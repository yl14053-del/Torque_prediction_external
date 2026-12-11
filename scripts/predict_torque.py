#!/usr/bin/env python3
"""Apply a trained torque estimator to a single robot trajectory."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import (
    arm_reach, collector_robot, gravity_direction, is_suction_run, model_features, read_calibration, sample_context,
    task_masks,
)
from torque_estimation.history import batched_history_window, prediction_frame_indices
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.normalization import load_torque_stats, robot_type
from torque_estimation.shared_context import SharedContextTransformer
from torque_estimation.task_states import predict_window, task_state_outputs
from plot_torque_prediction import plot_prediction, predict_flange_wrench


def prefix_end(data):
    if "task_start_frame" in data:
        return int(data["task_start_frame"])
    if "task_phase" not in data:
        return None
    task = np.flatnonzero(data["task_phase"] != 0)
    return int(task[0]) if len(task) else len(data["task_phase"])


def check_calibration(data, end, parser):
    if not 1 <= end <= len(data["time_s"]):
        parser.error("invalid calibration length")
    for flag in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
        if flag in data and data[flag][:end].any():
            parser.error(f"calibration includes frames with {flag}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("output", type=Path, help="new NPZ with time_s, frame_index and predicted torques (N m)")
    parser.add_argument("--plot", action="store_true",
                        help="plot predicted motor torque and flange force (tool torque for recordings "
                             "without model metadata or MuJoCo), overlaying available ground truth")
    parser.add_argument("--context-frames", type=int, help="clean prefix length in the calibration recording")
    parser.add_argument("--context-file", type=Path, help="separate calibration NPZ")
    parser.add_argument("--reach-m", type=float, help="arm reach for checkpoints trained with normalized inputs")
    parser.add_argument("--robot-type", help="robot model ID when trajectory has no parameters.json")
    parser.add_argument("--input-stats", type=Path, nargs="+",
                        help="reference torque stats for a new robot model; output statistics stay fixed")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(ckpt).eval()
    cfg = model.config
    shared = isinstance(model, SharedContextTransformer)
    trajectory = args.trajectory.resolve()
    run = next((p for p in trajectory.parents if (p / "parameters.json").is_file()), None)
    manifest = json.loads((run / "parameters.json").read_text()) if run is not None else None
    suction = manifest is not None and is_suction_run(manifest)
    context_file = args.context_file
    if suction and context_file is None:
        context_file = trajectory.parent.parent / "contexts/three_speed_28s.npz"
    reach = None
    torque_stats = None
    if cfg.normalize_inputs:
        recorded_root = run if run is not None else trajectory.parent.parent
        reach = args.reach_m if args.reach_m is not None else ckpt.get("reach_m", {}).get(str(recorded_root))
        if reach is None and manifest is not None:
            robot = collector_robot(manifest)
            reach = arm_reach(robot, None)
        if reach is None:
            parser.error("provide --reach-m for this trajectory")
        if cfg.input_torque_normalization == "reference_zscore":
            registry = dict(ckpt.get("input_torque_stats", {}))
            try:
                registry.update(load_torque_stats(args.input_stats))
            except (ValueError, KeyError, OSError) as exc:
                parser.error(str(exc))
            name = args.robot_type
            if name is None and manifest is not None:
                name = robot_type(collector_robot(manifest))
            if name is None:
                parser.error("provide --robot-type for a trajectory without robot metadata")
            if name not in registry:
                parser.error(f"no reference torque statistics for {name!r}; provide --input-stats")
            torque_stats = registry[name]
    masks = {}
    rate = ckpt["sample_hz"]
    context_rate = ckpt.get("context_sample_hz", rate)
    with np.load(args.trajectory, allow_pickle=False) as data:
        times = data["time_s"]
        try:
            frames = prediction_frame_indices(times, rate, recording_hz=rate if cfg.prediction_hz is None else None)
        except ValueError as exc:
            parser.error(str(exc))
        marked = prefix_end(data)
        if context_file:
            first = max(int(np.searchsorted(frames, marked or 0)), cfg.history_warmup)
        else:
            end = args.context_frames if args.context_frames is not None else marked
            if end is None:
                parser.error("provide --context-frames for a trajectory without task_phase")
            first = int(np.searchsorted(frames, end))
            if shared:
                check_calibration(data, end, parser)
                first = max(first, cfg.history_warmup)
                if not np.allclose(np.diff(times[:end]), 1 / context_rate, rtol=0.002, atol=1e-6):
                    parser.error(f"expected the calibration prefix at {context_rate} Hz or a --context-file")
            elif end < max(cfg.context_samples, cfg.history_warmup):
                parser.error("insufficient calibration prefix for this checkpoint")
        if first >= len(frames):
            parser.error("need at least one target frame with sufficient history")
        features = model_features(data, reach, cfg, torque_stats)
        history = torch.from_numpy(features[frames])
        if not context_file:
            if shared:
                context = torch.from_numpy(features[:end])[None]
            else:
                windows = sample_context(features[:first], cfg.context_samples, cfg.context_windows,
                                         data.get("context_anchor_frames"))
                context = torch.from_numpy(windows)[None]
        rated = torch.as_tensor(data["tau_max"], dtype=torch.float32)
        nominal = torch.as_tensor(data["tau_rigid_nominal"][frames], dtype=torch.float32)[None]
        gravity = torch.from_numpy(gravity_direction(data))[None]
        if suction:
            valid, contact = task_masks(data, data["task_phase"], int(frames[first]))
            masks = dict(valid_mask=valid[frames[first:]], contact_mask=contact[frames[first:]])
    if context_file:
        with np.load(context_file, allow_pickle=False) as donor:
            times_donor = donor["time_s"]
            if "context_round" in donor:
                raw, anchors = read_calibration(context_file, reach, cfg, torque_stats)
                end = len(times_donor)
                if args.context_frames is not None:
                    if not 1 <= args.context_frames <= len(raw):
                        parser.error("invalid calibration length")
                    raw = raw[:args.context_frames]
                    if anchors is not None:
                        anchors = anchors.clip(0, len(raw) - 1)
            else:
                end = args.context_frames if args.context_frames is not None else prefix_end(donor)
                end = len(times_donor) if end is None else end
                check_calibration(donor, end, parser)
                raw = model_features(donor, reach, cfg, torque_stats)[:end]
                anchors = donor.get("context_anchor_frames")
            if not np.allclose(np.diff(times_donor[:end]), 1 / context_rate, rtol=0.002, atol=1e-6):
                parser.error("calibration sampling rate differs from checkpoint")
            if raw.shape[1:] != features.shape[1:] or not np.isfinite(raw).all():
                parser.error("calibration features must be finite and match the target arm")
            if not shared:
                raw = sample_context(raw, cfg.context_samples, cfg.context_windows, anchors)
            context = torch.from_numpy(raw)[None]
    code = model.encode_context(context)
    predictions = []
    probabilities = []
    for start in range(first, len(frames), 128):
        end = min(start + 128, len(frames))
        pred, logits = predict_window(model, batched_history_window(history, start, end, cfg), code, gravity)
        nm = model.torques_nm(pred, nominal[:, start:end], rated)
        predictions.append(torch.stack(nm, dim=-1)[0])
        if logits is not None:
            probabilities.append(logits[0].sigmoid())
    names = (("tau_motor", "tau_ext_tool") if cfg.output_channels == 2
             else ("tau_motor", "tau_ext", "tau_ext_tool"))
    values = {name: value.numpy() for name, value in zip(names, torch.cat(predictions).unbind(-1))}
    if probabilities:
        values.update(task_state_outputs(torch.cat(probabilities).numpy()))
    frame = frames[first:]
    if suction:
        with np.load(args.trajectory, allow_pickle=False) as data:
            wrench, sigma_min = predict_flange_wrench(data, frame, values["tau_ext_tool"])
        values.update(wrench_tool_flange=wrench, jacobian_scaled_sigma_min=sigma_min)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, frame_index=frame, time_s=times[frame],
                            **values, **masks)
    motor = values["tau_motor"]
    print(f"{len(motor)} frames x {motor.shape[1]} joints -> {args.output}")
    if args.plot:
        print(plot_prediction(args.trajectory, args.output))


if __name__ == "__main__":
    main()

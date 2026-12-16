#!/usr/bin/env python3
"""Infer legacy v1, Tianji v2, or Sculptor EVT/DVT v4 trajectories.

Writes per-trajectory NPZ/PNG/JSON, config/trajectory CSVs and a summary JSON.
Output statistics stay fixed. EVT checkpoints can use DVT's unloaded
calibrations for the per-joint nominal-torque input statistics. Re-running
an identical invocation resumes completed trajectories.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, deque
import csv
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from torque_estimation.data import (
    gravity_direction, is_evt_run, is_suction_run, model_features, read_calibration, read_scenes,
    scene_torque_stats, task_masks,
)
from torque_estimation.history import batched_history_window, prediction_frame_indices
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.normalization import reference_torque_stats
from torque_estimation.task_states import predict_window, sidecar_path, task_state_outputs
from torque_estimation.task_validation import evaluate_states, evaluate_torque_events, state_metrics, torque_event_metrics
from plot_torque_prediction import plot_prediction, predict_flange_wrench
from predict_torque import prefix_end


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def config_signatures(directory):
    path = Path(directory) / "scene.json"
    if path.is_file():
        meta = json.loads(path.read_text())
        return {json.dumps(robot["params"], sort_keys=True) for robot in meta["robots"]}
    path = Path(directory) / "robot_config.json"
    if path.is_file():
        return {json.dumps(json.loads(path.read_text())["params"], sort_keys=True)}
    raise FileNotFoundError(f"No physical configuration metadata in {directory}")


def error_totals(predictions, truth, masks):
    totals = {}
    for subset, mask in masks.items():
        totals[subset] = {}
        for key in truth:
            error = (predictions[key] - truth[key])[mask].astype(np.float64)
            totals[subset][key] = dict(frames=len(error),
                                      abs_sum=np.abs(error).sum(0).tolist(),
                                      sq_sum=np.square(error).sum(0).tolist())
    return totals


def merge_totals(rows):
    result = {}
    for row in rows:
        for subset, signals in row.items():
            for key, stats in signals.items():
                entry = result.setdefault(subset, {}).setdefault(
                    key, dict(frames=0, abs_sum=np.zeros(len(stats["abs_sum"])),
                              sq_sum=np.zeros(len(stats["sq_sum"]))))
                entry["frames"] += stats["frames"]
                entry["abs_sum"] += stats["abs_sum"]
                entry["sq_sum"] += stats["sq_sum"]
    return result


def metrics(totals):
    result = {}
    for subset, signals in totals.items():
        result[subset] = {}
        for key, stats in signals.items():
            n = stats["frames"]
            absolute, squared = np.array(stats["abs_sum"]), np.array(stats["sq_sum"])
            result[subset][key] = dict(
                frames=n, unit="N" if key == "force" else "N m",
                mae=float(absolute.mean() / n) if n else None,
                rmse=float(np.sqrt(squared.mean() / n)) if n else None,
                mae_per_axis=(absolute / n).tolist() if n else None,
                rmse_per_axis=np.sqrt(squared / n).tolist() if n else None)
    return result


def render_and_evaluate(trajectory, output, values, robot, context_frames=None, sample_hz=None, takeoff_label=None):
    """CPU worker: score and render joint torques and flange force."""
    torch.set_num_threads(1)
    trajectory, output = Path(trajectory), Path(output)
    frame = values["frame_index"]
    extra_metrics = {}
    with np.load(trajectory, allow_pickle=False) as src:
        valid, contact = task_masks(src, src["task_phase"], int(frame[0]))
        valid, contact = valid[frame], contact[frame]
        masks = dict(all=valid, contact=valid & contact, free=valid & ~contact)
        values.update(valid_mask=valid, contact_mask=contact)
        wrench, sigma_min = predict_flange_wrench(src, frame, values["tau_ext_tool"], robot)
        values.update(wrench_tool_flange=wrench, jacobian_scaled_sigma_min=sigma_min)
        truth = {key: src[key][frame] for key in ("tau_motor", "tau_ext_tool")}
        truth["force"] = src["wrench_tool_flange"][frame, :3]
        scores = error_totals(dict(values, force=wrench[:, :3]), truth, masks)
        if sample_hz is not None:
            extra_metrics["torque_events"] = evaluate_torque_events(
                src, trajectory, frame, valid, values["tau_ext_tool"], sample_hz, takeoff_label)
            if "task_state" in values:
                extra_metrics["task_state_metrics"] = evaluate_states(src, frame, valid, values["task_state"], sample_hz)
    if not valid.any() or not all(np.isfinite(x).all() for x in values.values() if x.dtype.kind in "fciub"):
        raise ValueError(f"{trajectory}: no valid frames or non-finite predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    # A missing JSON marks an interrupted trajectory. The caller only resumes
    # existing products with matching manifest provenance.
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(output)
    plot_prediction(trajectory, output, external_force=True)
    config = trajectory.parent.parent.name if trajectory.parent.name == "episodes" else trajectory.parent.name
    record = dict(config=config, trajectory=trajectory.stem,
                  source=str(trajectory), output=str(output), predicted_frames=len(frame),
                  context_frames=int(frame[0]) if context_frames is None else context_frames,
                  totals=scores, metrics=metrics(scores), **extra_metrics)
    write_json(output.with_suffix(".json"), record)
    return record


@torch.inference_mode()
def infer(model, checkpoint, trajectory, scene, device, chunk, code=None):
    cfg = model.config
    rate = checkpoint["sample_hz"]
    with np.load(trajectory, allow_pickle=False) as data:
        times = data["time_s"]
        recording_rate = rate if cfg.prediction_hz is None else scene.sample_hz
        frames = prediction_frame_indices(times, rate, recording_hz=recording_rate)
        prefix = prefix_end(data)
        if prefix is None:
            raise ValueError(f"{trajectory}: insufficient calibration or task frames")
        first = int(np.searchsorted(frames, prefix))
        if code is not None:
            first = max(first, cfg.history_warmup)
        if first < cfg.history_warmup or first >= len(frames):
            raise ValueError(f"{trajectory}: insufficient calibration or task frames")
        if code is None:
            if scene.sample_hz != checkpoint.get("context_sample_hz", rate):
                raise ValueError(f"{trajectory}: calibration sample rate differs from checkpoint")
            for key in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
                if data[key][:prefix].any():
                    raise ValueError(f"{trajectory}: calibration contains {key}")
        stats = scene_torque_stats(scene, cfg, checkpoint.get("input_torque_stats"))
        features = model_features(data, scene.reach_m, cfg, stats)
        if not np.isfinite(features).all():
            raise ValueError(f"{trajectory}: non-finite features")
        history = torch.from_numpy(features[frames]).to(device)
        nominal = torch.as_tensor(data["tau_rigid_nominal"][frames], device=device).unsqueeze(0)
        rated = torch.as_tensor(data["tau_max"], device=device)
        gravity = torch.as_tensor(gravity_direction(data), device=device).unsqueeze(0)
    if code is None:
        code = model.encode_context(torch.from_numpy(features[:prefix]).unsqueeze(0).to(device))
    outputs = []
    probabilities = []
    for start in range(first, len(frames), chunk):
        end = min(start + chunk, len(frames))
        pred, logits = predict_window(model, batched_history_window(history, start, end, cfg), code, gravity)
        decoded = model.torques_nm(pred, nominal[:, start:end], rated)
        outputs.append(torch.stack(decoded, dim=-1)[0].cpu())
        if logits is not None:
            probabilities.append(logits[0].sigmoid().cpu())
    names = ("tau_motor", "tau_ext_tool") if cfg.output_channels == 2 else ("tau_motor", "tau_ext", "tau_ext_tool")
    result = dict(frame_index=frames[first:], time_s=times[frames[first:]],
                  **{k: v.numpy() for k, v in zip(names, torch.cat(outputs).unbind(-1))})
    if probabilities:
        result.update(task_state_outputs(torch.cat(probabilities).numpy()))
    return result


def write_csv(path, rows):
    columns = ["config", "trajectory", "subset", "frames", "motor_mae_nm", "tool_mae_nm", "force_mae_n",
               "motor_rmse_nm", "tool_rmse_nm", "force_rmse_n"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            for subset, values in row["metrics"].items():
                motor, tool = values["tau_motor"], values["tau_ext_tool"]
                force = values.get("force", {})
                writer.writerow(dict(config=row["config"], trajectory=row.get("trajectory", "ALL"),
                                     subset=subset, frames=motor["frames"], motor_mae_nm=motor["mae"],
                                     tool_mae_nm=tool["mae"], force_mae_n=force.get("mae"),
                                     motor_rmse_nm=motor["rmse"], tool_rmse_nm=tool["rmse"], force_rmse_n=force.get("rmse")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path, help="a collector run or its parent containing one run")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--configs", nargs="+", help="infer only the named configurations")
    parser.add_argument("--takeoff-labels", type=Path,
                        help="optional replayed platform-contact sidecars for pre-takeoff torque evaluation")
    args = parser.parse_args()
    if min(args.workers, args.chunk) < 1:
        parser.error("workers and chunk must be positive")
    torch.set_num_threads(2)
    # Keep inference consistent with the original CPU CLI: the fused CUDA
    # Transformer eval path differs measurably for this trained checkpoint.
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    roots = ([args.dataset] if (args.dataset / "parameters.json").is_file()
             else [p.parent for p in sorted(args.dataset.rglob("parameters.json"))])
    if len(roots) != 1:
        parser.error("dataset must contain exactly one collector run")
    run = roots[0].resolve()
    parameters = json.loads((run / "parameters.json").read_text())
    suction = is_suction_run(parameters)
    tianji = parameters.get("format_version") == 2 and parameters.get("collector") == "tianji_collection"
    standalone_context = suction or tianji
    if parameters.get("format_version") != 1 and not standalone_context:
        parser.error("this batch command expects legacy v1, Tianji v2 or Sculptor EVT/DVT v4 trajectories")
    if args.takeoff_labels and not is_evt_run(parameters):
        parser.error("platform takeoff evaluation requires an EVT run")
    # Training can replace best.pt while inference is running.
    checkpoint_data = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_data), map_location="cpu", weights_only=True)
    model = model_from_checkpoint(checkpoint, require_shared=True).eval().to(args.device)
    scenes = read_scenes(run, None, normalize_inputs=model.config.normalize_inputs)
    registry = checkpoint.get("input_torque_stats") or {}
    dvt_reference = None
    if (scenes[0].robot_type == "sculptor_DVT" and "sculptor_DVT" not in registry
            and model.config.normalize_inputs and model.config.input_torque_normalization == "reference_zscore"):
        references = sorted({scene.contexts["three_speed_28s"] for scene in scenes})
        stats = reference_torque_stats(references)
        checkpoint["input_torque_stats"] = {**registry, "sculptor_DVT": stats}
        dvt_reference = dict(stats, sha256={str(path): sha256(path) for path in references})
    if args.configs:
        unknown = set(args.configs) - {scene.directory.name for scene in scenes}
        if unknown:
            parser.error(f"unknown configurations: {', '.join(sorted(unknown))}")
        scenes = [scene for scene in scenes if scene.directory.name in args.configs]
    rate = checkpoint["sample_hz"]
    allowed_rates = (rate,) if model.config.prediction_hz is None else (rate, 2 * rate)
    if any(s.sample_hz not in allowed_rates for s in scenes):
        parser.error("collector rate does not match checkpoint")
    if standalone_context and any("three_speed_28s" not in (s.contexts or {}) for s in scenes):
        parser.error("batch inference requires a three_speed_28s calibration for each selected configuration")
    tasks = [(scene, scene.directory / name) for scene in scenes for name in sorted(scene.files)]
    missing = [str(path) for _, path in tasks if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    takeoff_labels = {}
    if args.takeoff_labels:
        for _, trajectory in tasks:
            path = sidecar_path(trajectory, args.takeoff_labels.resolve())
            if path.is_file():
                takeoff_labels[trajectory] = path
        if not takeoff_labels:
            parser.error("--takeoff-labels has no sidecars for the requested trajectories")
    has_task_states = "task_state_names" in checkpoint
    event_rate = checkpoint["sample_hz"] if has_task_states or args.takeoff_labels else None
    trained = set().union(*(config_signatures(p) for p in checkpoint["train_scenes"]))
    overlap = [s.directory.name for s in scenes if config_signatures(s.directory) & trained]
    manifest = dict(checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=hashlib.sha256(checkpoint_data).hexdigest(),
                    checkpoint_epoch=checkpoint["epoch"], architecture=checkpoint["architecture"],
                    dataset=str(run), configs=len(scenes), trajectories=len(tasks),
                    sources=[str(p) for _, p in tasks], device=args.device, chunk=args.chunk,
                    precision="float32; TF32 and fused MHA eval fastpath disabled",
                    context="own clean phase-0 prefix, before task; no task frames in context",
                    normalization="fixed checkpoint statistics; no fitting on inference data",
                    physical_configs_overlapping_training=overlap,
                    metric_mask="task_phase > 0 and != 99; excludes limit_active and self_collision",
                    contact="ext_tool_active OR ext_link_active",
                    force="flange-frame damped inverse of J.T from predicted tool torque; damping=0.02",
                    plot="all post-calibration frames, including idle padding; MAE uses metric_mask",
                    script_sha256={p.name: sha256(p) for p in (Path(__file__), ROOT / "scripts/plot_torque_prediction.py")})
    if suction:
        robot_name = scenes[0].robot_type.removeprefix("sculptor_")
        manifest.update(context="phase 0 of each configuration's standalone three_speed_28s recording",
                        metric_mask="valid task frames before task_finished; excludes phase 99, limits and self collision",
                        contact="box contact, link contact or nonzero tool torque",
                        force="flange-frame damped inverse of J.T from predicted tool torque; "
                              f"Jacobian from recorded {robot_name} geometry; damping=0.02")
    if tianji:
        manifest.update(context="each configuration's standalone three_speed_28s recording",
                        plot="task frames after history warmup; MAE uses metric_mask",
                        force="flange-frame damped inverse of J.T from predicted tool torque; "
                              "Jacobian from Tianji arm geometry at recorded joint angles; damping=0.02")
        for path in (ROOT / "tianji_collection/model.py", ROOT / parameters["config"]["robot"]["xml"]):
            manifest["script_sha256"][path.name] = sha256(path)
    if dvt_reference is not None:
        manifest.update(normalization="DVT nominal-torque input statistics from standalone unloaded calibrations; "
                                      "checkpoint feature scaling and output statistics",
                        dvt_input_torque_stats=dvt_reference)
    if model.config.prediction_hz is not None:
        manifest.update(sample_hz=rate, context_sample_hz=checkpoint["context_sample_hz"],
                        long_history_hz=model.config.long_history_hz)
    if event_rate is not None:
        manifest.update(task_state_names=checkpoint.get("task_state_names", []),
                        takeoff_labels={str(path): sha256(path) for path in takeoff_labels.values()})
        for name in ("task_states.py", "task_validation.py"):
            manifest["script_sha256"][name] = sha256(ROOT / "src/torque_estimation" / name)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Output manifest differs; choose a new output directory")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Refusing to reuse a nonempty output directory without a matching manifest")
        write_json(manifest_path, manifest)
    started = time.monotonic()
    records = []
    def report(record):
        records.append(record)
        count = len(records)
        if count == 1 or count % 20 == 0 or count == len(tasks):
            progress = dict(completed=count, total=len(tasks), elapsed_seconds=round(time.monotonic() - started, 1),
                            last=f"{record['config']}/{record['trajectory']}")
            write_json(args.output / "progress.json", progress)
            message = json.dumps(progress)
            print(message, flush=True)
            with (args.output / "inference.log").open("a") as stream:
                stream.write(message + "\n")
    print(f"{len(scenes)} configs / {len(tasks)} trajectories; device={args.device}; training overlap={overlap}", flush=True)
    pending = deque()
    code = None
    context_path = None
    context_frames = None
    robot = None if suction else parameters["config"]["robot"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for scene, trajectory in tasks:
            output = args.output / scene.directory.name / trajectory.name
            if all(output.with_suffix(suffix).is_file() for suffix in (".npz", ".png", ".json")):
                report(json.loads(output.with_suffix(".json").read_text()))
                continue
            if standalone_context and context_path != scene.contexts["three_speed_28s"]:
                context_path = scene.contexts["three_speed_28s"]
                stats = scene_torque_stats(scene, model.config, checkpoint.get("input_torque_stats"))
                features, _ = read_calibration(context_path, scene.reach_m, model.config, stats,
                                               sample_hz=checkpoint.get("context_sample_hz"))
                context_frames = len(features)
                with torch.inference_mode():
                    code = model.encode_context(torch.from_numpy(features)[None].to(args.device))
            values = infer(model, checkpoint, trajectory, scene, args.device, args.chunk, code)
            pending.append(pool.submit(render_and_evaluate, trajectory, output, values, robot, context_frames,
                                       event_rate, takeoff_labels.get(trajectory)))
            if len(pending) >= 2 * args.workers:
                report(pending.popleft().result())
        while pending:
            report(pending.popleft().result())
    records.sort(key=lambda row: (row["config"], row["trajectory"]))
    grouped = defaultdict(list)
    for record in records:
        grouped[record["config"]].append(record["totals"])
    configs = [dict(config=name, trajectories=len(rows), metrics=metrics(merge_totals(rows)))
               for name, rows in sorted(grouped.items())]
    summary = dict(configs=len(configs), trajectories=len(records),
                   predicted_frames=sum(row["predicted_frames"] for row in records),
                   elapsed_seconds=time.monotonic() - started,
                   pooled=metrics(merge_totals(row["totals"] for row in records)),
                   per_config=configs, physical_configs_overlapping_training=overlap)
    if event_rate is not None:
        summary["torque_events"] = torque_event_metrics(records)
    if has_task_states:
        summary["task_state_metrics"] = state_metrics(records)
    summary["equal_config_mae"] = {}
    for subset, signals in summary["pooled"].items():
        row = {}
        for key in signals:
            values = [r["metrics"][subset][key]["mae"] for r in configs if r["metrics"][subset][key]["mae"] is not None]
            row[key] = sum(values) / len(values) if values else None
        summary["equal_config_mae"][subset] = row
    write_csv(args.output / "metrics_by_trajectory.csv", records)
    write_csv(args.output / "metrics_by_config.csv", configs)
    write_json(args.output / "summary.json", summary)
    print("COMPLETE " + json.dumps(summary["pooled"]["all"]), flush=True)


if __name__ == "__main__":
    main()

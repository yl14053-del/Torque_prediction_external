#!/usr/bin/env python3
"""Reconstruct DVT torque features and predict from a LeRobot v3 recording.

Run a single episode with this command.
    python scripts/predict_torque_lerobot.py real_data/DVT_02/POC runs/torque/poc --episodes 0

Omit --episodes to process the whole dataset. Outputs contain reconstructed
inputs and torque predictions in Nm. This uses simulated unloaded calibration,
recorded arm targets as servo target proxies, and resampled 30 Hz observations.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "runs/torque/evt_dual_rate_100hz_20hz_val9/best.pt"
JOINTS = tuple(f"elfin_joint{i}" for i in range(1, 7))


def read_lerobot(dataset, requested):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("expected a LeRobot v3.0 dataset")
    fps = info["fps"]
    if not isinstance(fps, int) or fps <= 0:
        raise ValueError("expected a positive integer LeRobot frame rate")

    episodes = pq.read_table(
        dataset / "meta/episodes",
        columns=["episode_index", "length", "dataset_from_index", "dataset_to_index"],
    ).to_pylist()
    by_id = {row["episode_index"]: row for row in episodes}
    if len(by_id) != len(episodes) or len(by_id) != info["total_episodes"]:
        raise ValueError("episode metadata disagrees with meta/info.json")
    selected = sorted(set(requested) if requested else by_id)
    if unknown := sorted(set(selected) - by_id.keys()):
        raise ValueError(f"unknown episode indices: {unknown}")
    if not selected:
        raise ValueError("dataset contains no episodes")

    state_key, action_key = "observation.state", "action"
    table = pq.read_table(
        dataset / "data", filters=[("episode_index", "in", selected)],
        columns=["episode_index", "frame_index", "index", "timestamp", state_key, action_key],
    ).sort_by("index")
    lengths = [by_id[i]["length"] for i in selected]
    if sum(lengths) != len(table):
        raise ValueError("Parquet row count disagrees with episode metadata")

    offset = 0
    columns = {key: table[key].to_numpy() for key in ("episode_index", "frame_index", "index", "timestamp")}
    for idx, length in zip(selected, lengths):
        row = by_id[idx]
        section = slice(offset, offset + length)
        indices = np.arange(length)
        if (length < 2 or not np.all(columns["episode_index"][section] == idx)
                or not np.array_equal(columns["frame_index"][section], indices)
                or not np.array_equal(columns["index"][section] - row["dataset_from_index"], indices)
                or row["dataset_to_index"] - row["dataset_from_index"] != length
                or not np.allclose(columns["timestamp"][section], indices / fps, rtol=1e-7, atol=1e-6)):
            raise ValueError(f"episode {idx}: invalid frame indices or timestamps")
        offset += length

    def read_features(key, names):
        feature = info["features"][key]
        width, = feature["shape"]
        if (not feature["names"] or len(set(feature["names"])) != width
                or not set(names).issubset(feature["names"])):
            raise ValueError(f"{key}: expected named DVT channels {', '.join(names)}")
        column = table[key].combine_chunks()
        if column.null_count or np.any(pc.list_value_length(column).to_numpy() != width):
            raise ValueError(f"{key}: missing rows or wrong vector length")
        values = pc.list_flatten(column).to_numpy().reshape(len(table), width)
        values = values[:, [feature["names"].index(name) for name in names]]
        if not np.isfinite(values).all():
            raise ValueError(f"{key}: required channels contain non-finite values")
        return values

    state = read_features(state_key, JOINTS + tuple(f"{joint}_velocity" for joint in JOINTS)
                          + ("base_vx", "base_vy", "base_wz"))
    target = read_features(action_key, tuple(f"{joint}_action" for joint in JOINTS))
    return dict(fps=fps, episode_ids=selected, lengths=lengths, state=state, target=target)


def load_lerobot(dataset, requested, parquet_python):
    if parquet_python is None and importlib.util.find_spec("pyarrow") is not None:
        return read_lerobot(dataset, requested)
    if parquet_python is None:
        parquet_python = Path(sys.prefix).parent / "mujoco/bin/python"
        if not parquet_python.is_file():
            raise ValueError("install pyarrow or pass --parquet-python with a Python that has pyarrow")
    with TemporaryDirectory(prefix="torque-lerobot-") as directory:
        archive = Path(directory) / "recording.npz"
        worker = subprocess.run(
            [str(parquet_python), str(Path(__file__).resolve()), "--read-parquet", str(dataset),
             str(archive), *(str(idx) for idx in requested or ())],
            capture_output=True, text=True,
        )
        if worker.returncode:
            detail = worker.stderr.strip() or f"reader exited with code {worker.returncode}"
            raise ValueError(f"cannot read LeRobot with {parquet_python}: {detail}")
        with np.load(archive, allow_pickle=False) as data:
            return dict(data)


class DVTDynamics:
    def __init__(self):
        import mujoco
        from collect_dvt_suction_dataset import configure_dvt
        from suction_collection.model import nominal_model

        configure_dvt()
        self.model, self.robot = nominal_model()
        self.data = mujoco.MjData(self.model)
        self.mujoco = mujoco
        self.rne = np.empty(self.model.nv)

    def complete(self, state, targets, fps, rate):
        from suction_collection.config import QD_MAX, TAU_MAX

        frames = np.arange((len(state) - 1) * rate // fps + 1)
        times = frames / rate
        source_times = np.arange(len(state)) / fps
        source_frame = frames * fps // rate

        def interpolate(values):
            return np.column_stack([np.interp(times, source_times, col) for col in values.T])

        q, qd, base_velocity = np.split(interpolate(state), (6, 12), axis=1)
        qdd, base_acceleration = np.split(interpolate(np.gradient(state[:, 6:], 1 / fps, axis=0)), (6,), axis=1)
        # Use the same interpolation for actual and target position so
        # resampling alone cannot introduce a sawtooth in tracking error.
        command = interpolate(targets).astype(np.float32)
        # For planar motion RNE is invariant to world XY and yaw. Evaluate with
        # yaw zero and express inertial acceleration in that local orientation.
        base_acceleration[:, 0] -= base_velocity[:, 2] * base_velocity[:, 1]
        base_acceleration[:, 1] += base_velocity[:, 2] * base_velocity[:, 0]
        axes = np.empty((len(times), 6, 3), dtype=np.float32)
        anchors = np.empty_like(axes)
        nominal = np.empty((len(times), 6), dtype=np.float32)
        d, m, r, mj = self.data, self.model, self.robot, self.mujoco
        for i in range(len(times)):
            d.qpos[r.qa] = q[i]
            d.qvel[r.va], d.qvel[r.vb] = qd[i], base_velocity[i]
            d.qacc[r.va], d.qacc[r.vb] = qdd[i], base_acceleration[i]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_comVel(m, d)
            mj.mj_rne(m, d, 1, self.rne)
            rotation = d.xmat[r.base].reshape(3, 3)
            axes[i] = d.xaxis[r.arm_joints] @ rotation
            anchors[i] = (d.xanchor[r.arm_joints] - d.xpos[r.base]) @ rotation
            nominal[i] = self.rne[r.va]
        return dict(
            time_s=times, source_frame_index=source_frame,
            q=q.astype(np.float32), qd=qd.astype(np.float32), qdd=qdd.astype(np.float32),
            q_cmd=command, q_cmd_servo=command, joint_axis_base=axes, joint_pos_base=anchors,
            tau_rigid_nominal=nominal, gravity_dir_base=np.array([0, 0, -1], dtype=np.float32),
            qd_max=np.asarray(QD_MAX, dtype=np.float32), tau_max=np.asarray(TAU_MAX, dtype=np.float32),
        )


def infer_episode(model, code, trajectory, reach, stats, device, chunk):
    import torch
    from torque_estimation.data import model_features
    from torque_estimation.history import batched_history_window
    from torque_estimation.task_states import predict_window, task_state_outputs

    cfg = model.config
    features = model_features(trajectory, reach, cfg, stats)
    if not np.isfinite(features).all() or len(features) <= cfg.history_warmup:
        raise ValueError("need finite features and enough frames for the checkpoint history")
    history = torch.as_tensor(features, device=device)
    nominal = torch.as_tensor(trajectory["tau_rigid_nominal"], device=device).unsqueeze(0)
    rated = torch.as_tensor(trajectory["tau_max"], device=device)
    gravity = torch.as_tensor(trajectory["gravity_dir_base"], device=device).unsqueeze(0)
    outputs, probabilities = [], []
    for start in range(cfg.history_warmup, len(features), chunk):
        end = min(start + chunk, len(features))
        prediction, logits = predict_window(model, batched_history_window(history, start, end, cfg), code, gravity)
        torques = model.torques_nm(prediction, nominal[:, start:end], rated)
        outputs.append(torch.stack(torques, dim=-1)[0].cpu())
        if logits is not None:
            probabilities.append(logits[0].sigmoid().cpu())
    names = ("tau_motor", "tau_ext_tool") if cfg.output_channels == 2 else ("tau_motor", "tau_ext", "tau_ext_tool")
    values = dict(zip(names, torch.cat(outputs).numpy().transpose(2, 0, 1)))
    if probabilities:
        values.update(task_state_outputs(torch.cat(probabilities).numpy()))
    values["frame_index"] = np.arange(cfg.history_warmup, len(features))
    if any(not np.isfinite(value).all() for value in values.values() if value.dtype.kind == "f"):
        raise ValueError("inference produced non-finite predictions")
    return values


def run(args):
    import torch

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    from torque_estimation.data import EVT_POSITION_SCALE_M, read_calibration, sample_context
    from torque_estimation.model_loading import model_from_checkpoint
    from torque_estimation.normalization import reference_torque_stats
    from torque_estimation.shared_context import SharedContextTransformer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(checkpoint).eval().to(device)
    cfg = model.config
    rate = checkpoint["sample_hz"]
    context_rate = checkpoint.get("context_sample_hz", rate)
    calibration_run = args.calibration_run
    if calibration_run is None:
        runs = sorted((ROOT / "sim_data/dvt_suction_dataset").glob("*/parameters.json"))
        if len(runs) != 1:
            raise ValueError("specify a DVT simulation run with --calibration-run")
        calibration_run = runs[0].parent
    calibration = json.loads((calibration_run / "parameters.json").read_text())
    if calibration.get("robot", "").partition(";")[0] != "sculptor_DVT":
        raise ValueError(f"{calibration_run}: expected a Sculptor DVT calibration run")
    refs = sorted(calibration_run.glob("config_*/contexts/three_speed_28s.npz"))
    if not refs:
        raise ValueError(f"{calibration_run}: no DVT unloaded three_speed_28s calibrations")
    context_path = args.context_file or refs[0]
    reach = EVT_POSITION_SCALE_M if cfg.normalize_inputs else None
    stats = None
    if cfg.normalize_inputs and cfg.input_torque_normalization == "reference_zscore":
        stats = (checkpoint.get("input_torque_stats") or {}).get("sculptor_DVT")
        if stats is None:
            stats = reference_torque_stats(refs)

    features, anchors = read_calibration(context_path, reach, cfg, stats, sample_hz=context_rate)
    if not isinstance(model, SharedContextTransformer):
        features = sample_context(features, cfg.context_samples, cfg.context_windows, anchors)
    recordings = load_lerobot(args.dataset, args.episodes, args.parquet_python)
    fps = int(recordings["fps"])
    dynamics = DVTDynamics()
    manifest = dict(
        dataset=str(args.dataset.resolve()), checkpoint=str(args.checkpoint.resolve()),
        architecture=checkpoint.get("architecture"), source_fps=fps, prediction_hz=rate,
        context_hz=context_rate, device=device,
        episodes=[int(idx) for idx in recordings["episode_ids"]],
        context_file=str(context_path.resolve()), input_torque_stats=stats,
        units={"tau_motor": "Nm", "tau_ext_tool": "Nm", "tau_rigid_nominal": "Nm"},
        input_reconstruction={
            "joint_states": "linear interpolation; acceleration from velocity differences on the source grid",
            "q_cmd_servo": "linear interpolation of the recorded arm target on the joint-state grid",
            "nominal_torque": "DVT 1208 MuJoCo RNE with planar odometry and neutral suction pad",
            "gravity": "level chassis",
        },
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"{len(recordings['episode_ids'])} episodes, {fps} -> {rate} Hz, {device}, context {context_path}", flush=True)
    offset = 0
    with torch.inference_mode():
        code = model.encode_context(torch.from_numpy(features)[None].to(device))
        for idx, length in zip(recordings["episode_ids"], recordings["lengths"]):
            section = slice(offset, offset + length)
            offset += length
            completed = dynamics.complete(recordings["state"][section], recordings["target"][section], fps, rate)
            predicted = infer_episode(model, code, completed, reach, stats, device, args.chunk)
            frame = predicted["frame_index"]
            path = args.output / f"episode_{idx:06d}.npz"
            temporary = path.with_suffix(".tmp")
            input_times = completed.pop("time_s")
            source_frames = completed.pop("source_frame_index")
            with temporary.open("xb") as stream:
                # Keep prediction-aligned arrays plus the complete model input history.
                np.savez_compressed(
                    stream, episode_index=idx, time_s=input_times[frame],
                    source_frame_index=source_frames[frame], input_time_s=input_times,
                    **predicted, **completed,
                )
            temporary.replace(path)
            print(f"episode {idx}: {len(frame)} predicted frames -> {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="DVT LeRobot v3 dataset directory")
    parser.add_argument("output", type=Path, help="new directory for episode predictions")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--episodes", type=int, nargs="+", help="zero-based episode indices (default is all)")
    parser.add_argument("--calibration-run", type=Path, help="DVT simulation run with unloaded calibrations")
    parser.add_argument("--context-file", type=Path, help="override the default simulated context with a calibration NPZ")
    parser.add_argument("--parquet-python", type=Path, help="alternate Python interpreter with pyarrow")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default uses CUDA if available")
    parser.add_argument("--chunk", type=int, default=256, help="prediction frames per batch")
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")
    try:
        run(args)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--read-parquet"]:
        dataset, archive, *episodes = sys.argv[2:]
        try:
            recording = read_lerobot(Path(dataset), [int(idx) for idx in episodes])
        except (ImportError, KeyError, OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
        np.savez(archive, **recording)
    else:
        main()

#!/usr/bin/env python3
"""Collect equal-length three-speed path controls without editing the collector."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from torque_collect import config as C
from torque_collect.motions import task as task_module
from torque_collect.motions.air_pick import plan_air_pick
from torque_collect.recorder import load_scene_params
from torque_collect.runner import run_scene

# Fixed before evaluation, never selected using torque prediction errors.
VARIANTS = {
    "replayed_original": [0.0, 0.0, 0.0],
    "path_plus": [0.05, 0.04, 0.0],
    "path_minus": [-0.05, -0.04, 0.0],
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_npz(path, arrays):
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


class TranslatedIK:
    """Translate only the five air-pick waypoint targets, retaining orientation."""

    def __init__(self, ik, shift):
        self.ik, self.shift = ik, np.asarray(shift)

    def solve(self, position, rotation, seed):
        return self.ik.solve(position + self.shift, rotation, seed)


def calibration_planner(shift, frames):
    def plan(ik, checker, start, duration, dt, **kwargs):
        qs, meta = plan_air_pick(TranslatedIK(ik, shift), checker, start, duration, dt, **kwargs)
        # Legacy task_phase follows held commands: some prefixes have one extra
        # 200 Hz sample after the 28.058 s reference ends. Reproduce that last
        # home-pose hold exactly, rather than resampling or dropping a speed round.
        last_step = int(round(frames / (C.SIM["sample_hz"] * dt)))
        extension = max(0, last_step - len(qs))
        if extension:
            qs = np.concatenate((qs, np.repeat(qs[-1:], extension, axis=0)))
        meta.update(path_shift_xyz_m=shift, additional_terminal_hold_s=extension * dt,
                    reference_duration_s=duration)
        return qs, meta
    return plan


def checks(arrays, expected_frames, expected_times):
    if len(arrays["time_s"]) != expected_frames:
        raise ValueError("calibration frame count differs from the original")
    np.testing.assert_array_equal(arrays["time_s"], expected_times)
    if np.any(arrays["task_phase"] != 0):
        raise ValueError("control contains non-calibration frames")
    for flag in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
        if arrays[flag].any():
            raise ValueError(f"unclean control: {flag}")
    if not np.allclose(np.diff(arrays["time_s"]), 1 / C.SIM["sample_hz"], atol=1e-6, rtol=0.002):
        raise ValueError("noncontinuous timestamps")
    for name in ("q", "qd", "q_cmd", "tau_rigid_nominal", "joint_axis_base", "joint_pos_base"):
        if not np.isfinite(arrays[name]).all():
            raise ValueError("nonfinite signals")
    closure = float(np.abs(arrays["closure_err"]).max())
    if closure >= 1e-3:
        raise ValueError("dynamics balance check failed")
    return dict(frames=expected_frames, first_time_s=float(expected_times[0]),
                last_time_s=float(expected_times[-1]), sample_hz=C.SIM["sample_hz"],
                closure_max_nm=closure, q_min_rad=arrays["q"].min(0).tolist(),
                q_max_rad=arrays["q"].max(0).tolist(), qd_rms_rad_s=np.sqrt((arrays["qd"] ** 2).mean(0)).tolist(),
                tracking_error_rms_rad=np.sqrt(((arrays["q_cmd"] - arrays["q"]) ** 2).mean(0)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/torque/shared_context_20261201_213430_377475/inference/torque_5configs/context_mismatch/results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    source = read_json(args.source)
    protocol = dict(
        source=str(args.source.resolve()), source_sha256=sha(args.source),
        checkpoint=source["checkpoint"], checkpoint_sha256=source["checkpoint_sha256"],
        configs=source["configuration_order"], variants=VARIANTS,
        speed_multipliers=C.AIR_PICK_SPEEDS, planned_reference_s=C.AIR_PICK_DURATION_S,
        perturbation="Translate all five virtual air-pick waypoints; keep home pose, yaw, wrist offsets and timing.",
        equal_duration="Exact per-config timestamps/frame count match recorded original; 0 or 2 ms terminal hold matches legacy held-command prefix.",
        evaluation="All ten existing scenes per config, robot_00; identical task histories, targets and masks.",
        primary="Recorded original versus same-config alternative paths. Replayed original quantifies generation differences.",
        secondary="Cross all five configs with original/alternative paths on the same tasks to compare path and config effects.",
        source_code_sha256={str(p.relative_to(ROOT)): sha(p)
                            for base in (ROOT / "src", ROOT / "scripts", ROOT / "test")
                            for p in sorted(base.rglob("*.py"))},
        collector_sha256=sha(__file__), mujoco_version=mujoco.__version__,
        limitations=["Two fixed translated paths and five external physical configs; no claim about arbitrary paths.",
                     "Common initial posture and waveform timing are intentionally retained.",
                     "Exact speed factors/timing are held fixed; changed path can still change per-joint speed/amplitude.",
                     "Repeated scenes are not independent physical configs.",
                     "Inference only; model and normalization fixed; no no-context baseline training."],
    )
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError("resume protocol or source code changed")
    else:
        write_json(protocol_path, protocol)
    summaries = {}
    for config in source["configuration_order"]:
        donor = Path(source["context_donors"][config]["trajectory"])
        original_meta = read_json(donor.parent / "scene.json")
        scene, robots, duration = load_scene_params(donor.parent / "scene.json")
        scene = copy.deepcopy(scene)
        scene.n_robots = 1
        scene.endings = scene.endings[:1]
        for field in ("cube_placements", "cube_masses", "press_distances"):
            if getattr(scene, field) is not None:
                setattr(scene, field, getattr(scene, field)[:1])
        scene.air_pick_fixed_speeds = True
        scene.air_pick_repeats = 1
        with np.load(donor) as data:
            total = len(data["time_s"])
            frames = int(np.flatnonzero(data["task_phase"] != 0)[0])
            original = {k: data[k][:frames] if data[k].ndim and len(data[k]) == total else data[k]
                        for k in data.files}
        folder = args.output / "calibrations" / config
        folder.mkdir(parents=True, exist_ok=True)
        save_npz(folder / "recorded_original.npz", original)
        config_summary = dict(source=str(donor), source_sha256=sha(donor), params=robots[0].to_dict(),
                              recorded_original=checks(original, frames, original["time_s"]), variants={})
        for name, shift in VARIANTS.items():
            path, meta_path = folder / (name + ".npz"), folder / (name + ".json")
            if args.resume and path.exists() and meta_path.exists():
                config_summary["variants"][name] = read_json(meta_path)["checks"]
                print(f"Already complete: {config}/{name}", flush=True)
                continue
            previous = task_module.plan_air_pick
            task_module.plan_air_pick = calibration_planner(shift, frames)
            try:
                arrays, meta, _ = run_scene(scene, [robots[0]], duration, context_only=True)
            finally:
                task_module.plan_air_pick = previous
            data = arrays[0]
            if meta["robots"][0]["params"] != original_meta["robots"][0]["params"]:
                raise ValueError("physical config changed")
            if meta["robots"][0]["servo"] != original_meta["robots"][0]["servo"]:
                raise ValueError("actual servo settings changed")
            np.testing.assert_allclose(meta["q_start"], original_meta["q_start"], rtol=0, atol=1e-10)
            if meta["context"]["rounds"] != original_meta["context"]["rounds"]:
                raise ValueError("speed-round timing changed")
            check = checks(data, frames, original["time_s"])
            differences = {key: float(np.abs(data[key].astype(float) - original[key]).max())
                           for key in ("q", "qd", "q_cmd", "tau_rigid_nominal", "tau_motor")}
            check["difference_from_recorded_max_abs"] = differences
            if name != "replayed_original" and differences["q_cmd"] < 0.01:
                raise ValueError("alternative path is too similar to the original")
            save_npz(path, data)
            meta.update(variant=name, config_name=config, source_trajectory=str(donor), checks=check)
            write_json(meta_path, meta)
            config_summary["variants"][name] = check
            print(f"Collected {config}/{name}: {frames} frames, "
                  f"q_cmd change={differences['q_cmd']:.4g} rad, "
                  f"closure={check['closure_max_nm']:.2g} Nm", flush=True)
        summaries[config] = config_summary
        write_json(args.output / "collection_checks.json", summaries)
    changed = [p for p, checksum in protocol["source_code_sha256"].items() if sha(ROOT / p) != checksum]
    if changed:
        raise ValueError(f"main code changed: {changed}")
    print("All controls complete; main code unchanged.", flush=True)


if __name__ == "__main__":
    main()

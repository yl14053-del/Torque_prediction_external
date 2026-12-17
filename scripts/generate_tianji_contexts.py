"""Generate additional unloaded Tianji calibrations without touching v2 task runs."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tianji_collection import cli, config as C
from tianji_collection.labels import Contacts, Labels
from tianji_collection.model import build
from tianji_collection.runner import apply_servo, planning_model
from tianji_collection.trajectory import Planner, smooth


KINDS = ("guided", "multiaxis")
REAL_COMMANDS = C.ROOT / "real_data/compressed_records/tianji_noload/topic_csv/motion_control__record__joint_activate_cmd.csv"


@lru_cache(maxsize=1)
def load_commands(path):
    stamps, commands = [], []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            names = json.loads(row["name"])
            angles = json.loads(row["position"])
            commands.append([angles[names.index(name)] for name in C.RIGHT_JOINTS])
            stamps.append(int(row["header_stamp_ns"]))
    if not stamps:
        raise ValueError("empty Tianji command log")
    times = (np.asarray(stamps, dtype=np.int64) - stamps[0]) * 1e-9
    if (len(times) < 21 or times[-1] < 4 or not np.isfinite(commands).all()
            or not np.allclose(np.diff(times), .01, atol=.002, rtol=0)):
        raise ValueError("expected continuous 100 Hz unloaded Tianji commands")
    return times, savgol_filter(commands, 21, 3, axis=0)


def make_reference(commands, kind, seed, attempt):
    """Vary the path independently of servo gains. Never replay measured responses."""
    times, q = commands
    rng = np.random.default_rng([seed, KINDS.index(kind), attempt, 9427])
    center = q.mean(axis=0)
    offset = np.deg2rad(rng.uniform(-1., 1., 7) * [6, 4, 6, 5, 5, 5, 6])
    if kind == "guided":
        # Smooth time warp with positive derivative, preserving both endpoints.
        duration = times[-1] * rng.uniform(.92, 1.16)
        n = round(duration * C.SAMPLE_HZ) * C.STRIDE
        u = np.arange(n + 1) / n
        u += rng.uniform(-.18, .18) * np.sin(2 * np.pi * u) / (2 * np.pi)
        path = CubicSpline(times, q, bc_type="clamped")(u * times[-1])
        path = center + offset + (path - center) * rng.uniform(.83, 1.2, 7)
    else:
        # Each joint has independent low- and high-frequency excitation.
        t = np.arange(round(10 / C.DT) + 1)[:, None] * C.DT
        envelope = smooth(np.clip(np.minimum(t, 10 - t) / 1.1, 0, 1))

        def wave(low, high):
            return np.sin(2 * np.pi * (t * rng.uniform(low, high, 7) + rng.random(7)))

        amplitude = np.deg2rad([14, 8, 12, 14, 9, 12, 12]) * rng.uniform(.72, 1.14, 7)
        path = center + offset + envelope * amplitude * (.86 * wave(.22, .53) + .23 * wave(.66, 1.16))

    planner = Planner(*planning_model())
    planner.q = path[0].copy()
    planner.hold(C.SETTLE_S, C.Phase.SETTLE, 0.)
    planner._add(path[1:], C.Phase.CONTEXT, 0.)
    return planner.finish()


def simulate(params, ref):
    """Use the original controller, dynamics and joint labels at their native rates."""
    model, robot = build(params=params)
    data = mujoco.MjData(model)
    data.qpos[robot.qpos] = ref.q[0]
    mujoco.mj_forward(model, data)
    labels = Labels(model, robot)
    gravity = model.opt.gravity / np.linalg.norm(model.opt.gravity)
    gravity_base = gravity @ data.site_xmat[robot.base].reshape(3, 3)
    integral = np.zeros(7)
    stride = round(1 / (params.command_hz * C.DT))
    settle = round(C.SETTLE_S / C.DT)
    records = defaultdict(list)
    for k in range(len(ref.q)):
        mujoco.mj_step1(model, data)
        issued = k // stride * stride
        servo = max(0, (k - params.delay_steps) // stride * stride)
        save = k >= settle and k % C.STRIDE == 0
        if save:
            q, qd = data.qpos.copy(), data.qvel.copy()
        apply_servo(model, data, robot, ref, servo, integral, params)
        mujoco.mj_step2(model, data)
        if data.ncon or np.any(np.abs(data.ctrl[robot.motor]) >= C.TAU_MAX - 1e-6):
            raise ValueError("contact or motor saturation")
        if not save:
            continue
        frame = labels.compute(data, q, qd, Contacts(model, data, robot))
        if frame["limit_active"] or np.any(np.abs(frame["qd"]) > C.QD_MAX):
            raise ValueError("joint limit or excessive speed")
        frame.update(time_s=(k - settle) * C.DT, valid=True, task_phase=int(ref.phase[issued]),
                     q_cmd=ref.q[issued], q_cmd_servo=ref.q[servo], qd_cmd_servo=ref.qd[servo])
        for key, value in frame.items():
            records[key].append(value)

    arrays = {}
    for key, values in records.items():
        a = np.asarray(values)
        arrays[key] = a.astype(bool if a.dtype == bool else np.int16 if key == "task_phase" else np.float32)
    arrays.update(qd_max=C.QD_MAX.astype(np.float32), tau_max=C.TAU_MAX.astype(np.float32),
                  gravity_dir_base=gravity_base.astype(np.float32))
    if not all(np.isfinite(a).all() for a in arrays.values()) or np.any(arrays["task_phase"]):
        raise ValueError("invalid unloaded recording")
    closure = float(np.abs(arrays["closure_err"]).max())
    if closure > .001:
        raise ValueError("force balance failed")
    return arrays, dict(frames=len(arrays["q"]), max_closure_err_Nm=closure)


def generate(job):
    root, commands, config, kind = job
    folder = root / config["config_id"] / "contexts"
    stem = folder / kind
    params = C.RobotParams(**config["params"])
    template = load_commands(commands)
    for attempt in range(32):
        try:
            ref = make_reference(template, kind, config["seed"], attempt)
            arrays, stats = simulate(params, ref)
        except ValueError as exc:
            reason = str(exc)
            continue
        tmp = stem.with_suffix(".npz.tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(stem.with_suffix(".npz"))
        cli.write_json(stem.with_suffix(".json"), dict(
            complete=True, context=kind, config_id=config["config_id"], seed=config["seed"],
            configuration=config["params"], attempt=attempt, stats=stats))
        return stats["frames"], attempt
    raise ValueError(f"{stem}: no valid path in 32 attempts ({reason})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=C.ROOT / "sim_data/tianji/run_20261214_175748_512852")
    parser.add_argument("--commands", type=Path, default=REAL_COMMANDS, help="unloaded joint_activate_cmd CSV")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the context bank")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source = cli.load(args.source)
    load_commands(args.commands)
    root = args.output.resolve()
    if root.is_relative_to(args.source.resolve()) or args.workers < 1:
        parser.error("choose an output outside the source run and a positive worker count")
    jobs = []
    for name in source["config_ids"]:
        config = cli.read_json(args.source / name / "robot_config.json")
        if config["config_id"] != name:
            raise ValueError(f"{name}: mismatched robot configuration")
        jobs.extend((root, args.commands, config, kind) for kind in KINDS)
    root.mkdir(parents=True, exist_ok=False)
    for name in source["config_ids"]:
        (root / name / "contexts").mkdir(parents=True)
    print(f"Generating {len(jobs)} unloaded records in {root}", flush=True)
    frames, retries = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, (size, attempt) in enumerate(pool.map(generate, jobs), 1):
            frames += size
            retries += attempt
            if count % 20 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} records, {frames} frames, {retries} retries", flush=True)
    cli.write_json(root / "parameters.json", dict(
        format_version=1, robot_type="tianji", sample_hz=C.SAMPLE_HZ, contexts=KINDS,
        config_ids=source["config_ids"], source=str(args.source.resolve()), frames=frames,
        collector_fingerprint=source["fingerprint"], commands=str(args.commands.resolve()),
        commands_sha256=hashlib.sha256(args.commands.read_bytes()).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()

"""Compare a Tianji gain sweep with aligned real inputs, without fitting any delay."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def signals(path, *, task=False, real=False):
    with np.load(path) as data:
        q = data["q"]
        e = 1000 * (data["q_cmd_servo"].astype(float) - q)
        v = data["qd"].astype(float)
        t = data["time_s"]
        rate = 100 if real and task else 200
        if (e.shape != v.shape or e.shape != (len(t), 7) or not np.isfinite(e).all()
                or not np.isfinite(v).all() or not np.allclose(np.diff(t), 1/rate, atol=5e-6)):
            raise ValueError(f"expected finite seven-axis inputs at {rate} Hz in {path}")
        if real and "joint_names" in data:
            np.testing.assert_array_equal(data["joint_names"], [f"Joint{i}_R" for i in range(1, 8)])
        if task and not real:
            phase = data["task_phase"]
            valid = (phase > 0) & (phase != 99) & ~data["limit_active"] & ~data["self_collision"]
            valid[:int(data["task_start_frame"])] = False
            idx = np.flatnonzero(valid[::2]) * 2
            e, v = e[idx], v[idx]
    return np.stack((e, v), axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def compare(sim, real):
    """Percentage of real samples inside per-axis simulation P1..P99."""
    row = dict(sim_n=len(sim), real_n=len(real))
    for label, a in (("sim", sim), ("real", real)):
        if len(a):
            lo, hi = np.percentile(a, [1, 99])
            row.update({label+"_p01": lo, label+"_p99": hi, label+"_mean": a.mean(),
                        label+"_std": a.std(), label+"_rms": rms(a)})
    if len(sim) and len(real):
        row["coverage_pct"] = 100 * np.mean((real >= row["sim_p01"]) & (real <= row["sim_p99"]))
    return row


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def report(output, kind, parts, real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = np.concatenate(parts)
    rows = []
    fig, axes = plt.subplots(7, 2, figsize=(12, 12), layout="constrained")
    for j, pair in enumerate(axes):
        for k, (ax, name) in enumerate(zip(pair, ("error_mrad", "speed_rad_s"))):
            a, b = sim[:, j, k], real[:, j, k]
            stats = compare(a, b)
            rows.append(dict(joint=j+1, signal=name, speed_bin="all", **stats))
            # Empirical CDF on the complete range, with no histogram bin dependence.
            for x, color, label in [(a, "#007777", "sim"), (b, "#ca501f", "real")]:
                probs = np.linspace(0, 1, 501)
                ax.plot(np.quantile(x, probs), probs, color=color, label=label, lw=1.7)
            ax.set_ylim(-.04, 1.04)
            ax.grid(alpha=.2)
            ax.axvline(0, color="grey", lw=.6)
            ax.set_ylabel(f"J{j+1}")
            ax.set_title(f"{name}    P1-P99 coverage {stats['coverage_pct']:.1f}%", fontsize=10)
        for low, high in ((0, .01), (.01, .1), (.1, .3), (.3, np.inf)):
            def subset(data):
                speed = np.abs(data[:, j, 1])
                return data[(speed >= low) & (speed < high), j, 0]
            rows.append(dict(joint=j+1, signal="error_mrad", speed_bin=f"[{low},{high})",
                             **compare(subset(sim), subset(real))))
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Tianji  /  {kind}  /  cumulative distributions", fontsize=16)
    fig.savefig(output / f"{kind}.png", dpi=130)
    plt.close(fig)
    table(output / f"{kind}.csv", rows)
    covered = [r["coverage_pct"] for r in rows if r["speed_bin"] == "all" and r["signal"] == "error_mrad"]
    print(f"{kind}: sim {rms(sim[...,0]):.3f}, real {rms(real[...,0]):.3f} mrad RMS, "
          f"mean axis coverage {np.mean(covered):.1f}%")


def replay_unloaded(context, configs):
    """Isolate Kp/Kd by replaying one recorded reference with fixed nuisance parameters."""
    import mujoco
    from scipy.signal import savgol_filter
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tianji_collection import config as C
    from tianji_collection.model import build
    from tianji_collection.runner import apply_servo

    with np.load(context) as data:
        cmd = data["q_cmd_raw"][::2].astype(float)
        n = len(data["q"])
    if len(cmd) < 9 or not np.isfinite(cmd).all():
        raise ValueError("replay requires finite 100 Hz recorded commands")
    ref = SimpleNamespace(q=cmd, qd=savgol_filter(cmd, 9, 3, deriv=1, delta=.01, axis=0),
                          grip=np.zeros(len(cmd)))
    model, arm = build()
    for robot in configs:
        gains = robot["params"]
        params = C.RobotParams(gain_scale=gains["gain_scale"], damping_scale=gains["damping_scale"])
        d = mujoco.MjData(model)
        d.qpos[arm.qpos] = cmd[0]
        integral = np.zeros(7)
        samples = np.empty((n, 7, 2))
        stride = round(1 / (params.command_hz * C.DT))
        for k in range(-round(C.SETTLE_S / C.DT), n * C.STRIDE):
            mujoco.mj_step1(model, d)
            index = max(0, (k - params.delay_steps) // stride)
            apply_servo(model, d, arm, ref, index, integral, params)
            if d.ncon or np.any(np.abs(d.ctrl[arm.motor]) >= C.TAU_MAX):
                raise ValueError(f"{robot['config_id']}: contact or saturation in unloaded replay")
            if k >= 0 and k % C.STRIDE == 0:
                samples[k//C.STRIDE, :, 0] = 1000 * (cmd[index] - d.qpos[arm.qpos])
                samples[k//C.STRIDE, :, 1] = d.qvel[arm.dof]
            mujoco.mj_step2(model, d)
        if not np.isfinite(samples).all():
            raise ValueError(f"{robot['config_id']}: nonfinite replay")
        yield samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--real-context", required=True, type=Path)
    parser.add_argument("--real-task", type=Path)
    parser.add_argument("--replay-unloaded", action="store_true",
                        help="also replay real q_cmd_raw in simulation, varying only gains")
    parser.add_argument("--require-placed", action="store_true",
                        help="keep configs with at least one successful placement and score placed tasks only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run/"parameters.json").read_text())
    if manifest.get("collector") != "tianji_collection":
        parser.error("expected a Tianji v2 dataset")
    contexts, tasks, rows, configs = [], [], [], []
    for name in manifest["config_ids"]:
        folder = args.run/name
        robot = json.loads((folder/"robot_config.json").read_text())
        params = robot["params"]
        ctx = signals(folder/"contexts/three_speed_28s.npz")
        row = dict(config=name, band=robot.get("gain_band"), context_rms_mrad=rms(ctx[...,0]),
                   loaded=0, empty=0, lifted=0, placed=0, aborted=0, saturated_frames=0)
        for key in ("gain_scale", "damping_scale"):
            for i, value in enumerate(np.broadcast_to(params[key], (7,))):
                row[f"{key}_J{i+1}"] = value
        samples = []
        for path in sorted((folder/"episodes").glob("*.json")):
            meta = json.loads(path.read_text())
            if not meta.get("complete"):
                continue
            if not meta["task"].get("cube_present", True):
                row["empty"] += 1
                continue
            result = meta["stats"]["outcome"]
            row["loaded"] += 1
            row["lifted"] += result["lifted"]
            row["placed"] += result["placed"]
            row["aborted"] += "abort_reason" in result
            row["saturated_frames"] += meta["stats"]["saturated_frames"]
            if args.real_task and (not args.require_placed or result["placed"]):
                samples.append(signals(path.with_suffix(".npz"), task=True))
        if args.require_placed and not row["placed"]:
            continue
        configs.append(robot)
        contexts.append(ctx)
        if samples and sum(map(len, samples)):
            tasks.extend(samples)
            row["task_rms_mrad"] = rms(np.concatenate(samples)[...,0])
        rows.append(row)
    if not configs:
        parser.error("no configurations satisfy the requested filter")
    if args.real_task and not tasks:
        parser.error("no non-empty simulated task frames, omit --real-task for contexts only")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"inputs.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    real = signals(args.real_context, real=True)
    if args.replay_unloaded:
        replays = list(replay_unloaded(args.real_context, configs))
        for row, replay in zip(rows, replays):
            row["replay_rms_mrad"] = rms(replay[..., 0])
        report(args.output, "replay", replays, real)
    table(args.output/"configs.csv", rows)
    report(args.output, "context", contexts, real)
    if args.real_task:
        report(args.output, "task", tasks, signals(args.real_task, task=True, real=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stronger follow-up: exchange both virtual workstations at identical three-speed timing."""

import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np

from collect import (C, checks, load_scene_params, plan_air_pick, read_json, run_scene,
                     save_npz, sha, task_module, write_json)


class StationSwapIK:
    def __init__(self, ik):
        self.ik = ik

    def solve(self, position, rotation, seed):
        # 180-degree rotation about the original two-station midpoint. It maps
        # (0.10,-0.64) <-> (-0.14,-0.70), retaining height and target orientation.
        target = position.copy()
        target[:2] = 2 * np.array([-0.02, -0.67]) - position[:2]
        return self.ik.solve(target, rotation, seed)


def planner(frames):
    def plan(ik, checker, start, duration, dt, **kwargs):
        q, meta = plan_air_pick(StationSwapIK(ik), checker, start, duration, dt, **kwargs)
        extra = max(0, round(frames / (C.SIM["sample_hz"] * dt)) - len(q))
        if extra:
            q = np.concatenate((q, np.repeat(q[-1:], extra, axis=0)))
        meta.update(path_transform="exchange virtual stations in XY; retain height, yaw and start posture",
                    additional_terminal_hold_s=extra * dt)
        return q, meta
    return plan


def collect(parent):
    root = parent / "station_swap"
    root.mkdir(exist_ok=False)
    protocol = copy.deepcopy(read_json(parent / "protocol.json"))
    protocol.update(variants={"station_swap": "XY rotation by pi about (-0.02,-0.67) m"},
                    perturbation="Exchange virtual workstation positions; retain original home, yaw, wrist offsets and timing.",
                    collector_sha256=sha(__file__), parent_result=str(parent.resolve()),
                    design_note="Exploratory stronger control added after inspecting local translation results; no performance-based path selection.")
    protocol["limitations"].append("Only one station-swap trajectory; unchanged initial posture and motion schedule.")
    write_json(root / "protocol.json", protocol)
    source = read_json(protocol["source"])
    collected = {}
    for config in protocol["configs"]:
        path = Path(source["context_donors"][config]["trajectory"])
        original_meta = read_json(path.parent / "scene.json")
        scene, robots, duration = load_scene_params(path.parent / "scene.json")
        scene.n_robots = 1
        scene.endings = scene.endings[:1]
        for key in ("cube_placements", "cube_masses", "press_distances"):
            if getattr(scene, key) is not None:
                setattr(scene, key, getattr(scene, key)[:1])
        folder = root / "calibrations" / config
        folder.mkdir(parents=True)
        shutil.copyfile(parent / "calibrations" / config / "recorded_original.npz", folder / "recorded_original.npz")
        with np.load(folder / "recorded_original.npz") as original:
            timestamps = original["time_s"].copy()
            original_command = original["q_cmd"].copy()
        previous = task_module.plan_air_pick
        task_module.plan_air_pick = planner(len(timestamps))
        try:
            arrays, meta, _ = run_scene(scene, [robots[0]], duration, context_only=True)
        finally:
            task_module.plan_air_pick = previous
        assert meta["robots"][0]["params"] == original_meta["robots"][0]["params"]
        assert meta["robots"][0]["servo"] == original_meta["robots"][0]["servo"]
        assert meta["context"]["rounds"] == original_meta["context"]["rounds"]
        np.testing.assert_allclose(meta["q_start"], original_meta["q_start"], atol=1e-10, rtol=0)
        check = checks(arrays[0], len(timestamps), timestamps)
        check["q_cmd_max_change_rad"] = float(np.abs(arrays[0]["q_cmd"] - original_command).max())
        check["q_cmd_rms_change_rad_per_joint"] = np.sqrt(((arrays[0]["q_cmd"] - original_command) ** 2).mean(0)).tolist()
        meta["checks"] = check
        save_npz(folder / "station_swap.npz", arrays[0])
        write_json(folder / "station_swap.json", meta)
        collected[config] = check
        write_json(root / "collection_checks.json", collected)
        print(f"Collected {config}/station_swap: {len(timestamps)} frames; "
              f"max command change {check['q_cmd_max_change_rad']:.3f} rad", flush=True)


def evaluate(parent):
    import evaluate as evaluation
    evaluation.PATHS = ("recorded_original", "station_swap")
    evaluation.run(argparse.Namespace(result=parent / "station_swap", threads=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "evaluate"))
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    (collect if args.stage == "collect" else evaluate)(args.parent)

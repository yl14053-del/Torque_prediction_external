"""Command line: argument parsing and multi-process scheduling (plan section 9).

    python scripts/collect_torque_dataset.py --mode task --scenes 100 --robots-per-scene 10 --workers 8
    python scripts/collect_torque_dataset.py --mode task --scenes 1 --render
    python scripts/collect_torque_dataset.py --replay sim_data/torque_dataset/run_X/scene_0003
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C
from .params import sample_scene
from .recorder import load_scene_params, summary_entry, write_parameters, write_scene, write_summary

MODES = ("task", "air_pick", "joint_random", "static")


def scene_seed(base_seed: int, scene_idx: int) -> int:
    return base_seed * 100_003 + scene_idx


def _job(job: tuple) -> dict[str, Any]:
    scene_idx, seed, n_robots, context_s, run_dir, render_speed, fixed_robot, mode, repeats, fixed_speeds = job
    from .runner import _shared, run_scene

    t0 = time.time()
    try:
        _shared()
        motion = "air_pick" if mode == "air_pick" else "multisine"
        scene, robots = sample_scene(seed, n_robots, fixed_robot, context_motion=motion)
        if mode == "air_pick":
            scene.air_pick_repeats = repeats
            scene.air_pick_fixed_speeds = fixed_speeds
        viewer = None
        if render_speed:
            from .viewer import SceneViewer
            print(f"Preparing the {n_robots}-robot scene and trajectory; the viewer opens after planning.", flush=True)
            viewer = SceneViewer(speed=render_speed)
        try:
            arrays, meta, _ = run_scene(scene, robots, context_s, viewer_cb=viewer)
        finally:
            if viewer is not None:
                viewer.close()
        meta["timing_s"]["total"] = time.time() - t0
        write_scene(run_dir, scene_idx, arrays, meta)
        return {"ok": True, "entry": summary_entry(scene_idx, meta)}
    except Exception as e:  # a failed scene must not kill the run
        return {"ok": False, "scene": scene_idx, "seed": seed, "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}


def _report(res: dict[str, Any], i: int, n: int) -> None:
    if not res["ok"]:
        print(f"[{i}/{n}] scene {res['scene']:04d} FAILED: {res['error']}")
        return
    e = res["entry"]
    rob = e["robots"]
    closure = max((r["max_abs_closure_err_Nm"] or 0.0) for r in rob)
    g1 = sum(bool(r["grasp_ok_1"]) for r in rob)
    g2 = [r["grasp_ok_2"] for r in rob if r["grasp_ok_2"] is not None]
    fmax = max((r["max_tool_force_N"] or 0.0) for r in rob)
    print(f"[{i}/{n}] scene {e['scene']:04d} seed {e['seed']}  robots {len(rob)}  grasp1 {g1}/{len(rob)}  "
          f"grasp2 {sum(g2)}/{len(g2)}  closure {closure:.1e}  max|F_tool| {fmax:.0f} N  {e['wall_time_s']:.1f} s"
          + ("  (stopped in viewer)" if e["stopped_by_user"] else ""))


def replay(scene_path: Path) -> int:
    """Re-run a recorded scene from its scene.json and compare every array bit by bit."""
    from .runner import run_scene

    scene_path = Path(scene_path)
    scene_json = scene_path / "scene.json" if scene_path.is_dir() else scene_path
    scene, robots, context_s = load_scene_params(scene_json)
    params_json = scene_json.parent.parent / "parameters.json"
    if params_json.exists():
        import json
        cfg = json.loads(params_json.read_text(encoding="utf-8"))["config"]
        if cfg != C.as_dict(context_motion=scene.context_motion, context_s=context_s,
                            air_pick_fixed_speeds=scene.air_pick_fixed_speeds):
            print("WARNING: config.py differs from the run's parameters.json; results may differ")
    print(f"replaying {scene_json} (seed {scene.seed}, {scene.n_robots} robots)")
    arrays, _, _ = run_scene(scene, robots, context_s)
    bad = 0
    for i, a in enumerate(arrays):
        f = scene_json.parent / f"robot_{i:02d}.npz"
        if not f.exists():
            continue
        with np.load(f) as ref:
            diff = [k for k in ref.files if not np.array_equal(ref[k], a[k])]
            missing = sorted(set(ref.files) ^ set(a))
        status = "identical" if not diff and not missing else f"DIFFERENT: {diff + missing}"
        bad += bool(diff or missing)
        print(f"  robot_{i:02d}.npz: {status}")
    print("replay: all arrays identical" if not bad else f"replay: {bad} file(s) differ")
    return int(bool(bad))


def main(argv: list[str] | None = None, *, default_mode: str = "task") -> int:
    argv = sys.argv[1:] if argv is None else argv
    if any(arg == "--stage" or arg.startswith("--stage=") for arg in argv):
        from .staged import main as staged_main
        return staged_main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default=default_mode)
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--robots-per-scene", type=int,
                    help="robot count (task default 10, air_pick default 1). Air-pick robots share dynamics "
                         "and each draws its own initial and target cube poses.")
    ap.add_argument("--robot-params-from", type=Path, metavar="SCENE_JSON",
                    help="use robot 0's parameters from this scene.json for every robot in every new scene")
    ap.add_argument("--context", type=float, help="explicit calibration seconds; selects duration-based timing for air_pick "
                    "(default air_pick: one pass each at 0.8x, 1.0x, 1.3x, about 28.06 s)")
    ap.add_argument("--air-pick-repeats", type=int, metavar="N",
                    help="explicit cycles per round; selects duration-based air_pick timing")
    ap.add_argument("--seed", type=int, default=0, help="base seed; scene i uses seed*100003 + i")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output-dir", type=Path, default=C.ROOT / "sim_data/torque_dataset")
    ap.add_argument("--render", action="store_true", help="show a MuJoCo window (forces --workers 1); close it to stop")
    ap.add_argument("--render-speed", type=float, default=1.0, help="playback speed for --render (1 = real time)")
    ap.add_argument("--replay", type=Path, default=None, help="re-run a recorded scene directory and compare")
    args = ap.parse_args(argv)

    if args.replay is not None:
        return replay(args.replay)
    if args.mode not in ("task", "air_pick"):
        ap.error(f"--mode {args.mode} is not implemented yet (plan section 11, step 5)")
    air_pick = args.mode == "air_pick"
    args.air_pick_fixed_speeds = air_pick and args.context is None and args.air_pick_repeats is None
    if args.robots_per_scene is None:
        args.robots_per_scene = 1 if air_pick else 10
    if args.air_pick_fixed_speeds:
        args.context = C.AIR_PICK_DURATION_S
        args.air_pick_repeats = 1
    elif args.context is None:
        args.context = C.AIR_PICK_LEGACY_DURATION_S if air_pick else C.CONTEXT["duration_s"]
    if air_pick and (not np.isfinite(args.context) or args.context <= 0):
        ap.error("air_pick requires a positive, finite --context")
    if args.air_pick_repeats is not None and (not air_pick or args.air_pick_repeats < 1):
        ap.error("--air-pick-repeats requires air_pick mode and a positive count")
    if air_pick and args.air_pick_repeats is None:
        args.air_pick_repeats = max(1, int(np.floor(args.context / C.AIR_PICK_LEGACY_DURATION_S + 0.5)))
    if min(args.scenes, args.workers, args.robots_per_scene) < 1:
        ap.error("--scenes, --workers and --robots-per-scene must be positive")
    fixed_robot = None
    if args.robot_params_from is not None:
        try:
            _, recorded_robots, _ = load_scene_params(args.robot_params_from)
            fixed_robot = recorded_robots[0]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            ap.error(f"cannot read robot parameters from {args.robot_params_from}: {exc}")
    if args.render and args.workers != 1:
        print("--render: using a single worker")
        args.workers = 1

    run_dir = args.output_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    from .controller import min_workspace_inertia
    from .scene import build_nominal
    param_source = "one configuration sampled per scene" if air_pick else "sampled separately for each robot"
    write_parameters(run_dir, {k: v for k, v in vars(args).items()}, {
        "mode": args.mode,
        "scene_seed_rule": "scene i: seed = args.seed * 100003 + i",
        "robot_parameters": ("robot 0 from --robot-params-from" if fixed_robot is not None
                             else param_source),
        "servo_gain_design_inertia": min_workspace_inertia(build_nominal()).tolist(),
        "pushes": "off in task mode: external forces come only from real contacts",
    })

    render_speed = args.render_speed if args.render else None
    jobs = [(i, scene_seed(args.seed, i), args.robots_per_scene, args.context, run_dir, render_speed, fixed_robot,
             args.mode, args.air_pick_repeats, args.air_pick_fixed_speeds)
            for i in range(args.scenes)]
    print(f"{len(jobs)} scene(s) x {args.robots_per_scene} robots, mode {args.mode} -> {run_dir}")
    if air_pick:
        timing = "one pass each at 0.8x / 1.0x / 1.3x" if args.air_pick_fixed_speeds else "duration-based timing"
        print(f"Air-pick calibration: {timing}, {args.context:g} simulation seconds", flush=True)
    entries: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    t0 = time.time()

    def collect(res: dict[str, Any]) -> bool:
        (entries.append(res["entry"]) if res["ok"] else failed.append({k: res[k] for k in ("scene", "seed", "error")}))
        _report(res, len(entries) + len(failed), len(jobs))
        if not res["ok"]:
            print(res["traceback"])
        write_summary(run_dir, entries, failed)  # rewritten after every scene: a crash keeps the rest
        return res["ok"] and res["entry"]["stopped_by_user"]

    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for res in pool.imap_unordered(_job, jobs):
                collect(res)
    else:
        for j in jobs:
            if collect(_job(j)):
                print("viewer closed -> stopping (the partially recorded scene is kept)")
                break

    totals = write_summary(run_dir, entries, failed)
    if not entries:
        print(f"no scene recorded ({len(failed)} failed)")
        return 1
    grasp_rate = totals["grasp_ok_1_rate"]
    grasp_text = "n/a" if grasp_rate is None else f"{grasp_rate:.1%}"
    print(f"done in {time.time() - t0:.0f} s: {totals['scenes']} scene(s), {totals['scenes_failed']} failed, "
          f"worst closure {totals['worst_closure_err_Nm']:.1e} N m ({'PASS' if totals['closure_pass'] else 'CHECK LABELS'}), "
          f"grasp1 {grasp_text}, endings {totals['endings']}")
    return 0 if not failed else 1

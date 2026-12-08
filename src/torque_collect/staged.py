"""Two-stage collection: a fixed robot bank, three contexts, then synchronized task batches."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

from . import config as C
from .controller import ServoBank
from .labels import FIELDS
from .params import CubePlacement, RobotParams, SceneParams, sample_config_batch, sample_robot
from .recorder import write_json
from .runner import _shared, run_scene
from .scene import build_scene

FORMAT_VERSION = 2


def batch_seed(seed: int, batch: int) -> int:
    return int(np.random.SeedSequence([seed, 1, batch]).generate_state(1)[0])


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def record_complete(stem: Path) -> bool:
    if not stem.with_suffix(".npz").is_file() or not stem.with_suffix(".json").is_file():
        return False
    return read_json(stem.with_suffix(".json")).get("complete", False)


def load_bank(run: Path) -> tuple[dict, list[str], list[RobotParams]]:
    manifest = read_json(run / "parameters.json")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("--config-dir requires a format-version-2 run directory")
    if manifest["config"] != C.as_dict():
        raise ValueError("collector settings differ from parameters.json; restore the saved settings before resuming")
    if manifest["mujoco_version"] != mujoco.__version__:
        raise ValueError("MuJoCo version differs from parameters.json")
    if (manifest["contexts"] != C.CONFIG_CONTEXTS or
            manifest["context_reference_seed"] != C.CONTEXT_REFERENCE_SEED):
        raise ValueError("context definitions differ from parameters.json")
    ids = manifest["config_ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("invalid config registry")
    robots = []
    for config_id in ids:
        entry = read_json(run / config_id / "robot_config.json")
        if entry["config_id"] != config_id:
            raise ValueError(f"config id mismatch in {config_id}")
        robots.append(RobotParams(**entry["params"]))
    return manifest, ids, robots


def create_bank(args: argparse.Namespace) -> Path:
    count = 10 if args.configs is None else args.configs
    seed = 0 if args.seed is None else args.seed
    run = args.output_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir(parents=True, exist_ok=False)
    ids = [f"config_{i:04d}" for i in range(count)]
    robots, seeds = [], []
    for i in range(count):
        config_seed = int(np.random.SeedSequence([seed, 0, i]).generate_state(1)[0])
        seeds.append(config_seed)
        robots.append(sample_robot(np.random.default_rng(config_seed)))
    gains = ServoBank(robots, _shared()["inertia"]).gains()
    for i, (config_id, robot) in enumerate(zip(ids, robots)):
        folder = run / config_id
        (folder / "contexts").mkdir(parents=True)
        (folder / "episodes").mkdir()
        write_json(folder / "robot_config.json", {
            "format_version": FORMAT_VERSION, "config_id": config_id,
            "seed": seeds[i], "params": robot.to_dict(),
            "servo": {name: value[i] for name, value in gains.items()},
            "effective_delay_s": gains["delay_steps"][i] * C.SIM["dt"],
        })
    write_json(run / "parameters.json", {
        "format_version": FORMAT_VERSION, "created": datetime.now().astimezone().isoformat(),
        "mujoco_version": mujoco.__version__, "config": C.as_dict(),
        "seed": seed, "config_ids": ids, "contexts": C.CONFIG_CONTEXTS,
        "context_reference_seed": C.CONTEXT_REFERENCE_SEED,
        "fields": {**FIELDS, "context_anchor_frames": "zero-based event frame indices in the context",
                   "task_start_frame": "first task frame, after the recorded phase -1 history"},
        "episode_history": "the 0.5 s settling segment is recorded as phase -1 at time_s <= 0; "
                           "task_start_frame indexes the first task target",
        "schedule": "one scene per worker, one robot per config, synchronized episodes within each scene. "
                    "Shorter endings hold in phase 99",
        "sign_convention": "all tau_* act on the joint, using the MuJoCo convention",
        "balance": "tau_rigid_true + tau_armature = tau_motor + tau_friction + tau_ext_tool + tau_ext_link "
                   "+ tau_limit + tau_self + tau_equality + tau_other",
    })
    refresh_summary(run)
    return run


def refresh_summary(run: Path, *, failure: dict | None = None, resolved: tuple[str, str] | None = None) -> dict:
    path = run / "summary.json"
    failed = read_json(path).get("failed", []) if path.exists() else []
    if resolved is not None:
        failed = [f for f in failed if (f["stage"], f["record"]) != resolved]
    if failure is not None:
        failed = [f for f in failed if (f["stage"], f["record"]) != (failure["stage"], failure["record"])]
        failed.append(failure)
    configs, errors, grasps, second_grasps = {}, [], [], []
    for folder in sorted(run.glob("config_*")):
        contexts, episodes = [], []
        for stage, target in (("contexts", contexts), ("episodes", episodes)):
            for meta_path in sorted((folder / stage).glob("*.json")):
                if not meta_path.with_suffix(".npz").is_file():
                    continue
                meta = read_json(meta_path)
                if not meta.get("complete"):
                    continue
                target.append(meta_path.stem)
                stats = meta["robot"]["stats"]
                errors.append(stats["max_abs_closure_err_Nm"])
                if stage == "episodes":
                    for key, values in (("grasp_ok_1", grasps), ("grasp_ok_2", second_grasps)):
                        value = meta["robot"][key]
                        if value is not None:
                            values.append(value)
        configs[folder.name] = {"contexts": contexts, "episodes": len(episodes)}
    totals = {
        "configs": len(configs), "contexts": sum(len(c["contexts"]) for c in configs.values()),
        "episodes": sum(c["episodes"] for c in configs.values()),
        "worst_closure_err_Nm": max(errors, default=None),
        "closure_pass": bool(errors) and max(errors) < 1e-3,
        "grasp_ok_1_rate": float(np.mean(grasps)) if grasps else None,
        "grasp_ok_2_rate": float(np.mean(second_grasps)) if second_grasps else None,
    }
    write_json(path, {"format_version": FORMAT_VERSION, "totals": totals, "configs": configs, "failed": failed})
    return totals


def write_batch(run: Path, ids: list[str], arrays: list[dict], meta: dict, *,
                stage: str, name: str) -> None:
    """Commit JSON last so an interrupted NPZ write can be retried on the next invocation."""
    for i, (config_id, data) in enumerate(zip(ids, arrays)):
        stem = run / config_id / stage / name
        if record_complete(stem):
            continue
        robot = meta["robots"][i]
        scene = meta["scene"]
        record = {
            "format_version": FORMAT_VERSION, "complete": True,
            "config_id": config_id, "kind": stage, "record": name,
            "sample_hz": C.SIM["sample_hz"], "batch_config_ids": ids, "robot_slot": i,
            "scene": scene, "robot": robot, "context": meta["context"],
            "q_start": meta["q_start"], "steps": meta["steps"], "timing_s": meta["timing_s"],
            "key_poses": [p for p in meta["key_poses"]
                          if not p["label"].startswith("r") or p["label"].startswith(f"r{i}/")],
        }
        if stage == "contexts":
            record["duration_s"] = C.CONFIG_CONTEXTS[name]
        else:
            placement = scene["cube_placements"][i]
            record["task"] = {**placement, "cube_mass": scene["cube_masses"][i],
                              "press_r": scene["press_distances"][i], "ending": scene["endings"][i],
                              "speed": scene["speed"], "forward_d": scene["forward_d"]}
            record["context_files"] = {key: f"../contexts/{key}.npz" for key in C.CONFIG_CONTEXTS}
        tmp = stem.with_suffix(".npz.tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        tmp.replace(stem.with_suffix(".npz"))
        write_json(stem.with_suffix(".json"), record)


class BatchCollector:
    """A worker retains one compiled scene while processing independent batch indices."""

    def __init__(self, run: Path, ids: list[str], robots: list[RobotParams], stage: str,
                 seed: int, render_speed: float | None = None):
        self.run, self.ids, self.robots = run, ids, robots
        self.stage, self.seed, self.render_speed = stage, seed, render_speed
        self.world = None

    def __call__(self, job: tuple[int, str]) -> dict:
        index, name = job
        seed = batch_seed(self.seed, 0 if self.stage == "contexts" else index)
        viewer = None
        start = time.monotonic()
        try:
            scene = sample_config_batch(seed, self.robots)
            calibration = self.stage == "contexts"
            duration = C.CONFIG_CONTEXTS[name] if calibration else 0.0
            if name == "three_speed_28s":
                scene.context_motion = "air_pick"
                scene.air_pick_fixed_speeds = True
            if self.world is None:
                self.world = build_scene(scene, self.robots)
            if self.render_speed is not None:
                from .viewer import SceneViewer
                viewer = SceneViewer(self.render_speed)
            arrays, meta, _ = run_scene(scene, self.robots, duration, viewer_cb=viewer,
                                        context_only=calibration, world=self.world, record_settle=not calibration)
            if meta["stopped_by_user"]:
                return {"ok": False, "record": name, "seed": seed,
                        "error": "viewer closed", "stopped": True}
            write_batch(self.run, self.ids, arrays, meta, stage=self.stage, name=name)
            return {"ok": True, "record": name, "timing_s": meta["timing_s"],
                    "wall_time_s": time.monotonic() - start}
        except Exception as exc:
            self.world = None
            return {"ok": False, "record": name, "seed": seed,
                    "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        finally:
            if viewer is not None:
                viewer.close()


_POOL_COLLECTOR: BatchCollector | None = None


def _init_pool(run: Path, ids: list[str], robots: list[RobotParams], stage: str, seed: int) -> None:
    global _POOL_COLLECTOR
    _POOL_COLLECTOR = BatchCollector(run, ids, robots, stage, seed)


def _pool_record(job: tuple[int, str]) -> dict:
    return _POOL_COLLECTOR(job)


def collect(run: Path, args: argparse.Namespace) -> int:
    manifest, ids, robots = load_bank(run)
    if args.configs is not None and args.configs != len(ids):
        raise ValueError("--configs differs from the saved robot bank")
    if args.stage == "contexts":
        if args.seed is not None and args.seed != manifest["seed"]:
            raise ValueError("--seed differs from the saved robot bank")
        records = list(C.CONFIG_CONTEXTS)
        seed = manifest["seed"]
    else:
        missing = [(cid, key) for cid in ids for key in C.CONFIG_CONTEXTS
                   if not record_complete(run / cid / "contexts" / key)]
        if missing:
            raise ValueError(f"complete the context stage first; missing {missing[:3]}")
        previous = manifest.get("episode_collection")
        seed = args.seed if args.seed is not None else manifest["seed"]
        if previous is not None:
            if args.seed is None:
                seed = previous["seed"]
            if seed != previous["seed"]:
                raise ValueError("episode seed differs from the previous episode collection")
        manifest["episode_collection"] = {"seed": seed, "episodes_per_config": args.episodes_per_config,
                                           "workers": args.workers}
        write_json(run / "parameters.json", manifest)
        records = [f"episode_{i:05d}" for i in range(args.episodes_per_config)]
    jobs = []
    for index, name in enumerate(records):
        if all(record_complete(run / cid / args.stage / name) for cid in ids):
            continue
        jobs.append((index, name))
    completed = len(records) - len(jobs)
    workers = min(args.workers, len(jobs)) if jobs else 1
    print(f"{args.stage}: {len(ids)} configs per scene, {workers} worker(s), "
          f"{completed} complete, {len(jobs)} pending -> {run}", flush=True)
    failed = False
    wall_start = time.monotonic()

    def finish(result: dict) -> bool:
        nonlocal failed, completed
        completed += 1
        name = result["record"]
        if result["ok"]:
            totals = refresh_summary(run, resolved=(args.stage, name))
            print(f"[{completed}/{len(records)}] {name}: {len(ids)} records, "
                  f"closure={totals['worst_closure_err_Nm']:.2e} Nm, "
                  f"{result['wall_time_s']:.1f}s incl. save", flush=True)
        else:
            failed = True
            refresh_summary(run, failure={"stage": args.stage, "record": name,
                                         "seed": result["seed"], "error": result["error"]})
            print(f"[{completed}/{len(records)}] {name} FAILED: {result['error']}", flush=True)
            if "traceback" in result:
                print(result["traceback"], flush=True)
        return result.get("stopped", False)

    if workers > 1:
        with mp.get_context("spawn").Pool(workers, initializer=_init_pool,
                                           initargs=(run, ids, robots, args.stage, seed)) as pool:
            for result in pool.imap_unordered(_pool_record, jobs):
                finish(result)
    else:
        collector = BatchCollector(run, ids, robots, args.stage, seed,
                                   args.render_speed if args.render else None)
        for job in jobs:
            if finish(collector(job)):
                print("Viewer closed. Rerun the same command to resume this batch.", flush=True)
                break
    totals = refresh_summary(run)
    print(f"Saved {totals['contexts']} contexts and {totals['episodes']} episodes. "
          f"This invocation: {time.monotonic() - wall_start:.1f}s. Run directory: {run}", flush=True)
    return int(failed)


def replay_record(path: Path, *, render_speed: float | None = None) -> int:
    meta_path = path.with_suffix(".json")
    record = read_json(meta_path)
    run = meta_path.parents[2]
    _, ids, robots = load_bank(run)
    if record["batch_config_ids"] != ids:
        raise ValueError("recorded batch differs from the robot bank")
    values = record["scene"]
    values["cube_placements"] = [CubePlacement(**p) for p in values["cube_placements"]]
    scene = SceneParams(**values)
    calibration = record["kind"] == "contexts"
    viewer = None
    if render_speed is not None:
        from .viewer import SceneViewer
        viewer = SceneViewer(render_speed)
    print(f"Replaying {record['record']}, {len(robots)} robots. Comparing {record['config_id']}.", flush=True)
    try:
        arrays, meta, _ = run_scene(scene, robots, record.get("duration_s", 0.0), context_only=calibration,
                                    world=build_scene(scene, robots), record_settle=not calibration,
                                    viewer_cb=viewer)
    finally:
        if viewer is not None:
            viewer.close()
    if meta["stopped_by_user"]:
        print("Replay stopped when the viewer was closed.")
        return 1
    actual = arrays[record["robot_slot"]]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as expected:
        differences = sorted(set(actual) ^ set(expected.files))
        differences += [key for key in expected.files if key in actual and not np.array_equal(expected[key], actual[key])]
    print(f"{path}: " + (f"DIFFERENT {differences}" if differences else "all arrays identical"))
    return int(bool(differences))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("contexts", "episodes", "replay"))
    parser.add_argument("--configs", type=int, help="new robot configurations in the scene (default 10)")
    parser.add_argument("--config-dir", type=Path, help="format-version-2 run directory to load or resume")
    parser.add_argument("--episodes-per-config", type=int, default=100, help="total desired episodes per config")
    parser.add_argument("--workers", type=int, default=1, help="parallel scenes, each containing the saved robot bank")
    parser.add_argument("--seed", type=int, help="new run seed, or independent episode seed (default run seed)")
    parser.add_argument("--output-dir", type=Path, default=C.ROOT / "sim_data/torque_dataset")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-speed", type=float, default=1.0)
    parser.add_argument("--replay", type=Path, help="saved context or episode NPZ/JSON")
    args = parser.parse_args(argv)
    if (args.configs is not None and args.configs < 1) or args.episodes_per_config < 1 or args.workers < 1:
        parser.error("config, episode and worker counts must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")
    if not np.isfinite(args.render_speed) or args.render_speed <= 0:
        parser.error("render speed must be positive and finite")
    if args.stage == "replay":
        if args.replay is None:
            parser.error("--stage replay requires --replay RECORD.npz")
        return replay_record(args.replay, render_speed=args.render_speed if args.render else None)
    if args.stage == "episodes" and args.config_dir is None:
        parser.error("--stage episodes requires --config-dir RUN_DIRECTORY")
    if args.render and args.workers > 1:
        print("--render: using a single worker", flush=True)
        args.workers = 1
    try:
        run = create_bank(args) if args.config_dir is None else args.config_dir
        import fcntl
        with (run / ".collection.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"another collector is writing to {run}")
            try:
                return collect(run, args)
            except KeyboardInterrupt:
                refresh_summary(run)
                print("Stopped. Rerun the same command to resume incomplete batches.", flush=True)
                return 130
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 1

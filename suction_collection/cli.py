"""Bounded scenes, a fixed config bank, and resumable balanced task slots (v4)."""
import argparse
import fcntl
from functools import lru_cache
import multiprocessing as mp
import signal
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import mujoco
from . import FORMAT_VERSION, config as C
from .params import Episode, RobotConfig, child_seed, sample_episode, sample_robot
from .runner import run_scene
from .context import context_episode
from .pose_scene import sample_pose_episode
from .storage import FIELD_NOTES, compatible_fingerprint, complete, compare_record, fingerprint, read_json, save_record, summary, write_json


def create_run(args):
    seed = 0 if args.seed is None else args.seed
    count = args.configs or 100
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    run = args.output / ("run_"+now.strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    ids = [f"config_{i:04d}" for i in range(count)]
    manifest = {"format_version": FORMAT_VERSION, "created": now.isoformat(), "seed": seed, "config_ids": ids,
                "mujoco_version": mujoco.__version__, "fingerprint": fingerprint(),
                "settings": C.settings(), "contexts": {"three_speed_28s": C.CONTEXT_SECONDS},
                "context_kind": "three_speed", "episodes_per_config": args.episodes_per_config or 100,
                "robots_per_scene": args.robots_per_scene or 1,
                "outcome": args.outcome or "mixed", "motion": args.motion or "mixed",
                "layout": args.layout or "randomized", "place_orientation": args.place_orientation or "flange_down",
                "fields": FIELD_NOTES,
                "robot": "sculptor_EVT; planar guided chassis; fixed relative mast; original link inertias",
                "tool_boundary": "flange_Link subtree; external wrench excludes tool self gravity/inertia",
                "balance": "tau_rigid_true + tau_armature = tau_motor + tau_friction + tau_ext_tool + tau_ext_link + tau_limit + tau_self + tau_equality + tau_other",
                "force_sign": "generalized forces acting ON robot; moments about flange origin",
                "simulation_limits": "simulation assumptions; URDF does not supply valid arm ratings",
                "observable_inputs": ["q", "qd", "q_cmd", "qd_cmd", "base_q", "base_qd"],
                "sampling": "uniform area, aspect, height; conditional uniform mass; centred CoM; alternating top/front slots; 10 source-height strata per grasp",
                "retry_policy": "complete physical failures count; planning/numerical errors resample same grasp/height stratum; attempt journal survives resume"}
    write_json(run/"parameters.json", manifest)
    for i, cid in enumerate(ids):
        folder = run/cid
        for sub in ("contexts", "episodes", "attempts"):
            (folder/sub).mkdir(parents=True)
        robot = sample_robot(child_seed(seed, 0, i))
        write_json(folder/"robot_config.json", {"config_id": cid, "seed": child_seed(seed, 0, i),
                   "effective_delay_s": robot.delay_steps*C.DT, "params": robot.to_dict(),
                   "gain_design": "min diagonal EVT M over fixed bounded poses, including armature; kp=I*wn^2, kd=2*zeta*wn*I, ki=kp*wn*integral_ratio"})
    return run


def load_run(run, args=None):
    manifest = read_json(run/"parameters.json")
    if manifest["format_version"] != FORMAT_VERSION or not compatible_fingerprint(manifest["fingerprint"]):
        raise ValueError("collector/model differs from this run; start a new v4 run or restore the recorded source")
    if manifest["mujoco_version"] != mujoco.__version__:
        raise ValueError("MuJoCo version differs from this run")
    if args is not None:
        checks = {"configs": len(manifest["config_ids"]), "seed": manifest["seed"],
                  **{k: manifest[k] for k in ("motion", "outcome", "layout", "place_orientation", "robots_per_scene")}}
        for key, expected in checks.items():
            value = getattr(args, key)
            if value is not None and value != expected:
                raise ValueError(f"--{key.replace('_', '-')} differs from saved run")
    robots = [RobotConfig(**read_json(run/cid/"robot_config.json")["params"]) for cid in manifest["config_ids"]]
    return manifest, robots


@lru_cache(maxsize=4)
def worker_run(run):
    # Immutable during a worker's lifetime; avoid rehashing meshes for each slot.
    return load_run(Path(run))


def task_episode(manifest, config_index, episode_index, attempt):
    seed = child_seed(manifest["seed"], 1, config_index, episode_index, attempt)
    if manifest["layout"] == "flat":
        return sample_episode(seed, manifest["outcome"], manifest["motion"])
    grasp = "top" if (episode_index+config_index) % 2 == 0 else "front"
    height_bin = (episode_index//2+config_index) % 10
    return sample_pose_episode(seed, manifest["outcome"], manifest["motion"], grasp=grasp,
                               place_orientation=manifest["place_orientation"], height_bin=height_bin)


def pending_jobs(run, manifest, stage, count, render=False, render_speed=1., max_attempts=30):
    n = len(manifest["config_ids"])
    size = manifest["robots_per_scene"]
    names = list(manifest["contexts"]) if stage == "contexts" else [f"episode_{i:05d}" for i in range(count)]
    for index, name in enumerate(names):
        for first in range(0, n, size):
            slots = [i for i in range(first, min(n, first+size))
                     if not complete(run/manifest["config_ids"][i]/stage/name)]
            if slots:
                yield (str(run), stage, name, index, slots, render, render_speed, max_attempts)


def collect_job(job):
    run_string, stage, name, index, slots, render, render_speed, max_attempts = job
    run = Path(run_string)
    started = time.monotonic()
    try:
        manifest, bank = worker_run(run_string)
        context = stage == "contexts"
        context_s = manifest["contexts"][name] if context else 0.
        journals = {}
        for i in slots:
            path = run/manifest["config_ids"][i]/"attempts"/(name+".json")
            journals[i] = read_json(path) if path.exists() else {"next_attempt": 0, "rejected": []}

        def episode(i):
            return context_episode() if context else task_episode(manifest, i, index, journals[i]["next_attempt"])

        def execute(indices):
            episodes = [episode(i) for i in indices]
            arrays, meta = run_scene(episodes, [bank[i] for i in indices], context_s=context_s,
                                     context_only=context, context_kind=manifest["context_kind"],
                                     render=render, render_speed=render_speed)
            if meta["stopped_by_user"]:
                return False
            if not all(r["complete"] for r in meta["robots"]):
                raise RuntimeError("scene returned an incomplete record")
            for slot, i in enumerate(indices):
                cid = manifest["config_ids"][i]
                save_record(run/cid/stage/name, arrays[slot], {
                    "format_version": FORMAT_VERSION, "complete": True,
                    "runtime_fingerprint": manifest["fingerprint"], "config_id": cid, "stage": stage,
                    "name": name, "batch": index, "attempt": journals[i]["next_attempt"],
                    "rejected_attempts": len(journals[i]["rejected"]),
                    "robot_slot": slot, "scene_config_ids": [manifest["config_ids"][j] for j in indices],
                    "robot": meta["robots"][slot], "scene_episodes": [ep.to_dict() for ep in episodes],
                    "context_s": context_s, "context_only": context, "context_kind": manifest["context_kind"],
                    "context_files": {key: f"../contexts/{key}.npz" for key in manifest["contexts"]},
                    "simulation_s": meta["simulation_s"], "wall_s": meta["wall_s"]})
            return True

        # Multi-robot failure is isolated by replaying individual slots. A bad
        # neighbour must not cause successful task candidates to be resampled.
        if len(slots) > 1:
            try:
                if execute(slots):
                    return {"ok": True, "record": name, "records": len(slots), "wall_s": time.monotonic()-started}
                return {"ok": False, "record": name, "error": "viewer closed", "stopped": True}
            except (ValueError, RuntimeError, FloatingPointError):
                pass
        errors, saved = [], 0
        for i in slots:
            cid = manifest["config_ids"][i]
            for _ in range(1 if context else max_attempts):
                ep = episode(i)
                try:
                    if not execute([i]):
                        return {"ok": False, "record": name, "error": "viewer closed", "stopped": True}
                    saved += 1
                    break
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    journal = journals[i]
                    journal["rejected"].append({"attempt": journal["next_attempt"], "episode": ep.to_dict(),
                                                "error": f"{type(exc).__name__}: {exc}"})
                    if not context:
                        journal["next_attempt"] += 1
                    write_json(run/cid/"attempts"/(name+".json"), journal)
                    print(f"{cid}/{name}: rejected attempt {journal['rejected'][-1]['attempt']}: {exc}", flush=True)
            else:
                errors.append(f"{cid}/{name}: {journals[i]['rejected'][-1]['error']}")
        return {"ok": not errors, "record": name, "records": saved, "error": "; ".join(errors),
                "wall_s": time.monotonic()-started}
    except Exception as exc:
        return {"ok": False, "record": name, "error": str(exc), "traceback": traceback.format_exc()}


def replay(path, render=False, render_speed=1.):
    path = Path(path).resolve().with_suffix(".npz")
    record = read_json(path.with_suffix(".json"))
    manifest, bank = load_run(path.parents[2])
    robots = [bank[manifest["config_ids"].index(cid)] for cid in record["scene_config_ids"]]
    episodes = [Episode(**data) for data in record["scene_episodes"]]
    arrays, meta = run_scene(episodes, robots, context_s=record["context_s"], context_only=record["context_only"],
                             context_kind=record["context_kind"], render=render, render_speed=render_speed)
    if meta["stopped_by_user"]:
        raise ValueError("viewer closed before replay completed")
    compare_record(path, arrays[record["robot_slot"]])
    print(f"Replay PASS: all arrays exactly match {path}", flush=True)


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    worker_run.cache_clear()


def _main(argv=None):
    parser = argparse.ArgumentParser(description="EVT suction collection: 100 configs x 100 tasks, bounded scenes (v4)")
    parser.add_argument("--stage", choices=["all", "contexts", "episodes", "replay"], default="all")
    parser.add_argument("--run", type=Path, help="existing v4 run for resume/append")
    parser.add_argument("--output", type=Path, default=C.ROOT/"sim_data/suction_dataset")
    parser.add_argument("--configs", type=int, help="total independent configurations, default 100")
    parser.add_argument("--episodes-per-config", type=int, help="desired total per config, default 100; even for balanced grasps")
    parser.add_argument("--robots-per-scene", type=int, help="scene cap, default 1, maximum 8; independent of total configs")
    parser.add_argument("--max-attempts-per-record", type=int, default=30, help="retry budget per missing slot per invocation")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--outcome", choices=["mixed", *C.MIXED_OUTCOMES])
    parser.add_argument("--motion", choices=["mixed", "arm", "base", "combined"])
    parser.add_argument("--layout", choices=["flat", "randomized"], help="default randomized")
    parser.add_argument("--place-orientation", choices=["box_upright", "flange_down"], help="default flange_down")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-speed", type=float, default=1.)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    for key in ("configs", "episodes_per_config", "robots_per_scene", "workers", "max_attempts_per_record"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error("counts must be positive")
    if args.robots_per_scene is not None and args.robots_per_scene > C.MAX_ROBOTS_PER_SCENE:
        parser.error(f"--robots-per-scene must be <= {C.MAX_ROBOTS_PER_SCENE}")
    if args.episodes_per_config is not None and args.episodes_per_config % 2:
        parser.error("--episodes-per-config must be even for a 50/50 top/front allocation")
    if not 0 < args.render_speed < float("inf") or (args.seed is not None and args.seed < 0):
        parser.error("render speed must be finite and positive; seed must be nonnegative")
    if args.render and args.workers != 1:
        parser.error("rendering requires --workers 1")
    if args.stage == "replay":
        if args.replay is None:
            parser.error("--stage replay requires --replay RECORD")
        replay(args.replay, args.render, args.render_speed)
        return 0
    if args.stage == "episodes" and args.run is None:
        parser.error("--stage episodes requires --run RUN")
    if args.run is None and args.layout == "flat":
        if args.place_orientation == "flange_down":
            parser.error("flange_down requires randomized layout")
        args.place_orientation = "box_upright"
    run = create_run(args) if args.run is None else args.run.resolve()
    with (run/".collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another collector is writing this run") from None
        manifest, _ = load_run(run, args)
        count = args.episodes_per_config or manifest["episodes_per_config"]
        if count < manifest["episodes_per_config"]:
            raise ValueError("cannot reduce the saved episode target; use a new run for a smaller collection")
        manifest["episodes_per_config"] = count
        write_json(run/"parameters.json", manifest)
        worker_run.cache_clear()
        print(f"Run: {run}\n{len(manifest['config_ids'])} configs x {count} tasks; "
              f"at most {manifest['robots_per_scene']} robots/scene x {args.workers} worker(s)", flush=True)
        stages = ("contexts", "episodes") if args.stage == "all" else (args.stage,)
        failed = False
        for stage in stages:
            if stage == "episodes":
                missing = [f"{cid}/{key}" for cid in manifest["config_ids"] for key in manifest["contexts"]
                           if not complete(run/cid/"contexts"/key)]
                if missing:
                    raise ValueError(f"complete contexts first: {missing[:3]}")
            jobs = list(pending_jobs(run, manifest, stage, count, args.render, args.render_speed,
                                     args.max_attempts_per_record))
            print(f"{stage}: {len(jobs)} pending scene jobs", flush=True)
            pool, refreshed = None, 0.
            stage_failed = False
            try:
                if args.workers > 1 and len(jobs) > 1:
                    pool = mp.get_context("spawn").Pool(min(args.workers, len(jobs)), initializer=_worker_init)
                    results = pool.imap_unordered(collect_job, jobs)
                else:
                    results = map(collect_job, jobs)
                for n, result in enumerate(results, 1):
                    print(f"[{n}/{len(jobs)}] {result['record']}: "
                          f"{result.get('records', 0)} saved, "
                          + (f"{result['wall_s']:.1f}s" if result["ok"] else f"FAILED: {result['error']}"), flush=True)
                    if not result["ok"]:
                        stage_failed = failed = True
                        if result.get("traceback"):
                            print(result["traceback"], flush=True)
                    if time.monotonic()-refreshed >= 10 or not result["ok"]:
                        summary(run)
                        refreshed = time.monotonic()
                    if result.get("stopped"):
                        return 1
            finally:
                if pool is not None:
                    pool.terminate()
                    pool.join()
                summary(run)
            if stage_failed and stage == "contexts":
                break
        print(summary(run), flush=True)
        return int(failed)


def main(argv=None):
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("\nStopped. Completed records and rejection attempts are preserved; resume with --run.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

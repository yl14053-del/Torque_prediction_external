"""Collect, resume and replay Tianji datasets with the shared trainer's v2 layout."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
import scipy

from . import config as C
from .runner import run, select_horizontal_task


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def fingerprint():
    result = hashlib.sha256()
    sources = list(Path(__file__).parent.glob("*.py")) + [p for p in C.ASSETS.rglob("*") if p.is_file()]
    for path in sorted(sources):
        result.update(str(path.relative_to(C.ROOT)).encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def create(output, seed, configs, obstacle_yaws, layout, drop_probability=C.POSITIVE_Y_DROP_PROBABILITY,
           *, empty_pair_probability=0., empty_episodes_per_config=0, episodes_per_config=16, context=None, gain_profile="legacy"):
    path = output / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    path.mkdir(parents=True, exist_ok=False)
    bands = C.gain_schedule(seed, configs, gain_profile) if gain_profile != "legacy" else [None] * configs
    config_ids = []
    for i in range(configs):
        name = f"config_{i:04d}"
        config_ids.append(name)
        folder = path / name
        (folder / "contexts").mkdir(parents=True)
        (folder / "episodes").mkdir()
        config_seed = int(np.random.SeedSequence([seed, i]).generate_state(1)[0])
        params = C.robot_params(config_seed, i)
        if bands[i]:
            params = C.vary_gains(params, config_seed, *bands[i], profile=gain_profile)
        write_json(folder / "robot_config.json", {
            "config_id": name, "seed": config_seed, "gain_band": bands[i][0] if bands[i] else None,
            "params": asdict(params),
        })
    contexts = C.CONTEXTS if context is None else {context: C.CONTEXTS[context]}
    manifest = {
        "format_version": 2, "collector": "tianji_collection", "fingerprint": fingerprint(),
        "mujoco_version": mujoco.__version__, "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "seed": seed,
        "config_ids": config_ids, "contexts": contexts, "obstacle_yaws": obstacle_yaws, "layout": layout,
        "config": {
            "robot": {"xml": "robot/tianji/tianji.urdf", "reach_m": C.REACH_SCALE, "joints": C.RIGHT_JOINTS,
                      "training_frame": "right_arm_mount", "left_locked_q_deg": np.rad2deg(C.CANDY_LEFT).tolist()},
            "sim": {"sample_hz": C.SAMPLE_HZ, "dt": C.DT, "gravity_world": C.GRAVITY_WORLD},
            "task": {"cube_yaws_deg": C.CUBE_YAWS, "cube_densities_kg_m3": C.CUBE_DENSITIES,
                     "obstacle_size_m": C.OBSTACLE_SIZE,
                     "phases": {int(phase): phase.name for phase in C.Phase}},
        },
    }
    manifest["gain_profile"] = gain_profile
    if gain_profile != "legacy":
        manifest["gain_sampling"] = dict(kp_bands_with_slots=C.GAIN_PROFILES[gain_profile], kd_relative=C.KD_RELATIVE,
                                         joint_jitter=C.JOINT_JITTER, ki_over_kp=.35)
    task_config = manifest["config"]["task"]
    if layout == "horizontal":
        task_config.update(
            stand_height_m=C.STAND_HEIGHT_M, pickup_x_m=C.HORIZONTAL_PICK_X,
            pickup_y_m=C.HORIZONTAL_PICK_Y, obstacle_mass_bands_kg=C.HORIZONTAL_OBSTACLE_MASS_BANDS_KG,
            cube_mass_range_kg=C.HORIZONTAL_CUBE_MASS_KG,
            cube_densities_kg_m3=tuple(mass / C.CUBE_VOLUME_M3 for mass in C.HORIZONTAL_CUBE_MASS_KG),
            max_cube_obstacle_face_angle_deg=C.MAX_CUBE_FACE_ANGLE_DEG,
            lateral_target_y_m=C.LATERAL_TARGET_Y, lateral_travel_m=C.LATERAL_TRAVEL_M,
            horizontal_start_back_m=C.HORIZONTAL_PREGRASP_BACK_M,
            forward_from_pick_m=C.HORIZONTAL_FORWARD_M, negative_y_pitch_deg=C.NEGATIVE_Y_PITCH_DEG,
            positive_y_drop_probability=drop_probability, empty_pair_probability=empty_pair_probability,
        )
        if empty_episodes_per_config:
            task_config.update(empty_episodes_per_config=empty_episodes_per_config,
                               empty_pair_source_episodes=episodes_per_config)
    else:
        task_config.update(cube_xy=C.CUBE_XY, obstacle_masses_kg=C.OBSTACLE_MASSES,
                           obstacle_face_x_m=C.OBSTACLE_FACE_X, push_distance_m=C.PUSH_DISTANCE)
    write_json(path / "parameters.json", manifest)
    return path, manifest


def load(path):
    manifest = read_json(path / "parameters.json")
    if manifest.get("collector") != "tianji_collection" or manifest["format_version"] != 2:
        raise ValueError("expected a Tianji collection run")
    if (manifest["fingerprint"] != fingerprint() or manifest["mujoco_version"] != mujoco.__version__
            or manifest["numpy_version"] != np.__version__ or manifest["scipy_version"] != scipy.__version__):
        raise ValueError("Tianji code, model assets or numerical runtime differ from the original run")
    return manifest


def complete(stem):
    return (stem.with_suffix(".npz").is_file() and stem.with_suffix(".json").is_file()
            and read_json(stem.with_suffix(".json")).get("complete", False))


def choose_task(index, obstacle_yaws, seed, layout, drop_probability=C.POSITIVE_Y_DROP_PROBABILITY,
                cube_present=True):
    if layout == "horizontal":
        task = select_horizontal_task(index, obstacle_yaws, seed, drop_probability)
        return task if cube_present else replace(task, cube_present=False)
    return C.task_for(index, obstacle_yaws, seed)


def record(job):
    stem, params, task_request, context, render = job
    try:
        task = choose_task(*task_request) if task_request is not None else None
        arrays, stats = run(params, task, context, render=render)
        tmp = stem.with_suffix(".npz.tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(stem.with_suffix(".npz"))
        metadata = {"complete": True, "context": context, "configuration": asdict(params), "stats": stats}
        if task:
            metadata["task"] = {**asdict(task), "cube_mass_kg": task.cube_mass, "nominal_touch_x_m": task.touch_x}
            if task.stand_height:
                metadata["task"]["forward_target_x_m"] = task.forward_x
        write_json(stem.with_suffix(".json"), metadata)
    except (ValueError, OSError) as exc:
        return stem, None, str(exc)
    return stem, stats, None


def jobs(path, manifest, stage, count, render):
    task_config = manifest["config"]["task"]
    drop_probability = task_config.get("positive_y_drop_probability", C.POSITIVE_Y_DROP_PROBABILITY)
    empty_pair_probability = task_config.get("empty_pair_probability", 0.)
    empty_count = task_config.get("empty_episodes_per_config", 0)
    contexts = manifest["contexts"]
    for name in manifest["config_ids"]:
        folder = path / name
        robot_config = read_json(folder / "robot_config.json")
        params = C.RobotParams(**robot_config["params"])
        if stage == "contexts":
            for ctx in contexts:
                stem = folder / "contexts" / ctx
                if not complete(stem):
                    yield stem, params, None, ctx, render
        else:
            if not all(complete(folder / "contexts" / ctx) for ctx in contexts):
                raise ValueError(f"{folder.name} is missing contexts; collect the contexts stage first")
            empty_indices = set()
            if empty_count or empty_pair_probability:
                pair_seed = np.random.SeedSequence([robot_config["seed"], 4])
                rng = np.random.default_rng(pair_seed)
                if empty_count:
                    # Use the original source pool even when a run is extended.
                    source_count = task_config["empty_pair_source_episodes"]
                    empty_indices.update(rng.choice(source_count, size=empty_count, replace=False))
                else:
                    selected = rng.random(count // C.HORIZONTAL_VARIANTS) < empty_pair_probability
                    for group in np.flatnonzero(selected):
                        start = group * C.HORIZONTAL_VARIANTS
                        empty_indices.update(range(start, start + C.HORIZONTAL_VARIANTS))
            for i in range(count):
                request = (i, manifest["obstacle_yaws"], manifest["seed"], manifest["layout"], drop_probability)
                stem = folder / "episodes" / f"episode_{i:05d}"
                if not complete(stem):
                    yield stem, params, request, None, render
                if i in empty_indices:
                    empty_stem = stem.with_name(f"{stem.name}_empty")
                    if not complete(empty_stem):
                        yield empty_stem, params, (*request, False), None, render


def summary(path, manifest, failures):
    configs = {}
    for name in manifest["config_ids"]:
        folder = path / name
        contexts = [ctx for ctx in manifest["contexts"] if complete(folder / "contexts" / ctx)]
        records = [read_json(p) for p in sorted((folder / "episodes").glob("*.json"))
                   if complete(p.with_suffix(""))]
        episodes = [record["stats"] for record in records]
        configs[name] = {
            "contexts": contexts, "episodes": len(episodes),
            "empty_episodes": sum(not record["task"].get("cube_present", True) for record in records),
            "lifted": sum(s["outcome"]["lifted"] for s in episodes),
            "placed": sum(s["outcome"]["placed"] for s in episodes),
            "pushed": sum(s["outcome"]["pushed"] for s in episodes),
            "forward_reached": sum(s["outcome"]["forward_reached"] for s in episodes),
            "transferred": sum(s["outcome"]["transferred"] for s in episodes),
            "intentional_drops": sum(s["outcome"]["intentional_drop"] for s in episodes),
            "aborted": sum("abort_reason" in s["outcome"] for s in episodes),
            "max_closure_err_Nm": max((s["max_closure_err_Nm"] for s in episodes), default=0.),
            "max_wrench_projection_err_Nm": max((s["max_wrench_projection_err_Nm"] for s in episodes), default=0.),
        }
    write_json(path / "summary.json", {"configs": configs, "failed": failures})


def collect(path, manifest, args):
    failures = {}
    summary_path = path / "summary.json"
    if summary_path.exists():
        failures.update(read_json(summary_path)["failed"])
    stages = ("contexts", "episodes") if args.stage == "all" else (args.stage,)
    has_errors = False

    def report(results):
        nonlocal has_errors
        for stem, stats, failure in results:
            name = str(stem.relative_to(path))
            if failure:
                has_errors = True
                failures[name] = failure
                print(f"{name} failed: {failure}", flush=True)
            else:
                failures.pop(name, None)
                outcome = stats["outcome"]
                print(f"{name}: {stats['frames']} frames, obstacle={stats['max_obstacle_displacement_m']:.3f} m"
                      f"{', ' + outcome['abort_reason'] if 'abort_reason' in outcome else ''}", flush=True)

    try:
        for stage in stages:
            queue = list(jobs(path, manifest, stage, args.episodes_per_config, args.render))
            if args.workers > 1 and len(queue) > 1:
                with multiprocessing.get_context("spawn").Pool(min(args.workers, len(queue))) as pool:
                    report(pool.imap_unordered(record, queue))
            else:
                report(map(record, queue))
            if has_errors and stage == "contexts":
                break
    finally:
        summary(path, manifest, failures)
    return int(has_errors)


def replay(path, render):
    load(path.parents[2])
    if not complete(path.with_suffix("")):
        raise ValueError("record is incomplete")
    meta = read_json(path.with_suffix(".json"))
    task_data = meta.get("task")
    task = C.Task(**{
        name: task_data[name] for name in C.Task.__dataclass_fields__ if name in task_data
    }) if task_data else None
    actual, stats = run(C.RobotParams(**meta["configuration"]), task, meta["context"], render=render)
    with np.load(path, allow_pickle=False) as expected:
        if set(expected.files) != set(actual):
            raise ValueError("replay field names differ")
        for key, value in actual.items():
            if expected[key].dtype != value.dtype or not np.array_equal(expected[key], value):
                raise ValueError(f"replay differs in {key}")
    print(f"Replay matched all {len(actual)} arrays in {path} ({stats['frames']} frames).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "contexts", "episodes", "replay", "demo"), default="all")
    parser.add_argument("--run", type=Path, help="existing run directory for collection or resume")
    parser.add_argument("--output", type=Path, default=C.ROOT / "sim_data/tianji_torque_dataset",
                        help="parent directory for a new run")
    parser.add_argument("--replay", type=Path, help="context or episode .npz to replay")
    parser.add_argument("--gain-profile", choices=("legacy", *C.GAIN_PROFILES),
                        help="legacy scalar gains (default), wide (20%% low) or low-heavy (40%% low)")
    parser.add_argument("--configs", type=int, default=1)
    parser.add_argument("--episodes-per-config", type=int,
                        help="grasp episodes per config before no-cube copies (default for new runs: 16)")
    parser.add_argument("--context", choices=C.CONTEXTS,
                        help="collect only this context for a new run (default: all contexts)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layout", choices=("horizontal", "vertical"),
                        help="grasp layout for a new run; defaults to horizontal")
    parser.add_argument("--obstacle-yaws", type=float, nargs="+",
                        help="obstacle face angles in degrees, from -30 to 30")
    parser.add_argument("--drop-probability", type=float,
                        help="probability of releasing the cube on a +Y transfer (default: 0.25)")
    empty_options = parser.add_mutually_exclusive_group()
    empty_options.add_argument("--empty-pair-probability", type=float,
                               help="probability of adding no-cube copies for a horizontal group (default: 0)")
    empty_options.add_argument("--empty-episodes-per-config", type=int,
                               help="exact number of matched no-cube episodes to add per horizontal config")
    parser.add_argument("--case", type=int, default=2, help="task index for the interactive demo")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)
    episode_count = 16 if args.episodes_per_config is None else args.episodes_per_config
    if min(args.configs, episode_count, args.workers) < 1 or min(args.seed, args.case) < 0:
        parser.error("counts must be positive, and seed and case must be nonnegative")
    layout = args.layout or "horizontal"
    drop_probability = C.POSITIVE_Y_DROP_PROBABILITY if args.drop_probability is None else args.drop_probability
    if not 0. <= drop_probability <= 1.:
        parser.error("--drop-probability must be between 0 and 1")
    empty_pair_probability = 0. if args.empty_pair_probability is None else args.empty_pair_probability
    if not 0. <= empty_pair_probability <= 1.:
        parser.error("--empty-pair-probability must be between 0 and 1")
    empty_count = 0 if args.empty_episodes_per_config is None else args.empty_episodes_per_config
    if empty_count < 0:
        parser.error("--empty-episodes-per-config must be nonnegative")
    if args.stage in ("demo", "replay") and any(value is not None for value in (
            args.context, args.gain_profile, args.empty_pair_probability, args.empty_episodes_per_config)):
        parser.error("context, gain and empty-episode options apply to collection stages")
    if (empty_pair_probability or empty_count) and layout != "horizontal":
        parser.error("empty pairs require the horizontal layout")
    obstacle_yaws = args.obstacle_yaws or (list(C.DEFAULT_OBSTACLE_YAWS) if layout == "horizontal" else [0.])
    if not all(np.isfinite(yaw) and abs(yaw) <= 30 for yaw in obstacle_yaws):
        parser.error("obstacle face angles must be within [-30, 30] degrees")
    if len(set(obstacle_yaws)) != len(obstacle_yaws):
        parser.error("obstacle face angles must be distinct")
    if args.render and args.workers != 1:
        parser.error("--render requires one worker")
    if args.stage == "replay":
        if args.replay is None:
            parser.error("replay requires --replay FILE.npz")
    elif args.replay is not None:
        parser.error("--replay applies to the replay stage")
    try:
        if args.stage == "demo":
            task = choose_task(args.case, obstacle_yaws, args.seed, layout, drop_probability)
            _, stats = run(C.RobotParams(), task, render=args.render)
            print(json.dumps({"task": asdict(task), **stats}, indent=2))
            result = stats["outcome"]
            if task.drop_fraction is None:
                finish_ok = result["placed"] and (task.transfer_y is None or result["transferred"])
            else:
                finish_ok = result["intentional_drop"] and "abort_reason" not in result
            forward_ok = not task.stand_height or result["forward_reached"]
            return int(not (finish_ok and forward_ok
                            and (result["pushed"] or not task.obstacle_mass)))
        if args.stage == "replay":
            replay(args.replay.resolve(), args.render)
            return 0
        if args.run is None:
            if args.stage == "episodes":
                parser.error("episodes requires --run from the contexts stage")
            if empty_count > episode_count:
                parser.error("--empty-episodes-per-config cannot exceed --episodes-per-config")
            path, manifest = create(args.output.resolve(), args.seed, args.configs, obstacle_yaws, layout,
                                    drop_probability, empty_pair_probability=empty_pair_probability,
                                    empty_episodes_per_config=empty_count, episodes_per_config=episode_count,
                                    context=args.context, gain_profile=args.gain_profile or "legacy")
        else:
            path = args.run.resolve()
            manifest = load(path)
            if args.gain_profile and args.gain_profile != manifest.get("gain_profile", "legacy"):
                parser.error("resume requires the gain profile from the existing run")
            if args.layout is not None and layout != manifest["layout"]:
                parser.error("resume requires the grasp layout from the existing run")
            if args.obstacle_yaws is not None and obstacle_yaws != manifest["obstacle_yaws"]:
                parser.error("resume requires the obstacle face angles from the existing run")
            if args.context is not None and set(manifest["contexts"]) != {args.context}:
                parser.error("resume requires the contexts from the existing run")
            task_config = manifest["config"]["task"]
            saved_probability = task_config.get("positive_y_drop_probability")
            if saved_probability is not None and args.drop_probability is not None and drop_probability != saved_probability:
                parser.error("resume requires the drop probability from the existing run")
            saved_empty_probability = task_config.get("empty_pair_probability", 0.)
            if args.empty_pair_probability is not None and empty_pair_probability != saved_empty_probability:
                parser.error("resume requires the empty pair probability from the existing run")
            saved_empty_count = task_config.get("empty_episodes_per_config", 0)
            if args.empty_episodes_per_config is not None and empty_count != saved_empty_count:
                parser.error("resume requires the empty episode count from the existing run")
            if saved_empty_count:
                source_count = task_config["empty_pair_source_episodes"]
                if args.episodes_per_config is None:
                    episode_count = source_count
                if episode_count < source_count:
                    parser.error(f"resume requires at least {source_count} grasp episodes per config")
        args.episodes_per_config = episode_count
        print(f"Run: {path}", flush=True)
        with (path / ".collection.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return collect(path, manifest, args)
    except KeyboardInterrupt:
        print("Stopped. Use --run to resume complete records.")
        return 130
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

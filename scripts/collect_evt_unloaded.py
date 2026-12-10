#!/usr/bin/env python3
"""Add matched, physically unloaded EVT replays to a recorded training split."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suction_collection.params import Episode, RobotConfig
from suction_collection.runner import UnloadedReplay, run_scene
from suction_collection.storage import compare_record, complete, fingerprint, read_json, save_record, write_json


UNLOADED_FIELDS = ("tau_ext_tool", "tau_ext_link", "wrench_tool_flange", "contact_tool_box",
                   "suction_cmd", "suction_active", "lifted", "dropped")
MATCHED_FIELDS = (*UnloadedReplay.command_fields, "q_cmd_servo", "qd_cmd_servo", "base_cmd_servo",
                  "task_phase", "task_start_frame", "time_s")


def replay_unloaded(path):
    meta = read_json(path.with_suffix(".json"))
    robot = meta["robot"]
    if not (meta["complete"] and robot["result"] == "placed" and meta["scene_config_ids"] == [meta["config_id"]]
            and not meta["context_only"] and meta["context_s"] == 0):
        raise ValueError(f"expected a complete single-robot placement: {path}")
    with np.load(path, allow_pickle=False) as recording:
        replay = UnloadedReplay(recording, robot["q_start"])
        arrays, run = run_scene([Episode(**robot["episode"])], [RobotConfig(**robot["robot_config"])],
                                context_kind=meta["context_kind"], unloaded_replay=replay)
        data = arrays[0]
        for name in MATCHED_FIELDS:
            if not np.array_equal(data[name], recording[name]):
                raise ValueError(f"replayed {name} differs from {path}")
    if not data["valid"].all() or any(data[name].any() for name in UNLOADED_FIELDS):
        raise ValueError(f"replay contains contact, payload or invalid frames: {path}")
    return data, run


def collect_config(source, output, config, per_grasp, runtime_hash):
    folder = output/config
    candidates = {"top": [], "front": []}
    used = set()
    accepted = Counter()
    original = sorted((source/config/"episodes").glob("episode_*.json"))
    rng = np.random.default_rng(read_json(folder/"robot_config.json")["seed"])
    for i in rng.permutation(len(original)):
        path = original[i]
        meta = read_json(path)
        if meta["complete"] and meta["robot"]["result"] == "placed":
            layout = meta["robot"]["episode"]["layout"]
            candidates[layout["grasp"]].append((layout["height_bin"], path.with_suffix(".npz")))
    journal_path = folder/"unloaded_rejections.json"
    rejected = read_json(journal_path) if journal_path.exists() else {}
    used.update(rejected)
    first_id = 1 + max(int(p.stem.split("_")[1]) for p in original)
    for slot in range(2*per_grasp):
        index = first_id + slot
        stem = folder/"episodes"/f"episode_{index:05d}"
        if complete(stem):
            saved = read_json(stem.with_suffix(".json"))
            used.add(saved["source_episode"])
            layout = saved["robot"]["episode"]["layout"]
            accepted[layout["grasp"], layout["height_bin"]] += 1
            continue
        grasp = ("top", "front")[slot % 2]
        choices = sorted(candidates[grasp], key=lambda item: accepted[grasp, item[0]])
        for height_bin, path in choices:
            origin = str(path.resolve())
            if origin in used:
                continue
            used.add(origin)
            template = read_json(path.with_suffix(".json"))
            try:
                data, replay = replay_unloaded(path)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                rejected[origin] = str(exc)
                write_json(journal_path, rejected)
                continue
            robot = replay["robots"][0]
            robot["payload_mass_kg"] = 0.0
            save_record(stem, data, {
                **template, "name": stem.name, "batch": index, "attempt": 0, "rejected_attempts": 0,
                "runtime_fingerprint": runtime_hash, "collection_mode": "unloaded_replay",
                "source_episode": origin, "robot": robot,
                "simulation_s": replay["simulation_s"], "wall_s": replay["wall_s"],
            })
            accepted[grasp, height_bin] += 1
            break
        else:
            raise RuntimeError(f"{config}: exhausted successful {grasp} references at {stem.name}")
    return {"unloaded": sum(accepted.values()), "rejected": len(rejected),
            "unloaded_by_height": {g: [accepted[g, h] for h in range(10)] for g in candidates}}


def link_input(source, link):
    if link.is_symlink() and link.resolve() == source.resolve():
        return
    link.symlink_to(os.path.relpath(source, link.parent), target_is_directory=source.is_dir())


def prepare_split(source, output, manifest, parameters):
    path = output/"parameters.json"
    if path.exists() and read_json(path).get("unloaded_replay") != parameters:
        raise ValueError(f"{output}: existing collection parameters differ")
    for config in manifest["config_ids"]:
        src, dst = source/config, output/config
        (dst/"episodes").mkdir(parents=True, exist_ok=True)
        for name in ("robot_config.json", "contexts"):
            link_input(src/name, dst/name)
        for item in sorted((src/"episodes").glob("episode_*.json")):
            if complete(item.with_suffix("")):
                link_input(item.with_suffix(".npz"), dst/"episodes"/item.with_suffix(".npz").name)
                link_input(item, dst/"episodes"/item.name)
    write_json(path, {**deepcopy(manifest), "unloaded_replay": parameters})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--val-config", default="config_0009")
    parser.add_argument("--per-grasp", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", type=Path, help="verify an existing unloaded NPZ against a fresh simulation")
    args = parser.parse_args(argv)
    if args.replay:
        record = read_json(args.replay.with_suffix(".json"))
        if record.get("collection_mode") != "unloaded_replay":
            parser.error("--replay requires a saved unloaded record")
        data, _ = replay_unloaded(Path(record["source_episode"]))
        compare_record(args.replay, data)
        print(f"Exact unloaded replay verified: {args.replay}")
        return
    if not args.source or not args.output or min(args.per_grasp, args.workers) < 1:
        parser.error("provide --source, --output and positive --per-grasp/--workers")
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        parser.error("the output must be outside the source dataset")
    manifest = read_json(source/"parameters.json")
    if (manifest.get("format_version") != 4 or manifest.get("robots_per_scene") != 1
            or manifest["mujoco_version"] != mujoco.__version__ or "unloaded_replay" in manifest):
        parser.error("the source must be an original single-robot EVT v4 run using this MuJoCo version")
    training = [c for c in manifest["config_ids"] if c != args.val_config]
    if not training or args.val_config not in manifest["config_ids"]:
        parser.error("the source requires the validation config and at least one training config")
    for config in manifest["config_ids"]:
        count = sum(complete(p.with_suffix("")) for p in (source/config/"episodes").glob("episode_*.json"))
        if count != manifest["episodes_per_config"]:
            parser.error(f"{config}: incomplete original dataset ({count} episodes)")
    runtime = fingerprint()
    parameters = {"source": str(source), "val_config": args.val_config, "per_grasp": args.per_grasp,
                  "training_configs": training, "runtime_fingerprint": runtime,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output.mkdir(parents=True, exist_ok=True)
    with (output/".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(source, output, manifest, parameters)
        original_count = manifest["episodes_per_config"]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(training))) as pool:
            jobs = {c: pool.submit(collect_config, source, output, c, args.per_grasp, runtime) for c in training}
            configs = {args.val_config: {"original": original_count, "unloaded": 0}}
            for config, job in jobs.items():
                configs[config] = {**job.result(), "original": original_count}
                print(f"{config}: {configs[config]['unloaded']} unloaded, {configs[config]['rejected']} rejected", flush=True)
        total = sum(data["unloaded"] for data in configs.values())
        write_json(output/"summary.json", {"complete": True, "unloaded": total,
                                          "original": original_count*len(configs), "configs": configs})
        print(f"Completed {total} unloaded replays in {output}", flush=True)


if __name__ == "__main__":
    main()

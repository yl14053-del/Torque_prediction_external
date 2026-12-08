#!/usr/bin/env python3
"""Export EVT labels aligned to the original trajectory frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def save_labels(path, output, time_s, **labels):
    run = path.parents[2]
    run_relative = path.relative_to(run)
    destination = output / run.name / run_relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=destination.parent, suffix=".npz.tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, track_id=str(Path(run.name) / run_relative.with_suffix("")),
                                frame_index=np.arange(len(time_s), dtype=np.int32), time_s=time_s,
                                **labels)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def export_task_states(path, output):
    fields = {"contact": "contact_tool_box", "suction": "suction_active",
              "lifted": "lifted", "dropped": "dropped"}
    with np.load(path, allow_pickle=False) as source:
        time_s = source["time_s"]
        if time_s.ndim != 1 or not len(time_s) or not np.isfinite(time_s).all() or not np.all(np.diff(time_s) > 0):
            raise ValueError(f"{path}: time_s must contain increasing, finite timestamps")
        labels = {}
        lifted_available = "lifted" in source
        for label, field in fields.items():
            if label == "lifted" and not lifted_available:
                # Keep frame alignment while marking these labels as unknown.
                labels[label] = np.zeros(time_s.shape, dtype=bool)
                continue
            if field not in source:
                raise ValueError(f"{path}: missing required field {field!r}")
            values = source[field]
            if values.shape != time_s.shape or not np.isin(values, (0, 1)).all():
                raise ValueError(f"{path}: {field!r} must contain one binary value per frame")
            labels[label] = values.astype(bool)
    return save_labels(path, output, time_s, **labels, lifted_available=np.bool_(lifted_available))


@lru_cache(maxsize=4)
def replay_parameters(run):
    from suction_collection.cli import load_run

    manifest, bank = load_run(run)
    return dict(zip(manifest["config_ids"], bank))


def export_episode(path, output):
    from suction_collection.params import Episode
    from suction_collection.runner import run_scene
    from suction_collection.storage import compare_record, read_json

    run = path.parents[2]
    saved = read_json(path.with_suffix(".json"))
    if saved["stage"] != "episodes" or not saved["complete"]:
        raise ValueError(f"{path}: expected a complete EVT episode")
    bank = replay_parameters(run)
    robots = [bank[config] for config in saved["scene_config_ids"]]
    episodes = [Episode(**episode) for episode in saved["scene_episodes"]]
    slot = saved["robot_slot"]
    source_contact = []
    source_platform_contact = []
    target_contact = []
    platform_geom = None
    target_bodies = None

    def sample(model, data, indices, records, tasks):
        nonlocal platform_geom, target_bodies
        robot = indices[slot]
        if target_bodies is None:
            platform_geom = model.geom(robot.prefix + "source").id
            target_bodies = {body for body in range(model.nbody)
                             if (model.body(body).name or "").startswith(robot.prefix + "target")}
        source_contact.append(tasks[slot].source_contact)
        # The rear stop belongs to the source body but represents neighboring cargo.
        source_platform_contact.append(any(platform_geom in c.geom and robot.box in model.geom_bodyid[c.geom]
                                           for c in data.contact))
        # The first target contact is an evaluation timestamp for placement.
        target_contact.append(any(robot.box in model.geom_bodyid[c.geom]
                                  and target_bodies.intersection(model.geom_bodyid[c.geom])
                                  for c in data.contact))

    arrays, _ = run_scene(episodes, robots, context_s=saved["context_s"], context_only=saved["context_only"],
                          context_kind=saved["context_kind"], probe=sample)
    frames = arrays[slot]
    compare_record(path, frames)
    time_s = frames["time_s"]
    if len(source_contact) != len(time_s):
        raise ValueError(f"{path}: contact label frame count differs from the original")
    touches = np.flatnonzero(target_contact)
    return save_labels(path, output, time_s, source_contact=np.asarray(source_contact, dtype=bool),
                       source_platform_contact=np.asarray(source_platform_contact, dtype=bool),
                       target_touch_frame=np.int32(touches[0] if len(touches) else -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--label-set", choices=("source-contact", "task-states"), default="source-contact",
                        help="replay source contacts, or copy contact, suction, lifted and dropped from the NPZ")
    parser.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    paths = sorted({path.resolve() for path in args.episodes})
    output = args.output.resolve()
    if any(path.suffix != ".npz" or not path.is_file() or path.parent.name != "episodes" for path in paths):
        parser.error("each input must be an existing NPZ in an EVT episodes directory")
    destinations = {output / path.parents[2].name / path.relative_to(path.parents[2]) for path in paths}
    if destinations.intersection(paths):
        parser.error("--output must keep labels separate from the original episodes")
    if len(destinations) != len(paths):
        parser.error("episode paths collide under the label output directory")
    export = export_task_states if args.label_set == "task-states" else export_episode
    message = "Labels saved" if args.label_set == "task-states" else "Replay PASS"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(export, path, output) for path in paths]
        for job in as_completed(jobs):
            print(f"{message}: {job.result()}", flush=True)


if __name__ == "__main__":
    main()

"""Replay a successful one-robot task with zero external payload."""
import numpy as np

from .params import Episode, load_robot_config
from .runner import UnloadedReplay, run_scene
from .storage import complete, read_json, save_record, write_json


UNLOADED_FIELDS = ("tau_ext_tool", "tau_ext_link", "tau_suction", "wrench_tool_flange", "contact_tool_box",
                   "suction_cmd", "suction_active", "suction_force", "lifted", "dropped")
SERVO_FIELDS = ("q_cmd_servo", "qd_cmd_servo", "base_cmd_servo")
MATCHED_FIELDS = (*UnloadedReplay.command_fields, "task_phase", "task_start_frame", "time_s", *SERVO_FIELDS)


def replay_unloaded(path, *, render=False, render_speed=1.):
    meta = read_json(path.with_suffix(".json"))
    robot = meta["robot"]
    if not (meta["complete"] and robot["result"] == "placed" and meta["scene_config_ids"] == [meta["config_id"]]
            and not meta["context_only"] and meta["context_s"] == 0):
        raise ValueError(f"expected a complete single-robot placement: {path}")
    params = load_robot_config(robot["robot_config"])
    with np.load(path, allow_pickle=False) as recording:
        replay = UnloadedReplay(recording, robot["q_start"])
        (data,), run = run_scene([Episode(**robot["episode"])], [params], context_kind=meta["context_kind"],
                                 unloaded_replay=replay, render=render, render_speed=render_speed)
        if run["stopped_by_user"]:
            return data, run
        for name in MATCHED_FIELDS:
            expected = recording[name]
            matches = np.array_equal(data[name], expected)
            if (not matches and name in SERVO_FIELDS and "controller" in robot["robot_config"]
                    and data[name].shape == expected.shape and data[name].dtype == expected.dtype):
                # DVT extrapolates 200 Hz float32 command samples back to 1 kHz.
                matches = np.allclose(data[name], expected, rtol=1e-6, atol=1e-6)
            if not matches:
                raise ValueError(f"replayed {name} differs from {path}")
    if not data["valid"].all() or any(data[name].any() for name in UNLOADED_FIELDS):
        raise ValueError(f"replay contains contact, payload or invalid frames: {path}")
    return data, run


def collect_unloaded_config(folder, manifest, *, render=False, render_speed=1.):
    """Fill the unloaded slots using distinct, deterministically ordered placements."""
    count = manifest["episodes_per_config"]
    paths = [folder/"episodes"/f"episode_{i:05d}.npz" for i in range(count)]
    if not all(complete(path) for path in paths):
        raise ValueError(f"{folder.name}: complete all {count} loaded placements before pairing unloaded tasks")
    rng = np.random.default_rng(read_json(folder/"robot_config.json")["seed"])
    journal_path = folder/"unloaded_rejections.json"
    rejected = read_json(journal_path) if journal_path.exists() else {}
    stems = [folder/"episodes"/f"episode_{count+i:05d}" for i in range(manifest["empty_episodes_per_config"])]
    done = {stem: read_json(stem.with_suffix(".json")) for stem in stems if complete(stem)}
    used = set(rejected) | {row["source_episode"] for row in done.values()}
    candidates = iter(paths[i] for i in rng.permutation(count) if paths[i].name not in used)
    saved = 0
    for stem in stems:
        if stem in done:
            continue
        for source in candidates:
            try:
                data, replay = replay_unloaded(source, render=render, render_speed=render_speed)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                rejected[source.name] = str(exc)
                write_json(journal_path, rejected)
                continue
            if replay["stopped_by_user"]:
                return saved, True
            template = read_json(source.with_suffix(".json"))
            robot = replay["robots"][0]
            robot["payload_mass_kg"] = 0.
            save_record(stem, data, {**template, "name": stem.name, "batch": int(stem.name.partition("_")[2]),
                                     "attempt": 0, "rejected_attempts": 0, "robot": robot,
                                     "collection_mode": "unloaded_replay", "source_episode": source.name,
                                     "simulation_s": replay["simulation_s"], "wall_s": replay["wall_s"]})
            saved += 1
            break
        else:
            raise ValueError(f"{folder.name}: exhausted distinct placements while filling {stem.name}")
    return saved, False

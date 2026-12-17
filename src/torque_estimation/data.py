"""Read task collector runs and slice episodes without crossing their boundaries."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from .history import DualRateHistory, history_window, prediction_frame_indices
from .model import ModelConfig
from .normalization import robot_type, validate_torque_stats


FEATURE_NAMES = ("axis_x", "axis_y", "axis_z", "joint_pos_x", "joint_pos_y", "joint_pos_z",
                 "q_cmd_minus_q", "qd", "tau_rigid_nominal")
# Sum of the EVT URDF offsets from joint 2 to the flange plus the unloaded TCP offset.
EVT_POSITION_SCALE_M = 1.926


def feature_names(config: ModelConfig) -> tuple[str, ...]:
    """Ordered model inputs; FEATURE_NAMES retains the legacy nine-feature API."""
    angles = ("q",) if config.include_q else ()
    geometry = FEATURE_NAMES[:6] if config.include_joint_geometry else ()
    return geometry + angles + (config.q_error_feature_name,) + FEATURE_NAMES[-2:]


def joint_features(data, reach_m: float | None = None, *, torque_stats: dict | None = None,
                   include_q: bool = False, q_command_field: str = ModelConfig.q_command_field,
                   include_joint_geometry: bool = True) -> np.ndarray:
    """Build [T,J,F] features with optional axes, anchors and measured angles."""
    q = data["q"]
    try:
        command = data[q_command_field]
    except KeyError as exc:
        raise ValueError(f"tracking error requires the recording field {q_command_field!r}") from exc
    if command.shape != q.shape:
        raise ValueError(f"{q_command_field} must have the same [time, joints] shape as q")
    vel, rigid = data["qd"], data["tau_rigid_nominal"]
    if reach_m is not None:
        if not np.isfinite(reach_m) or reach_m <= 0:
            raise ValueError("reach_m must be positive and finite")
        speed = data["qd_max"]
        if not (np.isfinite(speed) & (speed > 0)).all():
            raise ValueError("joint speed ratings must be positive and finite")
        vel = vel / speed
        if torque_stats is None:  # Only legacy checkpoints divide nominal torque by tau_max.
            torque = data["tau_max"]
            if not (np.isfinite(torque) & (torque > 0)).all():
                raise ValueError("joint torque ratings must be positive and finite")
            rigid = rigid / torque
    if torque_stats is not None:
        mean, scale = validate_torque_stats(torque_stats, rigid.shape[1])
        rigid = (rigid - mean) / scale
    geometry = ()
    if include_joint_geometry:
        pos = data["joint_pos_base"]
        geometry = (data["joint_axis_base"], pos if reach_m is None else pos / reach_m)
    angles = (q[..., None],) if include_q else ()
    return np.concatenate((
        *geometry, *angles, (command - q)[..., None],
        vel[..., None], rigid[..., None],
    ), axis=-1).astype(np.float32, copy=False)


def model_features(data, reach: float | None, cfg: ModelConfig, torque_stats: dict | None = None):
    if not cfg.normalize_inputs:
        reach = None
    elif reach is None:
        raise ValueError("normalized inputs require an arm reach")
    if reach is None or cfg.input_torque_normalization == "legacy":
        torque_stats = None
    elif torque_stats is None:
        raise ValueError("reference Z-score inputs require fixed per-robot torque statistics (--input-stats)")
    return joint_features(data, reach, torque_stats=torque_stats, include_q=cfg.include_q,
                          q_command_field=cfg.q_command_field, include_joint_geometry=cfg.include_joint_geometry)


def scene_torque_stats(scene, cfg, registry):
    if cfg.normalize_inputs and cfg.input_torque_normalization == "reference_zscore":
        if not registry or scene.robot_type not in registry:
            raise ValueError(f"missing reference torque statistics for robot type {scene.robot_type!r}; "
                             "generate them with scripts/fit_torque_reference_stats.py and pass --input-stats")
        return registry[scene.robot_type]
    return None


def sample_context(prefix: np.ndarray, count: int, windows: int = 0,
                   anchors: np.ndarray | None = None) -> np.ndarray:
    """Return native-rate windows, or the uniformly spaced observations used by old checkpoints."""
    if len(prefix) < count:
        raise ValueError(f"context has {len(prefix)} frames, needs at least {count}")
    if windows == 0:
        return prefix[np.linspace(0, len(prefix) - 1, count).round().astype(int)]
    last = len(prefix) - count
    if anchors is None:  # older recordings have no planned event markers
        starts = np.linspace(0, last, windows).round().astype(int)
    else:
        if (anchors.shape != (windows,) or not np.issubdtype(anchors.dtype, np.integer)
                or np.any(anchors < 0) or np.any(anchors >= len(prefix))):
            raise ValueError("invalid context anchor frames for this calibration prefix")
        # Leave most of the window after the command event for the delayed response.
        starts = np.clip(anchors.astype(int) - count // 4, 0, last)
    return prefix[starts[:, None] + np.arange(count)]


@dataclass(frozen=True)
class Scene:
    directory: Path
    seed: int
    files: list[str]
    reach_m: float | None
    sample_hz: int
    contexts: dict[str, Path] | None = None
    robot_type: str = ""


def arm_reach(robot: dict, reach_override: float | None) -> float:
    reach = reach_override if reach_override is not None else robot.get("reach_m")
    if reach is None and Path(robot["xml"]).parent.name == "ur10e":
        reach = 1.30
    if reach is None or not np.isfinite(reach) or reach <= 0:
        raise ValueError("provide a positive arm reach in metres with --reach-m")
    return reach


def is_evt_run(manifest: dict) -> bool:
    return (manifest.get("format_version") == 4
            and str(manifest.get("robot", "")).partition(";")[0] == "sculptor_EVT")


def is_suction_run(manifest: dict) -> bool:
    return (manifest.get("format_version") == 4
            and str(manifest.get("robot", "")).partition(";")[0] in ("sculptor_EVT", "sculptor_DVT"))


def collector_robot(manifest: dict) -> dict:
    if is_suction_run(manifest):
        # Both Sculptor arms share the position scale used by the EVT checkpoint.
        return {"model_type": manifest["robot"].partition(";")[0], "reach_m": EVT_POSITION_SCALE_M}
    return manifest["config"]["robot"]


def read_scenes(run: Path, reach_override: float | None, *, normalize_inputs: bool = False) -> list[Scene]:
    manifest = json.loads((run / "parameters.json").read_text())
    version = manifest.get("format_version")
    suction = is_suction_run(manifest)
    robot = collector_robot(manifest)
    sample_hz = manifest["settings"]["SAMPLE_HZ"] if suction else manifest["config"]["sim"]["sample_hz"]
    reach = arm_reach(robot, reach_override) if normalize_inputs else None
    model_type = robot_type(robot)
    scenes = []
    if version == 2 or suction:
        for config_id in manifest["config_ids"]:
            folder = run / config_id
            robot_config = json.loads((folder / "robot_config.json").read_text())
            files = []
            for path in sorted((folder / "episodes").glob("episode_*.json")):
                meta = json.loads(path.read_text())
                if meta.get("complete") and path.with_suffix(".npz").is_file():
                    files.append(str(path.with_suffix(".npz").relative_to(folder)))
            if files:
                contexts = {}
                for name in manifest["contexts"]:
                    path = folder / "contexts" / f"{name}.npz"
                    if not path.is_file() or not json.loads(path.with_suffix(".json").read_text()).get("complete"):
                        raise ValueError(f"{folder}: incomplete context {name}")
                    contexts[name] = path
                scenes.append(Scene(folder, robot_config["seed"], files, reach, sample_hz, contexts,
                                    model_type))
    for path in sorted(run.glob("scene_*/scene.json")):
        meta = json.loads(path.read_text())
        if meta["files"]:
            scenes.append(Scene(path.parent, meta["scene"]["seed"], meta["files"],
                                reach, sample_hz, robot_type=model_type))
    if not scenes:
        raise ValueError(f"{run}: no recorded scenes")
    return scenes


def split_scenes(scenes: list[Scene], val_fraction: float | None, seed: int, val_robot_types=None,
                 *, val_configs=None):
    if sum((val_fraction is not None, bool(val_robot_types), bool(val_configs))) > 1:
        raise ValueError("choose only one of val_fraction, val_robot_types and val_configs")
    if len({scene.sample_hz for scene in scenes}) != 1:
        raise ValueError("all training runs must have the same recording rate")
    if val_robot_types:
        held_out = set(val_robot_types)
        known = {s.robot_type for s in scenes}
        if not held_out < known:
            raise ValueError("held-out robot types must exist and leave at least one training type")
        return ([s for s in scenes if s.robot_type not in held_out],
                [s for s in scenes if s.robot_type in held_out])
    # Replaying the same collector seed can reproduce the task across runs.
    seeds = sorted({scene.seed for scene in scenes})
    if len(seeds) < 2:
        raise ValueError("need at least two distinct scene seeds")
    if val_configs:
        requested = set(val_configs)
        unknown = requested - {s.directory.name for s in scenes}
        if unknown:
            raise ValueError(f"unknown validation configurations: {', '.join(sorted(unknown))}")
        # Withhold every occurrence of a selected seed, including copies in other runs.
        held_out = {s.seed for s in scenes if s.directory.name in requested}
        if len(held_out) == len(seeds):
            raise ValueError("validation configurations must leave at least one training group")
    elif val_fraction is None:
        held_out = {s.seed for s in scenes if s.directory.name in ("scene_0000", "config_0000")}
        if not held_out or len(held_out) == len(seeds):
            raise ValueError("need a recorded scene_0000/config_0000 and at least one other training group")
    else:
        if not 0 < val_fraction < 1:
            raise ValueError("need 0 < val_fraction < 1")
        n_val = min(len(seeds) - 1, max(1, round(len(seeds) * val_fraction)))
        held_out = set(np.random.default_rng(seed).permutation(seeds)[:n_val])
    return ([s for s in scenes if s.seed not in held_out], [s for s in scenes if s.seed in held_out])


@dataclass
class Episode:
    x: torch.Tensor
    context: torch.Tensor | None
    gravity: torch.Tensor
    target: torch.Tensor
    rated: torch.Tensor
    valid: torch.Tensor
    contact: torch.Tensor
    first: int
    state_targets: torch.Tensor | None = None
    state_available: torch.Tensor | None = None
    time_s: np.ndarray | None = None

    def align_for_prediction(self, config, recording_hz):
        if config.prediction_hz is None:
            return
        frames = prediction_frame_indices(self.time_s, config.prediction_hz, recording_hz=recording_hz)
        self.first = int(np.searchsorted(frames, self.first))
        if self.first >= len(frames):
            raise ValueError("no task targets on the prediction time grid")
        for name in ("x", "target", "valid", "contact", "state_targets"):
            data = getattr(self, name)
            if data is not None and len(data) != len(frames):
                setattr(self, name, data[frames])
        self.time_s = None


def gravity_direction(data) -> np.ndarray:
    gravity = data["gravity_dir_base"].astype(np.float32)
    if gravity.ndim == 2:
        # The planar EVT base leaves the recorded gravity direction fixed.
        if gravity.shape != (len(data["task_phase"]), 3) or not len(gravity) or not np.allclose(
                gravity, gravity[0], atol=1e-6, rtol=0):
            raise ValueError("expected a constant gravity direction for the planar EVT base")
        gravity = gravity[0].copy()
    return gravity


def task_masks(data, phase, first: int, tool=None):
    valid = ~(data["limit_active"].astype(bool) | data["self_collision"].astype(bool))
    valid &= phase != 99
    valid[first:] &= phase[first:] > 0
    if "contact_tool_box" in data:
        valid &= data["valid"] & ~data["task_finished"]
        tool = data["tau_ext_tool"] if tool is None else tool
        contact = data["contact_tool_box"] | data["contact_link"] | (np.abs(tool).max(axis=1) > 1e-6)
    else:
        contact = data["ext_tool_active"].astype(bool) | data["ext_link_active"].astype(bool)
    return valid, contact


def read_calibration(path: Path, reach: float | None, cfg: ModelConfig,
                     torque_stats: dict | None = None, *, sample_hz: int | None = None
                     ) -> tuple[np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as data:
        if sample_hz is not None:
            prediction_frame_indices(data["time_s"], sample_hz, recording_hz=sample_hz)
        evt = "context_round" in data
        flags = (("contact_tool_box", "contact_link") if evt
                 else ("ext_tool_active", "ext_link_active", "cube_in_hand"))
        for flag in ("limit_active", "self_collision", *flags):
            if data[flag].any():
                raise ValueError(f"{path}: calibration contains {flag}")
        phase = data["task_phase"]
        if not evt and np.any(phase != 0):
            raise ValueError(f"{path}: expected a standalone calibration")
        x = model_features(data, reach, cfg, torque_stats)
        anchors = data.get("context_anchor_frames")
        if evt:
            frames = np.flatnonzero(phase == 0)
            if not len(frames) or frames[-1] - frames[0] + 1 != len(frames) or not data["valid"].all():
                raise ValueError(f"{path}: expected a continuous, valid phase-0 calibration")
            x = x[frames[0]:frames[-1] + 1]
            if anchors is not None:
                anchors = np.clip(anchors - frames[0], 0, len(x) - 1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"{path}: empty or non-finite calibration")
    return x, anchors


def read_episode(path: Path, reach: float | None, cfg: ModelConfig, *, sample_own_context: bool = True,
                 context_path: Path | None = None, torque_stats: dict | None = None,
                 task_labels: Path | None = None) -> Episode:
    state_targets, state_available = None, None
    with np.load(path, allow_pickle=False) as d:
        if cfg.normalize_inputs and reach is None:
            raise ValueError(f"{path}: normalized inputs require an arm reach")
        x = model_features(d, reach, cfg, torque_stats)
        phase = d["task_phase"]
        end = np.flatnonzero(phase != 0)
        if not len(end):
            raise ValueError(f"{path}: no task frames after calibration")
        separate = "task_start_frame" in d
        first = int(d["task_start_frame"]) if separate else int(end[0])
        if separate and sample_own_context and context_path is None:
            raise ValueError(f"{path}: provide this config's standalone context")
        if first >= len(x):
            raise ValueError(f"{path}: no task targets")
        tool = d["tau_ext_tool"]
        evt = "contact_tool_box" in d
        valid, contact = task_masks(d, phase, first, tool)
        if first < max(cfg.history_warmup, cfg.context_samples if sample_own_context and context_path is None else 0):
            raise ValueError(f"{path}: too few phase-0 calibration frames ({first})")
        loaded_history = bool(d.get("loaded_history", False))
        if loaded_history:
            if (not separate or evt or not bool(d["cube_present"]) or not d["cube_in_hand"].all()
                    or not d["ext_tool_active"].all() or d["ext_link_active"].any()
                    or not valid.all() or not d["valid"].all()):
                raise ValueError(f"{path}: invalid continuous cube grasp")
        elif contact[:first].any() or not valid[:first].all():
            raise ValueError(f"{path}: calibration contains contacts or joint limits")
        if evt or loaded_history:
            valid[:first] = False
        rated = d["tau_max"].astype(np.float32)
        if not (np.isfinite(rated) & (rated > 0)).all():
            raise ValueError(f"{path}: output torque ratings must be positive and finite")
        targets = (d["tau_motor"] - d["tau_rigid_nominal"], tool)
        if cfg.output_channels == 3:  # Preserve the target layout of old checkpoints.
            targets = (targets[0], tool + d["tau_ext_link"], tool)
        y = np.stack(targets, axis=-1)
        y = y.astype(np.float32, copy=False)
        gravity = gravity_direction(d)
        ctx = None
        if sample_own_context:
            prefix, anchors = (x[:first], d.get("context_anchor_frames"))
            if context_path is not None:
                prefix, anchors = read_calibration(context_path, reach, cfg, torque_stats)
            ctx = torch.from_numpy(sample_context(prefix, cfg.context_samples, cfg.context_windows, anchors))
        if task_labels is not None:
            from .task_states import read_task_states

            state_targets, state_available = read_task_states(path, task_labels, d["time_s"])
        time_s = d["time_s"] if cfg.prediction_hz is not None else None
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(gravity).all()):
        raise ValueError(f"{path}: non-finite training data")
    return Episode(torch.from_numpy(x), ctx, *(torch.from_numpy(a) for a in (gravity, y, rated, valid, contact)),
                   first, state_targets, state_available, time_s)


class TorqueWindows(Dataset):
    def __init__(self, scenes: list[Scene], config: ModelConfig, chunk: int,
                 context_type: str = "three_speed_28s", input_torque_stats: dict | None = None):
        self.config = config
        self.history = config.history_frames
        self.chunk = chunk
        self.episodes = []
        self.windows = []
        for scene in scenes:
            torque_stats = scene_torque_stats(scene, config, input_torque_stats)
            for filename in scene.files:
                context_path = scene.contexts[context_type] if scene.contexts is not None else None
                ep = read_episode(scene.directory / filename, scene.reach_m, config, context_path=context_path,
                                  torque_stats=torque_stats)
                ep.align_for_prediction(config, scene.sample_hz)
                idx = len(self.episodes)
                self.episodes.append(ep)
                self.windows.extend((idx, start) for start in range(ep.first, len(ep.x), chunk))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        idx, start = self.windows[index]
        ep = self.episodes[idx]
        end = start + self.chunk
        history = history_window(ep.x, start, end, self.config)
        target, valid, contact = ep.target[start:end], ep.valid[start:end], ep.contact[start:end]
        # Include the trajectory tail; padded targets have no loss or metric weight.
        extra = end - len(ep.x)
        if extra > 0:
            if not isinstance(history, DualRateHistory):
                history = torch.cat((history, history[-1:].expand(extra, -1, -1)))
            target = torch.cat((target, target.new_zeros(extra, *target.shape[1:])))
            valid = torch.cat((valid, valid.new_zeros(extra)))
            contact = torch.cat((contact, contact.new_zeros(extra)))
        return dict(history=history, context=ep.context, gravity=ep.gravity, target=target,
                    rated=ep.rated, valid=valid, contact=contact)

    def feature_stats(self):
        inputs = self.config.input_dim
        sums, squares = torch.zeros(inputs, dtype=torch.float64), torch.zeros(inputs, dtype=torch.float64)
        count = 0
        for ep in self.episodes:
            rows = ep.x[ep.valid].reshape(-1, inputs).double()
            sums += rows.sum(0)
            squares += rows.square().sum(0)
            count += len(rows)
        if not count:
            raise ValueError("training has no valid observations")
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-8).sqrt()
        if self.config.input_torque_normalization == "reference_zscore":
            # Already normalized by model type and joint in both context/history.
            mean[-1], std[-1] = 0, 1
        return mean.float(), std.float()

    def output_stats(self, std_floor_nm: float = 1.0):
        if not np.isfinite(std_floor_nm) or std_floor_nm <= 0:
            raise ValueError("output std floor must be positive and finite (Nm)")
        count = 0
        mean = torch.zeros(self.config.output_channels, dtype=torch.float64)
        m2 = torch.zeros_like(mean)
        for ep in self.episodes:
            # Each real supervised frame appears once, before chunk/joint padding.
            rows = ep.target[ep.first:][ep.valid[ep.first:]].reshape(-1, len(mean)).double()
            if not len(rows):
                continue
            local_mean = rows.mean(0)
            delta = local_mean - mean
            total = count + len(rows)
            m2 += (rows - local_mean).square().sum(0) + delta.square() * count * len(rows) / total
            mean += delta * len(rows) / total
            count = total
        if not count:
            raise ValueError("training has no valid task targets")
        return mean.float(), (m2 / count).clamp_min(0).sqrt().clamp_min(std_floor_nm).float()


def collate_windows(items):
    """Pad the joint dimension only when a batch mixes different arm sizes."""
    counts = [len(item["rated"]) for item in items]
    n = max(counts)
    if min(counts) < n:
        for item, count in zip(items, counts):
            pad = n - count
            for name in ("history", "context", "target"):
                if name in item:
                    value = item[name]
                    if isinstance(value, DualRateHistory):
                        item[name] = value._replace(short=torch.nn.functional.pad(value.short, (0, 0, 0, pad)),
                                                    long=torch.nn.functional.pad(value.long, (0, 0, 0, pad)))
                    else:
                        item[name] = torch.nn.functional.pad(value, (0, 0, 0, pad))
            item["rated"] = torch.nn.functional.pad(item["rated"], (0, pad))
    batch = default_collate(items)
    batch["joints"] = torch.arange(n)[None] < torch.tensor(counts)[:, None]
    return batch

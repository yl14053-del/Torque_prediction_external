"""Variable-duration calibration shared between trajectories of the same scene."""

import json
import random
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import Episode, TorqueWindows, collate_windows, read_calibration, read_episode, scene_torque_stats
from .model import TorqueTransformer


ARCHITECTURE = "scene_shared_context_v1"


def add_calibrations(scenes, root: Path):
    """Attach standalone recordings shared by v2 runs with identical robot parameters."""
    manifest = json.loads((root / "parameters.json").read_text())
    names = manifest["contexts"]
    if (manifest.get("format_version") != 1 or not names or len(set(names)) != len(names)
            or any(not name.isidentifier() or name == "all" for name in names)):
        raise ValueError(f"{root}: invalid extra context manifest")
    result = []
    for scene in scenes:
        key = scene.directory.name
        if (scene.contexts is None or scene.robot_type != manifest["robot_type"]
                or scene.sample_hz != manifest["sample_hz"] or key not in manifest["config_ids"]):
            raise ValueError(f"{root}: incompatible extra contexts for {scene.directory}")
        params = json.loads((scene.directory / "robot_config.json").read_text())["params"]
        contexts = scene.contexts.copy()
        for name in names:
            path = root / key / "contexts" / f"{name}.npz"
            if name in contexts:
                raise ValueError(f"{path}: duplicate context name")
            info = json.loads(path.with_suffix(".json").read_text())
            if (not info.get("complete") or not path.is_file() or info["context"] != name
                    or info["config_id"] != key or info["seed"] != scene.seed or info["configuration"] != params):
                raise ValueError(f"{path}: incomplete recording or mismatched robot configuration")
            contexts[name] = path
        result.append(replace(scene, contexts=contexts))
    return result


def calibration_blocks(record, size, stride):
    """Group native-rate windows by length, aligning the final full window with the record end."""
    length, joints, features = record.shape
    if length <= size:
        return [record.unsqueeze(0)]
    if stride == 0:
        end = length // size * size
        blocks = [record[:end].reshape(-1, size, joints, features)]
        if end < length:
            blocks.append(record[end:].unsqueeze(0))
        return blocks
    blocks = record.unfold(0, size, stride).permute(0, 3, 1, 2)
    if (length - size) % stride:
        blocks = torch.cat((blocks, record[-size:].unsqueeze(0)))
    return [blocks]


class SharedContextTransformer(TorqueTransformer):
    """Encode every observed frame, then learn a window weight separately for each joint."""

    def __init__(self, config):
        super().__init__(config)
        self.window_score = nn.Linear(config.width, 1, bias=False)
        nn.init.zeros_(self.window_score.weight)

    def encode_context(self, context):
        """Accept [B,T,J,input_dim] or a list of unpadded [T,J,input_dim] recordings."""
        if isinstance(context, torch.Tensor) and context.ndim != 4:
            raise ValueError(f"expected a batch of [time,joints,{self.config.input_dim}] recordings")
        records = list(context)
        if not records or any(x.ndim != 3 or not len(x) or x.shape[-1] != self.config.input_dim
                              for x in records):
            raise ValueError("each calibration needs at least one frame of joint features")
        joints = max(x.shape[1] for x in records)
        size = self.config.context_samples
        groups = defaultdict(list)
        for i, x in enumerate(records):
            if x.shape[1] < joints:
                x = F.pad(x, (0, 0, 0, joints - x.shape[1]))
            for blocks in calibration_blocks(x, size, self.config.context_stride):
                groups[blocks.shape[1]].append((i, blocks))

        # Equal-length windows can share a convolution. A short tail sees only real frames.
        by_record = [[] for _ in records]
        for group in groups.values():
            owners, blocks = zip(*group)
            batch = self._prepare_input(torch.cat(blocks))
            encoded = self.context_encoder(self._channels_first(batch))
            encoded = encoded.reshape(len(batch), joints, self.config.width)
            for owner, part in zip(owners, encoded.split([len(block) for block in blocks])):
                by_record[owner].append(part)
        result = []
        for parts in by_record:
            windows = torch.cat(parts)
            weights = self.window_score(windows).softmax(dim=0)
            result.append((windows * weights).sum(0))
        return torch.stack(result)


def _read_shared_episode(path, *, reach, config, torque_stats, task_labels, align_hz):
    ep = read_episode(path, reach, config, sample_own_context=False, torque_stats=torque_stats,
                      task_labels=task_labels)
    if align_hz is not None:
        ep.align_for_prediction(config, align_hz)
    return ep


def _episode_arrays(path, *, read):
    # Send CPU arrays by value. Keeping thousands of shared tensor file descriptors
    # open for the entire training run would exhaust the process's descriptor limit.
    ep = read(path)
    return {k: v.numpy() if torch.is_tensor(v) else v for k, v in vars(ep).items()}


def _scene_episodes(scene, config, torque_stats, task_labels, pool):
    # Legacy donors need the native-rate prefix before prediction alignment.
    read = partial(_read_shared_episode, reach=scene.reach_m, config=config, torque_stats=torque_stats,
                   task_labels=task_labels, align_hz=scene.sample_hz if scene.contexts is not None else None)
    paths = (scene.directory / filename for filename in scene.files)
    if pool is None:
        yield from map(read, paths)
        return
    # Ordered map keeps window indices and seeded sampling identical to serial loading.
    for arrays in pool.map(partial(_episode_arrays, read=read), paths, chunksize=2):
        yield Episode(**{k: torch.from_numpy(v) if isinstance(v, np.ndarray) and k != "time_s" else v
                         for k, v in arrays.items()})


class SharedContextWindows(TorqueWindows):
    """Index the same task chunks as the baseline and pair each with a different donor."""

    def __init__(self, scenes, config, chunk, seed, *, training=False,
                 full_probability=0.5, crop_seconds=(2.0, 8.0), context_type="all", input_torque_stats=None,
                 task_labels=None, load_pool=None):
        self.config = config
        self.history = config.history_frames
        self.chunk = chunk
        self.training = training
        self.full_probability = full_probability
        self.crop_seconds = crop_seconds
        self.rng = random.Random(seed)
        self.context_sample_hz = scenes[0].sample_hz
        self.sample_hz = config.prediction_hz or self.context_sample_hz
        self.episodes = []
        self.windows = []
        self.contexts = []
        self.approaches = []
        self.choices = []
        self.donors = {}
        self.scene_ranges = {}
        self.scene_donors = {}
        self.config_keys = {}
        self.context_types = {}
        self.scene_robot_types = {}
        for scene in scenes:
            torque_stats = scene_torque_stats(scene, config, input_torque_stats)
            folder = scene.directory
            self.scene_robot_types[folder] = scene.robot_type
            if scene.contexts is not None:
                meta = json.loads((folder / "robot_config.json").read_text())
                self.config_keys[folder] = json.dumps(meta["params"], sort_keys=True)
                names = list(scene.contexts) if context_type == "all" else [context_type]
                donor_files = [str(scene.contexts[name]) for name in names]
            else:
                meta = json.loads((folder / "scene.json").read_text())
                keys = {json.dumps(r["params"], sort_keys=True) for r in meta["robots"]}
                if len(keys) != 1 or len(scene.files) < 2:
                    raise ValueError(f"{folder}: shared context needs one robot configuration and two trajectories")
                self.config_keys[folder] = keys.pop()
                rng = np.random.default_rng([seed, scene.seed])
                donor_files = rng.choice(sorted(scene.files), 2, replace=False).tolist()
            self.donors[str(folder.resolve())] = donor_files
            bank_ids = list(range(len(self.contexts), len(self.contexts) + len(donor_files)))
            self.scene_donors[folder] = bank_ids
            self.contexts.extend([None] * len(bank_ids))
            self.approaches.extend([None] * len(bank_ids))
            if scene.contexts is not None:
                self.context_types[folder] = dict(zip(names, bank_ids))
                calibration_rate = scene.sample_hz if config.prediction_hz is not None else None
                for donor, name in zip(bank_ids, names):
                    features, _ = read_calibration(scene.contexts[name], scene.reach_m, config, torque_stats,
                                                   sample_hz=calibration_rate)
                    self.contexts[donor] = torch.from_numpy(features)
            begin = len(self.windows)
            episodes = _scene_episodes(scene, config, torque_stats, task_labels, load_pool)
            for file_index, ep in enumerate(episodes):
                filename = scene.files[file_index]
                choices = bank_ids
                if scene.contexts is None and filename in donor_files:
                    slot = donor_files.index(filename)
                    self.contexts[bank_ids[slot]] = ep.x[:ep.first].clone()
                    if not training:
                        self.approaches[bank_ids[slot]] = clean_approach(folder / filename, ep)
                    choices = [bank_ids[1 - slot]]
                if scene.contexts is None:
                    ep.align_for_prediction(config, scene.sample_hz)
                if config.prediction_hz is None:
                    # Keep only the history needed by the first supervised target.
                    offset = ep.first - self.history + 1
                    ep.x = ep.x[offset:].clone()
                    ep.target = ep.target[offset:].clone()
                    ep.valid = ep.valid[offset:].clone()
                    ep.contact = ep.contact[offset:].clone()
                    if ep.state_targets is not None:
                        ep.state_targets = ep.state_targets[offset:].clone()
                    ep.first = self.history - 1
                idx = len(self.episodes)
                self.episodes.append(ep)
                self.choices.append(choices if training else [choices[file_index % len(choices)]])
                self.windows.extend((idx, start) for start in range(ep.first, len(ep.x), chunk))
            self.scene_ranges[folder] = range(begin, len(self.windows))

    def __getitem__(self, index):
        item = super().__getitem__(index)
        episode, frame = self.windows[index]
        ep = self.episodes[episode]
        if ep.state_targets is not None:
            target = ep.state_targets[frame:frame + self.chunk]
            item["state_target"] = F.pad(target, (0, 0, 0, self.chunk - len(target)))
            item["state_mask"] = item["valid"][:, None] & ep.state_available
        choices = self.choices[episode]
        donor = self.rng.choice(choices) if self.training else choices[0]
        length = len(self.contexts[donor])
        start = 0
        if self.training and self.rng.random() >= self.full_probability:
            lo, hi = (min(length, max(1, round(s * self.context_sample_hz))) for s in self.crop_seconds)
            count = self.rng.randint(lo, hi)
            start = self.rng.randint(0, length - count)
            length = count
        item["context"] = (donor, start, length)
        return item


def clean_approach(path: Path, ep):
    """A continuous unloaded segment of the donor's randomized pre-grasp motion."""
    with np.load(path) as data:
        phase = data["task_phase"]
        clean = (phase == 2) & ~data["cube_in_hand"].astype(bool)
    clean &= (ep.valid & ~ep.contact).numpy()
    bounds = np.flatnonzero(np.diff(clean.astype(int), prepend=0, append=0)).reshape(-1, 2)
    if not len(bounds):
        return None
    start, stop = max(bounds, key=lambda pair: pair[1] - pair[0])
    return ep.x[start:stop].clone()


def collate_shared(items):
    descriptors = [item.pop("context") for item in items]
    batch = collate_windows(items)
    batch["context"] = descriptors
    return batch

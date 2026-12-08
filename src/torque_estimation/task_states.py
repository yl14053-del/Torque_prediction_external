"""Aligned EVT task targets and frame-level task state predictions."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


TASK_STATES = ("contact", "suction", "lifted", "dropped")
TASK_STATE_FIELDS = ("contact_tool_box", "suction_active", "lifted", "dropped")
STATE_THRESHOLD = 0.5


def sidecar_path(trajectory, root):
    run = trajectory.parents[2]
    return Path(root) / run.name / trajectory.relative_to(run)


def check_alignment(data, sidecar, trajectory, times):
    run = trajectory.parents[2]
    track_id = str(Path(run.name) / trajectory.relative_to(run).with_suffix(""))
    if (data["track_id"].shape != () or data["track_id"].item() != track_id
            or data["frame_index"].dtype.kind not in "iu"
            or not np.array_equal(data["frame_index"], np.arange(len(times)))
            or data["time_s"].dtype != times.dtype or not np.array_equal(data["time_s"], times)):
        raise ValueError(f"{sidecar}: track ID, frame indices or timestamps do not match {trajectory}")


def read_task_states(trajectory, root, times):
    sidecar = sidecar_path(trajectory, root)
    with np.load(sidecar, allow_pickle=False) as data:
        check_alignment(data, sidecar, trajectory, times)
        columns = [data[name] for name in TASK_STATES]
        lifted_available = data["lifted_available"]
        if any(column.shape != times.shape or column.dtype != np.dtype(bool) for column in columns):
            raise ValueError(f"{sidecar}: expected four boolean labels per frame")
        if lifted_available.shape != () or lifted_available.dtype != np.dtype(bool):
            raise ValueError(f"{sidecar}: lifted_available must be a boolean scalar")
    available = torch.tensor((True, True, bool(lifted_available), True))
    return torch.from_numpy(np.column_stack(columns)), available


def task_state_counts(dataset):
    """Count valid labels once per training frame, excluding padded and unavailable targets."""
    positive = torch.zeros(len(TASK_STATES), dtype=torch.int64)
    negative = torch.zeros_like(positive)
    for episode in dataset.episodes:
        mask = episode.valid[episode.first:, None] & episode.state_available
        targets = episode.state_targets[episode.first:]
        positive += (targets & mask).sum(0)
        negative += (~targets & mask).sum(0)
    weights = torch.where((positive > 0) & (negative > 0), negative / positive.clamp_min(1), 1.0)
    return weights, {name: dict(positive=int(p), negative=int(n))
                     for name, p, n in zip(TASK_STATES, positive, negative)}


def task_state_loss(logits, target, mask, positive_weights):
    raw = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction="none",
                                             pos_weight=positive_weights)
    counts = mask.sum(dim=(0, 1))
    per_state = raw.masked_fill(~mask, 0).sum(dim=(0, 1)) / counts.clamp_min(1)
    return per_state.sum() / (counts > 0).sum().clamp_min(1)


def predict_window(model, history, context, gravity, joints=None):
    if getattr(model, "task_state_head", None) is not None:
        return model.predict_with_task_states(history, context, gravity, joints)
    return model.predict(history, context, gravity, joints), None


def task_state_outputs(probability):
    """Decode statuses in trajectory order. Lift and drop stay set once detected."""
    if (probability.ndim != 2 or probability.shape[1] != len(TASK_STATES)
            or not np.isfinite(probability).all()):
        raise ValueError("expected four finite task state probabilities per frame")
    state = probability >= STATE_THRESHOLD
    suction, lifted, dropped = (1, 2, 3)
    state[:, lifted:] = np.logical_or.accumulate(state[:, lifted:], axis=0)
    return dict(task_state_names=np.asarray(TASK_STATES), task_state_probability=probability,
                task_state=state, loaded=state[:, lifted] & state[:, suction] & ~state[:, dropped])

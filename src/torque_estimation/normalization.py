"""Fixed nominal-torque statistics from explicitly selected reference simulations."""

import json
from pathlib import Path

import numpy as np


def robot_type(robot: dict) -> str:
    """A stable model identifier, independent of randomized configuration/scene seeds."""
    name = robot.get("model_type") or Path(robot["xml"]).parent.name
    if not name:
        raise ValueError("provide robot.model_type in parameters.json")
    return name


def validate_torque_stats(stats: dict, joints: int | None = None):
    mean = np.asarray(stats["mean_nm"], dtype=np.float64)
    scale = np.asarray(stats["scale_nm"], dtype=np.float64)
    if (mean.ndim != 1 or not len(mean) or mean.shape != scale.shape
            or (joints is not None and mean.shape != (joints,))
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("reference torque statistics must contain finite per-joint means and positive scales")
    return mean, scale


def load_torque_stats(paths) -> dict:
    result = {}
    for path in paths or []:
        document = json.loads(Path(path).read_text())
        if document.get("format_version") != 1 or not document.get("robots"):
            raise ValueError(f"{path}: expected format_version 1 and a nonempty robots mapping")
        for name, stats in document["robots"].items():
            validate_torque_stats(stats)
            if name in result:
                raise ValueError(f"duplicate reference statistics for robot type {name}")
            result[name] = stats
    return result


def reference_torque_stats(paths, std_floor_nm: float = 1.0) -> dict:
    """Fit per-joint population moments on valid reference frames, never episode labels.

    Standalone EVT contexts use only phase 0. Other references may include task
    interactions; limits, self collisions and synchronized padding are excluded.
    """
    if not np.isfinite(std_floor_nm) or std_floor_nm <= 0:
        raise ValueError("input torque std floor must be positive and finite (Nm)")
    paths = [Path(path).resolve() for path in paths]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("provide nonempty, distinct reference recordings")
    count, mean, m2 = 0, None, None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            torque = np.asarray(data["tau_rigid_nominal"], dtype=np.float64)
            if torque.ndim != 2 or not torque.shape[1]:
                raise ValueError(f"{path}: expected nominal torque [time,joint]")
            valid = ~(data["limit_active"].astype(bool) | data["self_collision"].astype(bool))
            if "context_round" in data:
                valid &= data["valid"] & (data["task_phase"] == 0)
            elif "task_phase" in data:
                valid &= data["task_phase"] != 99
            if valid.shape != (len(torque),):
                raise ValueError(f"{path}: invalid frame mask")
            rows = torque[valid]
        if mean is not None and torque.shape[1:] != mean.shape:
            raise ValueError("reference recordings for a robot type must have the same joint layout")
        if not np.isfinite(rows).all():
            raise ValueError(f"{path}: non-finite reference torque")
        if not len(rows):
            continue
        # Merge centered moments to avoid cancellation for nearly constant joints.
        local_mean = rows.mean(0)
        local_m2 = ((rows - local_mean) ** 2).sum(0)
        if mean is None:
            mean, m2 = local_mean, local_m2
        else:
            delta = local_mean - mean
            total = count + len(rows)
            m2 += local_m2 + delta ** 2 * count * len(rows) / total
            mean += delta * len(rows) / total
        count += len(rows)
    if not count:
        raise ValueError("reference simulation has no valid observations")
    scale = np.maximum(np.sqrt(m2 / count), std_floor_nm)
    return dict(mean_nm=mean.tolist(), scale_nm=scale.tolist(), std_floor_nm=std_floor_nm,
                valid_frames=count, reference_files=[str(path) for path in paths])

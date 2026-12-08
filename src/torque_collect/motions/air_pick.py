"""Three unloaded calibration passes over a fixed pair of virtual pick locations."""

import numpy as np

from .. import config as C
from ..ik import DenseIK, tcp_rot
from .collision import CollisionChecker


def _travel(n: int) -> np.ndarray:
    """Unit displacement with cosine velocity ramps and a constant-speed middle."""
    t = np.arange(1, n + 1) / n
    ramp = 0.25
    u = np.minimum(t, 1.0 - t)
    distance = np.where(u < ramp, 0.5 * (u - ramp / np.pi * np.sin(np.pi * u / ramp)),
                        u - 0.5 * ramp) / (1.0 - ramp)
    return np.where(t <= 0.5, distance, 1.0 - distance)[:, None]


def plan_air_pick(ik: DenseIK, checker: CollisionChecker | None, start: np.ndarray,
                  duration: float, dt: float, *, repeats: int = 1, fixed_speeds: bool = False,
                  rescale_fixed_speeds: bool = False) -> tuple[np.ndarray, dict]:
    if fixed_speeds and (repeats != 1 or (not rescale_fixed_speeds and
                                        round(duration / dt) != round(C.AIR_PICK_DURATION_S / dt))):
        raise ValueError("fixed-speed calibration takes one pass per speed at the reference cadence")
    # Locations in base coordinates, independent of the task cube, seed and servo settings.
    top = C.SCENE["table_top_z"]
    poses = {"home": start}
    for name, x, y, height, yaw in [
        ("approach", 0.10, -0.64, 0.32, 0.25), ("dip", 0.10, -0.64, 0.17, 0.25),
        ("lift", 0.10, -0.64, 0.34, 0.25), ("transfer", -0.14, -0.70, 0.34, -0.25),
        ("lower", -0.14, -0.70, 0.20, -0.25),
    ]:
        q, err = ik.solve(np.array([x, y, top + height]), tcp_rot(yaw), start)
        if err > 1e-5:
            raise ValueError(f"air-pick IK failed at {name}: {err:.2g}")
        poses[name] = q

    # Each segment specifies its endpoint, nominal seconds and optional event anchor
    # (fraction along that segment). The same main path is run at three speeds.
    segments = []
    # Sample the four events across the whole round, independent of the number of cycles.
    event_cycle = dict(zip(("onset", "cruise", "reversal", "stop"),
                           np.linspace(0, repeats - 1, 4).round().astype(int)))
    legacy_pacing = {"slow": (1.55, 0.75), "normal": (1.0, 0.48), "dynamic": (0.75, 0.27)}
    for label, speed in C.AIR_PICK_SPEEDS.items():
        # Scale every segment of the same normal pass, including wrist sweeps and holds.
        pace, excursion = legacy_pacing["normal" if fixed_speeds else label]
        # All six axes reverse, including the wrist pitch that stays fixed in a top grasp.
        offset = np.array([0.045, -0.040, 0.055, -0.070, 0.15, -0.18])
        points = [
            (poses["approach"], pace, None),
            (poses["dip"], pace, None),
            (poses["dip"], 0.28, None),
            (poses["dip"] + offset, excursion, ("onset", 0.0)),
            (poses["dip"] - offset, 2 * excursion, None),
            (poses["dip"], excursion, None),
            (poses["lift"], pace, None),
            (poses["transfer"], 1.35 * pace, ("cruise", 0.5)),
            (poses["lower"], pace, None),
            (poses["lower"] - offset, excursion, None),
            (poses["lower"] + offset, 2 * excursion, ("reversal", 0.0)),
            (poses["lower"], excursion, None),
            (poses["transfer"], pace, None),
            (start, 1.35 * pace, ("stop", 1.0)),
            (start, 0.40, None),
        ]
        if repeats < 1 or len(points) * 3 * repeats * 2 > round(duration / dt):
            raise ValueError("too many or too few air-pick cycles for this calibration duration")
        for cycle in range(repeats):
            for target, seconds, anchor in points:
                selected = anchor if anchor is not None and event_cycle[anchor[0]] == cycle else None
                segments.append((label, target, seconds / speed if fixed_speeds else seconds, selected))

    ends = np.cumsum([seconds for _, _, seconds, _ in segments])
    ends = np.rint(ends / ends[-1] * round(duration / dt)).astype(int)
    pieces, anchors, rounds = [], [], []
    previous, begin = start, 0
    for (label, target, _, anchor), end in zip(segments, ends):
        n = int(end - begin)
        if n < 2:
            raise ValueError("air-pick duration is too short for the three passes")
        if not rounds or label != rounds[-1]["name"]:
            rounds.append({"name": label, "start_s": begin * dt})
            if fixed_speeds:
                rounds[-1]["speed_multiplier"] = C.AIR_PICK_SPEEDS[label]
        rounds[-1]["end_s"] = int(end) * dt
        if anchor is not None:
            event, fraction = anchor
            anchors.append({"round": label, "event": event, "time_s": (begin + n * fraction) * dt})
        pieces.append(previous + _travel(n) * (target - previous))
        previous, begin = target, int(end)
    qs = np.concatenate(pieces)
    if np.any(np.max(np.abs(np.diff(qs, axis=0)), axis=0) / dt > C.ROBOT["qd_max"]):
        raise ValueError("air-pick reference exceeds joint speed ratings; reduce --air-pick-repeats or increase --context for the same repeats")
    if checker is not None and not checker.path_free(qs[::10]):
        raise ValueError("air-pick reference violates the calibration clearance")
    metadata = {"kind": "air_pick", "duration": duration, "repeats_per_round": repeats, "rounds": rounds,
                "anchors": anchors, "waypoints_rad": {name: q.tolist() for name, q in poses.items()}}
    if rescale_fixed_speeds and fixed_speeds:
        metadata["reference_duration_s"] = C.AIR_PICK_DURATION_S
        metadata["time_scale"] = duration / C.AIR_PICK_DURATION_S
    return qs, metadata

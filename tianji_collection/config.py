"""Geometry and simulation settings for the fixed-base Tianji experiment."""

from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "robot" / "tianji"
DT = 0.001
SAMPLE_HZ = 200
STRIDE = round(1 / (DT * SAMPLE_HZ))
SETTLE_S = 0.6
GRAVITY_WORLD = (0., 0., -9.81)
TABLE_TOP = 0.740
TABLE_CENTER = (0.58, -0.40)
TABLE_SIZE = (0.82, 1.10, 0.08)
TABLE_FRICTION = (0.30, 0.004, 0.0001)
CUBE_HALF = 0.025
CUBE_VOLUME_M3 = (2 * CUBE_HALF) ** 3
REACH_SCALE = .75
CUBE_XY = (0.40, -0.30)
CUBE_YAWS = (0, -15, 15)
CUBE_DENSITIES = (2750., 500., 5000.)  # kg/m³
OBSTACLE_SIZE = (0.20, 0.30, 0.12)  # forward, lateral, height
OBSTACLE_MASSES = (0., 0.8, 1.5, 3.0)  # zero is the paired reference with no obstacle
OBSTACLE_FACE_X = (0.49, 0.47, 0.51)
STAND_HEIGHT_M = (.04, .20)
HORIZONTAL_PICK_X = (.38, .42)
HORIZONTAL_PICK_Y = (-.44, -.18)
LATERAL_TARGET_Y = (-.50, -.12)
LATERAL_TRAVEL_M = (.05, .15)
NEGATIVE_Y_PITCH_DEG = (15., 50.)
POSITIVE_Y_DROP_PROBABILITY = .25
POSITIVE_Y_DROP_MIN_TRAVEL_M = .05
PITCH_RETRACT_OFFSETS_M = (0., .06, .12, .16)
LATERAL_TRIALS_PER_SIDE = 8
HORIZONTAL_CUBE_MASS_KG = (.30, .70)
HORIZONTAL_OBSTACLE_MASS_BANDS_KG = ((.32, .50), (.65, .80), (1.00, 1.50))
HORIZONTAL_VARIANTS = 1 + len(HORIZONTAL_OBSTACLE_MASS_BANDS_KG)
DEFAULT_OBSTACLE_YAWS = (-30., 0., 30.)
MAX_CUBE_FACE_ANGLE_DEG = 25.
HORIZONTAL_LIFT_M = .05
HORIZONTAL_PREGRASP_BACK_M = .045
HORIZONTAL_FORWARD_M = .30
PUSH_DISTANCE = 0.03
CANDY_LEFT = np.deg2rad([142.71, -39.249, -108.993, -122.015, -39.608, -4.133, -24.222])
CANDY_RIGHT = np.deg2rad([-142.71, -39.249, 108.993, -122.015, 39.608, -4.133, 24.222])
VERTICAL_RIGHT = np.deg2rad([47.27, -60.77, -77.84, -109.48, 64.93, 19.64, 35.38])
RIGHT_JOINTS = tuple(f"Joint{i}_R" for i in range(1, 8))
FINGERS = ("right_gripper_finger_pos_joint", "right_gripper_finger_neg_joint")
# Simulation assumptions, not factory ratings.
TAU_MAX = np.array([108., 108., 66., 66., 18., 18., 18.])
QD_MAX = np.array([2.4, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5])
ARMATURE = np.array([.10, .10, .10, .10, .02, .02, .02])
JOINT_LOWER = np.deg2rad([-169.3, -119.3, -169.3, -144.3, -169.3, -59.3, -89.3])
JOINT_UPPER = np.deg2rad([169.3, -5.73, 169.3, -5.7, 169.3, 59.3, 89.3])
WRIST_RATIO = 1.025
WRIST_LIMIT = np.deg2rad(107)
KP = np.array([780., 720., 580., 540., 220., 165., 125.])
KD = np.array([62., 58., 45., 42., 15., 10., 8.])
CLOSE_SLIDE = 0.033
TOOL_MASS = 1.41  # AG95, fingers and wrist camera assembly in the simulation
CONTEXTS = {"multisine_3s": 3., "multisine_28s": 28., "three_speed_28s": 28.}


class Phase(IntEnum):
    SETTLE = -1
    CONTEXT = 0
    LEAVE_HOME = 1
    APPROACH = 2
    DESCEND = 3
    CLOSE = 4
    LIFT = 5
    HOLD_PAYLOAD = 6
    APPROACH_OBSTACLE = 7
    PUSH = 8
    HOLD_PUSH = 9
    RETRACT = 10
    PLACE = 11
    RELEASE = 12
    WITHDRAW = 13
    RETURN_HOME = 14
    END = 15
    ABORT = 16
    SIDE_APPROACH = 17
    LATERAL_TRANSFER = 18
    HOLD_LATERAL = 19
    LATERAL_RETURN = 20
    DROP_LATERAL = 21
    HOLD_DROP = 22


LATERAL_PHASES = (Phase.LATERAL_TRANSFER, Phase.HOLD_LATERAL, Phase.LATERAL_RETURN,
                  Phase.DROP_LATERAL, Phase.HOLD_DROP)


@dataclass(frozen=True)
class RobotParams:
    command_hz: int = 100
    delay_steps: int = 20
    gain_scale: float | tuple[float, ...] = 1.
    damping_scale: float | tuple[float, ...] = 1.
    friction_scale: float = 1.

    def __post_init__(self):
        # JSON stores the seven multipliers as lists. Scalars retain the original semantics.
        for name in ("gain_scale", "damping_scale"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape not in ((), KP.shape) or not np.isfinite(value).all() or np.any(value <= 0):
                raise ValueError(f"{name} requires a positive scalar or seven positive multipliers")
            if value.ndim:
                object.__setattr__(self, name, tuple(value.tolist()))


# (Kp multiplier bounds, slots per shuffled block). Kd multipliers include sqrt(Kp scale).
GAIN_BANDS = {"low": (.10, .25, 4), "medium_low": (.25, .50, 7),
              "medium_high": (.50, .80, 6), "high": (.80, 1.20, 3)}
GAIN_PROFILES = {
    "wide": GAIN_BANDS,
    "low-heavy": {name: (*GAIN_BANDS[name][:2], slots) for name, slots in
                  (("low", 8), ("medium_low", 6), ("medium_high", 4), ("high", 2))},
}
KD_RELATIVE = (.7, 1.3)
JOINT_JITTER = .10


def gain_schedule(seed, count, profile="wide"):
    """Repeatable prefixes, with exact proportions for every full block."""
    rng = np.random.default_rng([seed, 871])
    result = []
    while len(result) < count:
        block = []
        for band, (_, _, slots) in GAIN_PROFILES[profile].items():
            # Stratify both centers within each band so small pilots include the tails.
            for i, j in enumerate(rng.permutation(slots)):
                block.append((band, i, int(j)))
        rng.shuffle(block)
        result.extend(block)
    return result[:count]


def vary_gains(params, seed, band, kp_slot, kd_slot, *, profile="wide"):
    """Change only the two gain multipliers, preserving timing and friction."""
    rng = np.random.default_rng([seed, 872])

    lo, hi, slots = GAIN_PROFILES[profile][band]

    def correlated(lo, hi, slot):
        center = lo + (hi - lo) * (slot + rng.random()) / slots
        return rng.uniform(max(lo, center * (1 - JOINT_JITTER)),
                           min(hi, center * (1 + JOINT_JITTER)), size=len(KP))

    kp = correlated(lo, hi, kp_slot)
    kd = correlated(*KD_RELATIVE, kd_slot) * np.sqrt(kp)
    return replace(params, gain_scale=tuple(kp), damping_scale=tuple(kd))


def robot_params(seed: int, index: int) -> RobotParams:
    if index == 0:
        return RobotParams()
    rng = np.random.default_rng(seed)
    return RobotParams(
        int(rng.choice((100, 200, 500))), int(rng.integers(10, 46)),
        float(rng.uniform(.90, 1.12)), float(rng.uniform(.90, 1.12)), float(rng.uniform(.70, 1.35)),
    )


@dataclass(frozen=True)
class Task:
    cube_density: float = CUBE_DENSITIES[0]
    cube_yaw_deg: float = 0.
    obstacle_mass: float = 1.5
    face_x: float = OBSTACLE_FACE_X[0]
    obstacle_yaw_deg: float = 0.
    pick_x: float = CUBE_XY[0]
    pick_y: float = CUBE_XY[1]
    face_y: float = CUBE_XY[1]
    stand_height: float = 0.
    push_dy: float = 0.
    transfer_y: float | None = None
    transfer_pitch_deg: float = 0.
    transfer_x_offset_m: float = 0.
    drop_fraction: float | None = None
    cube_present: bool = True

    @property
    def pick_xy(self) -> tuple[float, float]:
        return self.pick_x, self.pick_y

    @property
    def support_z(self) -> float:
        return TABLE_TOP + self.stand_height

    @property
    def forward_x(self) -> float:
        return self.pick_x + HORIZONTAL_FORWARD_M

    @property
    def cube_mass(self) -> float:
        return self.cube_density * CUBE_VOLUME_M3 if self.cube_present else 0.

    @property
    def obstacle_normal(self) -> np.ndarray:
        angle = np.deg2rad(self.obstacle_yaw_deg)
        return np.array([np.cos(angle), np.sin(angle)])

    @property
    def touch_x(self) -> float:
        # Hold the obstacle's near-face centre fixed as its yaw changes. Project
        # the carried square's half extent onto that face's inward normal.
        relative = np.deg2rad(self.cube_yaw_deg - self.obstacle_yaw_deg)
        half = CUBE_HALF * (abs(np.cos(relative)) + abs(np.sin(relative)))
        nx, ny = self.obstacle_normal
        return self.face_x + (ny * (self.face_y - self.pick_y) - half) / nx


def task_for(index: int, obstacle_yaws: list[float], seed: int = 42) -> Task:
    settings = list(product(CUBE_DENSITIES, OBSTACLE_FACE_X, obstacle_yaws, CUBE_YAWS, OBSTACLE_MASSES))
    repetition, slot = divmod(index, len(settings))
    density, face_x, obstacle_yaw, cube_yaw, mass = settings[slot]
    if repetition:
        # All four mass variants, including zero, use the same reference.
        rng = np.random.default_rng(np.random.SeedSequence([seed, repetition, slot // len(OBSTACLE_MASSES)]))
        density = float(rng.uniform(min(CUBE_DENSITIES), max(CUBE_DENSITIES)))
        cube_yaw = float(rng.uniform(-15., 15.))
        face_x = float(rng.uniform(min(OBSTACLE_FACE_X), max(OBSTACLE_FACE_X)))
    return Task(density, cube_yaw, mass, face_x, obstacle_yaw)


def horizontal_task_for(index: int, obstacle_yaws: list[float], seed: int, trial: int = 0) -> Task:
    group, variant = divmod(index, HORIZONTAL_VARIANTS)
    rng = np.random.default_rng(np.random.SeedSequence([seed, group, trial]))
    x, y = float(rng.uniform(*HORIZONTAL_PICK_X)), float(rng.uniform(*HORIZONTAL_PICK_Y))
    height_edges = np.linspace(*STAND_HEIGHT_M, 5)
    height_band = group % 4
    height = float(rng.uniform(height_edges[height_band], height_edges[height_band + 1]))
    # Each sampled geometry has one no-obstacle reference and one trial per mass band.
    masses = (0., *(float(rng.uniform(*band)) for band in HORIZONTAL_OBSTACLE_MASS_BANDS_KG))
    obstacle_yaw = obstacle_yaws[group % len(obstacle_yaws)]
    # With a steep angle between the cube and obstacle faces, a finger pad can
    # project farther along the obstacle normal than the cube's leading edge.
    cube_low = max(-15., obstacle_yaw - MAX_CUBE_FACE_ANGLE_DEG)
    cube_high = min(15., obstacle_yaw + MAX_CUBE_FACE_ANGLE_DEG)
    return Task(
        cube_density=float(rng.uniform(*HORIZONTAL_CUBE_MASS_KG)) / CUBE_VOLUME_M3,
        cube_yaw_deg=float(rng.uniform(cube_low, cube_high)),
        obstacle_mass=masses[variant],
        face_x=x + float(rng.uniform(.115, .145)),
        obstacle_yaw_deg=obstacle_yaw,
        pick_x=x, pick_y=y,
        face_y=y + float(rng.uniform(-.045, .045)),
        stand_height=height,
    )


def sample_transfer_y(pick_y: float, index: int, seed: int, trial: int = 0) -> float:
    group = index // HORIZONTAL_VARIANTS
    rng = np.random.default_rng(np.random.SeedSequence([seed, group, trial, 1]))
    # Flip the preferred direction on the next round of height bands.
    # Otherwise even and odd height bands would always get opposite directions.
    direction = 1 if (group + group // 4 + trial // LATERAL_TRIALS_PER_SIDE) % 2 == 0 else -1
    limit = LATERAL_TARGET_Y[1 if direction == 1 else 0]
    available = min(LATERAL_TRAVEL_M[1], abs(limit - pick_y))
    return pick_y + direction * float(rng.uniform(LATERAL_TRAVEL_M[0], available))


def sample_transfer_pitch(index: int, seed: int, trial: int = 0) -> float:
    if trial % LATERAL_TRIALS_PER_SIDE == LATERAL_TRIALS_PER_SIDE - 1:
        return NEGATIVE_Y_PITCH_DEG[0]
    group = index // HORIZONTAL_VARIANTS
    rng = np.random.default_rng(np.random.SeedSequence([seed, group, trial, 2]))
    return float(rng.uniform(*NEGATIVE_Y_PITCH_DEG))


def sample_transfer_drop(index: int, seed: int, probability: float) -> float | None:
    group = index // HORIZONTAL_VARIANTS
    rng = np.random.default_rng(np.random.SeedSequence([seed, group, 0, 3]))
    if rng.random() < probability:
        return float(rng.uniform(.65, .90))
    return None

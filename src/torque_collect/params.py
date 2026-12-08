"""Scene parameters, cube placements in robot base coordinates, and robot dynamics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import config as C


@dataclass
class CubePlacement:
    cube_xy: list[float]
    cube_yaw: float
    target_xy: list[float]
    target_yaw: float


@dataclass
class SceneParams:
    seed: int
    n_robots: int
    forward_d: float
    cube_xy: list[float]  # robot 0 for per-robot placements, otherwise shared
    cube_yaw: float
    cube_mass: float
    target_xy: list[float]
    press_r: float  # > 0: the cube is pressed into the table by r
    speed: float  # all phase durations are multiplied by this
    endings: list[str]  # one per robot
    context_motion: str = "multisine"  # recordings predating air_pick used the multisine
    air_pick_repeats: int = 1  # old recordings executed one path per speed round
    air_pick_fixed_speeds: bool = False  # absent in fixed-duration recordings
    cube_placements: list[CubePlacement] | None = None
    cube_masses: list[float] | None = None
    press_distances: list[float] | None = None

    def __post_init__(self) -> None:
        for name in ("cube_placements", "cube_masses", "press_distances"):
            values = getattr(self, name)
            if values is not None and len(values) != self.n_robots:
                raise ValueError(f"{name} must have one entry per robot")
        if self.cube_masses is not None and any(not np.isfinite(x) or x <= 0 for x in self.cube_masses):
            raise ValueError("cube masses must be positive and finite")
        if self.press_distances is not None and not np.isfinite(self.press_distances).all():
            raise ValueError("press distances must be finite")

    def mass(self, i: int) -> float:
        return self.cube_mass if self.cube_masses is None else self.cube_masses[i]

    def press(self, i: int) -> float:
        return self.press_r if self.press_distances is None else self.press_distances[i]

    def placement(self, i: int) -> CubePlacement:
        if self.cube_placements is None:
            return CubePlacement(self.cube_xy, self.cube_yaw, self.target_xy, self.cube_yaw)
        return self.cube_placements[i]

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.cube_placements is None:
            del data["cube_placements"]
        for name in ("cube_masses", "press_distances"):
            if getattr(self, name) is None:
                del data[name]
        return data


@dataclass
class RobotParams:
    coulomb_Nm: list[float]
    stribeck_Nm: list[float]  # static (breakaway) friction, >= coulomb
    stribeck_vel: list[float]
    viscous_Nms: list[float]
    command_hz: int
    delay_s: float
    servo_bandwidth: list[float]
    servo_damping_ratio: list[float]
    gravity_ff_scale: float
    integral_ratio: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def ending_counts(n: int) -> dict[str, int]:
    """Largest-remainder split of n robots by TASK['ending_ratio'] (10 -> 5/2/3)."""
    ratio = C.TASK["ending_ratio"]
    raw = {k: n * v for k, v in ratio.items()}
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    return counts


def sample_scene(seed: int, n_robots: int, fixed_robot: RobotParams | None = None, *,
                 context_motion: str = "multisine") -> tuple[SceneParams, list[RobotParams]]:
    rng = np.random.default_rng(seed)
    R = C.SCENE_RANDOM

    def u(key: str) -> float:
        return float(rng.uniform(*R[key]))

    def positions() -> tuple[list[float], list[float]]:
        cube = np.array([u("cube_x"), u("cube_y")])
        for _ in range(1000):
            target = np.array([u("cube_x"), u("cube_y")])
            if np.linalg.norm(target - cube) >= R["target_min_dist"]:
                return cube.tolist(), target.tolist()
        raise RuntimeError("could not sample a target far enough from the cube")

    cube, target = positions()
    if n_robots == 1:  # a single robot draws its ending with the ratio as probabilities
        keys = list(C.TASK["ending_ratio"])
        endings = [str(rng.choice(keys, p=[C.TASK["ending_ratio"][k] for k in keys]))]
    else:
        endings = [k for k, c in ending_counts(n_robots).items() for _ in range(c)]
        rng.shuffle(endings)

    scene = SceneParams(
        seed=seed, n_robots=n_robots, forward_d=u("forward_d"), cube_xy=cube, cube_yaw=u("cube_yaw"),
        cube_mass=u("cube_mass"), target_xy=target, press_r=u("press_r"), speed=u("speed"),
        endings=list(endings), context_motion=context_motion,
    )
    if context_motion == "air_pick" and fixed_robot is None:
        fixed_robot = sample_robot(rng)
    robots = [fixed_robot] * n_robots if fixed_robot is not None else [sample_robot(rng) for _ in range(n_robots)]
    if context_motion == "air_pick":
        scene.cube_placements = [CubePlacement(cube, scene.cube_yaw, target, u("cube_yaw"))]
        for _ in range(1, n_robots):
            cube, target = positions()
            scene.cube_placements.append(CubePlacement(cube, u("cube_yaw"), target, u("cube_yaw")))
    return scene, robots


def sample_robot(rng: np.random.Generator) -> RobotParams:
    R = C.ROBOT_RANDOM
    n = len(C.ROBOT["joints"])
    tau_max, qd_max = np.asarray(C.ROBOT["tau_max"]), np.asarray(C.ROBOT["qd_max"])
    coulomb = tau_max * rng.uniform(*R["coulomb_frac_tau_max"], n)
    return RobotParams(
        coulomb_Nm=coulomb.tolist(),
        stribeck_Nm=(coulomb * rng.uniform(*R["stribeck_ratio"], n)).tolist(),
        stribeck_vel=rng.uniform(*R["stribeck_vel"], n).tolist(),
        viscous_Nms=(tau_max / qd_max * rng.uniform(*R["viscous_frac"], n)).tolist(),
        command_hz=int(rng.choice(R["command_hz"])),
        delay_s=float(rng.uniform(*R["delay_s"])),
        servo_bandwidth=rng.uniform(*R["servo_bandwidth"], n).tolist(),
        servo_damping_ratio=rng.uniform(*R["servo_damping_ratio"], n).tolist(),
        gravity_ff_scale=float(rng.uniform(*R["gravity_ff_scale"])),
        integral_ratio=rng.uniform(*R["integral_ratio"], n).tolist(),
    )


def sample_config_batch(seed: int, robots: list[RobotParams]) -> SceneParams:
    """Independent placements, masses and press distances, with a shared phase schedule."""
    scene, _ = sample_scene(seed, len(robots), robots[0], context_motion="air_pick")
    scene.context_motion = "multisine"
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    scene.cube_masses = rng.uniform(*C.SCENE_RANDOM["cube_mass"], len(robots)).tolist()
    scene.press_distances = rng.uniform(*C.SCENE_RANDOM["press_r"], len(robots)).tolist()
    return scene

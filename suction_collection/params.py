"""Reproducible independent robot configurations and single-box tasks."""
from dataclasses import asdict, dataclass
import numpy as np
from . import config as C


def child_seed(seed, *keys):
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1)[0])


def mass_limits(grasp):
    if grasp == "top":
        return C.MASS_MAX, C.DENSITY_MAX
    if grasp == "front":
        return C.FRONT_MASS_MAX, C.FRONT_DENSITY_MAX
    raise ValueError("invalid grasp face")


@dataclass
class RobotConfig:
    command_hz: int
    delay_steps: int
    coulomb: list
    viscous: list
    servo_bandwidth: list
    servo_damping_ratio: list
    integral_ratio: list
    design_inertia: list
    kp: list
    kd: list
    ki: list

    def to_dict(self):
        return asdict(self)

    def create_servo(self, initial):
        from .control import Servo
        return Servo(self, initial)


def load_robot_config(values):
    if values.get("controller") == "position_velocity_pi":
        from .dvt_control import DvtRobotConfig
        return DvtRobotConfig(**values)
    return RobotConfig(**values)


def sample_robot(seed):
    from .control import design_inertia
    rng = np.random.default_rng(seed)
    viscous = rng.uniform(*np.asarray(C.VISCOUS_RANGE).T)
    coulomb = rng.uniform(*np.asarray(C.COULOMB_RANGE).T)
    delay = int(round(rng.uniform(*C.DELAY_S)/C.DT))
    wn = rng.uniform(*C.SERVO_BANDWIDTH, 6)
    zeta = rng.uniform(*C.SERVO_DAMPING_RATIO, 6)
    integral = rng.uniform(*C.SERVO_INTEGRAL_RATIO, 6)
    inertia = design_inertia()
    kp, kd = inertia*wn**2, 2*zeta*wn*inertia
    return RobotConfig(C.COMMAND_HZ, delay, coulomb.tolist(), viscous.tolist(),
                       wn.tolist(), zeta.tolist(), integral.tolist(), inertia.tolist(),
                       kp.tolist(), kd.tolist(), (kp*wn*integral).tolist())


@dataclass
class SuctionTiming:
    descent_s: float
    press_s: float
    settle_s: float
    ready_fraction: float
    ready_hold_s: float
    press_timeout_s: float
    approach_clearance_m: float = .06

    def __post_init__(self):
        times = (self.descent_s, self.press_s, self.settle_s, self.ready_hold_s, self.press_timeout_s)
        if (not all(0 < value < np.inf for value in times) or not 0 < self.ready_fraction <= 1.
                or not 0 < self.approach_clearance_m < np.inf):
            raise ValueError("invalid suction timing or approach clearance")


@dataclass
class PickPlaceTiming:
    lower_time_scale: float
    motion_settle_s: float
    carry_hold_s: float
    place_hold_s: float
    release_s: float
    gap_adjustment_s: float

    def __post_init__(self):
        if not all(0 < value < np.inf for value in asdict(self).values()):
            raise ValueError("pick-and-place timings must be finite and positive")


@dataclass
class Episode:
    seed: int
    size: list
    mass: float
    box_xy: list
    box_yaw: float
    grasp_offset: list  # box-local xy; CoM always at box centre
    target_xy: list
    press_depth: float
    suction_force: float
    friction: list
    base_delta: list
    motion: str
    outcome: str
    speed_scale: float
    layout: dict | None = None  # tilted single-box layout; None keeps the flat task
    arm_travel_time_scale: float = 1.
    suction_timing: SuctionTiming | None = None
    pick_place_timing: PickPlaceTiming | None = None
    blend_transfer: bool = False
    blend_transfer_s: float | None = None

    def __post_init__(self):
        if isinstance(self.suction_timing, dict):
            self.suction_timing = SuctionTiming(**self.suction_timing)
        if isinstance(self.pick_place_timing, dict):
            self.pick_place_timing = PickPlaceTiming(**self.pick_place_timing)

    def to_dict(self):
        values = asdict(self)
        if self.arm_travel_time_scale == 1.:
            del values["arm_travel_time_scale"]
        if self.suction_timing is None:
            del values["suction_timing"]
        if self.pick_place_timing is None:
            del values["pick_place_timing"]
        if not self.blend_transfer:
            del values["blend_transfer"]
        if self.blend_transfer_s is None:
            del values["blend_transfer_s"]
        return values

    def validate(self, *, grasp=None, sampling=False):
        """Check physical validity; optionally enforce current sampling limits.

        Existing recorded/manual episodes can exceed the new front-grasp
        sampling cap, so pose replay retains the physical 15kg/1000kg/m^3 bounds.
        """
        x = np.asarray(self.size, float)
        if x.shape != (3,) or not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError("box dimensions must be positive finite metres")
        mode = self.layout["grasp"] if self.layout is not None else (grasp or "top")
        cap, density = mass_limits(mode) if sampling else (C.MASS_MAX, C.DENSITY_MAX)
        if not C.MASS_MIN <= self.mass <= min(cap, density * np.prod(x)) + 1e-9:
            raise ValueError("box mass violates mass/density limits")
        if self.outcome not in C.MIXED_OUTCOMES:
            raise ValueError("unknown outcome")
        if self.motion not in ("arm", "base", "combined"):
            raise ValueError("unknown motion")
        if self.blend_transfer and self.layout is None and self.motion != "arm":
            raise ValueError("flat continuous transfer requires arm-only motion")
        if self.blend_transfer_s is not None and not 0. < self.blend_transfer_s < np.inf:
            raise ValueError("continuous transfer duration must be finite and positive")
        if self.suction_force <= 0 or not 0 < self.press_depth < .02:
            raise ValueError("invalid suction force or press depth")
        if not 0 < self.arm_travel_time_scale < np.inf:
            raise ValueError("arm travel time scale must be finite and positive")
        if self.layout is not None:
            if self.layout["grasp"] not in ("top", "front"):
                raise ValueError("invalid grasp face")
            if not 0 <= self.layout["release_gap"] <= .1:
                raise ValueError("release gap must be 0 to 0.1 metres")
            if self.layout.get("place_orientation", "box_upright") not in ("box_upright", "flange_down"):
                raise ValueError("invalid placement orientation")


def sample_episode(seed, outcome="mixed", motion="mixed", *, grasp="top", min_mass_kg=C.MASS_MIN):
    cap, density = mass_limits(grasp)
    if outcome not in ("mixed", *C.MIXED_OUTCOMES):
        raise ValueError("unknown outcome")
    if not C.MASS_MIN <= min_mass_kg <= cap:
        raise ValueError(f"minimum payload must be between {C.MASS_MIN} and {cap} kg")
    rng = np.random.default_rng(seed)
    min_area_scale = max(C.AREA_SCALE[0], min_mass_kg/(density*C.FLANGE_AREA*C.HEIGHT[1]))
    area = C.FLANGE_AREA * rng.uniform(min_area_scale, C.AREA_SCALE[1])
    aspect = rng.uniform(*C.ASPECT)
    length, width = np.sqrt(area * aspect), np.sqrt(area / aspect)
    height = rng.uniform(*C.HEIGHT)
    max_mass = min(cap, density * area * height)
    if max_mass < min_mass_kg:
        height, mass = min_mass_kg / (density * area), min_mass_kg
    else:
        mass = rng.uniform(min_mass_kg, max_mass)
    if outcome == "mixed":
        outcome = str(rng.choice(C.MIXED_OUTCOMES, p=C.MIXED_OUTCOME_PROBABILITIES))
    if motion == "mixed":
        motion = str(rng.choice(["arm", "base", "combined"]))
    # Includes nearly centred and substantial eccentric grasps; not all must succeed.
    offset = (rng.uniform(-.32, .32, 2) * [length, width]).tolist()
    xy = [float(rng.uniform(.95, 1.12)), float(rng.uniform(-.12, .12))]
    side = rng.choice([-1, 1])
    suction = float(rng.uniform(*C.SUCTION_FORCE_RANGE))
    ep = Episode(seed, [float(length), float(width), float(height)], float(mass), xy,
                 float(rng.uniform(-.3, .3)), offset, [xy[0], xy[1] + side * .45],
                 float(rng.uniform(.005, .012)), suction,
                 [float(rng.uniform(.6, 1.2)), .008, .003],
                 [-float(rng.uniform(.08, .18)), float(side * rng.uniform(.06, .14)),
                  float(side * rng.uniform(.08, .20))], motion, outcome,
                 float(rng.uniform(.9, 1.15)))
    ep.validate(grasp=grasp, sampling=True)
    return ep

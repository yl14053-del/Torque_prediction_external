#!/usr/bin/env python3
"""Randomized MuJoCo data collection for cross-robot torque estimation.

Implements sections 5-7 of sim_data_collection_plan.md:
  * per-episode randomization of dynamics, payload, mounting (gravity
    direction), friction (Coulomb + viscous + Stribeck + load-dependent
    gearbox loss), rotor inertia, PD servo gains, control rate and command delay;
  * each episode starts with a contact-free "context" motion (multisine with
    velocity reversals), followed by random min-jerk motion with holds,
    near-singular poses and external forces applied with xfrc_applied;
  * every recorded frame carries the label decomposition of section 7.1 and a
    closure check:
        tau_rigid_true + tau_armature =
            tau_motor + tau_friction + tau_ext_tool + tau_ext_link
            + tau_limit + tau_self + tau_equality + tau_other

Sign convention: every tau_* on the right-hand side is the generalized force
acting ON the joint (MuJoCo convention). Friction therefore opposes motion.

Run inside the project's MuJoCo conda environment:
    conda run -n mujoco python scripts/collect_torque_dataset.py --episodes 4 --duration 10
    conda run -n mujoco python scripts/collect_torque_dataset.py --episodes 200 --workers 8

Output (one folder per run):
    sim_data/torque_dataset/run_<stamp>/
        manifest.json                 run config + field descriptions
        <robot>/episode_00000.npz     per-frame arrays (float32)
        <robot>/episode_00000.json    randomized parameters + episode stats
Sensor noise, quantization and repeated frames are NOT baked in: data are
clean, so noise models can be varied at training time.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DT = 0.001
COMMAND_HZ_CHOICES = (100, 200, 250, 500, 1000)
LIMIT_MARGIN = np.deg2rad(5.0)
CNSTR = mujoco.mjtConstraint
CONTACT_TYPES = (
    int(CNSTR.mjCNSTR_CONTACT_FRICTIONLESS),
    int(CNSTR.mjCNSTR_CONTACT_PYRAMIDAL),
    int(CNSTR.mjCNSTR_CONTACT_ELLIPTIC),
)


# What is randomized per episode. Disabled items use the model's nominal value.
RANDOMIZE = {
    "mount": False,            # gravity direction; False = floor mount
    "link_inertia": False,     # link mass / inertia / CoM (+-15 %, +-1 cm)
    "armature": False,         # rotor inertia; False = value from the MJCF
    "gear_efficiency": False,  # load-dependent gearbox loss; False = efficiency 1 (no loss)
    "payload": True,           # 0-2 kg at the flange, 70 % of episodes
}


# --------------------------------------------------------------------------- robots
@dataclass(frozen=True)
class RobotConfig:
    name: str
    xml: str  # arm-only MJCF, relative to ROOT
    joints: tuple[str, ...]
    base_body: str
    tool_body: str  # bodies in this subtree count as "tool" (below the F-T sensor)
    # Mechanical flange frame (z = tool axis, pointing out), added to tool_body as site "flange".
    flange_pos: tuple[float, float, float]
    flange_quat: tuple[float, float, float, float]
    tau_max: tuple[float, ...]  # rated torque, N m
    qd_max: tuple[float, ...]  # rated speed, rad/s
    home: tuple[float, ...]
    sample_span: float = np.pi  # waypoints are sampled within home +- span (and limits)
    singular: dict[str, tuple[float, ...]] = field(default_factory=dict)


ROBOTS: dict[str, RobotConfig] = {
    "ur10e": RobotConfig(
        name="ur10e",
        xml="robot/ur10e/ur10e.xml",
        joints=(
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ),
        base_body="base",
        tool_body="wrist_3_link",
        # Same as Menagerie's attachment_site. (robot/ur10e/ur10e.xml offsets its
        # attachment_site twice, putting it 10 cm off the tool axis, so it is not used here.)
        flange_pos=(0.0, 0.1, 0.0),
        flange_quat=(-1.0, 1.0, 0.0, 0.0),
        tau_max=(330.0, 330.0, 150.0, 56.0, 56.0, 56.0),
        qd_max=(2.094, 2.094, 3.142, 3.142, 3.142, 3.142),
        home=(-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0),
        # elbow straight -> elbow singularity; wrist_2 = 0 -> wrist_1 || wrist_3
        singular={"elbow_joint": (0.0,), "wrist_2_joint": (0.0, np.pi, -np.pi)},
    ),
}


# --------------------------------------------------------------------------- randomization
@dataclass
class EpisodeParams:
    seed: int
    mass_scale: list[float]
    inertia_scale: list[float]
    com_offset_m: list[list[float]]
    payload_kg: float
    payload_com_m: list[float]  # payload CoM in the flange frame
    gravity_dir_base: list[float]
    armature: list[float] | None  # None = MJCF value
    coulomb_Nm: list[float]
    stribeck_Nm: list[float]  # static (breakaway) friction, >= coulomb
    stribeck_vel: list[float]
    viscous_Nms: list[float]
    gear_efficiency: list[float]
    servo_bandwidth: list[float]  # rad/s
    servo_damping_ratio: list[float]
    gravity_ff_scale: float
    command_hz: int  # rate at which q_cmd updates (servo itself runs at 1 kHz)
    delay_s: float


def sample_params(cfg: RobotConfig, n_bodies: int, seed: int) -> EpisodeParams:
    rng = np.random.default_rng(seed)
    n = len(cfg.joints)
    tau_max = np.asarray(cfg.tau_max)
    qd_max = np.asarray(cfg.qd_max)

    r = rng.random() if RANDOMIZE["mount"] else 0.0
    if r < 0.7:
        g = np.array([0.0, 0.0, -1.0])  # floor mount
    elif r < 0.85:  # wall mount (like Paddy's right arm)
        g = np.zeros(3)
        g[rng.integers(2)] = rng.choice([-1.0, 1.0])
    else:
        g = rng.normal(size=3)
        g /= np.linalg.norm(g)

    coulomb = tau_max * rng.uniform(0.01, 0.04, n)
    payload = float(rng.uniform(0.0, 2.0)) if RANDOMIZE["payload"] and rng.random() < 0.7 else 0.0
    inertia_on = RANDOMIZE["link_inertia"]
    return EpisodeParams(
        seed=seed,
        mass_scale=(rng.uniform(0.85, 1.15, n_bodies) if inertia_on else np.ones(n_bodies)).tolist(),
        inertia_scale=(rng.uniform(0.85, 1.15, n_bodies) if inertia_on else np.ones(n_bodies)).tolist(),
        com_offset_m=(rng.uniform(-0.01, 0.01, (n_bodies, 3)) if inertia_on else np.zeros((n_bodies, 3))).tolist(),
        payload_kg=payload,
        # off-axis +-2 cm, 2-10 cm out along the tool axis
        payload_com_m=[float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.02, 0.10))],
        gravity_dir_base=g.tolist(),
        armature=(0.1 * rng.uniform(0.5, 2.0, n)).tolist() if RANDOMIZE["armature"] else None,
        coulomb_Nm=coulomb.tolist(),
        stribeck_Nm=(coulomb * rng.uniform(1.0, 1.6, n)).tolist(),
        stribeck_vel=rng.uniform(0.005, 0.05, n).tolist(),
        viscous_Nms=(tau_max / qd_max * rng.uniform(0.01, 0.08, n)).tolist(),
        gear_efficiency=(rng.uniform(0.7, 0.95, n) if RANDOMIZE["gear_efficiency"] else np.ones(n)).tolist(),
        servo_bandwidth=rng.uniform(20.0, 60.0, n).tolist(),  # on minimum inertia, 1 kHz servo
        servo_damping_ratio=rng.uniform(0.6, 1.2, n).tolist(),
        gravity_ff_scale=float(rng.uniform(1.0, 1.0)),  # fixed full ff; retain the RNG draw for reproducibility
        command_hz=int(rng.choice(COMMAND_HZ_CHOICES)),
        delay_s=float(rng.uniform(0.0, 0.15)),
    )


def build_model(cfg: RobotConfig, gravity_dir: np.ndarray, p: EpisodeParams | None) -> mujoco.MjModel:
    """Compile the arm with torque motors. p=None gives the nominal (datasheet) model."""
    spec = mujoco.MjSpec.from_file(str(ROOT / cfg.xml))
    for act in list(spec.actuators):
        spec.delete(act)
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Tight solver: M qacc = qfrc_smooth + J'f only holds exactly at convergence.
    spec.option.iterations = 200
    spec.option.tolerance = 1e-12
    spec.option.ls_iterations = 50
    spec.option.gravity = (9.81 * np.asarray(gravity_dir)).tolist()

    tool = next(b for b in spec.bodies if b.name == cfg.tool_body)
    flange = tool.add_site()
    flange.name = "flange"
    flange.pos = list(cfg.flange_pos)
    flange.quat = list(cfg.flange_quat)
    floor = spec.worldbody.add_geom()  # visual only: no collision, no mass
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [2, 2, 0.05]
    floor.rgba = [0.3, 0.35, 0.4, 0.5]
    floor.contype, floor.conaffinity = 0, 0

    joints = {j.name: j for j in spec.joints}
    for i, name in enumerate(cfg.joints):
        j = joints[name]
        # MuJoCo >= 4: damping is [linear, higher-order terms...]; keep it purely linear.
        j.damping = [0.0 if p is None else p.viscous_Nms[i], 0.0, 0.0]
        j.frictionloss = 0.0 if p is None else p.coulomb_Nm[i]
        if p is not None and p.armature is not None:
            j.armature = p.armature[i]
        act = spec.add_actuator()
        act.name = f"{name}_motor"
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-cfg.tau_max[i], cfg.tau_max[i]]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE

    if p is not None:
        massive = [b for b in spec.bodies if b.name != "world" and b.mass > 0]
        for k, body in enumerate(massive):
            body.mass *= p.mass_scale[k]
            body.inertia = (np.asarray(body.inertia) * p.inertia_scale[k] * p.mass_scale[k]).tolist()
            body.ipos = (np.asarray(body.ipos) + p.com_offset_m[k]).tolist()
        if p.payload_kg > 0:
            R_fl = np.zeros(9)
            mujoco.mju_quat2Mat(R_fl, np.asarray(cfg.flange_quat, dtype=float) / np.linalg.norm(cfg.flange_quat))
            payload = tool.add_body()
            payload.name = "payload"
            payload.pos = (np.asarray(cfg.flange_pos) + R_fl.reshape(3, 3) @ p.payload_com_m).tolist()
            payload.mass = p.payload_kg
            payload.ipos = [0.0, 0.0, 0.0]  # must be explicit: MjSpec otherwise copies pos into ipos
            payload.iquat = [1.0, 0.0, 0.0, 0.0]
            payload.inertia = [0.4 * p.payload_kg * 0.04**2] * 3  # 4 cm solid sphere
            payload.explicitinertial = True  # the visual geom below adds no mass
            vis = payload.add_geom()
            vis.type = mujoco.mjtGeom.mjGEOM_SPHERE
            vis.size = [0.02 + 0.015 * p.payload_kg, 0, 0]
            vis.rgba = [1.0, 0.8, 0.1, 0.9]
            vis.contype, vis.conaffinity, vis.group = 0, 0, 1
    return spec.compile()


def n_massive_bodies(cfg: RobotConfig) -> int:
    spec = mujoco.MjSpec.from_file(str(ROOT / cfg.xml))
    return sum(1 for b in spec.bodies if b.name != "world" and b.mass > 0)


# --------------------------------------------------------------------------- trajectories
def min_jerk(q0: np.ndarray, q1: np.ndarray, T: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    s = np.clip(t / T, 0.0, 1.0)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    return q0 + (q1 - q0) * pos, (q1 - q0) * vel


class CollisionChecker:
    """Kinematic self-collision check with a safety margin (on a private model copy)."""

    def __init__(self, model: mujoco.MjModel, qadr: np.ndarray, home: np.ndarray, margin: float = 0.02) -> None:
        self.m = copy.copy(model)
        self.m.geom_margin[:] = margin
        self.d = mujoco.MjData(self.m)
        self.qadr = qadr
        # Body pairs already within the margin at home are structural neighbours
        # (e.g. UR wrist_1/wrist_3); ignoring them avoids biasing the pose distribution.
        self.ignore: set[tuple[int, int]] = set()
        self.ignore = self._pairs(home)

    def _pairs(self, q: np.ndarray) -> set[tuple[int, int]]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        pairs = set()
        for i in range(self.d.ncon):
            b = sorted((int(self.m.geom_bodyid[self.d.contact[i].geom1]), int(self.m.geom_bodyid[self.d.contact[i].geom2])))
            pairs.add((b[0], b[1]))
        return pairs - self.ignore

    def free(self, q: np.ndarray) -> bool:
        return not self._pairs(q)

    def path_free(self, qs: np.ndarray) -> bool:
        return all(self.free(q) for q in qs)


class Trajectory:
    """Context multisine segment, then min-jerk waypoints with holds (self-collision free)."""

    def __init__(self, cfg: RobotConfig, model: mujoco.MjModel, jnt_ids: np.ndarray, checker: CollisionChecker,
                 context_s: float, duration_s: float, rng: np.random.Generator) -> None:
        n = len(cfg.joints)
        qd_max = np.asarray(cfg.qd_max)
        lo = np.maximum(model.jnt_range[jnt_ids, 0] + LIMIT_MARGIN, np.asarray(cfg.home) - cfg.sample_span)
        hi = np.minimum(model.jnt_range[jnt_ids, 1] - LIMIT_MARGIN, np.asarray(cfg.home) + cfg.sample_span)
        self.lo, self.hi = lo, hi
        self.context_s = context_s
        self._seg = 0
        self.rejected = 0

        # Context: q_c + w(t) * sum_k A_k sin(w_k t + phi_k), w(t) fades in/out over 0.5 s.
        for _ in range(200):
            self.q_c = rng.uniform(lo + 0.6, hi - 0.6)
            self.ctx_w = rng.uniform(2 * np.pi * 0.3, 2 * np.pi * 1.5, (3, n))
            self.ctx_phi = rng.uniform(0, 2 * np.pi, (3, n))
            amp = rng.uniform(0.3, 1.0, (3, n))
            speed = (amp * self.ctx_w).sum(0)
            scale = np.minimum(rng.uniform(0.3, 0.7, n) * qd_max / speed, 0.5 / amp.sum(0))
            self.ctx_amp = amp * scale
            self.segments = []
            if checker.path_free(np.array([self(t)[0] for t in np.linspace(0, context_s, 80, endpoint=False)])):
                break
            self.rejected += 1
        else:
            raise RuntimeError("could not find a collision-free context motion")

        # Main: list of (t_start, T, q_from, q_to); min-jerk moves along a straight joint-space line.
        t, q = context_s, self.q_c.copy()
        sing = [(cfg.joints.index(j), vals) for j, vals in cfg.singular.items()]
        while t < duration_s:
            if rng.random() < 0.25:
                T, q_next = rng.uniform(0.5, 2.5), q.copy()
            else:
                for _ in range(200):
                    q_next = rng.uniform(lo, hi)
                    if sing and rng.random() < 0.15:
                        idx, vals = sing[rng.integers(len(sing))]
                        q_next[idx] = np.clip(rng.choice(vals) + rng.normal(0, 0.02), lo[idx], hi[idx])
                    steps = int(np.ceil(np.abs(q_next - q).max() / 0.05)) + 1
                    if checker.path_free(np.linspace(q, q_next, steps)):
                        break
                    self.rejected += 1
                else:
                    q_next = q.copy()  # stay put rather than collide
                vfrac = rng.uniform(0.2, 0.9)
                T = max(rng.uniform(0.8, 3.0), float(np.max(1.875 * np.abs(q_next - q) / (vfrac * qd_max))))
            self.segments.append((t, T, q, q_next))
            t, q = t + T, q_next

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if t < self.context_s:
            fade_t = 0.5
            w = min(1.0, t / fade_t, (self.context_s - t) / fade_t)
            w = max(w, 0.0)
            dw = (1 / fade_t if t < fade_t else -1 / fade_t if t > self.context_s - fade_t else 0.0)
            w_s, dw_s = 3 * w**2 - 2 * w**3, (6 * w - 6 * w**2) * dw  # smoothstep
            arg = self.ctx_w * t + self.ctx_phi
            s = (self.ctx_amp * np.sin(arg)).sum(0)
            ds = (self.ctx_amp * self.ctx_w * np.cos(arg)).sum(0)
            return self.q_c + w_s * s, w_s * ds + dw_s * s
        while self._seg + 1 < len(self.segments) and t >= self.segments[self._seg + 1][0]:
            self._seg += 1
        t0, T, q0, q1 = self.segments[self._seg]
        return min_jerk(q0, q1, T, t - t0)


@dataclass
class ForceEvent:
    t0: float
    t1: float
    body: int
    on_tool: bool
    kind: str  # step | ramp | sine
    force: np.ndarray
    torque: np.ndarray
    freq: float
    point_flange: np.ndarray | None  # tool: point in flange frame; link: None = link CoM

    def value(self, t: float) -> np.ndarray:
        if not (self.t0 <= t < self.t1):
            return np.zeros(6)
        u = (t - self.t0) / (self.t1 - self.t0)
        k = {"step": 1.0, "ramp": 1.0 - abs(2 * u - 1), "sine": np.sin(2 * np.pi * self.freq * (t - self.t0))}[self.kind]
        return k * np.concatenate([self.force, self.torque])


def sample_force_events(t_start: float, t_end: float, tool_body: int, link_bodies: list[int],
                        rng: np.random.Generator) -> list[ForceEvent]:
    events, t = [], t_start + rng.uniform(0.3, 2.0)
    while t < t_end:
        dur = rng.uniform(0.5, 3.0)
        on_tool = rng.random() < 0.85 or not link_bodies
        direction = rng.normal(size=3)
        torque = rng.normal(size=3)
        events.append(ForceEvent(
            t0=t, t1=min(t + dur, t_end),
            body=tool_body if on_tool else int(rng.choice(link_bodies)),
            on_tool=on_tool,
            kind=str(rng.choice(["step", "ramp", "sine"])),
            force=direction / np.linalg.norm(direction) * rng.uniform(0.0, 30.0),
            torque=(torque / np.linalg.norm(torque) * rng.uniform(0.0, 3.0)) if rng.random() < 0.3 else np.zeros(3),
            freq=float(rng.uniform(0.2, 2.0)),
            # where a hand / object would touch the tool: +-2 cm off-axis, 0-15 cm out
            point_flange=np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(0.0, 0.15)])
            if on_tool else None,
        ))
        t += dur + rng.uniform(0.5, 3.0)
    return events


# --------------------------------------------------------------------------- episode
FIELDS = {
    "time_s": "sim time of the frame",
    "phase": "0 = contact-free context motion, 1 = main motion",
    "q": "joint position, rad",
    "qd": "joint velocity, rad/s",
    "qdd": "joint acceleration (true, from the solver), rad/s^2",
    "q_cmd": "latest command issued by the planner (what a logger records as 'action')",
    "q_cmd_servo": "delayed, zero-order-held command the 1 kHz servo is actually tracking",
    "tau_rigid_nominal": "M q'' + C q' + g from the NOMINAL model (datasheet masses, no payload, no armature) -> network input",
    "tau_rigid_true": "same with the randomized true model (incl. payload), no armature",
    "tau_armature": "rotor inertia term armature * q''",
    "tau_motor": "actuator torque at the joint (qfrc_actuator), not net of friction",
    "tau_friction": "tau_coulomb + tau_viscous (acts on joint, opposes motion)",
    "tau_coulomb": "frictionloss constraint force (Coulomb + Stribeck + load-dependent gear loss)",
    "tau_viscous": "qfrc_damper",
    "tau_ext_tool": "external torque from forces on the tool subtree (applied + env contact)",
    "tau_ext_link": "external torque from forces on links above the tool",
    "tau_limit": "joint limit constraint force",
    "tau_self": "self-collision contact force (internal)",
    "tau_equality": "equality constraint force (internal)",
    "tau_other": "remaining passive forces (springs/gravcomp/fluid; expected 0)",
    "closure_err": "lhs - rhs of the balance equation; should be ~1e-10",
    "wrench_tool_flange": "external wrench on tool, flange-site frame, moment about flange origin [Fx Fy Fz Mx My Mz]",
    "joint_axis_base": "joint axis unit vector in base frame (n x 3)",
    "joint_pos_base": "joint anchor position in base frame, m (n x 3)",
    "sigma_min": "smallest singular value of the 6xn flange Jacobian",
    "ext_tool_active": "external force on tool this frame",
    "ext_link_active": "external force on a link this frame",
    "limit_active": "joint limit force nonzero (mask out of losses)",
    "self_collision": "self contact nonzero (mask out of losses)",
    "torque_saturated": "any motor torque at its limit",
    "tau_max": "per-joint rated torque (per episode, for normalization)",
    "qd_max": "per-joint rated speed (per episode, for normalization)",
    "gravity_dir_base": "unit gravity direction in base frame (per episode)",
}


def efc_to_dof(m: mujoco.MjModel, d: mujoco.MjData, mask: np.ndarray) -> np.ndarray:
    f = np.zeros(d.nefc)
    f[mask] = d.efc_force[: d.nefc][mask]
    out = np.zeros(m.nv)
    if d.nefc:
        mujoco.mj_mulJacTVec(m, d, out, f)
    return out


def rne(m: mujoco.MjModel, d: mujoco.MjData, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray | None) -> np.ndarray:
    d.qpos[:] = q
    d.qvel[:] = qd
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_comVel(m, d)
    out = np.zeros(m.nv)
    if qdd is not None:
        d.qacc[:] = qdd
    mujoco.mj_rne(m, d, int(qdd is not None), out)
    return out


def subtree_of(m: mujoco.MjModel, root: int) -> set[int]:
    bodies = {root}
    for b in range(root + 1, m.nbody):
        if int(m.body_parentid[b]) in bodies:
            bodies.add(b)
    return bodies


def draw_overlay(viewer: Any, m: mujoco.MjModel, d: mujoco.MjData, cfg: RobotConfig, p: EpisodeParams,
                 t: float, context_s: float, applied: list, payload_id: int) -> None:
    """Arrows for external forces (red = tool, orange = other link) + status text."""
    scn = viewer.user_scn
    scn.ngeom = 0

    def add(kind: int, pos: np.ndarray, rgba: list[float], size: float = 0.015,
            frm: np.ndarray | None = None, width: float = 0.0) -> None:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.array([size, size, size]), np.asarray(pos, float),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        if frm is not None:
            mujoco.mjv_connector(g, kind, width, np.asarray(frm, float), np.asarray(pos, float))
        scn.ngeom += 1

    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")
    add(mujoco.mjtGeom.mjGEOM_SPHERE, d.site_xpos[site], [0.1, 0.4, 1.0, 1.0], 0.012)  # flange (blue)
    lines = []
    for e, f, tq, pt in applied:
        color = [1.0, 0.1, 0.1, 1.0] if e.on_tool else [1.0, 0.55, 0.0, 1.0]
        fn, tn = float(np.linalg.norm(f)), float(np.linalg.norm(tq))
        add(mujoco.mjtGeom.mjGEOM_SPHERE, pt, color, 0.018)
        if fn > 0.05:  # arrow ends at the application point, points along F, 1.5 cm per N
            add(mujoco.mjtGeom.mjGEOM_ARROW, pt, color, frm=pt - 0.015 * f, width=0.015)
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, e.body)
        lines.append(f"{'TOOL' if e.on_tool else 'LINK'} {name} ({e.kind}): |F| = {fn:5.1f} N"
                     + (f",  |M| = {tn:4.2f} N m" if tn > 0.01 else ""))
    phase = "CONTEXT (free motion, no force)" if t < context_s else "MAIN"
    left = "time\nphase\ncommand\npayload (yellow)\nexternal force"
    right = (f"{max(t, 0):6.2f} s\n{phase}\n{p.command_hz} Hz, delay {1000 * p.delay_s:.0f} ms\n"
             f"{p.payload_kg:.2f} kg" + ("" if payload_id >= 0 else " (none)") + "\n"
             + ("\n".join(lines) if lines else "none"))
    viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right)])


def run_episode(robot: str, seed: int, duration_s: float, context_s: float, sample_hz: int,
                settle_s: float, render_speed: float | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cfg = ROBOTS[robot]
    rng = np.random.default_rng(seed + 1_000_003)
    p = sample_params(cfg, n_massive_bodies(cfg), seed)
    g_dir = np.asarray(p.gravity_dir_base)
    m = build_model(cfg, g_dir, p)
    m_nom = build_model(cfg, g_dir, None)
    d, d_true, d_nom = mujoco.MjData(m), mujoco.MjData(m), mujoco.MjData(m_nom)

    n = len(cfg.joints)
    jnt = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in cfg.joints])
    qadr, dof = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg.base_body)
    tool = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg.tool_body)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "flange")
    robot_bodies = subtree_of(m, base)
    tool_bodies = subtree_of(m, tool)
    link_bodies = sorted({int(m.jnt_bodyid[j]) for j in jnt} - tool_bodies)[1:]  # skip the first (barely moves)

    tau_max, qd_max = np.asarray(cfg.tau_max), np.asarray(cfg.qd_max)
    coulomb, stribeck = np.asarray(p.coulomb_Nm), np.asarray(p.stribeck_Nm)
    v_s, eta = np.asarray(p.stribeck_vel), np.asarray(p.gear_efficiency)

    traj = Trajectory(cfg, m, jnt, CollisionChecker(m, qadr, np.asarray(cfg.home)), context_s, duration_s, rng)
    events = sample_force_events(context_s, duration_s, tool, link_bodies, rng)

    # Fixed servo gains tuned on the MINIMUM nominal joint inertia over the workspace
    # (pose-dependent inertia would otherwise push a discrete PD unstable when the arm folds).
    q0, _ = traj(0.0)
    inertia = np.full(n, np.inf)
    for q_probe in rng.uniform(traj.lo, traj.hi, (64, n)):
        d_nom.qpos[:] = q_probe
        mujoco.mj_forward(m_nom, d_nom)
        for i, k in enumerate(dof):  # diagonal of M via mj_mulM (portable across MuJoCo versions)
            e, col = np.zeros(m_nom.nv), np.zeros(m_nom.nv)
            e[k] = 1.0
            mujoco.mj_mulM(m_nom, d_nom, col, e)
            inertia[i] = min(inertia[i], col[k])
    if RANDOMIZE["armature"]:
        inertia -= 0.05  # randomized rotor inertia can be up to 0.05 below the MJCF value
    wn, zeta = np.asarray(p.servo_bandwidth), np.asarray(p.servo_damping_ratio)
    kp, kd = inertia * wn**2, 2 * zeta * wn * inertia
    cmd_stride = 1000 // p.command_hz
    sample_stride = 1000 // sample_hz
    delay_steps = int(round(p.delay_s / DT))

    cmd_hist: deque[tuple[int, np.ndarray, np.ndarray]] = deque()
    q_cmd, qd_cmd = q0.copy(), np.zeros(n)
    q_servo, qd_servo = q0.copy(), np.zeros(n)
    cmd_hist.append((-10**9, q_cmd, qd_cmd))

    d.qpos[qadr] = q0
    mujoco.mj_forward(m, d)

    settle_steps = int(round(settle_s / DT))
    total_steps = settle_steps + int(round(duration_s / DT))
    rec: dict[str, list] = {k: [] for k in FIELDS if k not in ("tau_max", "qd_max", "gravity_dir_base")}
    max_closure = 0.0

    viewer, stopped_by_user = None, False
    payload_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")
    if render_speed:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
        viewer.cam.lookat[:] = [0.0, 0.0, 0.6]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.2, 135.0, -20.0
        wall0 = time.time()

    for step in range(total_steps):
        t = (step - settle_steps) * DT  # recording time; negative while settling
        mujoco.mj_step1(m, d)
        q_snap, qd_snap = d.qpos.copy(), d.qvel.copy()
        q, qd = q_snap[qadr], qd_snap[dof]

        # Commands arrive at command_hz (zero-order hold) and reach the servo after delay_s.
        if step % cmd_stride == 0:
            if t >= 0:
                q_cmd, qd_cmd = traj(t)
            cmd_hist.append((step, q_cmd.copy(), qd_cmd.copy()))
        while len(cmd_hist) > 1 and cmd_hist[1][0] <= step - delay_steps:
            cmd_hist.popleft()
        _, q_servo, qd_servo = cmd_hist[0]
        # Joint servo: PD + imperfect model-based gravity feedforward, every 1 kHz step
        # (drives run their own fast loop; only the command stream is slow).
        g_ff = rne(m_nom, d_nom, q_snap, np.zeros(m_nom.nv), None)[dof]
        tau_cmd = kp * (q_servo - q) + kd * (qd_servo - qd) + p.gravity_ff_scale * g_ff
        d.ctrl[:] = np.clip(tau_cmd, -tau_max, tau_max)

        # Friction law, implemented through frictionloss (implicit -> stable, gives stiction).
        m.dof_frictionloss[dof] = (coulomb + (stribeck - coulomb) * np.exp(-((qd / v_s) ** 2))
                                   + (1.0 - eta) * np.abs(d.ctrl))

        # External forces (main phase only).
        # xfrc_applied acts at the body CoM, so shift the moment to the event's point.
        d.xfrc_applied[:] = 0.0
        active = [e for e in events if e.t0 <= t < e.t1]
        applied = []  # (event, force, torque, point_world)
        for e in active:
            w = e.value(t)
            pt = (d.site_xpos[site] + d.site_xmat[site].reshape(3, 3) @ e.point_flange
                  if e.point_flange is not None else d.xipos[e.body].copy())
            d.xfrc_applied[e.body, :3] += w[:3]
            d.xfrc_applied[e.body, 3:] += w[3:] + np.cross(pt - d.xipos[e.body], w[:3])
            applied.append((e, w[:3], w[3:], pt))

        mujoco.mj_step2(m, d)

        if viewer is not None:
            if not viewer.is_running():
                stopped_by_user = True
                break
            if step % 16 == 0:  # ~60 fps in sim time
                draw_overlay(viewer, m, d, cfg, p, t, context_s, applied, payload_id)
                viewer.sync()
                lag = (step + 1) * DT / render_speed - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)

        if t < 0 or (step - settle_steps + 1) % sample_stride != 0:
            continue

        # ---------------- labels (all quantities refer to the snapshot state)
        qacc = d.qacc.copy()
        nefc = d.nefc
        etype = np.asarray(d.efc_type[:nefc])
        eid = np.asarray(d.efc_id[:nefc])
        is_contact = np.isin(etype, CONTACT_TYPES)
        self_ids, env_tool_ids, env_link_ids = [], [], []
        wrench_site = np.zeros(6)
        site_pos, site_R = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.efc_address < 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = b1 in robot_bodies, b2 in robot_bodies
            if r1 and r2:
                self_ids.append(ci)
                continue
            rb = b1 if r1 else b2
            if rb in tool_bodies:
                env_tool_ids.append(ci)
                fc = np.zeros(6)
                mujoco.mj_contactForce(m, d, ci, fc)
                f_world = c.frame.reshape(3, 3).T @ fc[:3]
                f_on_robot = f_world if rb == b2 else -f_world
                wrench_site[:3] += f_on_robot
                wrench_site[3:] += np.cross(c.pos - site_pos, f_on_robot)
            else:
                env_link_ids.append(ci)

        tau_coulomb = efc_to_dof(m, d, etype == int(CNSTR.mjCNSTR_FRICTION_DOF))
        tau_limit = efc_to_dof(m, d, etype == int(CNSTR.mjCNSTR_LIMIT_JOINT))
        tau_equality = efc_to_dof(m, d, etype == int(CNSTR.mjCNSTR_EQUALITY))
        tau_self = efc_to_dof(m, d, is_contact & np.isin(eid, self_ids))
        tau_ext_tool = efc_to_dof(m, d, is_contact & np.isin(eid, env_tool_ids))
        tau_ext_link = efc_to_dof(m, d, is_contact & np.isin(eid, env_link_ids))
        ext_tool_on, ext_link_on = bool(env_tool_ids), bool(env_link_ids)
        for e, f_w, t_w, pt in applied:
            ft = np.zeros(m.nv)
            mujoco.mj_applyFT(m, d, f_w, t_w, pt, e.body, ft)
            if e.on_tool:
                tau_ext_tool += ft
                ext_tool_on = True
                wrench_site[:3] += f_w
                wrench_site[3:] += t_w + np.cross(pt - site_pos, f_w)
            else:
                tau_ext_link += ft
                ext_link_on = True
        tau_viscous = d.qfrc_damper.copy()
        tau_other = d.qfrc_passive - d.qfrc_damper + d.qfrc_applied
        tau_motor = d.qfrc_actuator.copy()
        tau_armature = m.dof_armature * qacc

        tau_rigid_true = rne(m, d_true, q_snap, qd_snap, qacc)
        tau_rigid_nom = rne(m_nom, d_nom, q_snap, qd_snap, qacc)
        rhs = (tau_motor + tau_coulomb + tau_viscous + tau_ext_tool + tau_ext_link + tau_limit
               + tau_self + tau_equality + tau_other)
        closure = (tau_rigid_true + tau_armature - rhs)[dof]
        max_closure = max(max_closure, float(np.abs(closure).max()))

        jac = np.zeros((6, m.nv))
        mujoco.mj_jacSite(m, d, jac[:3], jac[3:], site)
        R_b, p_b = d.xmat[base].reshape(3, 3), d.xpos[base]

        rec["time_s"].append(t + DT)
        rec["phase"].append(int(t >= context_s))
        rec["q"].append(q)
        rec["qd"].append(qd)
        rec["qdd"].append(qacc[dof])
        rec["q_cmd"].append(q_cmd)
        rec["q_cmd_servo"].append(q_servo)
        rec["tau_rigid_nominal"].append(tau_rigid_nom[dof])
        rec["tau_rigid_true"].append(tau_rigid_true[dof])
        rec["tau_armature"].append(tau_armature[dof])
        rec["tau_motor"].append(tau_motor[dof])
        rec["tau_friction"].append((tau_coulomb + tau_viscous)[dof])
        rec["tau_coulomb"].append(tau_coulomb[dof])
        rec["tau_viscous"].append(tau_viscous[dof])
        rec["tau_ext_tool"].append(tau_ext_tool[dof])
        rec["tau_ext_link"].append(tau_ext_link[dof])
        rec["tau_limit"].append(tau_limit[dof])
        rec["tau_self"].append(tau_self[dof])
        rec["tau_equality"].append(tau_equality[dof])
        rec["tau_other"].append(tau_other[dof])
        rec["closure_err"].append(closure)
        rec["wrench_tool_flange"].append(np.concatenate([site_R.T @ wrench_site[:3], site_R.T @ wrench_site[3:]]))
        rec["joint_axis_base"].append(d.xaxis[jnt] @ R_b)
        rec["joint_pos_base"].append((d.xanchor[jnt] - p_b) @ R_b)
        rec["sigma_min"].append(float(np.linalg.svd(jac[:, dof], compute_uv=False).min()))
        rec["ext_tool_active"].append(ext_tool_on)
        rec["ext_link_active"].append(ext_link_on)
        rec["limit_active"].append(bool(np.abs(tau_limit).max() > 1e-9))
        rec["self_collision"].append(bool(np.abs(tau_self).max() > 1e-9))
        rec["torque_saturated"].append(bool(np.any(np.abs(d.ctrl) >= tau_max - 1e-9)))

    if viewer is not None:
        viewer.close()
    if not rec["time_s"]:
        return {}, {"robot": robot, "stopped_by_user": stopped_by_user, "stats": {}}

    arrays: dict[str, np.ndarray] = {}
    for k, v in rec.items():
        a = np.asarray(v)
        arrays[k] = a if a.dtype == bool or k == "phase" else a.astype(np.float32)
    arrays["tau_max"] = tau_max.astype(np.float32)
    arrays["qd_max"] = qd_max.astype(np.float32)
    arrays["gravity_dir_base"] = g_dir.astype(np.float32)

    meta = {
        "robot": robot,
        "params": asdict(p),
        "servo_kp": kp.tolist(),
        "servo_kd": kd.tolist(),
        "stopped_by_user": stopped_by_user,
        "force_events": [
            {"t0": e.t0, "t1": e.t1, "body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, e.body),
             "kind": e.kind, "force_N": e.force.tolist(), "torque_Nm": e.torque.tolist(), "freq_hz": e.freq,
             "point_flange_m": None if e.point_flange is None else e.point_flange.tolist()}
            for e in events
        ],
        "stats": {
            "frames": len(rec["time_s"]),
            "max_abs_closure_err_Nm": max_closure,
            "frac_ext_tool": float(np.mean(rec["ext_tool_active"])),
            "frac_ext_link": float(np.mean(rec["ext_link_active"])),
            "frac_limit": float(np.mean(rec["limit_active"])),
            "frac_self_collision": float(np.mean(rec["self_collision"])),
            "frac_saturated": float(np.mean(rec["torque_saturated"])),
            "max_tracking_err_rad": float(np.abs(arrays["q_cmd_servo"] - arrays["q"]).max()),
            "max_abs_qd_ratio": float(np.abs(arrays["qd"] / qd_max).max()),
            "sigma_min_p5": float(np.percentile(arrays["sigma_min"], 5)),
            "rejected_colliding_waypoints": traj.rejected,
        },
    }
    return arrays, meta


# --------------------------------------------------------------------------- driver
def _job(args: tuple) -> dict[str, Any]:
    robot, ep, seed, out_dir, duration, context, sample_hz, settle, render_speed = args
    t0 = time.time()
    arrays, meta = run_episode(robot, seed, duration, context, sample_hz, settle, render_speed)
    if not arrays:  # viewer closed before the first recorded frame
        return {"robot": robot, "episode": ep, "stopped_by_user": True}
    stem = out_dir / robot / f"episode_{ep:05d}"
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    meta["wall_time_s"] = time.time() - t0
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"robot": robot, "episode": ep, **meta["stats"], "wall_time_s": meta["wall_time_s"],
            "stopped_by_user": meta["stopped_by_user"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robots", nargs="+", default=["ur10e"], choices=sorted(ROBOTS))
    ap.add_argument("--episodes", type=int, default=4, help="episodes per robot")
    ap.add_argument("--duration", type=float, default=30.0, help="recorded seconds per episode")
    ap.add_argument("--context", type=float, default=3.0, help="contact-free context seconds at episode start")
    ap.add_argument("--sample-hz", type=int, default=200, choices=(100, 200, 250, 500, 1000))
    ap.add_argument("--settle", type=float, default=0.5, help="unrecorded settling time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "sim_data/torque_dataset")
    ap.add_argument("--render", action="store_true",
                    help="show a MuJoCo window while collecting (forces --workers 1); close it to stop")
    ap.add_argument("--render-speed", type=float, default=1.0, help="playback speed for --render (1 = real time)")
    args = ap.parse_args()
    if not 1.0 <= args.context < args.duration:
        ap.error("need 1 <= context < duration")
    if args.render and args.workers != 1:
        print("--render: using a single worker")
        args.workers = 1
    render_speed = args.render_speed if args.render else None

    out = args.output_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    for r in args.robots:
        (out / r).mkdir(parents=True, exist_ok=True)
    manifest = {
        "created": datetime.now().astimezone().isoformat(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "sim_dt_s": DT,
        "robots": {r: {k: v for k, v in asdict(ROBOTS[r]).items()} for r in args.robots},
        "sign_convention": "all tau_* are generalized forces acting on the joint (MuJoCo convention)",
        "balance": "tau_rigid_true + tau_armature = tau_motor + tau_friction + tau_ext_tool + tau_ext_link "
                   "+ tau_limit + tau_self + tau_equality + tau_other",
        "randomize": RANDOMIZE,
        "fields": FIELDS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")

    jobs = [(r, ep, args.seed + 7919 * ri + ep, out, args.duration, args.context, args.sample_hz, args.settle,
             render_speed)
            for ri, r in enumerate(args.robots) for ep in range(args.episodes)]
    print(f"{len(jobs)} episodes -> {out}")
    results = []
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for res in pool.imap_unordered(_job, jobs):
                results.append(res)
                _report(res, len(results), len(jobs))
    else:
        for j in jobs:
            res = _job(j)
            if "frames" in res:
                results.append(res)
                _report(res, len(results), len(jobs))
            if res.get("stopped_by_user"):
                print("viewer closed -> stopping (a partially recorded episode is kept)")
                break
    if not results:
        print("no episodes recorded")
        return
    worst = max(r["max_abs_closure_err_Nm"] for r in results)
    (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"done. worst closure error {worst:.2e} N m  ({'PASS' if worst < 1e-3 else 'CHECK LABELS'})")


def _report(res: dict[str, Any], i: int, n: int) -> None:
    print(f"[{i}/{n}] {res['robot']} ep{res['episode']:05d}  frames={res['frames']}  "
          f"closure={res['max_abs_closure_err_Nm']:.1e}  ext_tool={res['frac_ext_tool']:.2f}  "
          f"limit={res['frac_limit']:.3f}  self={res['frac_self_collision']:.3f}  "
          f"sat={res['frac_saturated']:.3f}  track={res['max_tracking_err_rad']:.3f}rad  "
          f"{res['wall_time_s']:.1f}s")


if __name__ == "__main__":
    import sys

    # New multi-robot collector (task_scene_collection_plan.md). Until joint_random/static are
    # ported (plan step 5), calls without --mode / --replay still run the legacy code above.
    if any(a.startswith(("--mode", "--replay", "--stage")) for a in sys.argv[1:]):
        sys.path.insert(0, str(ROOT / "src"))
        from torque_collect.cli import main as task_main

        sys.exit(task_main())
    main()

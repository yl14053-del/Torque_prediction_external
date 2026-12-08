"""Joint servo bank for N robots, evaluated every 1 ms (plan sections 5.3, 10.2).

PID + imperfect gravity feed-forward, commands zero-order held at each robot's
command rate and delayed by its latency, plus the friction law (Coulomb + Stribeck
through dof_frictionloss, viscous through joint damping set at build time).
All per-robot quantities are N x 6 arrays.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import config as C
from .params import RobotParams
from .scene import NominalModel


class NominalDynamics:
    """Rigid-body dynamics of the nominal single arm (gripper as a rigid body at its current opening)."""

    def __init__(self, nom: NominalModel) -> None:
        self.nom = nom
        self.d = mujoco.MjData(nom.m)
        self.out = np.zeros(nom.m.nv)

    def rne(self, q: np.ndarray, hand_q: np.ndarray, qd: np.ndarray | None = None,
            qdd: np.ndarray | None = None) -> np.ndarray:
        m, d, nom = self.nom.m, self.d, self.nom
        d.qpos[nom.qadr] = q
        d.qpos[nom.hand_qadr] = hand_q
        d.qvel[:] = 0.0
        if qd is not None:
            d.qvel[nom.dof] = qd
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        d.qacc[:] = 0.0
        if qdd is not None:
            d.qacc[nom.dof] = qdd
        mujoco.mj_rne(m, d, int(qdd is not None), self.out)
        return self.out[nom.dof].copy()


_INERTIA_CACHE: np.ndarray | None = None


def min_workspace_inertia(nom: NominalModel) -> np.ndarray:
    """Minimum diagonal of M (incl. armature) per arm joint over random poses (fixed seed)."""
    global _INERTIA_CACHE
    if _INERTIA_CACHE is not None:
        return _INERTIA_CACHE.copy()
    g = C.GAIN_DESIGN
    m, d = nom.m, mujoco.MjData(nom.m)
    rng = np.random.default_rng(g["seed"])
    jr = m.jnt_range[[int(np.where(m.jnt_qposadr == a)[0][0]) for a in nom.qadr]]
    home = np.asarray(C.ROBOT["home"])
    lo = np.maximum(jr[:, 0] + g["limit_margin"], home - g["span"])
    hi = np.minimum(jr[:, 1] - g["limit_margin"], home + g["span"])
    inertia = np.full(len(nom.dof), np.inf)
    e, col = np.zeros(m.nv), np.zeros(m.nv)
    for q in rng.uniform(lo, hi, (g["n_poses"], len(nom.dof))):
        d.qpos[:] = 0.0
        d.qpos[nom.qadr] = q
        mujoco.mj_forward(m, d)
        for i, k in enumerate(nom.dof):  # diagonal of M via mj_mulM (portable across versions)
            e[:] = 0.0
            e[k] = 1.0
            mujoco.mj_mulM(m, d, col, e)
            inertia[i] = min(inertia[i], col[k])
    _INERTIA_CACHE = inertia
    return inertia.copy()


class ServoBank:
    def __init__(self, robots: list[RobotParams], inertia_min: np.ndarray) -> None:
        R = C.ROBOT_RANDOM
        self.n = len(robots)
        self.tau_max = np.asarray(C.ROBOT["tau_max"])
        wn = np.array([r.servo_bandwidth for r in robots])
        zeta = np.array([r.servo_damping_ratio for r in robots])
        self.kp = inertia_min * wn**2
        self.kd = 2.0 * zeta * wn * inertia_min
        self.ki = self.kp * wn * np.array([r.integral_ratio for r in robots])
        self.i_state_max = R["integral_limit_frac"] * self.tau_max / self.ki  # anti-windup on the state
        self.integral = np.zeros((self.n, 6))
        self.ff_scale = np.array([r.gravity_ff_scale for r in robots])[:, None]
        dt = C.SIM["dt"]
        self.dt = dt
        self.stride = np.array([int(round(1.0 / (r.command_hz * dt))) for r in robots])
        self.delay_steps = np.array([int(round(r.delay_s / dt)) for r in robots])
        self.coulomb = np.array([r.coulomb_Nm for r in robots])
        self.stribeck = np.array([r.stribeck_Nm for r in robots])
        self.v_s = np.array([r.stribeck_vel for r in robots])

    def indices(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Table index of the latest issued command and of the command the servo tracks at step k."""
        cmd = (k // self.stride) * self.stride
        servo = np.maximum(((k - self.delay_steps) // self.stride) * self.stride, 0)
        return cmd, servo

    def torque(self, q: np.ndarray, qd: np.ndarray, q_ref: np.ndarray, qd_ref: np.ndarray,
               g_ff: np.ndarray) -> np.ndarray:
        e = q_ref - q
        self.integral = np.clip(self.integral + e * self.dt, -self.i_state_max, self.i_state_max)
        tau = self.kp * e + self.kd * (qd_ref - qd) + self.ki * self.integral + self.ff_scale * g_ff
        return np.clip(tau, -self.tau_max, self.tau_max)

    def frictionloss(self, qd: np.ndarray) -> np.ndarray:
        """Coulomb + Stribeck breakaway (gear efficiency is 1: no load-dependent term)."""
        return self.coulomb + (self.stribeck - self.coulomb) * np.exp(-((qd / self.v_s) ** 2))

    def gains(self) -> dict:
        return {"kp": self.kp.tolist(), "kd": self.kd.tolist(), "ki": self.ki.tolist(),
                "stride_steps": self.stride.tolist(), "delay_steps": self.delay_steps.tolist()}

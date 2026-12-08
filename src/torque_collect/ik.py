"""Two-level IK (plan section 10.3).

* KeyPoseIK: the existing teleop solver (`mujoco_robot.Kinematics`, Mink DLS with joint
  and velocity limits) for the few key poses of a plan. Its 2 mm tolerance is fine there.
  Only its `ik()` is used: its Pinocchio `fk()` does not match MuJoCo for ur10e_2f85.xml.
* DenseIK: plain MuJoCo damped least squares, warm-started point by point, for the
  1 kHz command table. Converges to ~1e-7 m, so q_cmd has no steps.
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

from . import config as C
from .scene import NominalModel

R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # TCP z axis pointing down


def tcp_rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R_DOWN


def rot_err(R_cur: np.ndarray, R_goal: np.ndarray) -> np.ndarray:
    """0.5 * sum_i cur_i x goal_i  ==  0.5 * vee(G C' - C G')  (no np.cross: it is slow on 3-vectors)."""
    S = R_goal @ R_cur.T
    return 0.5 * np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])


class DenseIK:
    def __init__(self, nom: NominalModel) -> None:
        self.nom = nom
        self.m = nom.m
        self.d = mujoco.MjData(self.m)
        self.jac = np.zeros((6, self.m.nv))
        p = C.IK
        self.lam, self.tol, self.iters = p["dense_damping"], p["dense_tol"], p["dense_iters"]

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.nom.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        s = self.nom.tcp_site
        return self.d.site_xpos[s].copy(), self.d.site_xmat[s].reshape(3, 3).copy()

    def solve(self, pos: np.ndarray, R: np.ndarray, q0: np.ndarray) -> tuple[np.ndarray, float]:
        m, d, s, dof = self.m, self.d, self.nom.tcp_site, self.nom.dof
        q = np.array(q0, float)
        err = np.inf
        for _ in range(self.iters):
            d.qpos[self.nom.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e = np.concatenate((pos - d.site_xpos[s], rot_err(d.site_xmat[s].reshape(3, 3), R)))
            err = float(np.linalg.norm(e))
            if err < self.tol:
                break
            mujoco.mj_jacSite(m, d, self.jac[:3], self.jac[3:], s)
            J = self.jac[:, dof]
            q = q + J.T @ np.linalg.solve(J @ J.T + self.lam * np.eye(6), e)
        return q, err


class KeyPoseIK:
    """Wraps the existing Kinematics('pinch') solver; results are checked with MuJoCo FK."""

    def __init__(self, dense: DenseIK) -> None:
        sys.path.insert(0, str(C.ROOT / "src"))
        from mujoco_robot.robot_kinematics import Kinematics  # needs pinocchio + mink

        self.k = Kinematics(C.ROBOT["tcp_site"])
        self.k.buildFromMJCF(str(C.ROOT / C.ROBOT["xml"]))
        names = list(self.k.ik_solver.arm_joint_names)
        if names != list(C.ROBOT["joints"]):
            raise RuntimeError(f"Kinematics controls {names}, expected {C.ROBOT['joints']}")
        self.arm_idx = [int(self.k.model.joints[self.k.model.getJointId(j)].idx_q) for j in names]
        self.dense = dense

    def solve(self, pos: np.ndarray, R: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float]:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pos
        q_full = np.zeros(self.k.model.nq)
        q_full[self.arm_idx] = seed
        self.k.init_data = q_full.copy()
        sol, _ = self.k.ik(T, np.asarray(seed, float))
        q = np.asarray(sol)[self.arm_idx].copy()
        p, Rq = self.dense.fk(q)  # MuJoCo ground truth
        return q, float(np.linalg.norm(np.r_[pos - p, rot_err(Rq, R)]))

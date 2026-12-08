"""Per-robot label decomposition (plan section 6), same as the verified single-arm collector:

    tau_rigid_true + tau_armature = tau_motor + tau_friction + tau_ext_tool + tau_ext_link
                                    + tau_limit + tau_self + tau_equality + tau_other

Generalized forces act ON the joint (MuJoCo convention). Every constraint category is
mapped to joint space once for the whole model (contacts of robot i only reach robot i's
dofs and its cube's), then sliced per robot.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import config as C
from .controller import NominalDynamics
from .scene import CUBE, FLOOR, LINK, TABLE, TOOL, SceneIndex

CN = mujoco.mjtConstraint
CONTACT_TYPES = (int(CN.mjCNSTR_CONTACT_FRICTIONLESS), int(CN.mjCNSTR_CONTACT_PYRAMIDAL),
                 int(CN.mjCNSTR_CONTACT_ELLIPTIC))
NONE, SELF, EXT_TOOL, EXT_LINK = 0, 1, 2, 3

FIELDS = {
    "time_s": "sim time of the frame",
    "task_phase": "phase id of the latest issued command (parameters.json: task.phases; 99 = idle)",
    "q": "joint position, rad",
    "qd": "joint velocity, rad/s",
    "qdd": "joint acceleration (true, from the solver), rad/s^2",
    "q_cmd": "latest command issued by the planner (what a logger records as 'action')",
    "q_cmd_servo": "delayed, zero-order-held command the 1 kHz servo is actually tracking",
    "gripper_cmd": "latest issued gripper command, 0 (open) - 255 (closed)",
    "gripper_opening": "mean driver joint angle of the gripper, rad (0 = open, 0.8 = closed)",
    "tau_rigid_nominal": "M q'' + C q' + g of the NOMINAL single arm (gripper rigid at its opening, no cube) -> network input",
    "tau_rigid_true": "same with the full simulated model (gripper finger motion incl.), no armature",
    "tau_armature": "rotor inertia term armature * q''",
    "tau_motor": "actuator torque at the joint (qfrc_actuator), not net of friction",
    "tau_friction": "tau_coulomb + tau_viscous (acts on joint, opposes motion)",
    "tau_coulomb": "frictionloss constraint force (Coulomb + Stribeck)",
    "tau_viscous": "qfrc_damper",
    "tau_ext_tool": "external torque from contacts on the tool subtree (gripper below the F-T sensor): cube, table, floor",
    "tau_ext_link": "external torque from contacts on links above the F-T sensor",
    "tau_limit": "joint limit constraint force",
    "tau_self": "self-collision contact force (internal)",
    "tau_equality": "equality constraint force (gripper linkage, internal)",
    "tau_other": "remaining passive forces (springs/gravcomp/fluid; expected 0 on arm joints)",
    "closure_err": "lhs - rhs of the balance equation; should be ~1e-10",
    "wrench_tool_flange": "external wrench on the tool, F-T sensor frame, moment about its origin [Fx Fy Fz Mx My Mz]",
    "joint_axis_base": "joint axis unit vector in base frame (n x 3)",
    "joint_pos_base": "joint anchor position in base frame, m (n x 3)",
    "sigma_min": "smallest singular value of the 6xn flange Jacobian",
    "cube_pos": "cube position, base frame, m",
    "cube_quat": "cube orientation (w x y z), base frame",
    "cube_in_hand": "cube touches both fingers",
    "contact_tool_cube": "tool touches the cube",
    "contact_tool_table": "tool touches the table",
    "contact_link_table": "a link above the tool touches the table",
    "f_cube_table": "normal force between cube and table, N",
    "ext_tool_active": "external contact on the tool this frame",
    "ext_link_active": "external contact on a link this frame",
    "limit_active": "joint limit force nonzero (mask out of losses)",
    "self_collision": "self contact nonzero (mask out of losses)",
    "torque_saturated": "any motor torque at its limit",
    "tau_max": "per-joint rated torque (constant, for normalization)",
    "qd_max": "per-joint rated speed (constant, for normalization)",
    "gravity_dir_base": "unit gravity direction in base frame (constant)",
}
PER_FILE = ("tau_max", "qd_max", "gravity_dir_base")
INT_FIELDS = ("task_phase",)
BOOL_FIELDS = ("cube_in_hand", "contact_tool_cube", "contact_tool_table", "contact_link_table", "ext_tool_active",
               "ext_link_active", "limit_active", "self_collision", "torque_saturated")


class ContactSummary:
    """Contact classification of the current step (cheap; also used for the grasp checks)."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, sidx: SceneIndex) -> None:
        n = len(sidx.robots)
        self.ncon = d.ncon
        g = np.asarray(d.contact.geom[: d.ncon]).reshape(-1, 2)
        self.geom = g
        rob, role, side = sidx.geom_robot[g], sidx.geom_role[g], sidx.geom_side[g]
        is_r = (role == LINK) | (role == TOOL)
        both = is_r[:, 0] & is_r[:, 1]
        one = is_r[:, 0] ^ is_r[:, 1]
        k = np.where(is_r[:, 0], 0, 1)  # column of the robot geom (for one-sided contacts)
        o = 1 - k
        ar = np.arange(len(g))
        r_rob, r_role, o_role, o_rob = rob[ar, k], role[ar, k], role[ar, o], rob[ar, o]
        self.cat = np.full(len(g), NONE, int)
        self.cat[both] = SELF
        self.cat[one & (r_role == TOOL)] = EXT_TOOL
        self.cat[one & (r_role == LINK)] = EXT_LINK
        self.robot = np.where(both | one, r_rob, -1)
        self.robot_col = k
        mine = one & ((o_rob == r_rob) | (o_role == FLOOR))  # own cube/table, or the floor

        def flag(mask: np.ndarray) -> np.ndarray:
            out = np.zeros(n, bool)
            out[self.robot[mask]] = True
            return out

        self.tool_cube = flag(mine & (r_role == TOOL) & (o_role == CUBE))
        self.tool_table = flag(mine & (r_role == TOOL) & (o_role == TABLE))
        self.link_table = flag(mine & (r_role == LINK) & (o_role == TABLE))
        self.ext_tool = flag(self.cat == EXT_TOOL)
        self.ext_link = flag(self.cat == EXT_LINK)
        cube_side = mine & (r_role == TOOL) & (o_role == CUBE)
        right = flag(cube_side & (side[ar, k] == 1))
        left = flag(cube_side & (side[ar, k] == -1))
        self.in_hand = right & left
        ct = (((role[:, 0] == CUBE) & (role[:, 1] == TABLE)) | ((role[:, 0] == TABLE) & (role[:, 1] == CUBE))) \
            & (rob[:, 0] == rob[:, 1])
        self.cube_table_ids = np.nonzero(ct)[0]
        self.cube_table_robot = rob[ct, 0]
        self.f_cube_table = np.zeros(n)
        fc = np.zeros(6)
        for ci, r in zip(self.cube_table_ids, self.cube_table_robot):
            mujoco.mj_contactForce(m, d, int(ci), fc)
            self.f_cube_table[r] += fc[0]


class LabelComputer:
    def __init__(self, m: mujoco.MjModel, sidx: SceneIndex, dyn: NominalDynamics) -> None:
        self.m, self.sidx, self.dyn = m, sidx, dyn
        self.d_true = mujoco.MjData(m)
        self.tau_max = np.asarray(C.ROBOT["tau_max"])
        self.jac = np.zeros((6, m.nv))
        self.rne_out = np.zeros(m.nv)

    def _efc_to_dof(self, d: mujoco.MjData, mask: np.ndarray) -> np.ndarray:
        out = np.zeros(self.m.nv)
        if d.nefc and mask.any():
            f = np.zeros(d.nefc)
            f[mask] = d.efc_force[: d.nefc][mask]
            mujoco.mj_mulJacTVec(self.m, d, out, f)
        return out

    def compute(self, d: mujoco.MjData, q_snap: np.ndarray, qd_snap: np.ndarray) -> tuple[list[dict], ContactSummary]:
        """Labels for every robot. Call after mj_step2; q_snap/qd_snap are the state before integration."""
        m, sidx = self.m, self.sidx
        cs = ContactSummary(m, d, sidx)
        nefc = d.nefc
        etype = np.asarray(d.efc_type[:nefc])
        eid = np.asarray(d.efc_id[:nefc])
        is_c = np.isin(etype, CONTACT_TYPES)
        ecat = np.zeros(nefc, int)
        if cs.ncon:
            ecat[is_c] = cs.cat[eid[is_c]]
        tau_coulomb = self._efc_to_dof(d, etype == int(CN.mjCNSTR_FRICTION_DOF))
        tau_limit = self._efc_to_dof(d, etype == int(CN.mjCNSTR_LIMIT_JOINT))
        tau_equality = self._efc_to_dof(d, etype == int(CN.mjCNSTR_EQUALITY))
        tau_self = self._efc_to_dof(d, is_c & (ecat == SELF))
        tau_tool = self._efc_to_dof(d, is_c & (ecat == EXT_TOOL))
        tau_link = self._efc_to_dof(d, is_c & (ecat == EXT_LINK))
        tau_visc = d.qfrc_damper.copy()
        tau_other = d.qfrc_passive - d.qfrc_damper + d.qfrc_applied
        tau_motor = d.qfrc_actuator.copy()
        qacc = d.qacc.copy()
        tau_arm = m.dof_armature * qacc

        dt_ = self.d_true
        dt_.qpos[:], dt_.qvel[:], dt_.qacc[:] = q_snap, qd_snap, qacc
        mujoco.mj_kinematics(m, dt_)
        mujoco.mj_comPos(m, dt_)
        mujoco.mj_comVel(m, dt_)
        mujoco.mj_rne(m, dt_, 1, self.rne_out)
        tau_rigid = self.rne_out.copy()

        # tool wrenches (world frame, about the F-T site origin)
        wrench = np.zeros((len(sidx.robots), 6))
        fc = np.zeros(6)
        for ci in np.nonzero(cs.cat == EXT_TOOL)[0]:
            c = d.contact[int(ci)]
            if c.efc_address < 0:
                continue
            r = int(cs.robot[ci])
            mujoco.mj_contactForce(m, d, int(ci), fc)
            f_world = c.frame.reshape(3, 3).T @ fc[:3]  # force on geom2
            f_on_robot = f_world if cs.robot_col[ci] == 1 else -f_world
            p_site = d.site_xpos[sidx.robots[r].ft_site]
            wrench[r, :3] += f_on_robot
            a, b = c.pos - p_site, f_on_robot
            wrench[r, 3:] += (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

        out = []
        for r, ri in enumerate(sidx.robots):
            dof = ri.dof
            q, qd = q_snap[ri.qadr], qd_snap[dof]
            rhs = (tau_motor + tau_coulomb + tau_visc + tau_tool + tau_link + tau_limit + tau_self
                   + tau_equality + tau_other)[dof]
            closure = tau_rigid[dof] + tau_arm[dof] - rhs
            nominal = self.dyn.rne(q, q_snap[ri.hand_qadr], qd, qacc[dof])
            R_s = d.site_xmat[ri.ft_site].reshape(3, 3)
            mujoco.mj_jacSite(m, d, self.jac[:3], self.jac[3:], ri.ft_site)
            R_b, p_b = d.xmat[ri.base].reshape(3, 3), d.xpos[ri.base]
            ctrl = d.ctrl[ri.act]
            out.append({
                "q": q, "qd": qd, "qdd": qacc[dof],
                "gripper_opening": float(q_snap[ri.driver_qadr].mean()),
                "tau_rigid_nominal": nominal, "tau_rigid_true": tau_rigid[dof], "tau_armature": tau_arm[dof],
                "tau_motor": tau_motor[dof], "tau_friction": (tau_coulomb + tau_visc)[dof],
                "tau_coulomb": tau_coulomb[dof], "tau_viscous": tau_visc[dof],
                "tau_ext_tool": tau_tool[dof], "tau_ext_link": tau_link[dof], "tau_limit": tau_limit[dof],
                "tau_self": tau_self[dof], "tau_equality": tau_equality[dof], "tau_other": tau_other[dof],
                "closure_err": closure,
                "wrench_tool_flange": np.r_[R_s.T @ wrench[r, :3], R_s.T @ wrench[r, 3:]],
                "joint_axis_base": d.xaxis[ri.jnt] @ R_b,
                "joint_pos_base": (d.xanchor[ri.jnt] - p_b) @ R_b,
                "sigma_min": float(np.linalg.svd(self.jac[:, dof], compute_uv=False).min()),
                "cube_pos": (d.xpos[ri.cube] - p_b) @ R_b,
                "cube_quat": d.xquat[ri.cube].copy(),
                "cube_in_hand": bool(cs.in_hand[r]),
                "contact_tool_cube": bool(cs.tool_cube[r]),
                "contact_tool_table": bool(cs.tool_table[r]),
                "contact_link_table": bool(cs.link_table[r]),
                "f_cube_table": float(cs.f_cube_table[r]),
                "ext_tool_active": bool(cs.ext_tool[r]),
                "ext_link_active": bool(cs.ext_link[r]),
                "limit_active": bool(np.abs(tau_limit[dof]).max() > 1e-9),
                "self_collision": bool(np.abs(tau_self[dof]).max() > 1e-9),
                "torque_saturated": bool(np.any(np.abs(ctrl) >= self.tau_max - 1e-9)),
            })
        return out, cs

"""Right-arm dynamics and contact labels from a single MuJoCo integration step."""

import mujoco
import numpy as np

from . import config as C

CN = mujoco.mjtConstraint
CONTACT_TYPES = (int(CN.mjCNSTR_CONTACT_FRICTIONLESS), int(CN.mjCNSTR_CONTACT_PYRAMIDAL),
                 int(CN.mjCNSTR_CONTACT_ELLIPTIC))


class Contacts:
    def __init__(self, model, data, index):
        r = index
        bodies = model.geom_bodyid[data.contact.geom]
        collider = data.contact.efc_address >= 0
        robot = r.robot_bodies[bodies]
        right = r.right_bodies[bodies]
        tool = r.tool_bodies[bodies]
        self.internal = collider & robot.all(axis=1)
        self.tool = collider & tool.any(axis=1) & ~robot.all(axis=1)
        self.link = collider & right.any(axis=1) & ~tool.any(axis=1) & ~robot.all(axis=1)
        self.cube_obstacle = self.pair(bodies, collider, r.cube, r.obstacle)
        support = collider & r.support_bodies[bodies].any(axis=1)
        self.cube_supported = bool((support & (bodies == r.cube).any(axis=1)).any())
        self.tool_support = bool((support & tool.any(axis=1)).any())
        robot_obstacle = collider & robot.any(axis=1) & (r.obstacle >= 0) & (bodies == r.obstacle).any(axis=1)
        self.tool_obstacle = robot_obstacle & tool.any(axis=1)
        self.arm_obstacle = robot_obstacle & ~tool.any(axis=1)
        self.held = all(self.pair(bodies, collider, finger, r.cube).any() for finger in r.finger_bodies)
        self.tool_on_geom2 = tool[:, 1]
        self.cube_on_geom2 = bodies[:, 1] == r.cube

    @staticmethod
    def pair(bodies, active, a, b):
        return active & (a >= 0) & (b >= 0) & (bodies == a).any(axis=1) & (bodies == b).any(axis=1)


class Labels:
    def __init__(self, model, index):
        self.model, self.r = model, index
        self.inverse = mujoco.MjData(model)
        self.jac = np.zeros((6, model.nv))
        self.rne = np.zeros(model.nv)

    def generalized(self, data, mask):
        total = np.zeros(self.model.nv)
        if mask.any():
            row = np.zeros(data.nefc)
            row[mask] = data.efc_force[mask]
            mujoco.mj_mulJacTVec(self.model, data, total, row)
        return total

    def rigid_torque(self, q, qd, qdd):
        m, d = self.model, self.inverse
        d.qpos[:], d.qvel[:], d.qacc[:] = q, qd, qdd
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_rne(m, d, 1, self.rne)
        return self.rne[self.r.dof].copy()

    def compute(self, d, q, qd, contact):
        m, r = self.model, self.r
        axis = r.dof
        types, ids = d.efc_type, d.efc_id
        is_contact = np.isin(types, CONTACT_TYPES)

        def constraint(kind):
            return self.generalized(d, types == int(kind))[axis]

        def contact_torque(category):
            mask = is_contact.copy()
            mask[is_contact] = category[ids[is_contact]]
            return self.generalized(d, mask)[axis]

        coulomb = constraint(CN.mjCNSTR_FRICTION_DOF)
        viscous = d.qfrc_damper[axis].copy()
        limit = constraint(CN.mjCNSTR_LIMIT_JOINT)
        internal = contact_torque(contact.internal)
        tool = contact_torque(contact.tool)
        link = contact_torque(contact.link)
        equality = constraint(CN.mjCNSTR_EQUALITY)
        other = d.qfrc_passive[axis] - viscous + d.qfrc_applied[axis]
        motor = d.qfrc_actuator[axis].copy()
        armature = m.dof_armature[axis] * d.qacc[axis]
        rigid = self.rigid_torque(q, qd, d.qacc)
        # Compute the same pose and arm motion with the fingers rigidly held at
        # their measured opening, and without adding the carried cube to the arm.
        nominal_qd, nominal_qdd = qd.copy(), d.qacc.copy()
        nominal_qd[r.finger_dof] = 0.
        nominal_qdd[r.finger_dof] = 0.
        nominal = self.rigid_torque(q, nominal_qd, nominal_qdd)

        wrench = np.zeros(6)
        cube_on_obstacle = np.zeros(3)
        local = np.zeros(6)
        for ci in np.flatnonzero(contact.tool | contact.cube_obstacle):
            c = d.contact[int(ci)]
            mujoco.mj_contactForce(m, d, int(ci), local)
            contact_to_world = c.frame.reshape(3, 3).T
            if contact.tool[ci]:
                sign = 1. if contact.tool_on_geom2[ci] else -1.
                force = sign * (contact_to_world @ local[:3])
                wrench[:3] += force
                wrench[3:] += sign * (contact_to_world @ local[3:]) + np.cross(c.pos - d.site_xpos[r.flange], force)
            if contact.cube_obstacle[ci]:
                sign = -1. if contact.cube_on_geom2[ci] else 1.
                cube_on_obstacle += sign * (contact_to_world @ local[:3])

        base = d.site_xmat[r.base].reshape(3, 3)
        chassis = d.xmat[r.chassis].reshape(3, 3)
        flange = d.site_xmat[r.flange].reshape(3, 3)
        mujoco.mj_jacSite(m, d, self.jac[:3], self.jac[3:], r.flange)
        angles = q[r.qpos]
        wrist = bool(C.WRIST_RATIO * abs(angles[5]) + abs(angles[6]) >= C.WRIST_LIMIT)
        return {
            "q": q[r.qpos].copy(), "qd": qd[axis].copy(), "qdd": d.qacc[axis].copy(),
            "finger_q": q[r.finger_qpos].copy(),
            "tau_motor": motor, "tau_rigid_true": rigid, "tau_rigid_nominal": nominal,
            "tau_armature": armature, "tau_friction": coulomb + viscous,
            "tau_ext_tool": tool, "tau_ext_link": link, "tau_limit": limit,
            "tau_self": internal, "tau_equality": equality, "tau_other": other,
            "closure_err": rigid + armature - (motor + coulomb + viscous + tool + link + limit + internal + equality + other),
            "wrench_projection_err": self.jac[:, axis].T @ wrench - tool,
            "wrench_tool_world": wrench,
            "wrench_tool_flange": np.r_[wrench[:3] @ flange, wrench[3:] @ flange],
            "wrench_tool_base": np.r_[wrench[:3] @ base, wrench[3:] @ base],
            "wrench_tool_chassis": np.r_[wrench[:3] @ chassis, wrench[3:] @ chassis],
            "flange_pos_world": d.site_xpos[r.flange].copy(),
            "tcp_pos_world": d.site_xpos[r.tcp].copy(),
            "joint_axis_base": d.xaxis[r.joint] @ base,
            "joint_pos_base": (d.xanchor[r.joint] - d.site_xpos[r.base]) @ base,
            "sigma_min": float(np.linalg.svd(self.jac[:, axis], compute_uv=False).min()),
            "cube_pos_world": d.xpos[r.cube].copy() if r.cube >= 0 else np.zeros(3),
            "cube_quat_world": d.xquat[r.cube].copy() if r.cube >= 0 else np.array([1., 0., 0., 0.]),
            "obstacle_pos_world": d.xpos[r.obstacle].copy() if r.obstacle >= 0 else np.zeros(3),
            "obstacle_quat_world": d.xquat[r.obstacle].copy() if r.obstacle >= 0 else np.array([1., 0., 0., 0.]),
            "force_cube_on_obstacle_world": cube_on_obstacle,
            "ext_tool_active": bool(contact.tool.any()), "ext_link_active": bool(contact.link.any()),
            "cube_in_hand": contact.held,
            "cube_obstacle_contact": bool(contact.cube_obstacle.any()),
            "robot_obstacle_contact": bool((contact.arm_obstacle | contact.tool_obstacle).any()),
            "tool_obstacle_contact": bool(contact.tool_obstacle.any()),
            "arm_obstacle_contact": bool(contact.arm_obstacle.any()),
            "limit_active": bool(np.abs(limit).max() > 1e-7 or wrist),
            "wrist_limit_active": wrist,
            "self_collision": bool(contact.internal.any()),
            "torque_saturated": bool((np.abs(motor) >= m.actuator_forcerange[r.motor, 1] - 1e-6).any()),
        }

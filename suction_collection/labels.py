"""External contact + adhesion labels at one consistent pre-integration state.

tau_rigid_true + tau_armature = tau_motor + tau_friction + tau_ext_tool
    + tau_ext_link + tau_limit + tau_self + tau_equality + tau_other

Only arm joint actuators enter tau_motor. Active adhesion contributes to qfrc_actuator
in MuJoCo, but is external load on the arm and is therefore separated explicitly.
"""
import mujoco
import numpy as np
from .control import pad_contacts
from . import config as C

CN = mujoco.mjtConstraint
CONTACT = [int(CN.mjCNSTR_CONTACT_FRICTIONLESS), int(CN.mjCNSTR_CONTACT_PYRAMIDAL),
           int(CN.mjCNSTR_CONTACT_ELLIPTIC)]


class Labels:
    def __init__(self, m, robots):
        self.m, self.robots = m, robots
        self.true_data = mujoco.MjData(m)
        self.rne = np.zeros(m.nv)
        self.owner = np.full(m.nbody, -1, int)
        self.tool = np.full(m.nbody, -1, int)
        for i, r in enumerate(robots):
            self.owner[list(r.bodies)] = i
            self.tool[list(r.tool_bodies)] = i

    def project(self, d, mask):
        f = np.zeros(d.nefc)
        f[mask] = d.efc_force[:d.nefc][mask]
        out = np.zeros(self.m.nv)
        if d.nefc:
            mujoco.mj_mulJacTVec(self.m, d, out, f)
        return out

    def compute(self, d, q, v):
        m = self.m
        typ, ids = d.efc_type[:d.nefc], d.efc_id[:d.nefc]
        is_contact = np.isin(typ, CONTACT)
        categories = np.zeros(d.ncon, int)  # 1 self, 2 tool/environment, 3 link/environment
        for i, c in enumerate(d.contact):
            b1, b2 = m.geom_bodyid[c.geom]
            o1, o2 = self.owner[b1], self.owner[b2]
            if o1 >= 0 and o1 == o2:
                categories[i] = 1
            elif (o1 >= 0) != (o2 >= 0):
                b = b1 if o1 >= 0 else b2
                categories[i] = 2 if self.tool[b] >= 0 else 3
            elif o1 >= 0 and o2 >= 0:
                raise ValueError("independent robot workspaces made contact")
        ec = np.zeros(d.nefc, int)
        ec[is_contact] = categories[ids[is_contact]]
        contact_tool = self.project(d, is_contact & (ec == 2))
        link = self.project(d, is_contact & (ec == 3))
        self_force = self.project(d, is_contact & (ec == 1))
        limit = self.project(d, typ == int(CN.mjCNSTR_LIMIT_JOINT))
        coulomb = self.project(d, typ == int(CN.mjCNSTR_FRICTION_DOF))
        equality = self.project(d, typ == int(CN.mjCNSTR_EQUALITY))
        motors = np.zeros(m.nv)
        for r in self.robots:
            motors[r.va] = d.actuator_force[r.arm_act]*m.actuator_gear[r.arm_act, 0]
            motors[r.vb] = d.actuator_force[r.base_act]*m.actuator_gear[r.base_act, 0]
        suction = d.qfrc_actuator-motors
        # There are only joint motors + the pad adhesion actuators in this model.
        tool = contact_tool+suction
        viscous = d.qfrc_damper.copy()
        other = d.qfrc_passive-viscous+d.qfrc_applied
        armature = m.dof_armature*d.qacc
        td = self.true_data
        td.qpos[:], td.qvel[:], td.qacc[:] = q, v, d.qacc
        mujoco.mj_kinematics(m, td)
        mujoco.mj_comPos(m, td)
        mujoco.mj_comVel(m, td)
        mujoco.mj_rne(m, td, 1, self.rne)
        rhs = motors+coulomb+viscous+tool+link+limit+self_force+equality+other
        closure = self.rne+armature-rhs

        wrench = np.zeros((len(self.robots), 6))
        contacts_by_robot = [pad_contacts(m, d, r) for r in self.robots]
        for ci, c in enumerate(d.contact):
            if categories[ci] != 2:
                continue
            b1, b2 = m.geom_bodyid[c.geom]
            col = 0 if self.owner[b1] >= 0 else 1
            b = int(b1 if col == 0 else b2)
            ri = int(self.owner[b])
            local = np.zeros(6)
            if c.efc_address >= 0:
                mujoco.mj_contactForce(m, d, ci, local)
            r = self.robots[ri]
            if ci in contacts_by_robot[ri]:
                # The actuator distributes its total force over active AND gap contacts.
                local[0] -= d.actuator_force[r.suction]/len(contacts_by_robot[ri])
            sign = 1 if col == 1 else -1  # contact force convention: on geom2
            R = c.frame.reshape(3, 3).T
            force, moment = sign*(R @ local[:3]), sign*(R @ local[3:])
            wrench[ri, :3] += force
            wrench[ri, 3:] += moment+np.cross(c.pos-d.site_xpos[r.ft], force)

        out = []
        for i, r in enumerate(self.robots):
            a = r.va
            Rb, pb = d.xmat[r.base].reshape(3, 3), d.xpos[r.base]
            Rf = d.site_xmat[r.ft].reshape(3, 3)
            jac = np.zeros((6, m.nv))
            mujoco.mj_jacSite(m, d, jac[:3], jac[3:], r.ft)
            ww = wrench[i]
            tau_from_wrench = jac[:3, a].T @ ww[:3]+jac[3:, a].T @ ww[3:]
            contacts = contacts_by_robot[i]
            box_contact = any(r.box in m.geom_bodyid[d.contact[k].geom] for k in contacts)
            R_box_base = Rb.T @ d.xmat[r.box].reshape(3, 3)
            box_quat = np.empty(4)
            mujoco.mju_mat2Quat(box_quat, R_box_base.ravel())
            record = {
                "q": q[r.qa].copy(), "qd": v[a].copy(), "qdd": d.qacc[a].copy(),
                "base_q": q[r.qb].copy(), "base_qd": v[r.vb].copy(), "base_qdd": d.qacc[r.vb].copy(),
                "base_pos_world": pb.copy(), "base_quat_world": d.xquat[r.base].copy(),
                "flange_pos_world": d.site_xpos[r.ft].copy(), "flange_quat_world": d.xquat[r.flange].copy(),
                "box_pos_world": d.xpos[r.box].copy(), "box_quat_world": d.xquat[r.box].copy(),
                "box_pos_base": Rb.T @ (d.xpos[r.box]-pb), "box_quat_base": box_quat,
                "box_velocity": v[r.box_v:r.box_v+6].copy(),
                "pad_compression": float(-q[r.pad_q]), "pad_velocity": float(v[r.pad_v]),
                "tau_motor": motors[a].copy(), "tau_contact_tool": contact_tool[a].copy(),
                "tau_suction": suction[a].copy(), "tau_ext_tool": tool[a].copy(),
                "tau_ext_link": link[a].copy(), "tau_rigid_true": self.rne[a].copy(),
                # Same declared rigid parameters; includes measured base and pad motion.
                "tau_rigid_nominal": self.rne[a].copy(), "tau_armature": armature[a].copy(),
                "tau_coulomb": coulomb[a].copy(), "tau_viscous": viscous[a].copy(),
                "tau_friction": (coulomb+viscous)[a].copy(), "tau_limit": limit[a].copy(),
                "tau_self": self_force[a].copy(), "tau_equality": equality[a].copy(),
                "tau_other": other[a].copy(), "closure_err": closure[a].copy(),
                "wrench_tool_flange": np.r_[Rf.T@ww[:3], Rf.T@ww[3:]],
                "wrench_tool_world": ww.copy(), "wrench_projection_err": tau_from_wrench-tool[a],
                "joint_axis_base": d.xaxis[r.arm_joints] @ Rb,
                "joint_pos_base": (d.xanchor[r.arm_joints]-pb) @ Rb,
                "gravity_dir_base": Rb.T @ np.array([0., 0., -1.]),
                "sigma_min": float(np.linalg.svd(jac[:, a], compute_uv=False).min()),
                "contact_tool_box": bool(box_contact),
                "suction_active": bool(box_contact and d.actuator_force[r.suction] > 0),
                "suction_force": float(d.actuator_force[r.suction]),
                "limit_active": bool(np.max(np.abs(limit[a])) > 1e-6),
                "self_collision": bool(np.max(np.abs(self_force[a])) > 1e-6),
                "contact_link": bool(np.max(np.abs(link[a])) > 1e-6),
                "torque_saturated": bool(np.any(np.abs(motors[a]) >= np.asarray(C.TAU_MAX)-1e-6)),
            }
            record["valid"] = not (record["limit_active"] or record["self_collision"] or record["contact_link"])
            out.append(record)
        return out

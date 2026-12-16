"""Bounded, warm-started MuJoCo IK and full-path collision validation."""
import mujoco
import numpy as np
import copy
from . import config as C


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def down(yaw=0.):
    return rotation(yaw) @ np.diag([-1., 1., -1.])


def rotvec(matrix):
    quat, out = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix).ravel())
    if quat[0] < 0:
        quat *= -1
    mujoco.mju_quat2Vel(out, quat, 1.)
    return out


def rotmat(vector):
    theta = np.linalg.norm(vector)
    if theta < 1e-12:
        return np.eye(3)
    x, y, z = vector/theta
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3)+np.sin(theta)*K+(1-np.cos(theta))*(K@K)


def motion_rate(q):
    qd = np.gradient(q, C.DT, axis=0)
    qdd = np.gradient(qd, C.DT, axis=0)
    jerk = np.gradient(qdd, C.DT, axis=0)
    factor = max(np.max(np.abs(qd)/C.QD_MAX), np.sqrt(np.max(np.abs(qdd)/C.QDD_MAX)),
                 np.cbrt(np.max(np.abs(jerk)/C.JERK_MAX)), 1.)
    return qd, factor


class IK:
    def __init__(self, model, index):
        self.m, self.r = model, index
        self.d = mujoco.MjData(model)
        self.jac = np.zeros((6, model.nv))
        self.limits = model.jnt_range[index.arm_joints].copy()
        self.lo, self.hi = self.limits[:, 0]+.04, self.limits[:, 1]-.04

    def fk(self, q):
        self.d.qpos[self.r.qa] = q
        self.d.qpos[self.r.pad_q] = 0.
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.r.tcp].copy(), self.d.site_xmat[self.r.tcp].reshape(3, 3).copy()

    def solve(self, p, R, seed):
        q = np.clip(np.array(seed, float), self.lo, self.hi)
        for _ in range(100):
            pc, Rc = self.fk(q)
            ep, er = p-pc, rotvec(R @ Rc.T)
            if np.linalg.norm(ep) < 1e-10 and np.linalg.norm(er) < 1e-9:
                return q
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self.jac[:3], self.jac[3:], self.r.tcp)
            J = self.jac[:, self.r.va].copy()
            J[3:] *= .3
            e = np.r_[ep, .3*er]
            step = J.T @ np.linalg.solve(J @ J.T+1e-7*np.eye(6), e)
            step *= min(1., .10/max(np.max(np.abs(step)), 1e-12))
            q = np.clip(q+step, self.lo, self.hi)
        raise ValueError(f"IK failed: position error {np.linalg.norm(ep):.4g} m, rotation {np.linalg.norm(er):.4g} rad")

    def segment(self, q0, target, R, seconds):
        p0, R0 = self.fk(q0)
        angular = rotvec(R @ R0.T)
        n = max(2, int(round(seconds/C.DT)))
        u = np.linspace(0, 1, n+1)
        s = 10*u**3-15*u**4+6*u**5
        out = np.empty((n+1, 6))
        q = q0.copy()
        for i, t in enumerate(s):
            q = self.solve(p0+t*(target-p0), rotmat(t*angular)@R0, q)
            out[i] = q
        # Slow the same geometric path until command limits are satisfied.
        qd, factor = motion_rate(out)
        if factor > 1.001:
            return self.segment(q0, target, R, seconds*factor*1.03)
        qd[[0, -1]] = 0
        return out, qd

    def fixed_orientation_path(self, q0, R, position_at, seconds):
        """Sample a smooth Cartesian curve and stretch it to the joint limits."""
        for _ in range(6):
            n = max(2, round(seconds/C.DT))
            targets = position_at(np.linspace(0., 1., n+1))
            out = np.empty((n+1, 6))
            q = q0.copy()
            for i, p in enumerate(targets):
                q = self.solve(p, R, q)
                out[i] = q
            qd, factor = motion_rate(out)
            if factor <= 1.:
                qd[[0, -1]] = 0.
                return out, qd
            seconds = n*C.DT*factor*1.03
        raise ValueError("continuous transfer exceeds joint motion limits")

    def joint_segment(self, q0, goal, seconds):
        """Smooth free-space reorientation between two bounded joint poses.

        The intermediate tool orientation is free. This permits a wrist-branch
        change without clipping a Cartesian orientation path at a joint limit.
        The caller still collision-checks the full robot and held box sweep.
        """
        q0, goal = np.asarray(q0), np.asarray(goal)
        if np.any(np.minimum(q0, goal) < self.lo-1e-9) or np.any(np.maximum(q0, goal) > self.hi+1e-9):
            raise ValueError("joint reorientation exceeds planning limits")
        delta = goal-q0
        seconds = max(seconds, float(np.max(1.875*np.abs(delta)/C.QD_MAX)),
                      float(np.sqrt(np.max((10/np.sqrt(3))*np.abs(delta)/C.QDD_MAX))),
                      float(np.cbrt(np.max(60*np.abs(delta)/C.JERK_MAX))))
        n = max(2, int(np.ceil(seconds/C.DT)))
        u = np.linspace(0., 1., n+1)
        s = 10*u**3-15*u**4+6*u**5
        out = q0+s[:, None]*delta
        qd = (30*u**2-60*u**3+30*u**4)[:, None]*delta/(n*C.DT)
        return out, qd


class CollisionChecker:
    """Private MjData; includes box, pad, robot, chassis, supports and floor."""
    def __init__(self, m, indices):
        # Detection margins belong only to planning. Never change physical
        # contact onset, adhesion, or solver forces to obtain a safety buffer.
        self.m, self.indices = copy.copy(m), indices
        active = (self.m.geom_contype != 0) | (self.m.geom_conaffinity != 0)
        self.m.geom_margin[active] = np.maximum(self.m.geom_margin[active],
                                               max(C.PLANNING_CLEARANCE, C.SELF_COLLISION_CLEARANCE))
        self.d = mujoco.MjData(self.m)
        self.snapshot = m.qpos0.copy()

    @staticmethod
    def allowed_support(m, r, contact, allow_box_support):
        if not allow_box_support:
            return False
        modes = ('source', 'target') if allow_box_support is True else (allow_box_support,)
        names = {r.prefix+mode for mode in modes}
        if 'source' in modes:
            names.add(r.prefix+'rear_stop')
        return any((m.geom(int(g)).name or '') in names for g in contact.geom)

    def check(self, r, q, base=None, box_pose=None, allow_pad_box=False, allow_box_support=False):
        d, m = self.d, self.m
        d.qpos[:] = self.snapshot
        d.qpos[r.qa] = q
        d.qpos[r.qb] = np.zeros(3) if base is None else base
        d.qpos[r.pad_q] = 0.
        if box_pose is not None:
            d.qpos[r.box_q:r.box_q+7] = box_pose
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        errors = []
        for contact in d.contact:
            if contact.dist >= max(C.PLANNING_CLEARANCE, C.SELF_COLLISION_CLEARANCE)-1e-8:
                continue
            b1, b2 = m.geom_bodyid[contact.geom]
            own1, own2 = b1 in r.bodies, b2 in r.bodies
            if not (own1 or own2 or (box_pose is not None and r.box in (b1, b2))):
                continue
            clearance = C.SELF_COLLISION_CLEARANCE if own1 and own2 else C.PLANNING_CLEARANCE
            if contact.dist >= clearance-1e-8:
                continue
            if allow_pad_box and set((int(b1), int(b2))) == {r.pad, r.box}:
                continue
            if box_pose is not None and r.box in (b1, b2) and not (own1 or own2):
                if self.allowed_support(m, r, contact, allow_box_support):
                    if contact.dist >= -C.SUPPORT_PENETRATION_TOL:
                        continue
            errors.append((m.body(int(b1)).name, m.body(int(b2)).name, float(contact.dist)))
        return errors

    def path(self, r, qs, base_fn=None, carried=None, allow_box_support=False, **kwargs):
        # <= 5 ms. Velocity-limited tables bound each joint step to <= 0.01 rad.
        for k in range(0, len(qs), 5):
            args = dict(kwargs)
            base = np.zeros(3) if base_fn is None else base_fn(k*C.DT)
            args["base"] = base
            if carried is not None:
                # Relative box pose captured from the actual simulation at phase entry.
                relp, relR, ik = carried(qs[k], k*C.DT) if callable(carried) else carried
                p, R = ik.fk(qs[k])
                Rb = rotation(base[2])
                pivot = np.array([0., 0., .075])
                pworld = r.offset+np.r_[base[:2], 0.]+pivot+Rb@(p-pivot+R@relp)
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, (Rb@R@relR).ravel())
                args["box_pose"] = np.r_[pworld, quat]
                args["allow_box_support"] = allow_box_support
            errors = self.check(r, qs[k], **args)
            if errors:
                raise ValueError(f"planned path collision at sample {k}: {errors[:3]}")
        if (len(qs)-1) % 5:
            # Endpoint by recursion on a repeated table with its final base pose.
            end = (len(qs)-1)*C.DT
            final_box = carried(qs[-1], end) if callable(carried) else carried
            self.path(r, qs[-1:], base_fn=lambda t: base_fn(end) if base_fn else np.zeros(3),
                      carried=final_box, allow_box_support=allow_box_support, **kwargs)

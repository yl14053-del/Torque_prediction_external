"""Delayed joint PID, planar chassis servo and contact-gated active adhesion."""
from collections import deque
from functools import lru_cache
import mujoco
import numpy as np
from . import config as C


@lru_cache(maxsize=1)
def _design_inertia():
    """UR10e gain-design method, evaluated on EVT's own M including armature.

    Minimum diagonal over a fixed set of bounded joint poses. This is a servo
    design reference, not a claim that these are manufacturer-rated gains.
    """
    from .model import nominal_model
    m, r = nominal_model()
    d = mujoco.MjData(m)
    limits = m.jnt_range[r.arm_joints]
    rng = np.random.default_rng(C.GAIN_DESIGN_SEED)
    poses = rng.uniform(limits[:, 0]+C.GAIN_DESIGN_MARGIN,
                        limits[:, 1]-C.GAIN_DESIGN_MARGIN, (C.GAIN_DESIGN_POSES, 6))
    inertia = np.full(6, np.inf)
    unit, column = np.zeros(m.nv), np.zeros(m.nv)
    for q in poses:
        d.qpos[:] = m.qpos0
        d.qpos[r.qa] = q
        mujoco.mj_forward(m, d)
        for i, dof in enumerate(r.va):
            unit[:] = 0.
            unit[dof] = 1.
            mujoco.mj_mulM(m, d, column, unit)
            inertia[i] = min(inertia[i], column[dof])
    return tuple(inertia)


def design_inertia():
    return np.asarray(_design_inertia()).copy()


def set_base_control(d, r, position, velocity):
    force = (np.asarray(C.BASE_KP)*(position-d.qpos[r.qb])+
             np.asarray(C.BASE_KD)*(velocity-d.qvel[r.vb])+d.qfrc_bias[r.vb])
    d.ctrl[r.base_act] = np.clip(force, -np.asarray(C.BASE_FORCE_MAX), C.BASE_FORCE_MAX)


class Servo:
    def __init__(self, params, initial):
        self.params = params
        self.kp = np.asarray(params.kp)
        self.kd = np.asarray(params.kd)
        self.ki = np.asarray(params.ki)
        self.integral = np.zeros(6)
        self.stride = round(1/(params.command_hz*C.DT))
        self.issued = tuple(np.asarray(x).copy() for x in initial)
        self.queue = deque([self.issued]*(params.delay_steps+1), maxlen=params.delay_steps+1)
        self.k = 0

    def step(self, m, d, r, reference):
        if self.k % self.stride == 0:
            self.issued = tuple(np.asarray(x).copy() for x in reference)
        self.queue.append(self.issued)
        delayed = self.queue[0]
        q, qd, b, bd = delayed
        error = q-d.qpos[r.qa]
        bound = C.INTEGRAL_LIMIT_FRAC*np.asarray(C.TAU_MAX)/self.ki
        self.integral = np.clip(self.integral+error*C.DT, -bound, bound)
        arm = self.kp*error+self.kd*(qd-d.qvel[r.va])+self.ki*self.integral+d.qfrc_bias[r.va]
        d.ctrl[r.arm_act] = np.clip(arm, -np.asarray(C.TAU_MAX), C.TAU_MAX)
        set_base_control(d, r, b, bd)
        self.k += 1
        return self.issued, delayed

    def integrate(self, m, d, r):
        # The position PID updates its integral before stepping the solver.
        pass


def pad_contacts(m, d, r):
    return [i for i, c in enumerate(d.contact)
            if r.pad in m.geom_bodyid[c.geom] and
            ((c.exclude == 0 and c.efc_address >= 0) or c.exclude == 1)]


class Suction:
    def __init__(self, capacity=C.SUCTION_FORCE_DEFAULT, face_normal=None):
        self.capacity, self.force = capacity, 0.
        self.face_normal = np.array([0., 0., 1.]) if face_normal is None else np.asarray(face_normal)
        self.ramp_s = .35 if abs(self.face_normal[2]) < .5 else .10

    def step(self, m, d, r, enabled):
        contacts = pad_contacts(m, d, r)
        box_contact = any(r.box in m.geom_bodyid[d.contact[i].geom] for i in contacts)
        # A selected-face seal rule prevents adhesion from following a box
        # indefinitely around the sides of the spherical contact patches.
        normal_box = d.xmat[r.box].reshape(3, 3) @ self.face_normal
        normal_pad = d.site_xmat[r.tcp].reshape(3, 3)[:, 2]
        aligned = np.dot(-normal_pad, normal_box) >= np.cos(C.SEAL_TILT_MAX)
        face_contact = False
        for ci in contacts:
            c = d.contact[ci]
            b1, b2 = m.geom_bodyid[c.geom]
            if r.box not in (b1, b2):
                continue
            outward = c.frame[:3] if b1 == r.box else -c.frame[:3]
            face_contact |= np.dot(outward, normal_box) >= np.cos(C.SEAL_TILT_MAX)
        if enabled and box_contact and aligned and face_contact:
            self.force = min(self.capacity, self.force+self.capacity*C.DT/self.ramp_s)
        else:
            self.force = 0.
        d.ctrl[r.suction] = self.force
        return bool(box_contact), bool(self.force > 0)

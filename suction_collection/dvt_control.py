"""Sculptor DVT-03 position/velocity servo calibrated on the unloaded arm."""
from dataclasses import asdict, dataclass
import math

import numpy as np

from . import config as C
from .control import set_base_control


# DVT_gap_ana/results/kinematic/unit_ff.csv and results/delay.csv.
# Columns are in elfin_joint1 through elfin_joint6 order.
KPOS = (32.1761890980427, 50.28760540671939, 41.17640669214557,
        92.70862547972408, 19.16356286186595, 64.53291284839065)
KV = (5897.49962952309, 3722.772922770206, 1396.9493795348792,
      206.3023348782343, 752.4264397133877, 274.9665408876207)
VISCOUS = (96.87530465279868, 84.97362855856464, 90.0092151794361,
           42.527075263414154, 32.04763181024075, 37.93888999564916)
COULOMB = (29.975133253091574, 20.127493779552758, 36.0861572095319,
           3.3094262943378654, 8.253863607592582, 3.884357510817024)
DELAY_S = (.0081, .0079, .0082, .0083, .0086, .0083)
RELATIVE_SPREAD = {"kpos": .05, "kv": .05, "viscous": .10, "coulomb": .10}


@dataclass
class DvtRobotConfig:
    command_hz: int
    delay_s: list
    armature: list
    coulomb: list
    viscous: list
    kpos: list
    kv: list
    kff: list
    integral_rate: list
    controller: str = "position_velocity_pi"

    @property
    def delay_steps(self):
        return math.ceil(max(self.delay_s)/C.DT)

    def to_dict(self):
        return asdict(self)

    def create_servo(self, initial):
        return VelocityServo(self, initial)


def sample_dvt_robot(seed, index, *, relative_spread=RELATIVE_SPREAD):
    rng = np.random.default_rng(seed)
    axes = len(C.ARM_JOINTS)
    values = {}
    for name, nominal in (("kpos", KPOS), ("kv", KV), ("viscous", VISCOUS), ("coulomb", COULOMB)):
        spread = relative_spread[name] if index else 0.
        values[name] = (np.asarray(nominal)*rng.uniform(1.-spread, 1.+spread, axes)).tolist()
    return DvtRobotConfig(C.COMMAND_HZ, list(DELAY_S), [.04]*axes, **values,
                          kff=[1.]*axes, integral_rate=[10.]*axes)


class VelocityServo:
    """Drive native MuJoCo velocity actuators with delayed 100 Hz references."""

    def __init__(self, params, initial):
        self.kpos, self.kv = np.asarray(params.kpos), np.asarray(params.kv)
        self.kff, self.rate = np.asarray(params.kff), np.asarray(params.integral_rate)
        self.integral = np.zeros_like(self.kv)
        self.stride = round(1/(params.command_hz*C.DT))
        self.issued = tuple(np.asarray(x).copy() for x in initial)
        self.axes = np.arange(len(self.kv))
        # For each substep and axis, find the newest packet that has arrived
        # and how far to extrapolate its position and velocity.
        phase = np.arange(self.stride)[:, None]-np.asarray(params.delay_s)/C.DT
        self.packet_offset = np.floor(phase/self.stride).astype(int)
        self.age_s = (phase-self.packet_offset*self.stride)*C.DT
        count = 1-int(self.packet_offset.min())
        self.packets = np.tile(np.stack((*self.issued[:2], np.zeros_like(self.kv))), (count, 1, 1))
        self.packet = 0
        self.phase = 0

    def command(self, m, d, r, q_cmd, qd_cmd):
        v_target = self.kff*qd_cmd+self.kpos*(q_cmd-d.qpos[r.qa])
        self.increment = m.opt.timestep*self.rate*(v_target-d.qvel[r.va])
        d.ctrl[r.arm_act] = v_target+self.integral+d.qfrc_bias[r.va]/self.kv

    def step(self, m, d, r, reference):
        if self.phase == 0:
            previous_velocity = self.issued[1]
            self.issued = tuple(np.asarray(x).copy() for x in reference)
            q, qd = self.issued[:2]
            acceleration = (qd-previous_velocity)/(self.stride*C.DT)
            self.packet = (self.packet+1) % len(self.packets)
            self.packets[self.packet] = (q, qd, acceleration)
        packet = (self.packet+self.packet_offset[self.phase]) % len(self.packets)
        q, qd, acceleration = self.packets[packet, :, self.axes].T
        age = self.age_s[self.phase]
        q_cmd = q+qd*age+.5*acceleration*age**2
        qd_cmd = qd+acceleration*age
        base, base_velocity = self.issued[2:]
        self.command(m, d, r, q_cmd, qd_cmd)
        set_base_control(d, r, base, base_velocity)
        self.phase = (self.phase+1) % self.stride
        return self.issued, (q_cmd, qd_cmd, base, base_velocity)

    def integrate(self, m, d, r):
        limit = m.actuator_forcerange[r.arm_act, 1]
        torque = d.actuator_force[r.arm_act]
        allowed = (np.abs(torque) < limit-1e-6) | (torque*self.increment < 0.)
        bound = limit/self.kv
        self.integral = np.clip(self.integral+allowed*self.increment, -bound, bound)

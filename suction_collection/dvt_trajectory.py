"""Repeat a six-axis unloaded DVT path at three speeds on the same sample grid."""
from functools import lru_cache

import numpy as np

from . import config as C
from .context import context_home
from .kinematics import IK
from .model import nominal_model


TRAVEL_TIME_SCALE = (.42, .65)
# A larger excursion than the EVT context. Offsets stagger the axes, and
# the amplitudes keep the fastest round within the existing motion limits.
AMPLITUDE_RAD = (.42, .42, .42, .56, .47, .53)
PHASE_RAD = (5.1, 4.4, 1.27, 4.03, 2.21, 1.22)
CYCLES = 3
RAMP_FRACTION = .22


@lru_cache(maxsize=1)
def dvt_reference():
    ik = IK(*nominal_model())
    home = context_home(ik)
    omega = 2*np.pi*CYCLES
    weights = 1/np.asarray(C.CONTEXT_SPEEDS)
    ends = np.rint(np.cumsum(weights)/weights.sum()*C.CONTEXT_SECONDS/C.DT).astype(int)
    positions, velocities, rounds, anchors = [], [], [], []
    for name, speed, begin, end in zip(("slow", "normal", "dynamic"), C.CONTEXT_SPEEDS, np.r_[0, ends[:-1]], ends):
        u = np.arange(end-begin)/(end-begin)
        ramp = np.clip(np.minimum(u, 1.-u)/RAMP_FRACTION, 0., 1.)
        envelope = 10*ramp**3-15*ramp**4+6*ramp**5
        envelope_derivative = 30*ramp**2*(1.-ramp)**2*np.sign(.5-u)/RAMP_FRACTION
        phase = omega*u[:, None]+PHASE_RAD
        wave = np.sin(phase)
        displacement = envelope[:, None]*wave*AMPLITUDE_RAD
        velocity = (envelope_derivative[:, None]*wave+envelope[:, None]*omega*np.cos(phase))
        velocity *= np.asarray(AMPLITUDE_RAD)/((end-begin)*C.DT)
        positions.append(home+displacement)
        velocities.append(velocity)
        rounds.append({"name": name, "speed_multiplier": speed, "start_s": begin*C.DT, "end_s": end*C.DT})
        peak = int(np.argmax(np.linalg.norm(velocity, axis=1)))
        reversals = np.flatnonzero(velocity[peak:-1, 0]*velocity[peak+1:, 0] <= 0.)
        reversal = peak+int(reversals[0])+1
        anchors.extend({"round": name, "event": event, "time_s": step*C.DT}
                       for event, step in (("onset", begin), ("peak_speed", begin+peak),
                                           ("reversal", begin+reversal), ("stop", end-1)))

    q, qd = np.concatenate(positions), np.concatenate(velocities)
    qdd = np.gradient(qd, C.DT, axis=0)
    jerk = np.gradient(qdd, C.DT, axis=0)
    if (np.any(q < ik.lo) or np.any(q > ik.hi) or np.any(np.abs(qd) > C.QD_MAX)
            or np.any(np.abs(qdd) > C.QDD_MAX) or np.any(np.abs(jerk) > C.JERK_MAX)):
        raise ValueError("DVT context violates joint motion limits")
    return q, qd, {"kind": "three_speed", "duration_s": C.CONTEXT_SECONDS, "rounds": rounds, "anchors": anchors,
                   "home_rad": home.tolist(), "amplitude_rad": AMPLITUDE_RAD, "phase_rad": PHASE_RAD,
                   "cycles_per_round": CYCLES, "ramp_fraction": RAMP_FRACTION}

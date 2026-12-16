"""A common EVT unloaded path, repeated at 0.8x / 1.0x / 1.3x in 28 seconds."""
from functools import lru_cache
import numpy as np
from . import config as C
from .kinematics import IK, down
from .model import nominal_model
from .params import sample_episode


def context_episode():
    # Keep the free box and its supports well outside the excitation sweep.
    ep = sample_episode(0, "normal", "arm")
    ep.box_xy, ep.target_xy = [3., 0.], [3., 1.]
    return ep


def context_home(ik):
    return ik.solve(np.array([1.05, 0., 1.05]), down(), np.asarray(C.START_SEED))


@lru_cache(maxsize=1)
def reference():
    m, r = nominal_model()
    ik = IK(m, r)
    home = context_home(ik)
    a = np.array([.10, .08, -.08, .18, .15, .18])
    b = np.array([-.10, .04, .10, -.12, -.12, .14])
    points = np.array([home, home+a, home-a, home+b, home-b, home])
    weights = np.array([1., 1.5, 1.5, 1.5, 1.])
    total = round(C.CONTEXT_SECONDS/C.DT)
    round_ends = np.rint(np.cumsum(1/np.array(C.CONTEXT_SPEEDS)) /
                          np.sum(1/np.array(C.CONTEXT_SPEEDS))*total).astype(int)
    tables, velocities, rounds, anchors = [], [], [], []
    begin = 0
    for label, speed, end in zip(("slow", "normal", "dynamic"), C.CONTEXT_SPEEDS, round_ends):
        ends = np.rint(np.cumsum(weights)/weights.sum()*(end-begin)).astype(int)
        start = 0
        for i, stop in enumerate(ends):
            n = stop-start
            u = np.arange(n)/n
            delta = points[i+1]-points[i]
            tables.append(points[i]+(10*u**3-15*u**4+6*u**5)[:, None]*delta)
            velocities.append((30*u**2-60*u**3+30*u**4)[:, None]*delta/(n*C.DT))
            start = stop
        rounds.append({"name": label, "speed_multiplier": speed,
                       "start_s": begin*C.DT, "end_s": int(end)*C.DT})
        anchors.extend([{"round": label, "event": event, "time_s": step*C.DT}
                        for event, step in (("onset", begin), ("peak_speed", begin+ends[0]//2),
                                            ("reversal", begin+ends[0]), ("stop", int(end)-1))])
        begin = int(end)
    q, qd = np.concatenate(tables), np.concatenate(velocities)
    qdd = np.gradient(qd, C.DT, axis=0)
    jerk = np.gradient(qdd, C.DT, axis=0)
    if (np.any(q < ik.lo) or np.any(q > ik.hi) or np.any(np.abs(qd) > C.QD_MAX)
            or np.any(np.abs(qdd) > C.QDD_MAX) or np.any(np.abs(jerk) > C.JERK_MAX)):
        raise ValueError("three-speed context violates joint motion limits")
    return q, qd, {"kind": "three_speed", "duration_s": C.CONTEXT_SECONDS,
                   "rounds": rounds, "anchors": anchors, "waypoints_rad": points.tolist()}


class ContextTask:
    def __init__(self, ep, ik, checker, r, context_s, context_only, *, kind="three_speed"):
        if not context_only or context_s != C.CONTEXT_SECONDS:
            raise ValueError("three-speed context is a separate 28-second record")
        if kind == "dvt_three_speed":
            from .dvt_trajectory import dvt_reference
            self.table, self.velocity, self.context = dvt_reference()
        else:
            self.table, self.velocity, self.context = reference()
        self.q_start = self.table[0].copy()
        self.q, self.phase, self.k = self.q_start.copy(), -1, 0
        self.finished = self.lifted = self.dropped = False
        self.target = np.asarray(ep.target_xy)
        self.events = [{"time_s": 0., "event": "settle", "phase": -1}]
        self.n_settle = round(C.CONTEXT_SETTLE_S/C.DT)
        # Include the response to the final delayed command in a separate tail.
        self.n_tail = round((C.DELAY_S[1]+.5)/C.DT)
        checker.path(r, self.table)

    def update(self, contact, box_bottom, active):
        i = self.k-self.n_settle
        if i < 0:
            q, qd, phase = self.q_start, np.zeros(6), -1
        elif i < len(self.table):
            q, qd, phase = self.table[i], self.velocity[i], 0
        else:
            q, qd, phase = self.q_start, np.zeros(6), 10
            self.finished = i >= len(self.table)+self.n_tail
        if phase != self.phase:
            self.events.append({"time_s": self.k*C.DT, "event": C.PHASES[phase], "phase": phase})
        self.q, self.phase = q.copy(), phase
        self.k += 1
        return q.copy(), qd.copy(), np.zeros(3), np.zeros(3), False

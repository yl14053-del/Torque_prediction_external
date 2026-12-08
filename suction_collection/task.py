"""Per-robot contact-aware task; Cartesian paths become smooth 1 kHz tables."""
import numpy as np
from . import config as C
from .kinematics import down, rotation


def smooth(t):
    t = np.clip(t, 0., 1.)
    return 10*t**3-15*t**4+6*t**5


class Task:
    def hold_for_latency(self):
        """Finish the delayed move before observing contact/lift/release state."""
        if self.phase not in (1, 2, 3, 5, 6, 7, 9):
            return
        original = round(self.duration/C.DT)+1
        if len(self.table) < original:
            pad = original-len(self.table)
            self.table = np.r_[self.table, np.repeat(self.table[-1:], pad, axis=0)]
            self.velocity = np.r_[self.velocity, np.zeros((pad, 6))]
        n = round((getattr(self, "command_latency", 0.)+.2)/C.DT)
        self.table = np.r_[self.table, np.repeat(self.table[-1:], n, axis=0)]
        self.velocity = np.r_[self.velocity, np.zeros((n, 6))]
        self.duration += n*C.DT

    def __init__(self, ep, ik, checker=None, robot_index=None, context_s=0., context_only=False):
        self.ep, self.ik, self.checker, self.r = ep, ik, checker, robot_index
        self.context_s = context_s
        self.context_only = context_only
        if context_only and context_s <= 0:
            raise ValueError("context-only collection requires positive duration")
        self.R = down(ep.box_yaw)
        self.grasp_xy = np.asarray(ep.box_xy)+(rotation(ep.box_yaw)[:2, :2] @ ep.grasp_offset)
        self.top = C.SUPPORT_Z+ep.size[2]
        self.start = np.r_[self.grasp_xy, self.top+.18]
        self.q_start = ik.solve(self.start, self.R, np.asarray(C.START_SEED))
        self.q, self.qd = self.q_start.copy(), np.zeros(6)
        self.phase, self.elapsed, self.total_time = -1, 0., 0.
        self.table, self.velocity = self.q[None], self.qd[None]
        self.duration = 1.
        self.events = []
        self.finished = False
        self.contact_seen, self.lifted, self.dropped = False, False, False
        self.forced_off = False
        self.carry_arm = ep.motion in ("arm", "combined")
        self.target = np.asarray(ep.target_xy)
        self.press_origin = None
        self.actual_box = None
        self.actual_active = False
        self.events.append({"time_s": 0., "phase": -1, "event": "settle"})
        if checker is not None:
            errors = checker.check(robot_index, self.q)
            if errors:
                raise ValueError(f"start pose collision: {errors[:3]}")

    def _transition(self, phase):
        self.phase, self.elapsed = phase, 0.
        self.events.append({"time_s": self.total_time, "phase": phase, "event": C.PHASES[phase]})
        self.table, self.velocity = self.q[None].copy(), np.zeros((1, 6))
        e = self.ep
        duration = {0:self.context_s, 1:1., 2:1.4, 3:2., 4:.6, 5:1.7, 6:4.5, 7:1.7, 8:.5, 9:1.5, 10:1.}.get(phase, 1.)
        self.duration = duration*e.speed_scale if phase > 0 else duration
        target = None
        if phase == 1:
            target = np.r_[self.grasp_xy, self.top+.06]
        elif phase == 2:
            target = np.r_[self.grasp_xy, self.top-.001]
        elif phase == 3:
            # Start pressing from the actually reached contact reference.
            self.press_origin = self.ik.fk(self.q)[0]
            target = self.press_origin-[0, 0, e.press_depth]
        elif phase == 5:
            target = np.r_[self.grasp_xy, self.top+.22]
        elif phase == 6 and self.carry_arm:
            target = np.r_[self.target+(self.grasp_xy-e.box_xy), self.top+.22]
        elif phase == 7:
            target = np.r_[self.target+(self.grasp_xy-e.box_xy), self.top-.003]
        elif phase == 9:
            target = np.r_[self.target+(self.grasp_xy-e.box_xy), self.top+.20]
        if target is not None:
            if phase == 7 and not self.carry_arm:
                above = target.copy()
                above[2] = self.top+.22
                a, av = self.ik.segment(self.q, above, self.R, 1.7*e.speed_scale)
                b, bv = self.ik.segment(a[-1], target, self.R, self.duration)
                self.table, self.velocity = np.r_[a, b[1:]], np.r_[av, bv[1:]]
            else:
                self.table, self.velocity = self.ik.segment(self.q, target, self.R, self.duration)
            self.duration = (len(self.table)-1)*C.DT
        if phase == 6:
            self.motion_duration = self.duration
            self.duration += C.CARRY_HOLD_S
            if len(self.table) > 1:
                n_hold = round(C.CARRY_HOLD_S/C.DT)
                self.table = np.r_[self.table, np.repeat(self.table[-1:], n_hold, axis=0)]
                self.velocity = np.r_[self.velocity, np.zeros((n_hold, 6))]
        self.hold_for_latency()
        if self.checker is not None and (target is not None or phase == 6):
            qs = self.table
            if phase == 6 and len(qs) == 1:
                qs = np.repeat(qs, int(round(self.duration/C.DT))+1, axis=0)
            carried = None
            if phase in (5, 6, 7) and self.actual_box is not None and self.actual_active:
                pc, Rc, pb, Rb = self.actual_box
                carried = (Rc.T@(pb-pc), Rc.T@Rb, self.ik)
            self.checker.path(self.r, qs, allow_pad_box=True, carried=carried,
                              allow_box_support='source' if phase == 5 else 'target' if phase == 7 else False,
                              base_fn=self.base_position)

    def base_position(self, t):
        if self.phase != 6 or self.ep.motion not in ("base", "combined"):
            return np.zeros(3)
        u = np.clip(t/self.motion_duration, 0, 1)
        return smooth(2*u if u <= .5 else 2*(1-u))*np.asarray(self.ep.base_delta)

    def update(self, contact, box_bottom, active):
        if contact and not self.contact_seen:
            self.contact_seen = True
            self.events.append({"time_s": self.total_time, "event": "first_contact"})
        if (active and box_bottom > getattr(self, "lift_reference", C.SUPPORT_Z)+.025
                and not getattr(self, "source_contact", False) and not self.lifted):
            self.lifted = True
            self.events.append({"time_s": self.total_time, "event": "lifted"})
        if (self.lifted and not active and not self.dropped and
                (self.phase in (5, 6) or (self.phase == 7 and box_bottom > getattr(self, "target_height", C.SUPPORT_Z)+.01))):
            self.dropped = True
            self.events.append({"time_s": self.total_time, "event": "detached",
                                "cause": "forced_off" if self.forced_off else "contact_or_seal_lost"})
            self.forced_off = True  # do not reattach a falling box during this attempt
        # Let the descent finish its smooth deceleration after first contact.
        # Interrupting it here would jump qd_cmd to zero and create a servo impulse.
        if self.elapsed >= self.duration-1e-9:
            if self.phase == -1:
                self._transition(0 if self.context_s else 1)
            elif self.phase == 10 or (self.context_only and self.phase == 0):
                self.finished = True
            elif self.phase in (5, 6, 7) and (self.dropped or (self.phase == 5 and not self.lifted)):
                # Finish the smooth segment, then hold and record the failed grasp/drop.
                # A fallen box is dynamic; do not plan a blind delivery into its path.
                self.events.append({"time_s": self.total_time,
                                    "event": "drop_recovery" if self.dropped else "grasp_failed"})
                self.forced_off = True
                self._transition(10)
                self.duration = 2.
            else:
                if self.phase == 2 and not contact:
                    self.events.append({"time_s": self.total_time, "event": "contact_timeout"})
                self._transition(self.phase+1)
        k = min(int(round(self.elapsed/C.DT)), len(self.table)-1)
        self.q, self.qd = self.table[k].copy(), self.velocity[k].copy()
        if self.phase == 0:
            # Unloaded common reference, smooth on/off; q_start differs with workspace.
            t, T = self.elapsed, self.duration
            envelope = np.sin(np.pi*min(t/T, 1.))**2
            denv = np.pi/T*np.sin(2*np.pi*t/T)
            freq = np.array([.4, .5, .6, .7, .8, .9])
            amp = np.array([.025, .02, .02, .04, .03, .04])
            self.q = self.q_start+envelope*amp*np.sin(2*np.pi*freq*t)
            self.qd = amp*(denv*np.sin(2*np.pi*freq*t)+envelope*2*np.pi*freq*np.cos(2*np.pi*freq*t))
        base, bd = np.zeros(3), np.zeros(3)
        if self.phase == 6 and self.ep.motion in ("base", "combined"):
            # Accelerate, turn, brake, return to origin before placing.
            u = np.clip(self.elapsed/self.motion_duration, 0, 1)
            first = u <= .5
            v = u*2 if first else (1-u)*2
            base = smooth(v)*np.asarray(self.ep.base_delta)
            deriv = (30*v*v-60*v**3+30*v**4)*(2/self.motion_duration)*(1 if first else -1)
            bd = deriv*np.asarray(self.ep.base_delta)
        if self.phase == 6 and self.ep.outcome == "forced_drop" and self.elapsed > .45*self.motion_duration and not self.forced_off:
            self.forced_off = True
            self.events.append({"time_s": self.total_time, "event": "suction_forced_off"})
        suction = self.phase in (4, 5, 6, 7) and not self.forced_off
        self.elapsed += C.DT
        self.total_time += C.DT
        return self.q.copy(), self.qd.copy(), base, bd, suction

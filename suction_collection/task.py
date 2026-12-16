"""Per-robot contact-aware task; Cartesian paths become smooth 1 kHz tables."""
import numpy as np
from . import config as C
from .kinematics import down, rotation


def smooth(t):
    t = np.clip(t, 0., 1.)
    return 10*t**3-15*t**4+6*t**5


class Task:
    def _approach_clearance(self):
        timing = self.ep.suction_timing
        return .06 if timing is None else timing.approach_clearance_m

    def _begin_phase(self, phase, duration):
        self.phase, self.elapsed = phase, 0.
        self.events.append({"time_s": self.total_time, "phase": phase, "event": C.PHASES[phase]})
        self.table, self.velocity = self.q[None].copy(), np.zeros((1, 6))
        self.duration = duration*self.ep.speed_scale if phase > 0 else duration
        transfer = self.ep.pick_place_timing
        if transfer is not None:
            if phase == 7:
                self.duration *= transfer.lower_time_scale
            elif phase == 8:
                self.duration = transfer.release_s
        timing = self.ep.suction_timing
        if timing is None:
            return
        if phase == 2:
            self.duration = timing.descent_s
        elif phase == 3:
            self.press_start_s = self.total_time
            self.duration = timing.press_s
        elif phase == 4:
            self.suction_ready_since = None
            self.duration = max(0., timing.press_timeout_s-(self.total_time-self.press_start_s))

    def _move_settle_s(self):
        if self.phase in (2, 3) and self.ep.suction_timing is not None:
            return self.ep.suction_timing.settle_s
        if self.ep.pick_place_timing is not None:
            return self.ep.pick_place_timing.motion_settle_s
        return .2

    def hold_for_latency(self):
        """Finish the delayed move before observing contact/lift/release state."""
        if self.phase not in (1, 2, 3, 5, 6, 7, 9):
            return
        original = round(self.duration/C.DT)+1
        if len(self.table) < original:
            pad = original-len(self.table)
            self.table = np.r_[self.table, np.repeat(self.table[-1:], pad, axis=0)]
            self.velocity = np.r_[self.velocity, np.zeros((pad, 6))]
        n = round((getattr(self, "command_latency", 0.)+self._move_settle_s())/C.DT)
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
        self.transfer_tables = None
        self.events.append({"time_s": 0., "phase": -1, "event": "settle"})
        if checker is not None:
            errors = checker.check(robot_index, self.q)
            if errors:
                raise ValueError(f"start pose collision: {errors[:3]}")

    def _flat_placement(self, relative, box_rotation):
        half_height = np.abs(box_rotation[2])@(np.asarray(self.ep.size)/2)
        centre = np.r_[self.target, C.SUPPORT_Z+half_height+.02]
        return centre-self.R@relative

    def _plan_continuous_transfer(self):
        pc, Rc, pb, Rb = self.actual_box
        relative = Rc.T@(pb-pc)
        R_box_tool = Rc.T@Rb
        # The pad displacement during pressing differs from its airborne
        # deflection under the weight of the box and the movable pad.
        pad_mass = self.checker.m.body_mass[self.r.pad]
        gravity = np.linalg.norm(self.checker.m.opt.gravity)
        loaded_slide = (self.ep.mass+pad_mass)*gravity/C.PAD_STIFFNESS
        airborne = relative+np.array([0., 0., loaded_slide-self.pad_slide])
        start, _ = self.ik.fk(self.q)
        goal = self._flat_placement(airborne, self.R@R_box_tool)

        def positions(u):
            points = start+smooth(u)[:, None]*(goal-start)
            points[:, 2] += .11*(4*u*(1.-u))**3
            return points

        try:
            # Early trial records omitted the duration and used 2.9 seconds.
            seconds = 2.9 if self.ep.blend_transfer_s is None else self.ep.blend_transfer_s
            qs, qd = self.ik.fixed_orientation_path(self.q, self.R, positions, seconds*self.ep.speed_scale)
            i, j = np.rint((len(qs)-1)*np.array([.32, .72])).astype(int)
            self.checker.path(self.r, qs[:i+1], carried=(relative, R_box_tool, self.ik),
                              allow_pad_box=True, allow_box_support="source")
            self.checker.path(self.r, qs[i:], carried=(airborne, R_box_tool, self.ik), allow_pad_box=True)
        except ValueError as exc:
            self.events.append({"time_s": self.total_time, "event": "continuous_transfer_fallback", "reason": str(exc)})
            return None
        self.events.append({"time_s": self.total_time, "event": "continuous_transfer",
                            "motion_s": (len(qs)-1)*C.DT})
        return {5: (qs[:i+1], qd[:i+1]), 6: (qs[i:j+1], qd[i:j+1]), 7: (qs[j:], qd[j:])}

    def _transition(self, phase):
        e = self.ep
        duration = {0:self.context_s, 1:1., 2:1.4, 3:2., 4:.6, 5:1.7, 6:4.5, 7:1.7, 8:.5, 9:1.5, 10:1.}.get(phase, 1.)
        self._begin_phase(phase, duration)
        if phase == 5 and e.blend_transfer and e.outcome == "normal" and self.actual_active and self.checker is not None:
            self.transfer_tables = self._plan_continuous_transfer()
        if self.transfer_tables is not None and phase in self.transfer_tables:
            self.table, self.velocity = self.transfer_tables[phase]
            self.duration = (len(self.table)-1)*C.DT
            if phase == 7:
                self.hold_for_latency()
            return
        if phase == 8 and self.transfer_tables is not None:
            _, _, pb, Rb = self.actual_box
            gap = pb[2]-np.abs(Rb[2])@(np.asarray(e.size)/2)-C.SUPPORT_Z
            self.events.append({"time_s": self.total_time, "event": "planned_release",
                                "actual_gap_m": float(gap), "requested_gap_m": .02})
        target = None
        if phase == 1:
            target = np.r_[self.grasp_xy, self.top+self._approach_clearance()]
        elif phase == 2:
            target = np.r_[self.grasp_xy, self.top-.001]
        elif phase == 3:
            # Start pressing from the actually reached contact reference.
            self.press_origin = self.ik.fk(self.q)[0]
            target = self.press_origin-[0, 0, e.press_depth]
        elif phase == 5:
            lift_height = .14 if e.pick_place_timing is not None else .22
            target = np.r_[self.grasp_xy, self.top+lift_height]
        elif phase == 6 and self.carry_arm:
            lift_height = .14 if e.pick_place_timing is not None else .22
            target = np.r_[self.target+(self.grasp_xy-e.box_xy), self.top+lift_height]
        elif phase == 7:
            target = np.r_[self.target+(self.grasp_xy-e.box_xy), self.top-.003]
            if e.pick_place_timing is not None and self.actual_active:
                pc, Rc, pb, Rb = self.actual_box
                target = self._flat_placement(Rc.T@(pb-pc), self.R@Rc.T@Rb)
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
                faster = phase in (1, 5, 9) or (phase == 6 and e.motion == "arm")
                seconds = self.duration*e.arm_travel_time_scale if faster else self.duration
                self.table, self.velocity = self.ik.segment(self.q, target, self.R, seconds)
            self.duration = (len(self.table)-1)*C.DT
        if phase == 6:
            self.motion_duration = self.duration
            hold_s = C.CARRY_HOLD_S if e.pick_place_timing is None else e.pick_place_timing.carry_hold_s
            self.duration += hold_s
            if len(self.table) > 1:
                n_hold = round(hold_s/C.DT)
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

    def _suction_ready(self, active):
        timing = self.ep.suction_timing
        if not active or self.actual_suction_force < timing.ready_fraction*self.ep.suction_force:
            self.suction_ready_since = None
            return False
        if self.suction_ready_since is None:
            self.suction_ready_since = self.total_time
        return self.total_time-self.suction_ready_since >= timing.ready_hold_s-1e-9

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
        rapid_attach = self.phase == 4 and self.ep.suction_timing is not None
        suction_ready = rapid_attach and self._suction_ready(active)
        if self.elapsed >= self.duration-1e-9 or suction_ready:
            if self.phase == -1:
                self._transition(0 if self.context_s else 1)
            elif self.phase == 10 or (self.context_only and self.phase == 0):
                self.finished = True
            elif self.phase in (5, 6) and getattr(self, "transfer_tables", None) is not None:
                # A phase marker in the continuous move is not a stop point.
                # Let the arm reach the checked endpoint if the box detaches.
                if self.phase == 5 and not self.lifted:
                    self.forced_off = True
                self._transition(self.phase+1)
            elif self.phase in (5, 6, 7) and (self.dropped or (self.phase == 5 and not self.lifted)
                                             or (self.phase == 7 and getattr(self, "transfer_tables", None) is not None
                                                 and not self.lifted)):
                # Finish the smooth segment, then hold and record the failed grasp/drop.
                # A fallen box is dynamic; do not plan a blind delivery into its path.
                self.events.append({"time_s": self.total_time,
                                    "event": "drop_recovery" if self.dropped else "grasp_failed"})
                self.forced_off = True
                self._transition(10)
                self.duration = 2.
            elif rapid_attach:
                self.events.append({"time_s": self.total_time,
                                    "event": "suction_confirmed" if suction_ready else "suction_timeout",
                                    "press_to_event_s": self.total_time-self.press_start_s,
                                    "suction_force_N": float(self.actual_suction_force)})
                self._transition(5 if suction_ready else 10)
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
        pressing = self.phase == 3 and self.ep.suction_timing is not None
        suction = (pressing or self.phase in (4, 5, 6, 7)) and not self.forced_off
        self.elapsed += C.DT
        self.total_time += C.DT
        return self.q.copy(), self.qd.copy(), base, bd, suction

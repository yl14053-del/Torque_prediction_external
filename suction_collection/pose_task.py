"""Full top/front grasp, carry, reorient and elevated-release state machine."""
import numpy as np
from . import config as C
from .kinematics import rotation
from .pose_scene import box_rotation, face_frame, flange_down_rotation
from .task import Task, smooth


class PoseTask(Task):
    approach_offsets = (.18,)

    def __init__(self, ep, ik, checker, robot_index, context_s=0., context_only=False):
        self.ep, self.ik, self.checker, self.r = ep, ik, checker, robot_index
        self.context_s, self.context_only = context_s, context_only
        self.target, self.target_height = np.asarray(ep.target_xy), ep.layout["target_height"]
        self.source_p = np.r_[ep.box_xy, ep.layout["height"]]
        self.source_R = box_rotation(ep.layout)
        self.face, self.R, self.normal, self.face_normal_local = face_frame(
            self.source_p, self.source_R, np.asarray(ep.size), ep.layout["grasp"], ep.grasp_offset)
        self.lift_reference = self.source_p[2]-np.abs(self.source_R[2])@(np.asarray(ep.size)/2)
        self.start, self.q_start = self._start_configuration()
        self.q, self.qd = self.q_start.copy(), np.zeros(6)
        self.phase, self.elapsed, self.total_time = -1, 0., 0.
        self.table, self.velocity = self.q[None], np.zeros((1, 6))
        self.duration, self.finished = 1., False
        self.events = [{"time_s": 0., "phase": -1, "event": "settle", "grasp": ep.layout["grasp"]}]
        self.contact_seen = self.lifted = self.dropped = self.forced_off = False
        self.source_contact = True
        self.carry_arm = True
        self.actual_box, self.actual_active = None, False
        self.press_origin = None
        self.base_hold = np.zeros(3)
        self.extraction_base = np.zeros(3)
        self.base_move_start = 0.
        self.transport_base = None
        self.transport_start = 0.
        self.flange_down = ep.layout.get("place_orientation", "box_upright") == "flange_down"
        self.release_adjustments = 0

    def _start_configuration(self):
        errors = []
        for offset in self.approach_offsets:
            start = self.face+offset*self.normal
            bearing = np.arctan2(start[1], start[0])
            seeds = [np.asarray(C.START_SEED)]
            seeds += [np.array([bearing, q2, q3, q4, q5, q6])
                      for q2, q3 in ((.3, 1.8), (-.3, 1.2), (.7, .5), (1.2, 1.), (-.6, 2.))
                      for q4, q5, q6 in ((0., -.8, 0.), (0., .8, 1.57), (1., -.8, -1.57))]
            for seed in seeds:
                try:
                    q = self.ik.solve(start, self.R, seed)
                    collisions = self.checker.check(self.r, q)
                    if not collisions:
                        return start, q
                    errors.append(str(collisions[:2]))
                except ValueError as exc:
                    errors.append(str(exc))
        raise ValueError(f"no initial {self.ep.layout['grasp']} grasp IK: {errors[:2]}")

    def _relative_box(self):
        if self.actual_box is None:
            raise ValueError("actual box pose is required for loaded motion")
        pc, Rc, pb, Rb = self.actual_box
        return Rc.T@(pb-pc), Rc.T@Rb

    def _ee_for_box(self, position, R_box, relative):
        relp, relR = relative
        R = R_box@relR.T
        return np.asarray(position)-R@relp-np.r_[self.base_hold[:2], 0.], R

    def _placement_box_rotation(self, relative):
        if self.flange_down:
            return flange_down_rotation(self.ep.layout)@relative[1]
        return rotation(self.ep.layout["target_yaw"])

    def _placement_target(self):
        relative = self._relative_box()
        Rb = self._placement_box_rotation(relative)
        half_height = np.abs(Rb[2])@(np.asarray(self.ep.size)/2)
        centre = [*self.target, self.target_height+half_height+self.ep.layout["release_gap"]]
        return self._ee_for_box(centre, Rb, relative)

    def _direct_top_carry(self, p, R, seconds, relative):
        try:
            goal = self.ik.solve(np.asarray(p), R, self.q)
            qs, qd = self.ik.joint_segment(self.q, goal, seconds)
            self.checker.path(self.r, qs, base_fn=self.base_position,
                              carried=(*relative, self.ik), allow_pad_box=True)
        except ValueError:
            return None
        return qs, qd

    def _extend_arm_hold(self, steps):
        if steps <= 0:
            return
        self.table = np.r_[self.table, np.repeat(self.table[-1:], steps, axis=0)]
        self.velocity = np.r_[self.velocity, np.zeros((steps, 6))]
        self.duration += steps*C.DT

    def _finish_front_transport(self):
        steps = round(3.5*self.ep.speed_scale/C.DT)
        self.transport_start = self.duration
        if self.ep.pick_place_timing is not None and self.actual_active:
            # The arm stays in the moving chassis frame. Check the combined
            # sweep of the robot and the attached box before overlapping motion.
            self.transport_start = 0.
            extra = max(0, steps+1-len(self.table))
            qs = np.r_[self.table, np.repeat(self.table[-1:], extra, axis=0)]
            try:
                self.checker.path(self.r, qs, base_fn=self.base_position,
                                  carried=(*self._relative_box(), self.ik), allow_pad_box=True)
            except ValueError:
                self.transport_start = self.duration
            else:
                steps = extra
        self._extend_arm_hold(steps)

    def _downward_turn(self, q, p, R):
        errors = []
        time_scale = self.ep.speed_scale*self.ep.arm_travel_time_scale
        # A downward flange can require a different wrist branch, including
        # top grasps with a large target yaw. Check the entire loaded sweep.
        seeds = [np.asarray(C.START_SEED), q*np.array([1., 1., 1., -1., -1., 1.])]
        for wrist in (-1.2, 1.2):
            seed = q.copy()
            seed[3], seed[4], seed[5] = 0., wrist, 0.
            seeds.append(seed)
        goals = []
        for seed in seeds:
            try:
                goal = self.ik.solve(np.asarray(p), R, seed)
                if any(np.max(np.abs(goal-prev)) < 1e-4 for prev in goals):
                    continue
                goals.append(goal)
                # Try the direct turn, then two smooth joint-space detours.
                # Intermediate orientation is free during this airborne phase;
                # each candidate checks the entire robot + held-box sweep.
                offsets = (None, np.array([0., .25, -.35, 0., 0., 0.]),
                           np.array([0., -.25, .35, 0., 0., 0.]))
                for offset in offsets:
                    if offset is None:
                        qs, qd = self.ik.joint_segment(q, goal, 4.*time_scale)
                    else:
                        mid = np.clip((q+goal)/2+offset, self.ik.lo, self.ik.hi)
                        a, av = self.ik.joint_segment(q, mid, 2.*time_scale)
                        b, bv = self.ik.joint_segment(mid, goal, 2.*time_scale)
                        qs, qd = np.r_[a, b[1:]], np.r_[av, bv[1:]]
                    try:
                        self.checker.path(self.r, qs, base_fn=lambda t: self.base_hold,
                                          carried=(*self._relative_box(), self.ik), allow_pad_box=True)
                        return qs, qd
                    except ValueError as exc:
                        errors.append(str(exc))
            except ValueError as exc:
                errors.append(str(exc))
        raise ValueError(f"no collision-free downward wrist turn: {errors}")

    def base_position(self, t):
        if self.phase == 5 and self.ep.layout["grasp"] == "front":
            u = (t-self.base_move_start)/(2.*self.ep.speed_scale)
            return smooth(u)*self.extraction_base
        if self.phase == 6 and self.ep.layout["grasp"] == "front":
            return self.extraction_base+smooth((t-self.transport_start)/(3.5*self.ep.speed_scale))*(self.transport_base-self.extraction_base)
        return self.base_hold.copy()

    def update(self, contact, box_bottom, active):
        if (self.flange_down and self.phase == 7 and self.elapsed >= self.duration-1e-9
                and active and not self.dropped and self.release_adjustments < 2):
            gap = box_bottom-self.target_height
            if abs(gap-self.ep.layout["release_gap"]) > .01:
                # Correct the settled physical box gap after compliance changes;
                # every correction still keeps the flange normal pointing down.
                p, _ = self.ik.fk(self.q)
                p[2] += self.ep.layout["release_gap"]-gap
                R = flange_down_rotation(self.ep.layout)
                timing = self.ep.pick_place_timing
                correction_s = .8 if timing is None else timing.gap_adjustment_s
                hold_s = C.PLACE_HOLD_S if timing is None else timing.place_hold_s
                qs, qd = self.ik.segment(self.q, p, R, correction_s)
                n_hold = round((hold_s+getattr(self, "command_latency", 0.)+self._move_settle_s())/C.DT)
                self.table = np.r_[qs, np.repeat(qs[-1:], n_hold, axis=0)]
                self.velocity = np.r_[qd, np.zeros((n_hold, 6))]
                self.duration, self.elapsed = (len(self.table)-1)*C.DT, 0.
                self.checker.path(self.r, self.table, base_fn=self.base_position,
                                  carried=(*self._relative_box(), self.ik),
                                  allow_pad_box=True, allow_box_support='target')
                self.release_adjustments += 1
                self.events.append({"time_s": self.total_time, "event": "release_gap_adjustment",
                                    "actual_gap_m": float(gap)})
        # Keep the base where extraction left it throughout carry and release.
        q, qd, _, _, suction = super().update(contact, box_bottom, active)
        t = self.elapsed-C.DT
        base = self.base_position(t)
        velocity = np.zeros(3)
        if self.phase == 5 and self.ep.layout["grasp"] == "front":
            duration = 2.*self.ep.speed_scale
            u = np.clip((t-self.base_move_start)/duration, 0., 1.)
            velocity = (30*u*u-60*u**3+30*u**4)/duration*self.extraction_base
        elif self.phase == 6 and self.ep.layout["grasp"] == "front":
            duration = 3.5*self.ep.speed_scale
            u = np.clip((t-self.transport_start)/duration, 0., 1.)
            velocity = (30*u*u-60*u**3+30*u**4)/duration*(self.transport_base-self.extraction_base)
        return q, qd, base, velocity, suction

    def _transition(self, phase):
        if phase >= 6 and self.ep.layout["grasp"] == "front":
            self.base_hold = (self.transport_base if phase >= 7 and self.transport_base is not None
                              else self.extraction_base).copy()
        duration = {0:self.context_s, 1:1.2, 2:1.5, 3:1.8, 4:.6, 5:2.5,
                    6:5., 7:2.5, 8:.5, 9:1.5, 10:1.2}.get(phase, 1.)
        self._begin_phase(phase, duration)
        ep = self.ep
        timing = ep.pick_place_timing
        position, R_current = self.ik.fk(self.q)
        targets = []
        direct_carry = None
        if phase == 1:
            # Replan approach from the settled physical box, including its tilt.
            if self.actual_box is not None:
                _, _, pb, Rb = self.actual_box
                p = pb-self.r.offset
                self.face, self.R, self.normal, self.face_normal_local = face_frame(
                    p, Rb, np.asarray(ep.size), ep.layout["grasp"], ep.grasp_offset)
            targets = [(self.face+self._approach_clearance()*self.normal, self.R, self.duration)]
        elif phase == 2:
            targets = [(self.face-.001*self.normal, self.R, self.duration)]
        elif phase == 3:
            targets = [(position-ep.press_depth*self.normal, R_current, self.duration)]
        elif phase == 5:
            if ep.layout["grasp"] == "front":
                # Lift vertically, then extract with the chassis instead of
                # folding the elbow into the wrist at high reach.
                a = position+[0, 0, .14]
                targets = [(a, R_current, 1.5*ep.speed_scale)]
                direction = self.normal[:2]/np.linalg.norm(self.normal[:2])
                self.extraction_base = np.r_[.55*direction, 0.]
            else:
                lift_height = .14 if timing is not None else .22
                targets = [(position+lift_height*self.normal, R_current, self.duration)]
        elif phase == 6:
            relative = self._relative_box()
            _, _, pb, Rb_current = self.actual_box
            pb = pb-self.r.offset
            Rb = self._placement_box_rotation(relative)
            half_height = np.abs(Rb[2])@(np.asarray(ep.size)/2) if self.flange_down else ep.size[2]/2
            height = max(ep.layout["height"]+.23,
                         self.target_height+half_height+ep.layout["release_gap"]+.25)
            if ep.layout["grasp"] == "front":
                # The chassis has already cleared the source. Lower before
                # reorienting to stay away from high-reach joint limits.
                height = max(1.25, self.target_height+half_height+ep.layout["release_gap"]+.25)
                lower = np.r_[pb[:2], height]
                b = self._ee_for_box(lower, Rb_current, relative)
                c = self._ee_for_box(lower, Rb, relative)
                targets = [(*b, 1.5*ep.speed_scale), (*c, 2.*ep.speed_scale)]
                # Stop short of the final box XY so the arm can extend during
                # descent. A vertical side-grasp descent too close to the
                # shoulder reaches the wrist rotation limit on this EVT.
                preplace_xy = self.target-np.array([.25, 0.])
                self.transport_base = self.extraction_base+np.r_[preplace_xy-pb[:2], 0.]
            else:
                a = self._ee_for_box([pb[0], pb[1], height], Rb, relative)
                b = self._ee_for_box([*self.target, height], Rb, relative)
                if timing is not None and self.actual_active:
                    # End the airborne move near the placement height, with a
                    # higher route available when the loaded sweep needs it.
                    preplace_z = self.target_height+half_height+ep.layout["release_gap"]+.08
                    low = self._ee_for_box([*self.target, preplace_z], Rb, relative)
                    seconds = 3.5*ep.speed_scale*ep.arm_travel_time_scale
                    for goal in (low, b):
                        direct_carry = self._direct_top_carry(*goal, seconds, relative)
                        if direct_carry is not None:
                            break
                if direct_carry is None:
                    targets = [(*a, 1.8*ep.speed_scale), (*b, 3.5*ep.speed_scale)]
        elif phase == 7:
            # Refresh compliance/attachment transform after the carry hold.
            if self.flange_down:
                p, R = self._placement_target()
            else:
                centre = [*self.target, self.target_height+ep.size[2]/2+ep.layout["release_gap"]]
                p, R = self._ee_for_box(centre, rotation(ep.layout["target_yaw"]), self._relative_box())
            targets = [(p, R, self.duration)]
        elif phase == 8:
            _, _, pb, Rb = self.actual_box
            bottom = pb[2]-np.abs(Rb[2])@(np.asarray(ep.size)/2)
            self.events.append({"time_s": self.total_time, "event": "planned_release",
                                "requested_gap_m": ep.layout["release_gap"],
                                "actual_gap_m": float(bottom-self.target_height)})
            if self.flange_down:
                Rc = self.actual_box[1]
                tilt = float(np.rad2deg(np.arccos(np.clip(-Rc[2, 2], -1., 1.))))
                self.events[-1].update(flange_down_error_deg=tilt, place_orientation="flange_down")
                if tilt > C.PLACE_TILT_MAX_DEG:
                    raise ValueError(f"placement flange tilt {tilt:.2f} deg exceeds {C.PLACE_TILT_MAX_DEG} deg")
                if not -.002 <= bottom-self.target_height <= .102:
                    raise ValueError("physical release gap outside 0 to 10cm after placement corrections")
        elif phase == 9:
            outward = -R_current[:, 2]
            targets = [(position+.18*outward+[0, 0, .06], R_current, self.duration)]
        if direct_carry is not None:
            self.table, self.velocity = direct_carry
            self.duration = (len(self.table)-1)*C.DT
        elif targets:
            parts, velocities = [], []
            q = self.q.copy()
            for segment, (p, R, seconds) in enumerate(targets):
                if phase in (1, 5, 6, 9):
                    seconds *= ep.arm_travel_time_scale
                try:
                    if self.flange_down and phase == 6 and ep.layout["grasp"] == "front" and segment == 1:
                        qs, qd = self._downward_turn(q, p, R)
                    else:
                        try:
                            qs, qd = self.ik.segment(q, np.asarray(p), R, seconds)
                            if phase == 6:
                                # A numerically valid Cartesian IK path can
                                # still cut through the chassis or another link.
                                # Reject it here so a different wrist branch is
                                # tried before rejecting the task layout.
                                carried = (*self._relative_box(), self.ik) if self.actual_active else None
                                self.checker.path(self.r, qs, base_fn=lambda t: self.base_hold,
                                                  carried=carried, allow_pad_box=True)
                        except ValueError:
                            if not (self.flange_down and phase == 6):
                                raise
                            qs, qd = self._downward_turn(q, p, R)
                except ValueError as exc:
                    raise ValueError(f"phase {phase}, segment {segment}, target {np.asarray(p).tolist()}: {exc}") from exc
                parts.append(qs if not parts else qs[1:])
                velocities.append(qd if not velocities else qd[1:])
                q = qs[-1]
            self.table, self.velocity = np.concatenate(parts), np.concatenate(velocities)
            self.duration = (len(self.table)-1)*C.DT
        if phase == 7 and self.flange_down:
            hold_s = C.PLACE_HOLD_S if timing is None else timing.place_hold_s
            self._extend_arm_hold(round(hold_s/C.DT))
        if phase == 5 and ep.layout["grasp"] == "front":
            self.base_move_start = self.duration
            self._extend_arm_hold(round(2.*ep.speed_scale/C.DT))
        if phase == 6:
            if ep.layout["grasp"] == "front":
                self._finish_front_transport()
            self.motion_duration = self.duration
            hold_s = C.CARRY_HOLD_S if timing is None else timing.carry_hold_s
            self._extend_arm_hold(round(hold_s/C.DT))
        self.hold_for_latency()
        if targets or direct_carry is not None:
            carried = None
            if phase in (5, 6, 7) and self.actual_active:
                carried = (*self._relative_box(), self.ik)
            self.checker.path(self.r, self.table, base_fn=self.base_position,
                              carried=carried, allow_pad_box=True,
                              allow_box_support='source' if phase == 5 else 'target' if phase == 7 else False)

"""Fast DVT pick and place for the randomized top/front grasp layouts."""

import numpy as np

from . import config as C
from .kinematics import motion_rate, rotation
from .pose_scene import face_frame, flange_down_rotation
from .pose_task import PoseTask
from .task import Task, smooth


def continuous_path(joints, bases, ik):
    """Interpolate waypoints with continuous velocity and acceleration."""
    joints, bases = np.asarray(joints), np.asarray(bases)
    arm_delta = np.abs(np.diff(joints, axis=0))
    base_distance = np.linalg.norm(np.diff(bases[:, :2], axis=0), axis=1)
    seconds = np.maximum.reduce((.20*np.ones(len(arm_delta)),
                                 np.max(1.875*arm_delta/C.QD_MAX, axis=1),
                                 np.sqrt(np.max((10/np.sqrt(3))*arm_delta/C.QDD_MAX, axis=1)),
                                 np.cbrt(np.max(60*arm_delta/C.JERK_MAX, axis=1)),
                                 1.875*base_distance/.48,
                                 np.sqrt((10/np.sqrt(3))*base_distance/.90)))
    for _ in range(8):
        lengths = np.ceil(seconds/C.DT).astype(int)
        durations = lengths*C.DT
        rates = np.diff(joints, axis=0)/durations[:, None]
        slopes = np.zeros_like(joints)
        left, right = rates[:-1], rates[1:]
        np.divide(2*left*right, left+right, out=slopes[1:-1], where=left*right > 0.)
        arm, chassis = [], []
        for i, n in enumerate(lengths):
            u = np.linspace(0., 1., n+1)[:, None]
            q = (joints[i] + smooth(u)*(joints[i+1]-joints[i])
                 + durations[i]*(u*(1-u)**3*(1+3*u)*slopes[i]
                                 + u**3*(1-u)*(3*u-4)*slopes[i+1]))
            base = bases[i]+smooth(u)*(bases[i+1]-bases[i])
            arm.append(q if i == 0 else q[1:])
            chassis.append(base if i == 0 else base[1:])
        qs, bs = np.concatenate(arm), np.concatenate(chassis)
        if np.any(qs < ik.lo-1e-9) or np.any(qs > ik.hi+1e-9):
            raise ValueError("continuous interpolation exceeds joint limits")
        qd, arm_scale = motion_rate(qs)
        bd = np.gradient(bs, C.DT, axis=0)
        knots = np.r_[0, np.cumsum(lengths)]
        if arm_scale <= 1.:
            qd[[0, -1]] = bd[[0, -1]] = 0.
            return qs, qd, bs, bd, knots
        qdd = np.gradient(qd, C.DT, axis=0)
        jerk = np.gradient(qdd, C.DT, axis=0)
        rates = np.maximum.reduce((np.max(np.abs(qd)/C.QD_MAX, axis=1),
                                   np.sqrt(np.max(np.abs(qdd)/C.QDD_MAX, axis=1)),
                                   np.cbrt(np.max(np.abs(jerk)/C.JERK_MAX, axis=1))))
        seconds = durations*np.array([max(1., 1.02*np.max(rates[a:z+1]))
                                      for a, z in zip(knots[:-1], knots[1:])])
    raise ValueError("continuous path exceeds motion limits")


class DvtPoseTask(PoseTask):
    approach_offsets = (.18, .12, .08)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.front = self.ep.layout["grasp"] == "front"
        self.transfer_tables = None
        self.approach_tables = {}
        self.base_curve = None
        self.box_speed = 0.
        self.release_wait = 0.

    def base_position(self, t):
        if self.base_curve is None:
            return self.base_hold
        index = min(max(round(t/C.DT), 0), len(self.base_curve[0])-1)
        return self.base_curve[0][index]

    def _set_approach(self):
        self._begin_phase(1, 1.2)
        _, _, p, Rb = self.actual_box
        self.face, self.R, self.normal, _ = face_frame(
            p-self.r.offset, Rb, np.asarray(self.ep.size), self.ep.layout["grasp"], self.ep.grasp_offset)
        goal = self.face-.001*self.normal
        seconds = self.duration*self.ep.arm_travel_time_scale+self.ep.suction_timing.descent_s
        q, qd = self.ik.segment(self.q, goal, self.R, seconds)
        self.checker.path(self.r, q, allow_pad_box=True)
        distance = np.linalg.norm(self.ik.fk(self.q)[0]-goal)
        fractions = smooth(np.linspace(0., 1., len(q)))
        cut = np.clip(np.searchsorted(fractions, 1.-self._approach_clearance()/distance), 1, len(q)-2)
        self.approach_tables[2] = q[cut:], qd[cut:]
        self.table, self.velocity = q[:cut+1], qd[:cut+1]
        self.duration = cut*C.DT

    def _base_candidates(self):
        zero = np.zeros(3)
        if not self.front:
            return [(zero, zero)]
        normal = self.normal[:2]/np.linalg.norm(self.normal[:2])
        bearing = self.target/np.linalg.norm(self.target)
        extraction = [np.r_[distance*normal, 0.] for distance in (0., .15, .30, .50)]
        delivery = [np.r_[distance*bearing, 0.] for distance in (0., .12, .25, .42, .65)]
        delivery += [np.r_[self.target-[reach, 0.], 0.] for reach in (.55, .35, .25)]
        candidates = [(a, b) for a in extraction for b in delivery]
        candidates += [(a, a) for a in extraction[1:]]
        return sorted(candidates, key=lambda pair: np.linalg.norm(pair[0])+np.linalg.norm(pair[1]-pair[0]))

    def _arrival(self, base, relative, reference, yaw_turn):
        relp, relR = relative
        Rb = rotation(yaw_turn)@self._placement_box_rotation(relative)
        R = Rb@relR.T
        half_height = np.abs(Rb[2])@(np.asarray(self.ep.size)/2)
        gap = self.ep.layout["release_gap"]
        centre = np.r_[self.target-base[:2], self.target_height+half_height+gap]
        p = centre-R@relp
        bearing = np.arctan2(p[1], p[0])
        nominal = np.asarray(C.START_SEED)
        seeds = [reference, nominal, np.r_[bearing, nominal[1:]],
                 reference*np.array([1., 1., 1., -1., -1., 1.])]
        for wrist in (-1.2, 1.2):
            seed = reference.copy()
            seed[0], seed[3], seed[4], seed[5] = bearing, 0., wrist, 0.
            seeds.append(seed)
        for q2, q3 in ((.25, 1.9), (.8, 1.), (-.55, 2.2)):
            for wrist in (-1.2, 1.2):
                seeds.append(np.array([bearing, q2, q3, 0., wrist, 0.]))
        goals = []
        for seed in seeds:
            try:
                end = self.ik.solve(p, R, seed)
                if any(np.linalg.norm(end-goal) < .01 for goal in goals):
                    continue
                goals.append(end)
                above = self.ik.solve(p+[0., 0., .10], R, end)
            except ValueError:
                continue
            yield above, end

    def _lift(self, start, R, outward):
        escape = np.array([0., 0., 1.]) if self.front else self.normal
        lift = [self.q]
        for height in (.03, .065, .105, .145):
            target = start+height*escape
            if outward:
                horizontal = self.normal[:2]/np.linalg.norm(self.normal[:2])
                target[:2] += (outward*height+.012*smooth(height/.08))*horizontal
            try:
                lift.append(self.ik.solve(target, R, lift[-1]))
            except ValueError:
                if len(lift) < 4:
                    raise
                break
        return lift

    def _lift_candidates(self, start, R, carried):
        if not self.ep.layout.get("front_outward_lift"):
            return [self._lift(start, R, 0.)]
        # Precheck the support sweep before searching different chassis paths.
        lifts, errors = [], []
        for outward in (0., .60, .35):
            try:
                lift = self._lift(start, R, outward)
                q, _, _, _, _ = continuous_path(lift, np.zeros((len(lift), 3)), self.ik)
                duration = (len(q)-1)*C.DT
                self.checker.path(self.r, q, carried=lambda arm, t: carried(arm, t, duration),
                                  allow_pad_box=True, allow_box_support="source")
            except ValueError as exc:
                errors.append(str(exc))
            else:
                lifts.append(lift)
        if not lifts:
            raise ValueError(f"no clear front lift: {errors[-1]}")
        return lifts

    def _plan_transfer(self):
        start, R = self.ik.fk(self.q)
        relative = self._relative_box()
        relp, relR = relative
        gravity = self.checker.m.opt.gravity
        spring_load = (self.ep.mass+self.checker.m.body_mass[self.r.pad])/C.PAD_STIFFNESS
        final_rotation = self._placement_box_rotation(relative)@relR.T
        final_slide = np.clip(spring_load*(gravity@final_rotation[:, 2]), *C.PAD_TRAVEL)
        press_slide = self.pad_slide
        airborne = relp+np.array([0., 0., final_slide-press_slide]), relR

        def carried(arm, time, lift_seconds):
            _, R_arm = self.ik.fk(arm)
            slide = np.clip(spring_load*(gravity@R_arm[:, 2]), *C.PAD_TRAVEL)
            blend = smooth(time/lift_seconds)
            return relp+[0., 0., blend*(slide-press_slide)], relR, self.ik

        lifts = self._lift_candidates(start, R, carried)
        choices = ((extraction, delivery, lift) for extraction, delivery in self._base_candidates() for lift in lifts)
        zero = np.zeros(3)
        last_error = "destination IK unavailable"
        for extraction, delivery, lift in choices:
            lifted = len(lift)-1
            p_lift, _ = self.ik.fk(lift[-1])
            # An unmarked rectangular box fits the platform after either half-turn.
            end_poses = [(above, end, yaw_turn) for yaw_turn in (0., np.pi)
                         for above, end in self._arrival(delivery, airborne, lift[-1], yaw_turn)]
            if not end_poses:
                continue
            horizontal = self.normal[:2] if self.front else self.target-p_lift[:2]
            horizontal = np.r_[horizontal/np.linalg.norm(horizontal), 0.]
            routes = [] if self.front else [lift]
            route_bases = [] if self.front else [[zero]*len(lift)]
            for distance in (.14, .23):
                clear_p = p_lift+distance*horizontal
                try:
                    clear = self.ik.solve(clear_p-extraction, R, lift[-1])
                except ValueError:
                    continue
                routes.append([*lift, clear])
                route_bases.append([zero]*len(lift)+[extraction])
                if self.front:
                    # Turn after bringing a high side grasp lower when necessary.
                    clear_p[2] = max(1.16, min(clear_p[2]-.10, 1.35))
                    try:
                        lower = self.ik.solve(clear_p-extraction, R, clear)
                    except ValueError:
                        continue
                    routes.append([*lift, clear, lower])
                    route_bases.append([zero]*len(lift)+[extraction, extraction])
            for route, bases in zip(routes, route_bases):
                for above, end, yaw_turn in end_poses:
                    try:
                        q, qd, b, bd, knots = continuous_path([*route, above, end],
                                                             [*bases, delivery, delivery], self.ik)
                        lift_end, clear_end, descent = knots[lifted], knots[len(route)-1], knots[-2]

                        for first, last, support in ((0, lift_end, "source"), (lift_end, descent, False),
                                                     (descent, len(q)-1, "target")):
                            def base_at(t):
                                return b[first+round(t/C.DT)]

                            def box_at(arm, t):
                                return carried(arm, t+first*C.DT, lift_end*C.DT)

                            self.checker.path(self.r, q[first:last+1], base_fn=base_at, carried=box_at,
                                              allow_pad_box=True, allow_box_support=support)
                    except ValueError as exc:
                        last_error = str(exc)
                        continue
                    distance = np.linalg.norm(extraction)+np.linalg.norm(delivery-extraction)
                    self.events.append({"time_s": self.total_time, "event": "continuous_transfer",
                                        "motion_s": (len(q)-1)*C.DT, "base_translation_m": float(distance),
                                        "placement_half_turn": bool(yaw_turn)})
                    self.transport_base = delivery
                    self.release_rotation = rotation(yaw_turn)@flange_down_rotation(self.ep.layout)
                    return {phase: (q[a:z+1], qd[a:z+1], b[a:z+1], bd[a:z+1])
                            for phase, a, z in ((5, 0, clear_end), (6, clear_end, descent), (7, descent, len(q)-1))}
        raise ValueError(f"no continuous {self.ep.layout['grasp']} transfer: {last_error}")

    def _transition(self, phase):
        if phase == 1:
            self._set_approach()
            return
        if phase == 2:
            self._begin_phase(phase, 0.)
            self.table, self.velocity = self.approach_tables[phase]
            self.duration = (len(self.table)-1)*C.DT
            self.hold_for_latency()
            return
        if phase == 5:
            self.transfer_tables = self._plan_transfer()
        if phase in (5, 6, 7):
            self._begin_phase(phase, 0.)
            self.table, self.velocity, base, base_velocity = self.transfer_tables[phase]
            self.duration = self.motion_duration = (len(self.table)-1)*C.DT
            self.base_curve = base, base_velocity
            if phase == 7:
                self.base_hold = self.extraction_base = self.transport_base
                self.hold_for_latency()
            return
        self.base_curve = None
        super()._transition(phase)

    def update(self, contact, box_bottom, active):
        if self.phase == 7 and self.elapsed >= self.duration-1e-9 and self.lifted and active:
            gap = box_bottom-self.target_height
            error = self.ep.layout["release_gap"]-gap
            _, R, _, _ = self.actual_box
            down = np.rad2deg(np.arccos(np.clip(-R[2, 2], -1., 1.)))
            if self.box_speed > .08 and self.release_wait < .14:
                self.duration += C.DT
                self.release_wait += C.DT
            elif (abs(error) > .012 or (self.flange_down and down > C.PLACE_TILT_MAX_DEG)
                  or not -.002 <= gap <= .102) and not self.release_adjustments:
                p, target_R = self.ik.fk(self.q)
                p[2] += error
                if self.flange_down:
                    target_R = self.release_rotation
                self.table, self.velocity = self.ik.segment(self.q, p, target_R,
                                                            self.ep.pick_place_timing.gap_adjustment_s)
                self.checker.path(self.r, self.table, base_fn=self.base_position,
                                  carried=(*self._relative_box(), self.ik), allow_pad_box=True,
                                  allow_box_support="target")
                self.base_curve = None
                self.duration, self.elapsed = (len(self.table)-1)*C.DT, 0.
                self.hold_for_latency()
                self.release_adjustments += 1
                self.events.append({"time_s": self.total_time, "event": "release_gap_adjustment",
                                    "actual_gap_m": float(gap)})
            elif (self.box_speed > .08 or abs(error) > .020 or (self.flange_down and down > C.PLACE_TILT_MAX_DEG)
                  or not -.002 <= gap <= .102):
                raise ValueError(f"release pose did not settle: gap {gap:.3f} m, box speed {self.box_speed:.3f} m/s")
        q, qd, _, _, suction = Task.update(self, contact, box_bottom, active)
        t = self.elapsed-C.DT
        base = self.base_position(t)
        if self.base_curve is None:
            return q, qd, base, np.zeros(3), suction
        speed = self.base_curve[1][min(max(round(t/C.DT), 0), len(self.base_curve[1])-1)]
        return q, qd, base, speed, suction

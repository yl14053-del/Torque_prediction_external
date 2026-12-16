"""Collision-checked joint references for unloaded calibration and cube pushing."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from . import config as C
from .config import Phase


def smooth(u):
    return u**3 * (10. + u * (-15. + 6. * u))


@dataclass
class Reference:
    q: np.ndarray
    qd: np.ndarray
    grip: np.ndarray
    phase: np.ndarray
    anchors: np.ndarray | None = None


class Planner:
    def __init__(self, model, index):
        self.model = model
        self.r = index
        self.data = mujoco.MjData(model)
        self.bounds = (C.JOINT_LOWER, C.JOINT_UPPER)
        self.parts = []
        self.q = C.CANDY_RIGHT.copy()
        self.down = self.pose(C.VERTICAL_RIGHT)[1]

    def pose(self, q):
        self.data.qpos[self.r.qpos] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.r.tcp].copy(), self.data.site_xmat[self.r.tcp].reshape(3, 3).copy()

    def _solve(self, p, R, current):
        def residual(q):
            xyz, actual = self.pose(q)
            rotation = Rotation.from_matrix(R.T @ actual).as_rotvec()
            return np.r_[xyz - p, .12 * rotation, .0003 * (q - current)]

        q = least_squares(residual, current, bounds=self.bounds, gtol=1e-11, max_nfev=60).x
        error = residual(q)
        if np.linalg.norm(error[:3]) > .0005 or np.linalg.norm(error[3:6]) > .12 * np.deg2rad(.5):
            raise ValueError(f"unreachable TCP waypoint {p.round(4).tolist()}")
        return q

    def _add(self, q, phase, grip):
        self.parts.append((q, int(phase), grip))
        self.q = q[-1].copy()

    def hold(self, seconds, phase, grip):
        self._add(np.repeat(self.q[None], round(seconds / C.DT), axis=0), phase, grip)

    def joint_move(self, goal, seconds, phase, grip=0.):
        n = round(seconds / C.DT)
        self._add(self.q + smooth(np.arange(1, n + 1)[:, None] / n) * (goal - self.q), phase, grip)

    def line(self, point, yaw_from, yaw_to, seconds, phase, grip=0.):
        def orientation(t):
            yaw = np.deg2rad((1. - t) * yaw_from + t * yaw_to)
            return Rotation.from_rotvec([0., 0., yaw]).as_matrix() @ self.down

        self._line(point, orientation, abs(yaw_to - yaw_from), seconds, phase, grip)

    def pose_line(self, point, rotation, seconds, phase, grip=0.):
        _, start = self.pose(self.q)
        distance_deg = np.rad2deg(Rotation.from_matrix(start.T @ rotation).magnitude())
        interpolate = Slerp([0., 1.], Rotation.from_matrix([start, rotation]))
        self._line(point, lambda t: interpolate(t).as_matrix(), distance_deg, seconds, phase, grip)

    def _line(self, point, orientation, rotation_deg, seconds, phase, grip):
        start = self.pose(self.q)[0]
        p = np.asarray(point)
        count = max(2, int(np.ceil(np.linalg.norm(p - start) / .004)), int(np.ceil(rotation_deg / 2.)))
        u = np.linspace(0., 1., count + 1)
        knots = [self.q]
        for t in u[1:]:
            knots.append(self._solve(start + t * (p - start), orientation(t), knots[-1]))
        spline = PchipInterpolator(u, np.array(knots))
        t = np.linspace(0., 1., 201)
        du = (30. * t**2 * (1. - t)**2)[:, None]
        minimum = np.max(np.abs(spline.derivative()(smooth(t)) * du) / C.QD_MAX)
        seconds = max(seconds, 1.04 * minimum)
        n = round(seconds / C.DT)
        for _ in range(3):
            samples = spline(smooth(np.arange(n + 1) / n))
            speed_ratio = np.max(np.abs(np.diff(samples, axis=0)) / (C.DT * C.QD_MAX))
            if speed_ratio <= 1.:
                self._add(samples[1:], phase, grip)
                return
            n = int(np.ceil(n * 1.04 * speed_ratio))
        raise ValueError(f"could not time {phase.name} within the per-joint speed bound")

    def episode(self, task):
        if task.stand_height:
            return self.horizontal_episode(task)
        x, y = task.pick_xy
        yaw = 90. + task.cube_yaw_deg
        closed = C.CLOSE_SLIDE
        height = C.TABLE_TOP + .080
        contact_x = task.touch_x

        self.hold(C.SETTLE_S, Phase.SETTLE, 0.)
        self.joint_move(C.VERTICAL_RIGHT, 3.6, Phase.LEAVE_HOME)
        self.line([x, y, .885], 0., yaw, 1.4, Phase.APPROACH)
        self.line([x, y, C.TABLE_TOP + C.CUBE_HALF], yaw, yaw, 1.6, Phase.DESCEND)
        self.hold(.55, Phase.CLOSE, closed)
        self.line([x, y, height], yaw, yaw, 1.1, Phase.LIFT, closed)
        self.hold(1., Phase.HOLD_PAYLOAD, closed)
        self.line([contact_x - .008, y, height], yaw, yaw, .9, Phase.APPROACH_OBSTACLE, closed)
        self.line([contact_x + C.PUSH_DISTANCE, y, height], yaw, yaw, 1.6, Phase.PUSH, closed)
        self.hold(.35, Phase.HOLD_PUSH, closed)
        self.line([x, y, height], yaw, yaw, 1.15, Phase.RETRACT, closed)
        self.line([x, y, C.TABLE_TOP + C.CUBE_HALF + .002], yaw, yaw, 1.15, Phase.PLACE, closed)
        self.hold(.55, Phase.RELEASE, 0.)
        self.line([x, y, .885], yaw, yaw, 1.1, Phase.WITHDRAW)
        self.line(self.pose(C.VERTICAL_RIGHT)[0], yaw, 0., 1.3, Phase.WITHDRAW)
        self.joint_move(C.CANDY_RIGHT, 3.6, Phase.RETURN_HOME)
        self.hold(.6, Phase.END, 0.)
        return self.finish()

    def horizontal_episode(self, task):
        yaw = np.deg2rad(task.cube_yaw_deg)
        approach = np.array([np.cos(yaw), np.sin(yaw), 0.])
        closing = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        rotation = np.column_stack(([0., 0., -1.], -approach, closing))
        pick = np.array([*task.pick_xy, task.support_z + C.CUBE_HALF])
        pregrasp = pick - [C.HORIZONTAL_PREGRASP_BACK_M, 0., 0.]
        self.q = self._solve(pregrasp, rotation, C.CANDY_RIGHT)
        start_q = self.q.copy()
        carry = pick + [0., 0., C.HORIZONTAL_LIFT_M]
        before_contact = np.array([task.touch_x - .012, task.pick_y, carry[2]])
        pushed = np.array([task.forward_x, task.pick_y, carry[2]])
        if not carry[0] < before_contact[0] < pushed[0]:
            raise ValueError("the obstacle lies outside the forward approach and push segment")
        closed = C.CLOSE_SLIDE

        self.hold(C.SETTLE_S, Phase.SETTLE, 0.)
        self.pose_line(pick, rotation, 1.3, Phase.SIDE_APPROACH)
        self.hold(.55, Phase.CLOSE, closed)
        self.pose_line(carry, rotation, 1.1, Phase.LIFT, closed)
        self.hold(.85, Phase.HOLD_PAYLOAD, closed)
        self.pose_line(before_contact, rotation, 1.1, Phase.APPROACH_OBSTACLE, closed)
        self.pose_line(pushed, rotation, max(1.65, (task.forward_x - before_contact[0]) / .07), Phase.PUSH, closed)
        self.hold(.35, Phase.HOLD_PUSH, closed)
        retreat = carry + [task.transfer_x_offset_m, 0., 0.]
        self.pose_line(retreat, rotation, max(1.4, (pushed[0] - retreat[0]) / .10), Phase.RETRACT, closed)
        if task.transfer_y is not None:
            lateral = retreat.copy()
            lateral[1] = task.transfer_y
            seconds = max(1., abs(task.transfer_y - task.pick_y) / .075)
            lateral_rotation = Rotation.from_euler("y", task.transfer_pitch_deg, degrees=True).as_matrix() @ rotation
            seconds = max(seconds, abs(task.transfer_pitch_deg) / 45.)
            transfer_start = self.q.copy()
            self.pose_line(lateral, lateral_rotation, seconds, Phase.LATERAL_TRANSFER, closed)
            transfer_path = self.parts[-1][0]
            if task.drop_fraction is None:
                self.hold(.5, Phase.HOLD_LATERAL, closed)
            else:
                self.parts.pop()
                progress = smooth(np.arange(1, len(transfer_path) + 1) / len(transfer_path))
                split = min(int(np.searchsorted(progress, task.drop_fraction)), len(transfer_path) - 1)
                self._add(transfer_path[:split], Phase.LATERAL_TRANSFER, closed)
                self._add(transfer_path[split:], Phase.DROP_LATERAL, 0.)
                self.hold(.8, Phase.HOLD_DROP, 0.)
            # Reverse the verified joint path. Re-solving the reverse Cartesian
            # path can pick a different wrist configuration after a large tilt.
            return_grip = closed if task.drop_fraction is None else 0.
            self._add(np.vstack((transfer_path[-2::-1], transfer_start)), Phase.LATERAL_RETURN, return_grip)
            if task.transfer_x_offset_m:
                self.pose_line(carry, rotation, max(.9, task.transfer_x_offset_m / .10), Phase.RETRACT, return_grip)
        if task.drop_fraction is None:
            self.pose_line(pick + [0., 0., .004], rotation, 1.1, Phase.PLACE, closed)
            self.hold(.55, Phase.RELEASE, 0.)
            self.pose_line(pregrasp + [0., 0., .004], rotation, 1.2, Phase.WITHDRAW)
            self.pose_line(pregrasp, rotation, .5, Phase.RETURN_HOME)
        else:
            self.pose_line(pregrasp + [0., 0., C.HORIZONTAL_LIFT_M], rotation, 1.2, Phase.WITHDRAW)
            self.pose_line(pregrasp, rotation, 1.1, Phase.RETURN_HOME)
        self.joint_move(start_q, .5, Phase.RETURN_HOME)
        self.hold(.6, Phase.END, 0.)
        return self.finish(task=task)

    def context(self, name):
        self.hold(C.SETTLE_S, Phase.SETTLE, 0.)
        seconds = C.CONTEXTS[name]
        n = round(seconds / C.DT)
        t = np.arange(1, n + 1) * C.DT
        anchors = None
        if name.startswith("multisine"):
            rng = np.random.default_rng(0)
            omega = 2. * np.pi * rng.uniform(.40, 1.45, (3, 7))
            phi = rng.uniform(0., 2. * np.pi, (3, 7))
            amplitude = np.array([.072, .065, .072, .060, .090, .075, .095])
            envelope = smooth(np.clip(np.minimum(t, seconds - t) / .55, 0., 1.))
            offset = np.sin(t[:, None, None] * omega + phi).mean(axis=1) * amplitude
            self._add(C.CANDY_RIGHT + envelope[:, None] * offset, Phase.CONTEXT, 0.)
        else:
            profile = np.array([.23, -.17, .17, .16, -.16, .18, -.18])
            # Continuous out-and-back movements about Candy, repeated at three
            # speed multipliers with enough distance to excite all seven joints.
            speeds = np.array([.8, 1., 1.3])
            ends = np.r_[0, np.rint(np.cumsum(1. / speeds) / np.sum(1. / speeds) * n).astype(int)]
            events = []
            for a, b in zip(ends, ends[1:]):
                u = np.arange(1, b - a + 1) / (b - a)
                # Two full oscillations with stationary start and finish.
                fade = smooth(np.clip(np.minimum(u, 1. - u) / .18, 0., 1.))
                q = C.CANDY_RIGHT + (fade * np.sin(4. * np.pi * u))[:, None] * profile
                self._add(q, Phase.CONTEXT, 0.)
                for fraction in (.045, .25, .375, .95):
                    events.append(round((a + fraction * (b - a)) / C.STRIDE))
            anchors = np.array(events, dtype=np.int32)
        return self.finish(anchors)

    def finish(self, anchors=None, *, task=None):
        q = np.concatenate([part[0] for part in self.parts])
        phase = np.repeat([part[1] for part in self.parts], [len(part[0]) for part in self.parts])
        grip = np.repeat([part[2] for part in self.parts], [len(part[0]) for part in self.parts])
        qd = np.gradient(q, C.DT, axis=0)
        self.check(q, qd, grip, phase, task)
        return Reference(q, qd, grip, phase, anchors)

    def check(self, q, qd, grip, phase, task):
        if (q < C.JOINT_LOWER - 1e-8).any() or (q > C.JOINT_UPPER + 1e-8).any():
            raise ValueError("reference exceeds a joint limit")
        if np.any(C.WRIST_RATIO * np.abs(q[:, 5]) + np.abs(q[:, 6]) > C.WRIST_LIMIT):
            raise ValueError("reference exceeds the J6/J7 coupled wrist limit")
        if (np.abs(qd) > C.QD_MAX).any():
            raise ValueError("reference exceeds the per-joint speed bound")
        m, d, r = self.model, self.data, self.r
        carrying = (Phase.LIFT, Phase.HOLD_PAYLOAD, Phase.APPROACH_OBSTACLE,
                    Phase.PUSH, Phase.HOLD_PUSH, Phase.RETRACT) + C.LATERAL_PHASES
        finger_contact = (Phase.CLOSE, Phase.PLACE, Phase.RELEASE)
        mocap = m.body_mocapid[r.obstacle] if task is not None and r.obstacle >= 0 else -1
        if mocap >= 0:
            obstacle_start_x = d.mocap_pos[mocap, 0].copy()
        for k in range(0, len(q), 10):
            d.qpos[r.qpos] = q[k]
            d.qpos[r.finger_qpos] = grip[k]
            current = Phase(phase[k])
            if mocap >= 0 and current in (Phase.PUSH, Phase.HOLD_PUSH):
                # Check reach against the advancing contact face. The obstacle
                # remains a free body in the corresponding physics run.
                mujoco.mj_kinematics(m, d)
                advance = max(0., d.site_xpos[r.tcp, 0] - task.touch_x)
                d.mocap_pos[mocap, 0] = obstacle_start_x + advance
            mujoco.mj_fwdPosition(m, d)
            for contact in d.contact:
                bodies = m.geom_bodyid[contact.geom]
                if not r.robot_bodies[bodies].any():
                    continue
                if r.cube in bodies:
                    # The planning cube stays at the pickup site while the
                    # simulated cube travels with the gripper during transport.
                    if current in carrying or (current in finger_contact and np.isin(bodies, r.finger_bodies).any()):
                        continue
                if (r.obstacle in bodies and r.tool_bodies[bodies].any()
                        and current in (Phase.APPROACH_OBSTACLE, Phase.PUSH, Phase.HOLD_PUSH, Phase.RETRACT)):
                    continue
                names = [m.body(int(body)).name for body in bodies]
                raise ValueError(f"reference collision during {current.name} at {k*C.DT:.3f} s: "
                                 f"{names[0]} / {names[1]} ({contact.dist:.4g} m)")

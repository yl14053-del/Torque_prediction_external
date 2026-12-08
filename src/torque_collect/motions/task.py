"""Pick-and-place command tables (plan section 4).

The planner writes per-robot 1 kHz tables (q, qd, gripper command, phase) that cover the
whole episode including the unrecorded settle time. Global step k indexes every table.

* Calibration and the forward move are shared. Phases 2-10 follow each cube placement.
* After phase 10 each robot's ending (A/B/C) is planned from its own cube's actual pose.
Cartesian segments are min-jerk in position and yaw; every 1 ms point is solved by the
dense DLS IK warm-started from the previous point. The key pose at the end of every
segment is also solved by the existing teleop IK as a branch check.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .. import config as C
from ..ik import DenseIK, KeyPoseIK, tcp_rot
from ..params import CubePlacement, SceneParams
from .collision import CollisionChecker
from .air_pick import plan_air_pick
from .context import sample_context

IDLE = 99
SETTLE = -1


class PlanError(RuntimeError):
    pass


@dataclass
class Pose:
    pos: np.ndarray
    yaw: float

    def to_list(self) -> list[float]:
        return [*map(float, self.pos), float(self.yaw)]


def min_jerk(n: int) -> np.ndarray:
    s = np.arange(1, n + 1) / n
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def wrap_quarter(yaw: float) -> float:
    """Cube yaw is defined modulo 90 deg; return the representative in [-45, 45) deg."""
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def cube_grasp_yaw(quat: np.ndarray) -> tuple[float, float]:
    """Yaw for a top grasp of a (possibly tipped) cube, and its tilt from upright (rad)."""
    w, x, y, z = quat
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    up = int(np.argmax(np.abs(R[2])))  # cube axis closest to vertical
    side = R[:, (up + 1) % 3]
    return wrap_quarter(float(np.arctan2(side[1], side[0]))), float(np.arccos(min(1.0, abs(R[2, up]))))


@dataclass
class Tables:
    q: np.ndarray  # (N, n_total, 6)
    qd: np.ndarray
    grip: np.ndarray  # (N, n_total)
    phase: np.ndarray  # (N, n_total) int

    def write(self, robots: int | slice, start: int, segments: list) -> int:
        for pid, q, grip in segments:
            end = start + len(q)
            self.q[robots, start:end] = q
            self.grip[robots, start:end] = grip
            self.phase[robots, start:end] = pid
            start = end
        return start


@dataclass
class TaskPlanner:
    scene: SceneParams
    ik: DenseIK
    key_ik: KeyPoseIK | None
    checker: CollisionChecker | None
    context_s: float
    rng: np.random.Generator
    dt: float = C.SIM["dt"]
    context_only: bool = False
    # filled in by plan_common()
    q_start: np.ndarray = field(init=False)
    pose_start: Pose = field(init=False)
    retreat_poses: list[Pose] = field(init=False, default_factory=list)
    context: dict | None = field(init=False, default=None)
    n_settle: int = field(init=False)
    k_end_common: int = field(init=False)
    n_total: int = field(init=False)
    key_poses: list = field(init=False, default_factory=list)
    endings_planned: list = field(init=False, default_factory=list)
    context_rejected: int = field(init=False, default=0)

    # ------------------------------------------------------------------ helpers
    def steps(self, pid: int) -> int:
        return int(round(C.TASK["phases"][pid][1] * self.scene.speed / self.dt))

    @property
    def cz(self) -> float:  # TCP height that holds the cube resting on the table (TCP = cube centre)
        return C.SCENE["table_top_z"] + C.SCENE["cube_half"]

    def _segment(self, q0: np.ndarray, a: Pose, b: Pose, n: int) -> np.ndarray:
        if np.allclose(a.pos, b.pos) and np.isclose(a.yaw, b.yaw):
            return np.repeat(q0[None], n, 0)
        out = np.empty((n, 6))
        q = q0
        worst = 0.0
        for i, s in enumerate(min_jerk(n)):
            q, err = self.ik.solve(a.pos + (b.pos - a.pos) * s, tcp_rot(a.yaw + (b.yaw - a.yaw) * s), q)
            worst = max(worst, err)
            out[i] = q
        if worst > 1e-5:
            raise PlanError(f"dense IK did not converge ({worst:.1e})")
        return out

    def _key_check(self, label: str, pose: Pose, q_dense: np.ndarray, seed: np.ndarray) -> np.ndarray:
        """Check the dense solution independently and return the verifying solver's solution."""
        rec = {"label": label, "pose": pose.to_list(), "q_dense": q_dense.tolist()}
        q_key = q_dense
        if self.key_ik is not None:
            q_key, err = self.key_ik.solve(pose.pos, tcp_rot(pose.yaw), seed)
            diff = float(np.abs(q_key - q_dense).max())
            rec.update(q_key=q_key.tolist(), key_err=err, key_vs_dense_rad=diff)
            if not (err <= 5e-3 and diff <= C.IK["key_branch_tol"]):
                raise PlanError(f"key pose {label}: teleop IK err {err:.1e}, differs from dense by {diff:.3f} rad")
        if self.checker is not None and not self.checker.free(q_dense):
            rec["collisions"] = self.checker.names(q_dense)
        self.key_poses.append(rec)
        return q_key

    def _run(self, segments: list, q0: np.ndarray, pose0: Pose, tag: str, *,
             verify_via_midpoint: bool = False) -> tuple[list, Pose]:
        """segments: (phase_id, target Pose or None (= hold), gripper cmd). Returns [(pid, q, grip)]."""
        out, q, pose = [], q0, pose0
        for pid, target, grip in segments:
            n = self.steps(pid)
            target = pose if target is None else target
            qs = self._segment(q, pose, target, n)
            if target is not pose:
                label = f"{tag}{C.phase_name(pid)}"
                try:
                    self._key_check(label, target, qs[-1], q)
                except PlanError:
                    if not verify_via_midpoint:
                        raise
                    # A large XY/yaw move can send a one-shot IK to a different branch.
                    # Check both halves using the teleop solver's own seed at the midpoint.
                    mid = (n - 1) // 2
                    s = min_jerk(n)[mid]
                    waypoint = Pose(pose.pos + s * (target.pos - pose.pos), pose.yaw + s * (target.yaw - pose.yaw))
                    q_mid = self._key_check(f"{label}/mid", waypoint, qs[mid], q)
                    self._key_check(label, target, qs[-1], q_mid)
            out.append((pid, qs, grip))
            q, pose = qs[-1], target
        return out, pose

    def _first_pick(self, placement: CubePlacement, q: np.ndarray, forward: Pose, tag: str,
                    press_r: float) -> tuple[list, Pose]:
        op, cl = C.ROBOT["gripper_open"], C.ROBOT["gripper_closed"]
        above, carry = self.cz + C.TASK["above"], self.cz + C.TASK["carry"]

        def pose(xy: list[float], z: float, yaw: float) -> Pose:
            return Pose(np.array([*xy, z]), wrap_quarter(yaw))

        pick, pick_yaw = placement.cube_xy, placement.cube_yaw
        place, place_yaw = placement.target_xy, placement.target_yaw
        return self._run([
            (2, pose(pick, above, pick_yaw), op),
            (3, pose(pick, self.cz, pick_yaw), op),
            (4, None, cl),
            (5, pose(pick, carry, pick_yaw), cl),
            (6, pose(place, carry, place_yaw), cl),
            (7, pose(place, self.cz - press_r, place_yaw), cl),
            (8, None, cl),
            (9, None, op),
            (10, pose(place, above, place_yaw), op),
        ], q, forward, tag, verify_via_midpoint=self.scene.cube_placements is not None)

    # ------------------------------------------------------------------ through the first release (phases 0-10)
    def plan_common(self, n_robots: int) -> Tables:
        S, T = self.scene, C.TASK
        top, op = C.SCENE["table_top_z"], C.ROBOT["gripper_open"]
        q_seed = np.asarray(C.ROBOT["start_q"], float)
        p_seed, _ = self.ik.fk(q_seed)
        self.pose_start = Pose(np.array([p_seed[0], p_seed[1], top + T["start_above_table"]]), 0.0)
        self.q_start, err = self.ik.solve(self.pose_start.pos, tcp_rot(0.0), q_seed)
        if err > 1e-6:
            raise PlanError("start pose IK failed")
        self._key_check("start", self.pose_start, self.q_start, q_seed)

        self.n_settle = int(round(C.SIM["settle_s"] / self.dt))
        parts: list = [(SETTLE, np.repeat(self.q_start[None], self.n_settle, 0), op)]
        if self.context_s > 0:
            if S.context_motion == "air_pick":
                qs, self.context = plan_air_pick(self.ik, self.checker, self.q_start, self.context_s, self.dt,
                                                 repeats=S.air_pick_repeats, fixed_speeds=S.air_pick_fixed_speeds,
                                                 rescale_fixed_speeds=self.context_only)
            else:
                rng = np.random.default_rng(C.CONTEXT_REFERENCE_SEED) if self.context_only else self.rng
                duration = C.CONTEXT["duration_s"] if self.context_only else self.context_s
                motion, self.context_rejected = sample_context(rng, self.q_start, duration, self.checker)
                motion = replace(motion, duration=self.context_s)
                self.context = motion.to_dict()
                n_ctx = int(round(self.context_s / self.dt))
                qs, _ = motion.sample(np.arange(1, n_ctx + 1) * self.dt)
                qs[-1] = self.q_start
                if self.context_only:
                    if np.any(np.abs(np.diff(qs, axis=0)).max(axis=0) / self.dt > C.ROBOT["qd_max"]):
                        raise PlanError("multisine reference exceeds joint speed ratings")
                    if self.checker is not None and not self.checker.path_free(qs[::10]):
                        raise PlanError("multisine reference violates the calibration clearance")
            parts.append((0, qs, op))

        if self.context_only:
            self.n_total = sum(len(q) for _, q, _ in parts)
            self.k_end_common = self.n_total
            tabs = Tables(q=np.empty((n_robots, self.n_total, 6)),
                          qd=np.zeros((n_robots, self.n_total, 6)),
                          grip=np.empty((n_robots, self.n_total)),
                          phase=np.empty((n_robots, self.n_total), int))
            tabs.write(slice(None), 0, parts)
            tabs.qd[:] = np.gradient(tabs.q[0], self.dt, axis=0)
            tabs.qd[:, :self.n_settle + 1] = 0.0
            return tabs

        fwd = Pose(self.pose_start.pos + np.array([0.0, -S.forward_d, 0.0]), 0.0)
        forward, _ = self._run([(1, fwd, op)], self.q_start, self.pose_start, "")
        parts.extend(forward)
        self.k_end_common = sum(len(q) for _, q, _ in parts) + sum(self.steps(pid) for pid in range(2, 11))

        n_end = sum(self.steps(p) for p in T["endings"]["A"])
        self.n_total = self.k_end_common + n_end + int(round(T["tail_s"] / self.dt))
        N = n_robots
        tabs = Tables(q=np.empty((N, self.n_total, 6)), qd=np.zeros((N, self.n_total, 6)),
                      grip=np.empty((N, self.n_total)), phase=np.full((N, self.n_total), IDLE, int))
        k_pick = tabs.write(slice(None), 0, parts)
        shared = S.cube_placements is None and S.press_distances is None
        self.retreat_poses = []
        for i in range(1 if shared else N):
            rows = slice(None) if shared else i
            tag = "" if shared else f"r{i}/"
            segments, end_pose = self._first_pick(S.placement(i), tabs.q[i, k_pick - 1], fwd, tag, S.press(i))
            k = tabs.write(rows, k_pick, segments)
            self.retreat_poses.extend([end_pose] * (N if shared else 1))
            tabs.q[rows, k:] = tabs.q[i, k - 1]
            tabs.grip[rows, k:] = op
            tabs.qd[rows, :k] = np.gradient(tabs.q[i, :k], self.dt, axis=0)
        tabs.qd[:, : self.n_settle + 1] = 0.0
        return tabs

    # ------------------------------------------------------------------ endings (phases 11-19)
    def plan_ending(self, tabs: Tables, i: int, kind: str, cube_pos: np.ndarray, cube_quat: np.ndarray) -> dict:
        """Plan robot i's ending from its cube pose (base frame), write it into the tables."""
        T, S = C.TASK, self.scene
        op, cl = C.ROBOT["gripper_open"], C.ROBOT["gripper_closed"]
        cz = self.cz
        k0 = self.k_end_common
        q0 = tabs.q[i, k0 - 1].copy()
        pose0 = self.retreat_poses[i]
        yaw_g, tilt = cube_grasp_yaw(cube_quat)
        info = {"ending": kind, "executed": kind, "cube_pos_at_plan": cube_pos.tolist(),
                "cube_tilt_deg": float(np.degrees(tilt)), "grasp_yaw": yaw_g}

        bx, by = T["regrasp_box_x"], T["regrasp_box_y"]
        reachable = bx[0] <= cube_pos[0] <= bx[1] and by[0] <= cube_pos[1] <= by[1] and cube_pos[2] > C.SCENE["table_top_z"]
        if kind in ("A", "B") and not reachable:
            info["executed"] = "C"
            info["fallback_reason"] = "cube outside the re-grasp region"
        kind = info["executed"]

        placement = S.placement(i)
        c_xy, home_xy = cube_pos[:2], np.array(placement.cube_xy)

        def P(xy: np.ndarray, z: float, y: float = yaw_g) -> Pose:
            return Pose(np.array([xy[0], xy[1], z]), y)

        grasp = [
            (11, P(c_xy, cube_pos[2] + T["above"]), op),
            (12, P(c_xy, cube_pos[2]), op),
            (13, None, cl),
            (14, P(c_xy, cz + T["carry"]), cl),
        ]
        ret = (19, self.pose_start, op)
        if kind == "A":
            home_yaw = wrap_quarter(placement.cube_yaw) if S.cube_placements is not None else yaw_g
            segs = grasp + [
                (15, P(home_xy, cz + T["carry"], home_yaw), cl),
                (16, P(home_xy, cz, home_yaw), cl),
                (17, None, op),
                (18, P(home_xy, cz + T["above"], home_yaw), op),
                ret,
            ]
        elif kind == "B":
            segs = grasp + [(15, P(0.5 * (c_xy + home_xy), cz + T["carry"]), cl), (17, None, op), ret]
        else:
            segs = [ret]
        try:
            out, _ = self._run(segs, q0, pose0, f"r{i}/")
        except PlanError as e:  # fall back to returning empty-handed
            info.update(executed="C", fallback_reason=str(e))
            out, _ = self._run([ret], q0, pose0, f"r{i}/")
        if k0 + sum(len(q) for _, q, _ in out) > self.n_total:
            raise PlanError("ending longer than the episode")
        k1 = tabs.write(i, k0, out)
        q_end = tabs.q[i, k1 - 1]
        tabs.q[i, k1:] = q_end
        tabs.grip[i, k1:] = op
        tabs.phase[i, k1:] = IDLE
        # velocity over the junction with the common part (k0 - 1) and the ending
        tabs.qd[i, k0 - 1:] = np.gradient(tabs.q[i, k0 - 2:], self.dt, axis=0)[1:]
        info["end_q_vs_start_rad"] = float(np.abs(q_end - self.q_start).max())
        info["ending_steps"] = k1 - k0
        self.endings_planned.append(info)
        return info

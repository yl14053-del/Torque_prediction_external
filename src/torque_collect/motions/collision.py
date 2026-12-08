"""Kinematic collision check of one robot against itself, its table and the floor (with margin)."""

from __future__ import annotations

import copy

import mujoco
import numpy as np

from ..scene import CUBE, SceneIndex


class CollisionChecker:
    """Works on a private copy of a scene model; checks robot `ri` only, ignores cubes.

    Body pairs that already lie within the margin at the reference pose are structural
    neighbours (e.g. UR wrist_1/wrist_3, gripper links) and are ignored, as in the
    original collector; pairs with the table or floor are never ignored.
    """

    def __init__(self, model: mujoco.MjModel, sidx: SceneIndex, q_ref: np.ndarray, margin: float, ri: int = 0) -> None:
        self.m = copy.copy(model)
        self.m.geom_margin[:] = margin
        self.d = mujoco.MjData(self.m)
        self.sidx, self.r = sidx, sidx.robots[ri]
        self.ignore: set[tuple[int, int]] = set()
        self.ignore = {p for p in self._pairs(q_ref) if p[0] in self.r.bodies and p[1] in self.r.bodies}

    def _pairs(self, q: np.ndarray) -> set[tuple[int, int]]:
        self.d.qpos[self.r.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        pairs = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if CUBE in (self.sidx.geom_role[c.geom1], self.sidx.geom_role[c.geom2]):
                continue
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if b1 in self.r.bodies or b2 in self.r.bodies:
                pairs.add((min(b1, b2), max(b1, b2)))
        return pairs - self.ignore

    def free(self, q: np.ndarray) -> bool:
        return not self._pairs(q)

    def path_free(self, qs: np.ndarray) -> bool:
        return all(self.free(q) for q in qs)

    def names(self, q: np.ndarray) -> list[tuple[str, str]]:
        n = lambda b: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b)  # noqa: E731
        return sorted((n(a), n(b)) for a, b in self._pairs(q))

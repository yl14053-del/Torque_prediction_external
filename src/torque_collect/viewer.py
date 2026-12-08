"""MuJoCo window for a running scene (plan section 9): contact forces + per-robot status table.

Closing the window stops the scene; frames recorded so far are kept.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from . import config as C
from .scene import LINK, TOOL, SceneIndex


def _tool_forces(m: mujoco.MjModel, d: mujoco.MjData, sidx: SceneIndex) -> np.ndarray:
    """Sum external contact force magnitudes per tool in a single pass over contacts."""
    geom = d.contact.geom[:d.ncon]
    role, owner = sidx.geom_role[geom], sidx.geom_robot[geom]
    arm = (role == LINK) | (role == TOOL)
    internal = arm.all(axis=1) & (owner[:, 0] == owner[:, 1])
    contacts, sides = np.nonzero((role == TOOL) & ~internal[:, None])
    result = np.zeros(len(sidx.robots))
    fc = np.zeros(6)
    for ci, side in zip(contacts, sides):
        mujoco.mj_contactForce(m, d, int(ci), fc)
        result[owner[ci, side]] += np.linalg.norm(fc[:3])
    return result


class SceneViewer:
    def __init__(self, speed: float = 1.0, fps: float = 60.0) -> None:
        self.speed = speed
        self.every = max(1, int(round(1.0 / (fps * C.SIM["dt"]))))
        self.v = None
        self.wall0 = 0.0

    def _open(self, m: mujoco.MjModel, d: mujoco.MjData, n: int) -> None:
        from mujoco import viewer as mj_viewer

        m.vis.map.force = 0.005  # arrow length per N
        m.vis.scale.forcewidth = 0.03
        m.vis.scale.contactwidth = 0.05
        m.vis.scale.contactheight = 0.01
        self.v = mj_viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
        with self.v.lock():
            self.v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
            self.v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
        cols = min(n, C.SCENE["grid_cols"])
        rows = (n + C.SCENE["grid_cols"] - 1) // C.SCENE["grid_cols"]
        s = C.SCENE["spacing"]
        self.v.cam.lookat[:] = [(cols - 1) * s / 2, (rows - 1) * s / 2 - 0.5, 0.5]
        self.v.cam.distance = 2.8 if n == 1 else 3.5 + 2.2 * max(cols - 1, rows - 1)
        self.v.cam.azimuth, self.v.cam.elevation = 120.0, -25.0
        self.wall0 = time.monotonic()

    def __call__(self, m: mujoco.MjModel, d: mujoco.MjData, st: dict) -> bool:
        sidx, tabs, k = st["sidx"], st["tabs"], st["k"]
        if self.v is None:
            self._open(m, d, len(sidx.robots))
        if not self.v.is_running():
            return False
        if k % self.every:
            return True
        sim_time = k * C.SIM["dt"]
        rate = sim_time / max(time.monotonic() - self.wall0, 1e-6)
        lines_l = ["t / robot"]
        lines_r = [f"{max(0.0, sim_time - C.SIM['settle_s']):6.2f} s ({rate:.2f}x real time)   ending  phase          |F_tool|  grasp1 grasp2"]
        for i, f in enumerate(_tool_forces(m, d, sidx)):
            ph = int(tabs.phase[i, st["i_cmd"][i]])
            g = st["grasp"][i]
            fmt = lambda x: "-" if x is None else ("ok" if x else "FAIL")  # noqa: E731
            name = "settle" if ph < 0 else f"{ph} {C.phase_name(ph)}"
            lines_l.append(f"r{i}")
            lines_r.append(f"{st['scene'].endings[i]:>12}  {name:<14} {f:7.1f} N  {fmt(g['grasp_ok_1']):>5} {fmt(g['grasp_ok_2']):>5}")
        self.v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           "\n".join(lines_l), "\n".join(lines_r))])
        self.v.sync()
        lag = (k + 1) * C.SIM["dt"] / self.speed - (time.monotonic() - self.wall0)
        if lag > 0:
            time.sleep(lag)
        return True

    def close(self) -> None:
        if self.v is not None:
            self.v.close()

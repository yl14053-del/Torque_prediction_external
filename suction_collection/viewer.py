"""UR10e-style live telemetry from the exact labels written to the dataset.

Joint torques and flange wrench use separate plots/units. World-space arrows
show the resultant on the tool, including adhesion, rather than contact alone.
"""
from collections import deque
from queue import Empty, SimpleQueue

import mujoco
import numpy as np

from . import config as C


JOINT_COLORS = [(0.35, .78, 1.), (1., .62, .2), (.3, .9, .5),
                (1., .35, .4), (.8, .55, 1.), (.35, .95, .95)]
AXIS_COLORS = [(1., .35, .35), (.35, .9, .5), (.35, .65, 1.)]
PANELS = [("Motor joint torque (Nm)", slice(1, 7), [f"J{i}" for i in range(1, 7)]),
          ("Tool ext joint torque (Nm)", slice(7, 13), [f"J{i}" for i in range(1, 7)]),
          ("Flange force (N)", slice(13, 16), ["Fx", "Fy", "Fz"]),
          ("Flange moment (Nm)", slice(16, 19), ["Mx", "My", "Mz"])]
PLOT_FRACTION = .5


class Telemetry:
    def __init__(self, n_robots, window_s=4.):
        self.window_s = window_s
        self.selected = 0
        self.history = [deque(maxlen=mujoco.mjMAXLINEPNT) for _ in range(n_robots)]
        self.latest = []
        self.figures = []
        for title, _, names in PANELS:
            fig = mujoco.MjvFigure()
            fig.title, fig.xlabel = title, "Time (s)"
            fig.flg_extend = 0
            fig.flg_legend = 1
            fig.gridsize[:] = [5, 3]
            fig.linewidth = 2.
            fig.figurergba[:] = [.045, .06, .08, 1.]
            fig.panergba[:] = [.065, .08, .105, 1.]
            fig.range[:] = [[0., window_s], [-1., 1.]]
            fig.xformat, fig.yformat = "%.1f", "%.1f"
            colors = JOINT_COLORS if len(names) == 6 else AXIS_COLORS
            for line, (name, color) in enumerate(zip(names, colors)):
                fig.linename[line], fig.linergb[line] = name.encode(), color
            self.figures.append(fig)

    def push(self, records):
        self.latest = records
        for history, record in zip(self.history, records):
            t = float(record["time_s"])
            history.append(np.r_[t, record["tau_motor"], record["tau_ext_tool"],
                                 record["wrench_tool_flange"]])
            while history and history[0][0] < t-self.window_s:
                history.popleft()

    def cycle(self, direction):
        self.selected = (self.selected+direction) % len(self.history)

    def update_figures(self):
        history = self.history[self.selected]
        if not history:
            return
        values = np.asarray(history)
        now = values[-1, 0]
        for fig, (_, columns, names) in zip(self.figures, PANELS):
            y = values[:, columns]
            lo, hi = min(0., float(y.min())), max(0., float(y.max()))
            pad = max(.1*(hi-lo), .5)
            fig.range[:] = [[max(0., now-self.window_s), max(self.window_s, now)], [lo-pad, hi+pad]]
            count = len(values)
            for line in range(len(names)):
                fig.linepnt[line] = count
                points = fig.linedata[line, :2*count].reshape(-1, 2)
                points[:, 0], points[:, 1] = values[:, 0], y[:, line]

    def text(self):
        if not self.latest:
            return "Telemetry", "Waiting for first sample"
        record = self.latest[self.selected]
        wrench = record["wrench_tool_flange"]
        fmt = lambda v: " ".join(f"{float(x):+6.1f}" for x in v)
        phase = int(record["task_phase"])
        tilt_text = "-"
        if "flange_quat_world" in record:
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, np.asarray(record["flange_quat_world"], float))
            tilt = np.rad2deg(np.arccos(np.clip(-R.reshape(3, 3)[2, 2], -1., 1.)))
            tilt_text = f"{tilt:.2f} deg"
        names = ["Robot / time", "Phase", "Flange / down", "F flange [N]", "M flange [Nm]",
                 "Joints", "Motor [Nm]", "Tool ext [Nm]", "Contact / suction", "Arrows", "Keys"]
        values = [f"r{self.selected} / {record['time_s']:.2f} s",
                  C.PHASES.get(phase, "settle"),
                  tilt_text,
                  f"{fmt(wrench[:3])}  |F|={np.linalg.norm(wrench[:3]):.1f}",
                  f"{fmt(wrench[3:])}  |M|={np.linalg.norm(wrench[3:]):.1f}",
                  "   J1     J2     J3     J4     J5     J6",
                  fmt(record["tau_motor"]), fmt(record["tau_ext_tool"]),
                  f"{'yes' if record['contact_tool_box'] else 'no'} / "
                  f"{record['suction_force']:.1f} N adhesion",
                  "Red F / orange M axis (world)", "[ / ]: previous / next robot"]
        return "\n".join(names), "\n".join(values)

    def arrows(self, scene):
        """Append to either a cleared user scene or an updated render scene."""
        for record in self.latest:
            origin = np.asarray(record["flange_pos_world"], float)
            wrench = record["wrench_tool_world"]
            for vector, scale, cap, threshold, color in (
                (wrench[:3], .004, .65, .05, [1., .12, .12, 1.]),
                (wrench[3:], .025, .5, .01, [1., .65, .12, 1.]),
            ):
                length = float(np.linalg.norm(vector))
                if length <= threshold or scene.ngeom >= scene.maxgeom:
                    continue
                # As in the UR10e collector, the arrow head ends at the flange;
                # starting in free space keeps small load arrows out of the mesh.
                start = origin-np.asarray(vector)*min(scale, cap/length)
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                                   origin, np.eye(3).ravel(), np.asarray(color, np.float32))
                geom.category = mujoco.mjtCatBit.mjCAT_DECOR
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .012, start, origin)
                scene.ngeom += 1

    def panels(self, viewport):
        panel_width = int(viewport.width*PLOT_FRACTION)
        width, height = panel_width//2, viewport.height//2
        return [(mujoco.MjrRect(viewport.left+viewport.width-panel_width+(i % 2)*width,
                               viewport.bottom+(1-i//2)*height, width, height), fig)
                for i, fig in enumerate(self.figures)]


def camera_for(indices, episodes):
    camera = mujoco.MjvCamera()
    offsets = np.asarray([r.offset for r in indices])
    tilted = any(ep.layout for ep in episodes)
    camera.lookat[:] = offsets.mean(axis=0)+([.45, 0., 1.05] if tilted else [1., 0., .9])
    camera.distance = (4.2 if tilted else 3.5)+1.5*np.max(np.ptp(offsets, axis=0))
    camera.azimuth, camera.elevation = 135, -20
    if any(ep.layout and ep.layout.get("place_orientation") == "flange_down" for ep in episodes):
        camera.azimuth = 110
    return camera


class SceneViewer:
    def __init__(self, m, d, indices, episodes):
        from mujoco import viewer as mjviewer
        self.telemetry = Telemetry(len(indices))
        self.keys = SimpleQueue()
        self.v = mjviewer.launch_passive(m, d, key_callback=self.keys.put,
                                        show_left_ui=False, show_right_ui=False)
        camera = camera_for(indices, episodes)
        with self.v.lock():
            self.v.cam.lookat[:] = camera.lookat
            self.v.cam.distance = camera.distance
            self.v.cam.azimuth, self.v.cam.elevation = camera.azimuth, camera.elevation
            self.v.opt.geomgroup[3] = 0
        self.v.sync()
        # Make space for the plots while keeping the default scene in view.
        viewport = self.v.viewport
        if viewport is not None and viewport.height:
            shift = PLOT_FRACTION*camera.distance*np.tan(np.deg2rad(m.vis.global_.fovy/2))*viewport.width/viewport.height
            azimuth = np.deg2rad(camera.azimuth)
            with self.v.lock():
                self.v.cam.lookat[:] += shift*np.array([-np.sin(azimuth), np.cos(azimuth), 0.])

    def draw(self):
        if not self.v.is_running():
            return False
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                break
            if key in (ord("["), ord("]")):
                self.telemetry.cycle(1 if key == ord("]") else -1)
        self.telemetry.update_figures()
        left, right = self.telemetry.text()
        self.v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
        viewport = self.v.viewport
        if viewport is not None and viewport.width and viewport.height:
            self.v.set_figures(self.telemetry.panels(viewport))
        with self.v.lock():
            self.v.user_scn.ngeom = 0
            self.telemetry.arrows(self.v.user_scn)
        self.v.sync()
        return True

    def close(self):
        self.v.close()


class TelemetryRenderer:
    """Same plots/arrows in an offscreen frame, using public MuJoCo APIs."""
    def __init__(self, m, indices, episodes, width=1280, height=720):
        self.m, self.width, self.height = m, width, height
        self.telemetry = Telemetry(len(indices))
        self.gl = mujoco.GLContext(width, height)
        self.gl.make_current()
        self.context = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene = mujoco.MjvScene(m, maxgeom=10000)
        self.option, self.camera = mujoco.MjvOption(), camera_for(indices, episodes)
        self.option.geomgroup[3] = 0
        self.viewport = mujoco.MjrRect(0, 0, width, height)
        self.scene_rect = mujoco.MjrRect(0, 0, width-int(width*PLOT_FRACTION), height)

    def render(self, d):
        self.gl.make_current()
        mujoco.mjv_updateScene(self.m, d, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        self.telemetry.arrows(self.scene)
        self.telemetry.update_figures()
        mujoco.mjr_rectangle(self.viewport, .045, .06, .08, 1.)
        mujoco.mjr_render(self.scene_rect, self.scene, self.context)
        for rect, fig in self.telemetry.panels(self.viewport):
            mujoco.mjr_figure(rect, fig, self.context)
        left, right = self.telemetry.text()
        mujoco.mjr_overlay(mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           self.scene_rect, left, right, self.context)
        pixels = np.empty((self.height, self.width, 3), np.uint8)
        mujoco.mjr_readPixels(pixels, None, self.viewport, self.context)
        return np.flipud(pixels).copy()

    def close(self):
        self.gl.make_current()
        self.context.free()
        self.gl.free()

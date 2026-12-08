#!/usr/bin/env python3
"""Inspect recorded EVT motion and self-collisions without advancing physics.

From the repository root:
  conda run -n mujoco python scripts/replay_evt_collision.py
  conda run -n mujoco python scripts/replay_evt_collision.py RECORD.npz --speed 0.25
  MUJOCO_GL=egl conda run -n mujoco python scripts/replay_evt_collision.py --snapshot /tmp/collision.png --time 9.0

Space/P pause; left/right one frame; C first collision; R restart;
T actual/servo-command pose; H convex hulls; Z close/wide camera; [/] playback speed.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import struct
import sys
import time
import zlib

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suction_collection import config as C
from suction_collection.model import build_scene
from suction_collection.params import Episode, RobotConfig

DEFAULT_RECORD = ROOT/'sim_data/evt_dataset_100/run_20261203_191628_141968/config_0029/episodes/episode_00004.npz'
ACTUAL_COLOR = np.array([1., .48, .08, 1.], np.float32)
COMMAND_COLOR = np.array([.10, .85, 1., 1.], np.float32)


class Recording:
    """Rebuild one selected robot; world translations of other slots are removed."""
    def __init__(self, path):
        self.path = Path(path).resolve().with_suffix('.npz')
        self.meta = json.loads(self.path.with_suffix('.json').read_text())
        with np.load(self.path, allow_pickle=False) as arrays:
            self.arrays = {k: arrays[k] for k in arrays.files}
        a = self.arrays
        required = {'time_s', 'q', 'q_cmd_servo', 'qd', 'base_q', 'pad_compression',
                    'box_pos_world', 'box_quat_world', 'flange_pos_world',
                    'task_phase', 'self_collision'}
        if required-set(a):
            raise ValueError(f'Missing recorded fields: {sorted(required-set(a))}')
        self.times = a['time_s'].astype(float)
        if len(self.times) < 2 or not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError('Recording needs finite, increasing sample times')
        self.episode = Episode(**self.meta['robot']['episode'])
        self.robot = RobotConfig(**self.meta['robot']['robot_config'])
        self.model, indices = build_scene([self.episode], [self.robot])
        self.index, self.data = indices[0], mujoco.MjData(self.model)
        slot = self.meta['robot_slot']
        self.offset = np.array([(slot % 4)*5., (slot//4)*5., 0.])
        hits = np.flatnonzero(a['self_collision'])
        self.first_collision = int(hits[0]) if len(hits) else None
        self.rgba = self.model.geom_rgba.copy()
        self.focus_bodies = set()
        if self.first_collision is not None:
            self.apply(self.first_collision)
            contacts = self.contacts()
            self.focus_bodies = {b for _, bodies in contacts for b in bodies}
            self.focus = (np.mean([c.pos for c, _ in contacts], axis=0) if contacts else
                          self.data.site_xpos[self.index.ft].copy())
        else:
            self.apply(0)
            self.focus = self.data.site_xpos[self.index.ft].copy()
        self.actual_path = a['flange_pos_world'].astype(float)-self.offset
        self.command_path = np.empty_like(self.actual_path)
        for i in range(len(self.times)):
            self.apply(i, command=True, collision=False)
            self.command_path[i] = self.data.site_xpos[self.index.ft]
        # Recorded q is sufficient to reconstruct the flange: check a few
        # frames so changed geometry/kinematic conventions are not overlooked.
        for i in {0, len(self.times)-1, self.first_collision or 0}:
            self.apply(i, collision=False)
            if not np.allclose(self.data.site_xpos[self.index.ft], self.actual_path[i], atol=2e-6, rtol=0):
                raise ValueError('Current model kinematics differ from the recorded flange poses')
        self.apply(self.first_collision or 0)

    def frame(self, seconds):
        return int(np.clip(np.searchsorted(self.times, seconds, side='right')-1, 0, len(self.times)-1))

    def apply(self, frame, command=False, collision=True):
        a, r, d, m = self.arrays, self.index, self.data, self.model
        d.qpos[:] = m.qpos0
        d.qpos[r.qa] = a['q_cmd_servo' if command else 'q'][frame]
        d.qpos[r.qb] = a['base_q'][frame]
        d.qpos[r.pad_q] = -float(a['pad_compression'][frame])
        d.qpos[r.box_q:r.box_q+7] = np.r_[a['box_pos_world'][frame]-self.offset, a['box_quat_world'][frame]]
        d.time = self.times[frame]
        mujoco.mj_kinematics(m, d)
        if collision:
            mujoco.mj_collision(m, d)

    def contacts(self):
        """Geometric self-contact at saved float32 poses, not rerun force labels."""
        r, m = self.index, self.model
        out = []
        for c in self.data.contact:
            bodies = tuple(int(b) for b in m.geom_bodyid[c.geom])
            if c.dist < 0 and all(b in r.bodies for b in bodies):
                out.append((c, bodies))
        return out

    def colors(self, command=False):
        m = self.model
        m.geom_rgba[:] = self.rgba
        if command:
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) in self.index.bodies:
                    m.geom_rgba[g, :3] = COMMAND_COLOR[:3]
            return
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in self.focus_bodies:
                m.geom_rgba[g, :3] = [1., .65, .12]
        hit = {b for _, bodies in self.contacts() for b in bodies}
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in hit:
                m.geom_rgba[g, :3] = [1., .10, .08]

    def text(self, frame, speed, paused, command, hulls=False):
        a, m = self.arrays, self.model
        names = sorted({' / '.join(m.body(b).name.removeprefix('r0/') for b in bodies)
                        for _, bodies in self.contacts()})
        depth = max((-float(c.dist)*1000 for c, _ in self.contacts()), default=0.)
        error = np.degrees(a['q'][frame, 3]-a['q_cmd_servo'][frame, 3])
        keys = ['Time', 'View', 'Geometry', 'Playback', 'Phase', 'Recorded proxy contact', 'Proxy contact pairs',
                'Proxy penetration', 'J4 actual / command', 'J4 error', 'Paths', 'Keys', '']
        values = [f'{self.times[frame]:.3f}s  frame {frame}/{len(self.times)-1}',
                  'SERVO COMMAND (kinematic comparison)' if command else 'RECORDED ACTUAL POSE',
                  'CONVEX HULLS (physics collision envelopes)' if hulls else 'Original visible mesh (contact labels use convex hulls)',
                  f'{speed:g}x  '+('PAUSED' if paused else 'PLAYING'),
                  C.PHASES.get(int(a['task_phase'][frame]), str(a['task_phase'][frame])),
                  'YES' if a['self_collision'][frame] else 'no', '; '.join(names) if names else 'no self-contact',
                  f'{depth:.3f} mm', f'{np.degrees(a["q"][frame,3]):+.2f} / {np.degrees(a["q_cmd_servo"][frame,3]):+.2f} deg',
                  f'{error:+.2f} deg', 'Orange actual flange / cyan delayed-command flange',
                  'Space/P pause | Left/Right step | C first collision',
                  'T actual/command | H convex hulls | Z camera | R restart | [ / ] speed']
        return '\n'.join(keys), '\n'.join(values)

    def decorate(self, scene, first, last):
        def geom(kind, pos, size, color):
            if scene.ngeom >= scene.maxgeom:
                return None
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, kind, np.array(size), np.array(pos), np.eye(3).ravel(), color)
            g.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1
            return g
        for path, color in [(self.actual_path, ACTUAL_COLOR), (self.command_path, COMMAND_COLOR)]:
            indices = np.unique(np.linspace(first, last, min(120, last-first+1)).astype(int))
            for i, j in zip(indices[:-1], indices[1:]):
                if np.linalg.norm(path[j]-path[i]) < 1e-5:
                    continue
                g = geom(mujoco.mjtGeom.mjGEOM_LINE, path[i], [0., 0., 0.], color)
                if g is not None:
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 2., path[i], path[j])
        for c, _ in self.contacts():
            geom(mujoco.mjtGeom.mjGEOM_SPHERE, c.pos, [.009]*3, np.array([1., .05, .05, 1.], np.float32))

    def camera(self, wide=False):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [.5, 0., 1.1] if wide else self.focus
        cam.distance, cam.azimuth, cam.elevation = (3.8, 125., -15.) if wide else (1.25, 125., -12.)
        return cam


@dataclass
class Playback:
    times: np.ndarray
    start: float
    end: float
    speed: float = .25
    paused: bool = False
    command: bool = False
    wide: bool = False
    hulls: bool = False
    now: float | None = None

    def __post_init__(self):
        self.now = self.start

    def advance(self, elapsed):
        if not self.paused:
            self.now = min(self.end, self.now+elapsed*self.speed)
            if self.now >= self.end:
                self.paused = True

    def step(self, direction):
        i = int(np.clip(np.searchsorted(self.times, self.now, side='right')-1+direction, 0, len(self.times)-1))
        self.now = float(np.clip(self.times[i], self.start, self.end))
        self.paused = True


def show(recording, playback):
    from mujoco import viewer
    keys = SimpleQueue()
    r, p = recording, playback
    with viewer.launch_passive(r.model, r.data, key_callback=keys.put,
                               show_left_ui=False, show_right_ui=False) as view:
        def set_camera():
            cam = r.camera(p.wide)
            with view.lock():
                view.cam.lookat[:] = cam.lookat
                view.cam.distance, view.cam.azimuth, view.cam.elevation = cam.distance, cam.azimuth, cam.elevation
                view.opt.geomgroup[3] = 0
        set_camera()
        previous = time.monotonic()
        while view.is_running():
            tick = time.monotonic()
            p.advance(tick-previous)
            previous = tick
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key in (32, ord('P')):
                    p.paused = not p.paused
                elif key in (263, 262):  # GLFW left/right keys.
                    p.step(-1 if key == 263 else 1)
                elif key == ord('C') and r.first_collision is not None:
                    p.now = float(np.clip(r.times[r.first_collision], p.start, p.end))
                    p.paused = True
                elif key == ord('R'):
                    p.now, p.paused = p.start, False
                elif key == ord('T'):
                    p.command = not p.command
                elif key == ord('Z'):
                    p.wide = not p.wide
                    set_camera()
                elif key == ord('H'):
                    p.hulls = not p.hulls
                elif key in (ord('['), ord(']')):
                    p.speed = float(np.clip(p.speed*(.5 if key == ord('[') else 2.), .015625, 8.))
            frame = r.frame(p.now)
            with view.lock():
                r.apply(frame, p.command)
                r.colors(p.command)
                view.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = p.hulls
                view.opt.geomgroup[3] = int(p.hulls)
                view.user_scn.ngeom = 0
                r.decorate(view.user_scn, r.frame(p.start), frame)
            left, right = r.text(frame, p.speed, p.paused, p.command, p.hulls)
            view.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
            view.sync()
            time.sleep(max(0., 1/60-(time.monotonic()-tick)))


def write_png(path, pixels):
    """RGB PNG using the standard library; no plotting/Pillow dependency."""
    h, w, _ = pixels.shape
    def chunk(kind, data):
        return struct.pack('!I', len(data))+kind+data+struct.pack('!I', zlib.crc32(kind+data)&0xffffffff)
    rows = b''.join(b'\x00'+row.tobytes() for row in pixels)
    data = b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('!2I5B', w, h, 8, 2, 0, 0, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data+chunk(b'IDAT', zlib.compress(rows))+chunk(b'IEND', b''))


def snapshot(recording, playback, seconds, output):
    r, p = recording, playback
    frame = r.frame(seconds)
    r.apply(frame, p.command)
    r.colors(p.command)
    width, height = 1440, 900
    r.model.vis.global_.offwidth, r.model.vis.global_.offheight = width, height
    gl = mujoco.GLContext(width, height)
    context = None
    try:
        gl.make_current()
        context = mujoco.MjrContext(r.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
        scene = mujoco.MjvScene(r.model, maxgeom=10000)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = int(p.hulls)
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = p.hulls
        mujoco.mjv_updateScene(r.model, r.data, opt, None, r.camera(p.wide), mujoco.mjtCatBit.mjCAT_ALL, scene)
        r.decorate(scene, r.frame(min(p.start, seconds)), frame)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjr_render(viewport, scene, context)
        left, right = r.text(frame, p.speed, True, p.command, p.hulls)
        mujoco.mjr_overlay(mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           viewport, left, right, context)
        pixels = np.empty((height, width, 3), np.uint8)
        mujoco.mjr_readPixels(pixels, None, viewport, context)
        write_png(output, np.flipud(pixels))
    finally:
        if context is not None:
            context.free()
        gl.free()
    print(f'Snapshot: {Path(output).resolve()} (t={r.times[frame]:.3f}s)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('record', nargs='?', type=Path, default=DEFAULT_RECORD, help='NPZ/JSON; defaults to config_0029/episode_00004')
    ap.add_argument('--speed', type=float, default=.25)
    ap.add_argument('--start', type=float, help='default one second before the first recorded collision')
    ap.add_argument('--end', type=float, help='default recording end; pauses at end')
    ap.add_argument('--paused', action='store_true', help='start paused')
    ap.add_argument('--wide', action='store_true', help='start with whole-robot camera')
    ap.add_argument('--hulls', action='store_true', help='show the convex envelopes used for mesh collision tests; H toggles')
    ap.add_argument('--command', action='store_true', help='show delayed-command joint pose instead of actual pose')
    ap.add_argument('--check', action='store_true', help='validate frame reconstruction and print collisions without a window')
    ap.add_argument('--snapshot', type=Path, help='save one offscreen PNG instead of opening a window')
    ap.add_argument('--time', type=float, help='snapshot time, default first collision')
    args = ap.parse_args(argv)
    if not np.isfinite(args.speed) or args.speed <= 0:
        ap.error('--speed must be finite and positive')
    for key in ('start', 'end', 'time'):
        if getattr(args, key) is not None and not np.isfinite(getattr(args, key)):
            ap.error(f'--{key} must be finite')
    r = Recording(args.record)
    collision_time = float(r.times[r.first_collision]) if r.first_collision is not None else float(r.times[0])
    start = max(float(r.times[0]), collision_time-1.) if args.start is None else args.start
    end = float(r.times[-1]) if args.end is None else args.end
    if not r.times[0] <= start < end <= r.times[-1]:
        ap.error(f'--start/--end must define a range within {r.times[0]:.3f}..{r.times[-1]:.3f}s')
    p = Playback(r.times, start, end, args.speed, args.paused, args.command, args.wide, args.hulls)
    print(f'Record: {r.path}\nFrames: {len(r.times)}; playback: {start:.3f}..{end:.3f}s at {args.speed:g}x')
    print(f'First recorded convex-proxy contact: {collision_time:.3f}s' if r.first_collision is not None else 'No recorded self-contact')
    if r.first_collision is not None:
        r.apply(r.first_collision)
        pairs = sorted({' / '.join(r.model.body(b).name for b in bodies) for _, bodies in r.contacts()})
        print('Bodies: '+('; '.join(pairs) or 'No overlap at rounded saved pose'))
    if args.check:
        print('PASS: saved flange positions agree with reconstructed poses; physics was not advanced.')
    elif args.snapshot:
        seconds = collision_time if args.time is None else args.time
        if not r.times[0] <= seconds <= r.times[-1]:
            ap.error('--time must be within the recording')
        snapshot(r, p, seconds, args.snapshot)
    else:
        r.apply(r.frame(start), args.command)
        r.colors(args.command)
        print('Space/P pause | Left/Right step | C first contact | T actual/command | H convex hulls | Z camera | R restart | [/] speed', flush=True)
        show(r, p)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)

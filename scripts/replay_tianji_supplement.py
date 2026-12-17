"""Read-only playback of committed Tianji supplement recordings, including live runs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
import threading
import time
import zipfile

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tianji_collection import config as C
from tianji_collection.model import build
from tianji_collection.supplement import LOADED, RICH
from tianji_collection.supplement.simulate import motion_stats


def select(args):
    root = args.run
    if root is None:
        roots = sorted((ROOT / "sim_data/tianji_supplement").glob("run_*/parameters.json"))
        if not roots:
            raise ValueError("no supplemental run found, specify --run")
        root = roots[-1].parent
    manifest = json.loads((root / "parameters.json").read_text())
    if "supplement" not in manifest:
        raise ValueError("expected a Tianji supplemental run")
    print(root.resolve())
    found = []
    for folder in manifest["config_ids"]:
        if args.config and folder != args.config:
            continue
        for sidecar in sorted((root / folder / "episodes").glob("episode_*.json")):
            path = sidecar.with_suffix(".npz")
            meta = json.loads(sidecar.read_text())
            if not meta.get("complete"):
                continue
            if args.episode is not None and path.stem != f"episode_{args.episode:05d}":
                continue
            kind = meta["slot"]["kind"]
            if args.kind and kind not in args.kind:
                continue
            found.append((path, meta))
    if not found:
        raise ValueError("no committed episodes match these filters")
    print("Committed snapshot:", dict(Counter(m["slot"]["kind"] for _, m in found)))
    if not args.check and not args.all:
        first = {}
        for path, meta in found:
            first.setdefault(meta["slot"]["kind"], (path, meta))
        found = list(first.values())
    return found[:args.limit]


def audit(path, meta, z):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    slot = meta["slot"]
    kind = slot["kind"]
    t = z["time_s"]
    n, first = len(t), int(z["task_start_frame"])
    require(path.stem == f"episode_{slot['number']:05d}", "slot mismatch")
    require(n == meta["stats"]["frames"] and first == round(.6 * C.SAMPLE_HZ) < n, "frame count")
    require(np.allclose(t, (np.arange(n) - first) / C.SAMPLE_HZ, rtol=0, atol=1e-6), "time grid")
    for key in ("q", "qd", "q_cmd_servo", "tau_motor", "tau_rigid_nominal", "tau_ext_tool"):
        require(z[key].shape == (n, 7) and np.isfinite(z[key]).all(), key)
    require(z["valid"].all(), "invalid frames")
    for key in ("limit_active", "self_collision", "torque_saturated", "ext_link_active", "arm_obstacle_contact"):
        require(z[key].shape == (n,) and not z[key].any(), key)
    for key in ("tau_ext_link", "tau_self"):
        require(z[key].shape == (n, 7) and not z[key].any(), key)
    for key in ("closure_err", "wrench_projection_err"):
        require(np.max(np.abs(z[key])) <= .001, key)
    loaded = kind in LOADED
    require(bool(z["loaded_history"]) == loaded, "history type")
    require(bool(z["cube_present"]) == (loaded or kind == "carry"), "cube presence")
    require(bool(z["obstacle_present"]) == (kind == "push"), "obstacle presence")
    tcp = z["tcp_pos_world"]
    require(tcp.shape == (n, 3) and np.isfinite(tcp).all(), "TCP")
    stats = motion_stats(tcp if loaded else tcp[first:], loaded)
    if loaded:
        require(z["cube_in_hand"].all() and z["ext_tool_active"].all(), "lost grasp")
    else:
        require(not z["ext_tool_active"][:first].any(), "contact in unloaded history")
    if kind == "carry":
        require(z["cube_in_hand"][first:].any(), "no grasp")
    if kind == "fast":
        require(.2 <= stats["tcp_speed_p95_m_s"] <= .45, "fast speed")
    if kind in ("press", "push"):
        flag = "tool_support_contact" if kind == "press" else "tool_obstacle_contact"
        # Contact duration was measured at 1 kHz, the saved flags are sampled at 200 Hz.
        require(meta["stats"]["contact_s"] >= .05 and z[flag][first:].any(), "missing contact")
    if kind == "push":
        x = z["obstacle_pos_world"][:, 0]
        require(x.max() - x[0] > .005, "obstacle displacement")


class Playback:
    def __init__(self, path, meta, z):
        self.name = f"{path.parents[1].name} / {path.stem} / {meta['slot']['kind']}"
        task = dict(meta["task"])
        task.pop("cube_mass_kg", None)
        self.model, self.robot = build(C.Task(**task), C.RobotParams(**meta["configuration"]))
        self.model.vis.headlight.ambient[:] = .55
        self.data = mujoco.MjData(self.model)
        self.times = z["time_s"]
        self.qpos = np.tile(self.model.qpos0, (len(self.times), 1))
        self.qpos[:, self.robot.qpos] = z["q"]
        self.qpos[:, self.robot.finger_qpos] = z["finger_q"]
        for name in ("cube", "obstacle"):
            if getattr(self.robot, name) >= 0:
                start = self.model.joint(name + "_free").qposadr[0]
                self.qpos[:, start:start + 3] = z[name + "_pos_world"]
                self.qpos[:, start + 3:start + 7] = z[name + "_quat_world"]
        self.tcp = z["tcp_pos_world"]
        self.force = np.linalg.norm(z["wrench_tool_world"][:, :3], axis=1)
        self.phase = z["servo_phase"]
        self.held = z["cube_in_hand"]
        self.touch = z["ext_tool_active"]
        for i in (0, int(z["task_start_frame"]), len(self.times) // 2, len(self.times) - 1):
            self.frame(i)

    def frame(self, i):
        self.data.qpos[:] = self.qpos[i]
        self.data.time = float(self.times[i])
        mujoco.mj_forward(self.model, self.data)
        if not np.allclose(self.data.site_xpos[self.robot.tcp], self.tcp[i], rtol=0, atol=2e-6):
            raise ValueError(f"{self.name} frame {i}: reconstructed TCP differs from recording")
        state = "GRASP" if self.held[i] else "CONTACT" if self.touch[i] else "FREE"
        return f"{self.times[i]:+.3f} s   {C.Phase(self.phase[i]).name}   {state}   {self.force[i]:.1f} N"

    def camera(self, cam, opt):
        cam.lookat[:] = self.tcp.mean(axis=0) * .65 + np.array([.30, -.24, 1.0]) * .35
        cam.distance, cam.azimuth, cam.elevation = 1.55, 135, -20
        opt.geomgroup[3] = 0


@contextmanager
def viewer_window(clip, keys):
    import glfw
    from mujoco.viewer import launch_passive

    if not glfw.init():
        raise RuntimeError("No GLFW display. Use --check or MUJOCO_GL=egl with --video.")
    # MuJoCo 4.0.1 close() only requests shutdown. Wait for its render thread
    # to destroy the OpenGL context before reopening a window or exiting Python.
    before = set(threading.enumerate())
    view = launch_passive(clip.model, clip.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False)
    threads = set(threading.enumerate()) - before
    try:
        yield view
    finally:
        view.close()
        for thread in threads:
            thread.join()


def play(clip, speed, paused):
    import glfw

    keys = SimpleQueue()
    clip.frame(0)
    with viewer_window(clip, keys) as view:
        with view.lock():
            clip.camera(view.cam, view.opt)
        cursor, last = 0., time.monotonic()
        while view.is_running():
            now = time.monotonic()
            if not paused:
                cursor += (now - last) * speed * C.SAMPLE_HZ
            last = now
            while not keys.empty():
                key = keys.get_nowait()
                if key == glfw.KEY_Q:
                    return False
                if key == glfw.KEY_N:
                    return True
                if key == glfw.KEY_SPACE:
                    paused = not paused
                if key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
                    paused = True
                    cursor = np.clip(int(cursor) + (1 if key == glfw.KEY_RIGHT else -1), 0, len(clip.times) - 1)
                if key == glfw.KEY_R:
                    cursor = 0.
                if key in (glfw.KEY_MINUS, glfw.KEY_EQUAL):
                    speed = np.clip(speed * (2 if key == glfw.KEY_EQUAL else .5), .0625, 16)
            i = min(int(cursor), len(clip.times) - 1)
            with view.lock():
                status = clip.frame(i)
            mode = "paused" if paused else f"{speed:g}x"
            view.set_texts((None, None, f"{clip.name}\n{status}   {mode}\nSpace pause   Left/Right step   -/= speed   R restart   N next   Q quit", ""))
            view.sync()
            if cursor >= len(clip.times):
                return True
            time.sleep(1 / 90)
    return False


@contextmanager
def video_output(path):
    if path is None:
        yield None
        return
    if path.exists():
        raise FileExistsError(f"choose a new video filename: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "640x480", "-r", "25", "-i", "-", "-c:v", "libx264", "-threads", "2",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE) as ff:
        yield ff.stdin
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("video export failed")


def render(clip, speed, stream):
    from PIL import Image, ImageDraw

    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    clip.camera(cam, opt)
    with mujoco.Renderer(clip.model, height=480, width=640) as renderer:
        for index in np.arange(0, len(clip.times), speed * C.SAMPLE_HZ / 25):
            status = clip.frame(int(index))
            renderer.update_scene(clip.data, camera=cam, scene_option=opt)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 640, 40), fill="#142031")
            draw.text((12, 4), f"{clip.name}   {speed:g}x", fill="white")
            draw.text((12, 21), status, fill="#76e0d2")
            stream.write(image.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="default: newest supplemental run")
    parser.add_argument("--config", help="e.g. config_0009")
    parser.add_argument("--episode", type=int, help="e.g. 100")
    parser.add_argument("--kind", nargs="+", choices=(*LOADED, *RICH))
    parser.add_argument("--all", action="store_true", help="play every match instead of one per kind")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--paused", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="audit all matches without a display")
    mode.add_argument("--video", type=Path, help="export playback to a new MP4 with ffmpeg")
    args = parser.parse_args()
    if not 0 < args.speed < float("inf") or (args.limit is not None and args.limit < 1):
        parser.error("speed and limit must be positive and finite")
    try:
        selected = select(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    failed = checked = frames = 0
    with video_output(args.video) as stream:
        for path, meta in selected:
            try:
                with np.load(path, allow_pickle=False) as z:
                    audit(path, meta, z)
                    if not args.check:
                        clip = Playback(path, meta, z)
                    frames += meta["stats"]["frames"]
            except (OSError, KeyError, IndexError, ValueError, zipfile.BadZipFile) as exc:
                print(f"FAIL {path}: {exc}", file=sys.stderr)
                failed += 1
                continue
            checked += 1
            if args.check:
                continue
            print(clip.name)
            if stream is not None:
                render(clip, args.speed, stream)
            elif not play(clip, args.speed, args.paused):
                break
    print(f"Checked {checked + failed}, passed {checked}, failed {failed}")
    if args.check:
        print(f"Passed frames: {frames}. No active link, arm-obstacle or self contacts in these frames.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())

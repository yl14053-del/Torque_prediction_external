"""Watch complete physical top/front pick-and-place, without context collection.

python -m suction_collection.demo --case both --render
MUJOCO_GL=egl python -m suction_collection.demo --case both --output /tmp/grasp_demo --video
"""
import argparse
from pathlib import Path
import subprocess
import shutil
from .params import sample_robot
from .pose_scene import demo_episode, sample_pose_episode
from .runner import run_scene
from .storage import save_record, write_json
from .viewer import TelemetryRenderer


PHASE_NAMES = {-1:"稳定", 0:"校准", 1:"接近", 2:"接触箱面", 3:"缓慢下压",
               4:"开启吸附", 5:"提离支撑", 6:"搬运并调整姿态", 7:"下降到释放位置",
               8:"松手", 9:"撤离", 10:"等待落地稳定"}


class Monitor:
    def __init__(self, episode, video=None):
        self.episode, self.video = episode, video
        self.mode = episode.layout["grasp"]
        self.previous = None
        self.next_frame = 0.
        self.renderer = self.encoder = None

    def phase_name(self, phase):
        if self.mode == "front" and phase == 5:
            return "提离支撑 / 底盘后退抽箱"
        if self.mode == "front" and phase == 6:
            return "调整姿态 / 底盘搬运"
        return PHASE_NAMES[phase]

    def __call__(self, m, d, indices, labels, tasks):
        phase = tasks[0].phase
        if phase != self.previous:
            print(f"[{self.mode}] {d.time:5.2f}s {self.phase_name(phase)}", flush=True)
            self.previous = phase
        if self.video is None:
            return
        if self.renderer is None:
            self.renderer = TelemetryRenderer(m, indices, [self.episode])
            self.video.parent.mkdir(parents=True, exist_ok=True)
            self.encoder = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.renderer.width}x{self.renderer.height}", "-r", "20", "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(self.video)],
                stdin=subprocess.PIPE)
        self.renderer.telemetry.push(labels)
        if d.time < self.next_frame:
            return
        self.encoder.stdin.write(self.renderer.render(d).tobytes())
        self.next_frame += .05

    def close(self):
        if self.encoder is not None:
            self.encoder.stdin.close()
            code = self.encoder.wait(timeout=30)
            if code:
                raise RuntimeError(f"video encoder failed: {code}")
        if self.renderer is not None:
            self.renderer.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["top", "front", "both", "random"], default="both")
    p.add_argument("--render", action="store_true", help="open the live MuJoCo viewer")
    p.add_argument("--render-speed", type=float, default=1.)
    p.add_argument("--output", type=Path, help="optional NPZ/JSON/video output directory")
    p.add_argument("--video", action="store_true", help="record the physical simulation to MP4 (requires ffmpeg and --output)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=2, help="number of random scenes for --case random")
    p.add_argument("--place-orientation", choices=["box_upright", "flange_down"], default="box_upright",
                   help="keep original box top up, or place with suction/flange face pointing down (side grasps rotate the box)")
    args = p.parse_args(argv)
    if args.render_speed <= 0 or args.episodes < 1 or args.seed < 0:
        p.error("invalid speed, count or seed")
    if args.video and (args.output is None or shutil.which("ffmpeg") is None):
        p.error("--video requires --output and ffmpeg")
    cases = [(mode, demo_episode(mode, args.place_orientation)) for mode in (["top", "front"] if args.case=="both" else [args.case])] if args.case!="random" else [
        (f"random_{i:03d}", sample_pose_episode(args.seed+i, "normal", "arm", place_orientation=args.place_orientation)) for i in range(args.episodes)]
    report = []
    try:
        for name, episode in cases:
            video = args.output/(name+".mp4") if args.video else None
            monitor = Monitor(episode, video)
            try:
                arrays, meta = run_scene([episode], [sample_robot(5)], render=args.render,
                                         render_speed=args.render_speed, probe=monitor)
            finally:
                monitor.close()
            result = meta["robots"][0]
            report.append(result)
            if args.output is not None and not meta["stopped_by_user"]:
                save_record(args.output/name, arrays[0], result)
            print(f"[{name}] lifted={result['lifted']} placed={result['placed']} dropped={result['dropped']}", flush=True)
            if meta["stopped_by_user"]:
                return 0
    except KeyboardInterrupt:
        print("\nDemo stopped.", flush=True)
        return 0
    if args.output is not None:
        write_json(args.output/"summary.json", report)
    return 0 if all(r["placed"] for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())

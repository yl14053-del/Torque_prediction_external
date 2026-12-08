#!/usr/bin/env python3
"""Watch one task scene in a MuJoCo window (nothing is saved).

    python scripts/view_task_scene.py --seed 1002 --robots 1
    python scripts/view_task_scene.py --seed 0 --robots 10 --speed 0.5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from torque_collect import config as C  # noqa: E402
from torque_collect.params import sample_scene  # noqa: E402
from torque_collect.runner import run_scene  # noqa: E402
from torque_collect.viewer import SceneViewer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1002)
ap.add_argument("--robots", type=int, default=1)
ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
args = ap.parse_args()

scene, robots = sample_scene(args.seed, args.robots)
print(f"seed {args.seed}: cube {scene.cube_mass:.2f} kg at {[round(x, 2) for x in scene.cube_xy]}, "
      f"target {[round(x, 2) for x in scene.target_xy]}, press r = {100 * scene.press_r:.1f} cm, "
      f"speed x{scene.speed:.2f}, endings {scene.endings}")
print("planning the trajectory (a few seconds) ...")
v = SceneViewer(speed=args.speed)
try:
    _, meta, _ = run_scene(scene, robots, C.CONTEXT["duration_s"], viewer_cb=v)
finally:
    v.close()
for r in meta["robots"]:
    print(f"r{r['robot']}: ending {r['ending']}  grasp_ok_1={r['grasp_ok_1']}  grasp_ok_2={r['grasp_ok_2']}  "
          f"closure {r['stats'].get('max_abs_closure_err_Nm', float('nan')):.1e} N m")

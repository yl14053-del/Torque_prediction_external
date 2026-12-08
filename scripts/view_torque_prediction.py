"""Replay a recorded task with predicted and measured torques in MuJoCo."""

import argparse
import sys
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plot_torque_prediction import aligned_frames
from torque_collect import config as C
from torque_collect.recorder import load_scene_params
from torque_collect.runner import run_scene

CHANNELS = ("tau_motor", "tau_ext", "tau_ext_tool")
TITLES = ("Motor torque", "Total external torque", "Tool external torque")


def load_replay(trajectory, prediction):
    scene, robots, context_s = load_scene_params(trajectory.parent / "scene.json")
    robot_id = next((i for i in range(len(robots)) if trajectory.name == f"robot_{i:02d}.npz"), None)
    if robot_id is None:
        raise ValueError("Expected a robot_XX.npz belonging to this scene")
    with np.load(trajectory) as src, np.load(prediction) as pred:
        frames, times = aligned_frames(pred, src["time_s"])
        channels = tuple(key for key in CHANNELS if key in pred)
        titles = tuple(TITLES[CHANNELS.index(key)] for key in channels)
        estimates = np.stack([pred[key] for key in channels])
        tool = src["tau_ext_tool"][frames]
        targets = dict(tau_motor=src["tau_motor"][frames], tau_ext_tool=tool)
        if "tau_ext" in channels:
            targets["tau_ext"] = tool + src["tau_ext_link"][frames]
        actual = np.stack([targets[key] for key in channels])
        if estimates.shape != actual.shape:
            raise ValueError("Prediction shape does not match the recorded frames and joints")
        phase = src["task_phase"][frames]
        contact = (src["ext_tool_active"] | src["ext_link_active"])[frames]
        recorded_q = src["q"][frames]
        recorded_cube = src["cube_pos"][frames]
        recorded_opening = src["gripper_opening"][frames]

    # Older recordings store only mean finger opening. Recover the full linkage,
    # and the other robots, from the same simulation state used for each label.
    model = None
    poses = []

    def capture(m, d, sidx, labels, contacts, labeler, k):
        nonlocal model
        model = m
        poses.append(labeler.d_true.qpos.copy())

    print("Reconstructing the recorded scene ...", flush=True)
    arrays, _, _ = run_scene(scene, robots, context_s, probe=capture)
    replay = arrays[robot_id]
    if (frames[-1] >= len(poses)
            or not np.allclose(replay["q"][frames], recorded_q, atol=1e-5)
            or not np.allclose(replay["cube_pos"][frames], recorded_cube, atol=1e-5)
            or not np.allclose(replay["gripper_opening"][frames], recorded_opening, atol=1e-5)):
        raise ValueError("The reconstructed motion differs from the recording; check the scene and model configuration")
    return model, np.asarray(poses)[frames], times, phase, contact, actual, estimates, robot_id, titles


def show(trajectory, prediction, speed):
    model, poses, times, phase, contact, actual, estimates, robot_id, titles = load_replay(trajectory, prediction)
    data = mujoco.MjData(model)
    base = model.body(f"r{robot_id}/{C.ROBOT['base_body']}").id
    data.qpos[:] = poses[0]
    mujoco.mj_forward(model, data)
    keys = SimpleQueue()
    joint, channel = 1, 1  # start on shoulder lift, first available external torque
    fig = mujoco.MjvFigure()
    fig.linename[0], fig.linename[1] = b"Recorded", b"Predicted"
    fig.linergb[0], fig.linergb[1] = [0.35, 0.78, 1.0], [1.0, 0.62, 0.2]
    fig.xlabel = "Time (s)"
    fig.flg_legend = 1
    now = float(times[0])
    paused = False
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put,
                                      show_left_ui=False, show_right_ui=False) as view:
        with view.lock():
            view.cam.lookat[:] = data.xpos[base] + [0.0, -0.5, 0.55]
            view.cam.distance, view.cam.azimuth, view.cam.elevation = 2.7, 120, -23
        print("Viewer open. 1-6: joint, T: torque channel, P: pause, R: restart.", flush=True)
        previous = time.monotonic()
        while view.is_running():
            tick = time.monotonic()
            if not paused:
                now += (tick - previous) * speed
                if now > times[-1]:
                    now = float(times[0])
            previous = tick
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if ord("1") <= key < ord("1") + actual.shape[2]:
                    joint = key - ord("1")
                elif key == ord("T"):
                    channel = (channel + 1) % len(titles)
                elif key == ord("P"):
                    paused = not paused
                elif key == ord("R"):
                    now = float(times[0])
            i = max(0, int(times.searchsorted(now, side="right")) - 1)
            with view.lock():
                data.qpos[:] = poses[i]
                data.time = times[i]
                mujoco.mj_forward(model, data)

            true, pred = actual[channel], estimates[channel]
            heading = f"{titles[channel]} (N m)    Recorded / Predicted"
            names = ["Time", "Phase", "Contact", ""] + [f"J{j + 1}" for j in range(true.shape[1])]
            values = [f"{times[i]:.2f} s" + ("  [paused]" if paused else ""), C.phase_name(int(phase[i])),
                      "yes" if contact[i] else "no", heading]
            values += [f"{a:+8.2f}  /  {b:+8.2f}" for a, b in zip(true[i], pred[i])]
            view.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                            "\n".join(names + ["Keys"]), "\n".join(values + ["1-6 joint | T torque | P pause | R restart"])))

            # Plot every recorded sample in the last four seconds, even if the
            # display refreshes more slowly than the predictor's 200 Hz.
            start = max(int(times.searchsorted(times[i] - 4)), i + 1 - mujoco.mjMAXLINEPNT)
            count = i + 1 - start
            fig.title = f"J{joint + 1}   {titles[channel]} (N m)"
            fig.range[0] = [max(float(times[0]), float(times[i]) - 4), max(float(times[0]) + 4, float(times[i]))]
            for line, series in enumerate((true, pred)):
                fig.linepnt[line] = count
                points = fig.linedata[line, :2 * count].reshape(-1, 2)
                points[:, 0], points[:, 1] = times[start:i + 1], series[start:i + 1, joint]
            viewport = view.viewport
            if viewport is not None and viewport.width and viewport.height:
                width, height = int(viewport.width * 0.42), int(viewport.height * 0.34)
                view.set_figures((mujoco.MjrRect(viewport.left + viewport.width - width, viewport.bottom,
                                                 width, height), fig))
            view.sync()
            time.sleep(max(0.0, 1 / 60 - (time.monotonic() - tick)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="original scene_XXXX/robot_XX.npz")
    parser.add_argument("prediction", type=Path, help="output NPZ from predict_torque.py")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")
    show(args.trajectory, args.prediction, args.speed)

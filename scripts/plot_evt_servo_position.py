#!/usr/bin/env python3
"""Compare commanded and measured joint positions in two unloaded EVT windows."""

import argparse
from pathlib import Path

import numpy as np

from plot_evt_tracking_error import DEFAULT_SOURCE, INK, LATEST, ROOT, SERVO, figure_style
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_positions(trajectory: Path, joint: int, windows, output: Path):
    style, zh = figure_style()
    titles = ("近静止空载", "运动空载") if zh else ("Nearly stationary, unloaded", "Moving, unloaded")
    with np.load(trajectory, allow_pickle=False) as data:
        time = data["time_s"].astype(np.float64)
        positions = data["q"]
        if not 1 <= joint <= positions.shape[1]:
            raise ValueError(f"Joint must be between 1 and {positions.shape[1]}")
        j = joint - 1
        q = positions[:, j].astype(np.float64)
        servo = data["q_cmd_servo"][:, j].astype(np.float64)
        speed = np.abs(data["qd"][:, j])
        unloaded = (~data["contact_tool_box"].astype(bool) & ~data["suction_active"].astype(bool)
                    & np.all(data["tau_ext_tool"] == 0, axis=1))
        valid = data["valid"].astype(bool)

    selections = []
    for start, stop in windows:
        mask = (time >= start - 1e-6) & (time <= stop + 1e-6)
        if not np.isfinite([start, stop]).all() or mask.sum() < 2:
            raise ValueError(f"The window {start:g}–{stop:g} s must include at least two samples")
        if not (valid[mask] & unloaded[mask]).all():
            raise ValueError(f"The window {start:g}–{stop:g} s must contain only valid unloaded frames")
        selections.append(mask)

    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, sharex="col", figsize=(12.3, 6.4),
                                 gridspec_kw={"height_ratios": (1.65, 1)})
        fig.subplots_adjust(left=0.10, right=0.975, top=0.74, bottom=0.12, wspace=0.23, hspace=0.24)
        title = f"J{joint} 伺服指令与实际位置" if zh else f"J{joint} servo command and measured position"
        fig.suptitle(title, x=0.10, y=0.964, ha="left", fontsize=22, fontweight="bold")
        episode = trajectory.stem.removeprefix("episode_")
        case = f"Episode {int(episode):02d}" if episode.isdigit() else trajectory.stem
        detail = ("工具外力矩真值 0 N·m  ·  每列以首帧的 q 为位置零点" if zh else
                  "Simulated tool torque 0 N·m  ·  Each window uses its first measured q as the position origin")
        fig.text(0.10, 0.896, f"{case}  ·  {detail}", color="#435e65", fontsize=10)

        for (top, bottom), window, mask, label in zip(axes.T, windows, selections, titles):
            t = time[mask]
            q0 = q[mask][0]
            measured, = top.plot(t, (q[mask] - q0) * 1000, color=LATEST, lw=1.9,
                                 label="q  实际位置" if zh else "q  Measured position")
            commanded, = top.step(t, (servo[mask] - q0) * 1000, where="post", color=SERVO, lw=1.35,
                                  label="q_cmd_servo  伺服指令" if zh else "q_cmd_servo  Servo command")
            bottom.axhline(0, color="#93a6aa", lw=0.8)
            bottom.plot(t, (servo[mask] - q[mask]) * 1000, color=SERVO, lw=1.4)

            start, stop = window
            peak_speed = speed[mask].max()
            speed_label = f"最大 |qd| {peak_speed:.4g} rad/s" if zh else f"Peak |qd| {peak_speed:.4g} rad/s"
            top.set_title(f"{label}  ·  {speed_label}", loc="left", pad=9, fontweight="bold")
            ticks = np.linspace(start, stop, 5)
            for ax in (top, bottom):
                ax.set_xlim(start, stop)
                ax.set_xticks(ticks, [f"{x:.2f}" for x in ticks])
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.grid(axis="y", color="#dce4e5", lw=0.8)
                ax.set_axisbelow(True)
            bottom.set_xlabel("轨迹时间 (s)" if zh else "Trajectory time (s)")

        axes[0, 0].set_ylabel("相对位置 (mrad)" if zh else "Relative position (mrad)")
        axes[1, 0].set_ylabel("q_cmd_servo − q (mrad)")
        fig.legend(handles=(measured, commanded), loc="upper left", bbox_to_anchor=(0.10, 0.863),
                   ncol=2, frameon=False, borderaxespad=0, labelcolor=INK)
        fig.align_ylabels()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=175, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_SOURCE / "episode_00003.npz")
    parser.add_argument("--joint", type=int, default=2, help="One-based joint index")
    parser.add_argument("--still", type=float, nargs=2, default=(22.41, 22.81), metavar=("START", "END"))
    parser.add_argument("--moving", type=float, nargs=2, default=(18.45, 18.85), metavar=("START", "END"))
    parser.add_argument("--output", type=Path, default=ROOT / "reports/evt_unloaded_servo_position_comparison.png")
    args = parser.parse_args()
    try:
        plot_positions(args.trajectory, args.joint, (args.still, args.moving), args.output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot tracking errors, their rates, and tool torque for complete EVT trajectories."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from plot_torque_prediction import aligned_frames


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "sim_data/evt_dataset_100/run_20261203_213202_124259/config_0009/episodes"
DEFAULT_PREDICTION = (
    ROOT / "runs/torque/evt_100x100_val9_his_81_high2_delta05_cnn"
    / "inference_current_rules_val9/config_0009"
)
DEFAULT_OUTPUT_ROOT = ROOT / "runs/torque/compare_error_q_debug"
REFERENCE_MARKERS = {3: 18.10, 2: 12.74}

INK = "#182f36"
LATEST = "#325ba5"
SERVO = "#008177"
PREDICTION = "#af472b"
CONTACT = "#8ba8c4"
CONTACT_LINE = "#456b8c"
SUCTION = "#50a59a"
SUCTION_LINE = "#26796e"
LOAD = "#c6974c"
LIFT = "#906722"
DROP = "#aa4934"
EVENT = "#77654b"


@dataclass
class Episode:
    time: np.ndarray
    position_error: np.ndarray
    error_rate: np.ndarray
    torque_truth: np.ndarray
    torque_prediction: np.ndarray
    contact: np.ndarray
    suction: np.ndarray
    loaded: np.ndarray
    lifts: np.ndarray
    drops: np.ndarray


def onset_times(time, active):
    return time[np.flatnonzero(active & ~np.r_[False, active[:-1]])]


def load_episode(trajectory: Path, prediction: Path, joint: int) -> Episode:
    with np.load(trajectory, allow_pickle=False) as src, np.load(prediction, allow_pickle=False) as pred:
        time = src["time_s"].astype(np.float64)
        dt = np.diff(time)
        if time.ndim != 1 or time.size < 2 or not np.isfinite(time).all() or not (dt > 0).all():
            raise ValueError(f"{trajectory.name}: time_s must contain increasing, finite timestamps")
        try:
            frames, _ = aligned_frames(pred, time)
        except ValueError as error:
            raise ValueError(f"{prediction}: {error}") from error

        shape = src["q"].shape
        if len(shape) != 2 or shape[0] != time.size or not 1 <= joint <= shape[1]:
            raise ValueError(f"{trajectory.name}: J{joint} is outside the recorded joint data")
        j = joint - 1
        q = src["q"][:, j].astype(np.float64)
        commands = np.column_stack((src["q_cmd"][:, j], src["q_cmd_servo"][:, j]))
        valid = src["valid"].astype(bool)
        if valid.shape != time.shape:
            raise ValueError(f"{trajectory.name}: valid must have one value per source sample")
        errors = np.where(valid[:, None], (commands - q[:, None]) * 1000, np.nan)
        # Store the difference at the later timestamp. NaNs prevent differences across invalid frames.
        rates = np.full_like(errors, np.nan)
        rates[1:] = np.diff(errors, axis=0) / dt[:, None]

        truth = np.where(valid, src["tau_ext_tool"][:, j], np.nan)
        predicted_valid = pred["valid_mask"].astype(bool) if "valid_mask" in pred else np.ones(frames.shape, bool)
        predicted_torque = pred["tau_ext_tool"]
        if predicted_valid.shape != frames.shape or predicted_torque.shape != (len(frames), shape[1]):
            raise ValueError(f"{prediction}: invalid tool torque or prediction mask shape")
        torque = np.full(time.shape, np.nan)
        # Align onto the full source grid so missing or invalid frames break the curve.
        torque[frames] = np.where(predicted_valid & valid[frames], predicted_torque[:, j], np.nan)

        contact = src["contact_tool_box"].astype(bool)
        suction = src["suction_active"].astype(bool)
        lifted = src["lifted"].astype(bool)
        dropped = src["dropped"].astype(bool)
        loaded = lifted & suction & ~dropped
        lifts = onset_times(time, lifted)
        drops = onset_times(time, dropped)
    return Episode(time, errors, rates, truth, torque, contact, suction, loaded, lifts, drops)


def plot_task_states(ax, episode, start, stop, zh):
    labels = ("工具接触", "吸附有效", "提箱有载") if zh else ("Tool contact", "Suction active", "Holding box")
    tracks = (episode.contact, episode.suction, episode.loaded)
    for y, mask, color in zip((2, 1, 0), tracks, (CONTACT, SUCTION, LOAD)):
        ax.axhspan(y - 0.28, y + 0.28, color="#edf1f2", linewidth=0)
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        for begin, end in edges.reshape(-1, 2):
            left = max(start, episode.time[begin])
            right = min(stop, episode.time[min(end, len(episode.time) - 1)])
            if left < right:
                ax.broken_barh([(left, right - left)], (y - 0.28, 0.56), facecolors=color, linewidth=0)
    ax.set_yticks((2, 1, 0), labels, fontsize=8.5)
    ax.set_ylim(-0.45, 2.45)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_episode(axes, episode, window, anchor, title, zh):
    state_ax, position_ax, rate_ax, torque_ax = axes
    time = episode.time
    start, stop = window if window is not None else (time[0], time[-1])
    visible = (time >= start - 1e-6) & (time <= stop + 1e-6)
    if visible.sum() < 2:
        raise ValueError(f"{title}: time window must include at least two samples")
    t = time[visible]
    anchor_index = np.argmin(np.abs(time - anchor)) if anchor is not None and start <= anchor <= stop else None
    contacts = onset_times(time, episode.contact)
    contacts = contacts[(contacts >= start) & (contacts <= stop)]
    suction_starts = onset_times(time, episode.suction)
    suction_starts = suction_starts[(suction_starts >= start) & (suction_starts <= stop)]
    lifts = episode.lifts[(episode.lifts >= start) & (episode.lifts <= stop)]
    drops = episode.drops[(episode.drops >= start) & (episode.drops <= stop)]
    plot_task_states(state_ax, episode, start, stop, zh)
    for ax in axes[1:]:
        if anchor_index is not None:
            ax.axvline(time[anchor_index], color=EVENT, lw=1.0, ls="--", zorder=2)
        ax.axhline(0, color="#93a6aa", lw=0.9, zorder=1)
        ax.grid(axis="y", color="#dce4e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(start, stop)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(7))

    position_ax.plot(t, episode.position_error[visible, 0], color=LATEST, lw=1.45)
    position_ax.plot(t, episode.position_error[visible, 1], color=SERVO, lw=1.35, ls="--")
    rate_ax.plot(t, episode.error_rate[visible, 0], color=LATEST, lw=0.8, alpha=0.75)
    rate_ax.plot(t, episode.error_rate[visible, 1], color=SERVO, lw=0.8, alpha=0.75, ls="--")
    torque_ax.plot(t, episode.torque_truth[visible], color=INK, lw=1.7)
    torque_ax.plot(t, episode.torque_prediction[visible], color=PREDICTION, lw=1.6)

    for markers, verb, color, label_ax, label_y in (
        (contacts, "接触" if zh else "Contact", CONTACT_LINE, position_ax, 0.95),
        (suction_starts, "吸附生效" if zh else "Suction on", SUCTION_LINE, position_ax, 0.84 if contacts.size else 0.95),
        (lifts, "提起" if zh else "Lift", LIFT, torque_ax, 0.95),
        (drops, "掉落" if zh else "Drop", DROP, torque_ax, 0.84 if lifts.size else 0.95),
    ):
        for mark in markers:
            for ax in axes:
                ax.axvline(mark, color=color, lw=1.0, ls=":", zorder=2)
            near_right_edge = mark > start + 0.8 * (stop - start)
            label_ax.annotate(f"{mark:.3f} s {verb}", (mark, label_y), xycoords=("data", "axes fraction"),
                              xytext=(-4 if near_right_edge else 4, 0), textcoords="offset points",
                              ha="right" if near_right_edge else "left", va="top", color=color, fontsize=9)

    if anchor_index is not None:
        sample = time[anchor_index]
        truth, prediction = episode.torque_truth[anchor_index], episode.torque_prediction[anchor_index]
        for ax, values, colors in (
            (position_ax, episode.position_error[anchor_index], (LATEST, SERVO)),
            (rate_ax, episode.error_rate[anchor_index], (LATEST, SERVO)),
            (torque_ax, (truth, prediction), (INK, PREDICTION)),
        ):
            for value, color in zip(values, colors):
                ax.plot(sample, value, marker="o", color=color, ms=4, zorder=5)
        if np.isfinite([truth, prediction]).all():
            label = f"{sample:.2f} s  ·  {truth:.1f} / {prediction:+.1f} N·m"
            label_y = 0.94 - 0.11 * (bool(lifts.size) + bool(drops.size))
            torque_ax.text(0.98, label_y, label,
                           transform=torque_ax.transAxes, ha="right", va="top", color=INK, fontsize=9,
                           bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=3))

    state_ax.set_title(title, loc="left", fontweight="bold", pad=9)
    torque_ax.set_xlabel("轨迹时间 (s)" if zh else "Trajectory time (s)")


def figure_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    cjk_families = ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei",
                    "Noto Sans CJK JP", "Droid Sans Fallback")
    cjk_font = next((font for font in cjk_families if font in available), None)
    style = {
        "font.family": [cjk_font, "DejaVu Sans"] if cjk_font else ["DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#adbec0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#435e65",
        "ytick.color": "#435e65",
    }
    return style, cjk_font is not None


def plot_comparison(cases, joint: int, config: str, is_reference_prediction: bool, output: Path):
    style, zh = figure_style()
    labels = ("位置误差 (mrad)", "误差变化率 (mrad/s)", "工具外力矩 (N·m)") if zh else (
        "Position error (mrad)", "Error rate (mrad/s)", "Tool torque (N·m)"
    )
    with plt.rc_context(style):
        fig, axes = plt.subplots(4, len(cases), sharex="col", squeeze=False,
                                 figsize=(max(7.5, 6.65 * len(cases)), 10),
                                 gridspec_kw={"height_ratios": (0.65, 2.2, 2.2, 2.2)})
        fig.subplots_adjust(left=0.13, right=0.975, top=0.81, bottom=0.08, hspace=0.30, wspace=0.27)
        fig.suptitle("关节跟踪误差与工具外力矩" if zh else "Joint tracking errors and tool torque",
                     x=0.13, y=0.975, ha="left", fontsize=22, fontweight="bold")
        rate_label = "变化率按原始时间戳逐帧差分" if zh else "Error rates use consecutive source timestamps"
        fig.text(0.13, 0.921, f"EVT  ·  {config}  ·  J{joint}  ·  {rate_label}", color="#435e65")

        truth_label = "仿真真值" if zh else "Simulation truth"
        pred_label = ("差分版预测" if zh else "Delta-model prediction") if is_reference_prediction else (
            "预测" if zh else "Prediction"
        )
        handles = [
            Line2D([], [], color=LATEST, lw=1.6, label="q_cmd − q"),
            Line2D([], [], color=SERVO, lw=1.6, ls="--", label="q_cmd_servo − q"),
            Line2D([], [], color=INK, lw=1.7, label=truth_label),
            Line2D([], [], color=PREDICTION, lw=1.7, label=pred_label),
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.13, 0.898),
                   ncol=2, frameon=False, borderaxespad=0)

        for column, (number, episode, window, anchor) in enumerate(cases):
            start, stop = window if window is not None else (episode.time[0], episode.time[-1])
            title = f"Episode {number:02d}  ·  {start:.2f}–{stop:.2f} s"
            plot_episode(axes[:, column], episode, window, anchor, title, zh)
        for ax, label in zip(axes[1:, 0], labels):
            ax.set_ylabel(label)
        fig.align_ylabels()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=175, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, nargs="+", help="Episode numbers (defaults to all trajectories)")
    parser.add_argument("--joint", type=int, nargs="+",
                        help="One-based joint indices (defaults to 2 3, or 2 for --output)")
    parser.add_argument("--window", type=float, nargs=2, action="append", metavar=("START", "END"),
                        help="Optional time limits in seconds. Pass one pair per episode in the same order.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE, help="EVT config's episodes directory")
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION,
                        help="Matching config's per-episode inference directory")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output-dir", type=Path, help="Directory for one PNG per trajectory and joint")
    destination.add_argument("--output", type=Path, help="Single comparison image for explicitly selected episodes")
    args = parser.parse_args()
    if args.output is not None and args.episode is None:
        parser.error("--output requires --episode. Use --output-dir to save separate trajectory images.")
    joints = args.joint if args.joint is not None else ([2] if args.output is not None else [2, 3])
    if args.output is not None and len(joints) != 1:
        parser.error("--output requires one joint. Use --output-dir to save separate joint images.")
    trajectories = (sorted(args.source_dir.glob("episode_*.npz")) if args.episode is None else
                   [args.source_dir / f"episode_{number:05d}.npz" for number in args.episode])
    if not trajectories:
        parser.error(f"no episode files found in {args.source_dir}")
    if args.window and len(args.window) != len(trajectories):
        parser.error("--window requires one START END pair per episode")
    if args.window and any(not np.isfinite(window).all() or not window[0] < window[1] for window in args.window):
        parser.error("each --window needs finite limits with START < END")

    config = args.source_dir.resolve().parent.name
    output_dir = args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_ROOT / config
    reference_source = args.source_dir.resolve() == DEFAULT_SOURCE.resolve()
    reference_prediction = args.prediction_dir.resolve() == DEFAULT_PREDICTION.resolve()
    try:
        for joint in joints:
            cases = []
            for i, trajectory in enumerate(trajectories):
                number = int(trajectory.stem.removeprefix("episode_"))
                episode = load_episode(trajectory, args.prediction_dir / trajectory.name, joint)
                window = args.window[i] if args.window is not None else None
                marker = REFERENCE_MARKERS.get(number) if reference_source and reference_prediction else None
                cases.append((number, episode, window, marker))
            if args.output is not None:
                plot_comparison(cases, joint, config, reference_prediction, args.output)
                print(args.output.resolve())
            else:
                for trajectory, case in zip(trajectories, cases):
                    plot_comparison([case], joint, config, reference_prediction,
                                    output_dir / f"{trajectory.stem}_J{joint}.png")
                print(f"Saved {len(cases)} J{joint} figures to {output_dir.resolve()}", flush=True)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

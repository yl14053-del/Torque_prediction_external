#!/usr/bin/env python3
"""Create a standalone report and static figures for the equal-duration path control."""

import argparse
import csv
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PATHS = ("recorded_original", "replayed_original", "path_plus", "path_minus")
PRIMARY_PATHS = ("recorded_original", "path_plus", "path_minus")
PATH_LABELS = dict(recorded_original="Original", replayed_original="Replay original",
                   path_plus="Shift (+5,+4) cm", path_minus="Shift (-5,-4) cm", station_swap="Exchange stations")
COLORS = ("#475569", "#2563eb", "#0f766e", "#d97706")


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return "<div class='scroll'><table><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + \
        "</tr>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in rows) + "</table></div>"


def figure(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    content = buffer.getvalue()
    return content[content.index("<svg"):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    out = args.result
    metrics, controls, distances, protocol, verified = (read(out / f) for f in (
        "metrics.json", "collection_checks.json", "embedding_distances.json", "protocol.json", "verification.json"))
    primary = metrics["primary_config_balanced"]
    cells = read(out / "crossed_metrics.json")
    names = protocol["configs"]
    labels = read(out / "embedding_labels.json")
    codes = np.load(out / "embeddings.npz")["codes"]
    active_paths = list(PRIMARY_PATHS)
    station_root = out / "station_swap"
    total_cases = verified["evaluation_cases"]
    extra_checks = {}
    if (station_root / "metrics.json").exists():
        station = read(station_root / "metrics.json")
        primary["station_swap"] = station["primary_config_balanced"]["station_swap"]
        cells.extend(c for c in read(station_root / "crossed_metrics.json") if c["path"] == "station_swap")
        distances["station_swap"] = read(station_root / "embedding_distances.json")["station_swap"]
        station_labels = read(station_root / "embedding_labels.json")
        indices = [i for i, label in enumerate(station_labels) if label["path"] == "station_swap"]
        codes = np.concatenate((codes, np.load(station_root / "embeddings.npz")["codes"][indices]))
        labels.extend(station_labels[i] for i in indices)
        active_paths.append("station_swap")
        total_cases += read(station_root / "verification.json")["evaluation_cases"]
        extra_checks = read(station_root / "collection_checks.json")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for row, subset in enumerate(("all", "free")):
        for col, output in enumerate(("motor", "tool")):
            ax = axes[row, col]
            for i, path in enumerate(active_paths):
                values = [primary[path][subset]["by_config"][c]["mae_nm"][output] for c in names]
                spacing = 0.8 / len(active_paths)
                ax.bar(np.arange(5) + (i - (len(active_paths) - 1) / 2) * spacing,
                       values, width=spacing * 0.95, color=COLORS[i], label=PATH_LABELS[path])
            ax.set_xticks(np.arange(5), ["C" + n.split("_")[-1] for n in names])
            ax.set_ylabel("MAE (Nm)")
            ax.set_title(f"{subset}: {output}")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Same physical config, equal-duration three-speed calibrations, 10 fixed tasks/config")
    error_svg = figure(fig, out, "path_control_mae")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    x = np.arange(6)
    for i, path in enumerate(active_paths[1:]):
        spacing = 0.7 / (len(active_paths) - 1)
        axes[0].bar(x + (i - (len(active_paths) - 2) / 2) * spacing,
                    distances[path]["mean_same_config_path_distance_per_joint"],
                    width=spacing * 0.95, color=COLORS[i + 1], label=PATH_LABELS[path])
    between = distances["recorded_original"]["mean_between_config_distance_per_joint"]
    axes[0].plot(x, between, "o--", color=COLORS[0], label="Different configs, original path")
    axes[0].set_xticks(x, [f"J{i+1}" for i in x])
    axes[0].set(ylabel="Mean embedding L2 distance", title="Path change vs physical-config change")
    axes[0].legend(fontsize=8)
    code_rows, tick_labels = [], []
    for config in names:
        for path in active_paths:
            code_rows.append(codes[labels.index(dict(path=path, donor=config))])
            tick_labels.append(config.replace("config_", "C") + ":" + {"recorded_original": "A", "path_plus": "B", "path_minus": "C", "station_swap": "D"}[path])
    arr = np.asarray(code_rows, float)
    # Mean of six per-joint L2 distances, keeping each joint equally weighted.
    matrix = np.linalg.norm(arr[:, None] - arr[None], axis=-1).mean(-1)
    im = axes[1].imshow(matrix, cmap="viridis")
    axes[1].set_xticks(range(len(tick_labels)), tick_labels, rotation=90, fontsize=7)
    axes[1].set_yticks(range(len(tick_labels)), tick_labels, fontsize=7)
    axes[1].set_title("A original; B/C shifted; D station exchange")
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    embedding_svg = figure(fig, out, "embedding_path_vs_config")

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), constrained_layout=True, sharex=True)
    for color, path in zip(COLORS, active_paths):
        source_root = station_root if path == "station_swap" else out
        with np.load(source_root / "calibrations/config_0" / (path + ".npz")) as data:
            for ax, j in zip(axes, (0, 1, 5)):
                ax.plot(data["time_s"], data["q_cmd"][:, j], color=color, label=PATH_LABELS[path], linewidth=1)
                ax.set_ylabel(f"J{j+1} command (rad)")
    rounds = read(out / "calibrations/config_0/path_plus.json")["context"]["rounds"]
    for ax in axes:
        for speed_round in rounds[1:]:
            ax.axvline(speed_round["start_s"], color="#94a3b8", ls="--", lw=0.8)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Calibration time (s); slow / normal / dynamic timing unchanged")
    fig.suptitle("Changed calibration path, fixed start posture and three-speed timing")
    path_svg = figure(fig, out, "reference_commands")

    summary_rows, per_config_rows = [], []
    for subset in ("all", "free", "contact"):
        original = primary["recorded_original"][subset]
        for path in active_paths:
            m = primary[path][subset]
            summary_rows.append([subset, PATH_LABELS[path], f"{m['mae_nm']['motor']:.4f}",
                                 f"{100 * (m['mae_nm']['motor'] / original['mae_nm']['motor'] - 1):+.2f}%",
                                 f"{m['mae_nm']['tool']:.4f}",
                                 f"{100 * (m['mae_nm']['tool'] / original['mae_nm']['tool'] - 1):+.2f}%"])
    for config in names:
        for path in active_paths:
            m = primary[path]["all"]["by_config"][config]
            per_config_rows.append([config, PATH_LABELS[path], f"{m['mae_nm']['motor']:.4f}", f"{m['mae_nm']['tool']:.4f}"])
    cross_rows = []
    for path in active_paths:
        for subset in ("all", "free"):
            wrong = [c for c in cells if c["path"] == path and c["subset"] == subset and c["target"] != c["donor"]]
            own = primary[path][subset]
            mean_wrong = {o: np.mean([c["mae_nm"][o] for c in wrong]) for o in ("motor", "tool")}
            cross_rows.append([PATH_LABELS[path], subset, f"{own['mae_nm']['motor']:.4f}", f"{mean_wrong['motor']:.4f}",
                               f"{own['mae_nm']['tool']:.4f}", f"{mean_wrong['tool']:.4f}"])
    distance_rows = []
    for i in range(6):
        distance_rows.append([f"J{i+1}", *[f"{distances[path]['mean_same_config_path_distance_per_joint'][i]:.4f}"
                                          for path in active_paths[1:]], f"{between[i]:.4f}"])

    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subset", "context", "motor_mae_nm", "motor_relative_change", "tool_mae_nm", "tool_relative_change"])
        writer.writerows(summary_rows)
    closure = max(v["closure_max_nm"] for c in controls.values() for v in c["variants"].values())
    if extra_checks:
        closure = max(closure, max(v["closure_max_nm"] for v in extra_checks.values()))
    speed_rows = [[r["name"], r["speed_multiplier"], f"{r['start_s']:.3f}", f"{r['end_s']:.3f}"] for r in rounds]
    body = f"""
    <h1>等时长三段速：同配置换路径对照</h1>
    <p class='subtitle'>2026-12-02 · 原模型冻结 · 5 个外部 config × 10 条固定任务轨迹 · {total_cases:,} 组预测</p>
    <div class='callout'><strong>结果：对本次平移和虚拟工作位置交换，context 表现出一定稳定性。</strong>
    <p>同配置 path_plus 相比原路径，整体 motor/tool MAE 分别变化 −1.48% / −1.13%；path_minus 分别为 +0.17% / +0.23%；交换两处虚拟工作位置后为 −1.50% / −1.67%。不同配置的 code 差异明显大于同配置换路径造成的 code 差异。这支持一定的路径变化稳定性，不能推断它已经具备任意轨迹不变性或准确物理参数辨识能力。</p></div>
    <h2>实验只改变什么</h2>
    <p>原路径 A 保留。路径 B 将 approach/dip/lift/transfer/lower 五个虚拟标定目标平移 (+5 cm,+4 cm,0)；路径 C 平移 (−5 cm,−4 cm,0)。各个目标的朝向、六关节换向偏移、初始／返回姿态和各段时序均保留。两条路径在评估前固定，未按模型表现选择。</p>
    <p>在查看局部平移结果后，另加探索性路径 D：交换 (0.10,−0.64) 与 (−0.14,−0.70) 两个虚拟工作位置，即绕两点中点将 XY 旋转 180°，保持各目标高度与朝向。最大关节指令变化约 0.327 rad，比平移路径更大。它在独立子目录单独采集和评估，不按结果筛选路径，也不用于调参。</p>
    <p>同一个 config 的真实物理参数和实际伺服增益逐项一致。每种路径都完整执行三种速度。路径变化会自然改变关节运动幅度和实际速度分布，因此这里控制的是速度倍率及时间安排，并不宣称每关节速度数值相同。</p>
    {table(['速度段', '倍率', '开始 s', '结束 s'], speed_rows)}
    <p>规划时长为 28.058 s。旧数据的 phase-0 前缀受指令保持边界影响：config_0 有 5,611 帧，其他各有 5,612 帧。本次按 config 精确匹配其原始首尾时间戳与帧数：后四个配置只在三段运动结束后的 home hold 延长 2 ms；无重采样，无截掉任何速度段。</p>
    {path_svg}
    <h2>先检查生成过程是否引入差异</h2>
    <p>每个 config 额外生成 replayed_original 和三条变化路径，共 20 条新标定记录。原路径重放的 q/q_cmd/motor torque 与原始记录完全一致；其余信号最大差异仅为浮点舍入量级。各新标定均无外部接触、抓持、关节限位或自碰撞，最大动力学闭合误差 {closure:.2g} Nm。</p>
    <p>固定第 20 epoch checkpoint、输入／输出归一化、重力、history 和标签。每个 config 使用原有全部十个 scene 的 robot_00。首轮四种记录与五个 donor config 交叉，追加实验为原路径／工作位置交换两种记录与五个 donor config 交叉，共 1,500 次预测，含两轮重复的原路径对照。原 mismatch 实验的全部 50 组指标重新复现，最大 MAE 差异 {verified['max_original_metric_difference_nm']:.2g} Nm。</p>
    <h2>同配置换路径：任务误差</h2>
    <p>先在各 config 内按有效任务帧汇总，再对 5 个物理 config 等权平均。all 为全部有效任务，free 为无接触任务帧，contact 为存在 tool/link 接触的任务帧。free 未额外筛成只包括空夹爪状态；它与此前 mismatch 的 mask 定义一致。下表变化为相对原路径的百分比，负值表示 MAE 下降。</p>
    {table(['任务子集', 'Context', 'Motor MAE Nm', 'Motor 变化', 'Tool MAE Nm', 'Tool 变化'], summary_rows)}
    {error_svg}
    <h2>Embedding：路径变化与配置变化</h2>
    <p>逐关节比较 48 维 code 的 L2 距离。同配置换路径的距离先对五个配置取均值；不同配置的距离对十对不同配置取均值。热图对六个关节的 L2 距离等权平均，避免将高范数关节的平方和直接作为全部证据。距离不是物理参数辨识分数。</p>
    {table(['关节', *['同配置：原路径 vs ' + p for p in active_paths[1:]], '不同配置：相同原路径'], distance_rows)}
    {embedding_svg}
    <h2>保持新路径后，再换 config</h2>
    <p>对每种路径分别比较同配置 context 与其他四个配置的 context。所有比较使用同一任务 history。这一步检查：换路径以后，物理配置对应关系是否仍然带来收益。</p>
    {table(['标定路径', '任务子集', '正确 config Motor', '平均错配 Motor', '正确 config Tool', '平均错配 Tool'], cross_rows)}
    <h2>能回答到什么程度</h2>
    <p>这组结果支持：当前表示保留了一些跨上述标定路径变化的配置响应信息。替换 context 仍造成平均约 0.14–0.21 Nm 的 motor 预测变化，尽管汇总 MAE 接近，所以不能称预测完全不变。</p>
    <p>平移幅度约 6.4 cm，另有虚拟位置交换；但起始姿态、动作顺序、朝向和速度时序均相同。不同起始姿态和另一类充分激励轨迹仍未覆盖。相近 MAE 也可能来自预测器对 code 变化不敏感，而非 encoder 完全分离了轨迹与动力学。不同 config 错配总体变差提供了额外支持，但无 context 重训基线仍未执行，本实验不能回答 context 比纯 history 模型好多少。</p>
    <p>50 条任务轨迹仍只有 5 个独立物理 config。该结果不证明真实机器人上的稳定性，也不证明摩擦／延迟可被唯一恢复。</p>
    <details><summary>逐配置整体 MAE</summary>{table(['Config', 'Context', 'Motor MAE Nm', 'Tool MAE Nm'], per_config_rows)}</details>
    <h2>文件与复现</h2>
    <p><a href='../README.md'>复现说明</a> · <a href='protocol.json'>采集协议</a> · <a href='collection_checks.json'>标定检查</a> · <a href='metrics.json'>平移结果</a> · <a href='station_swap/metrics.json'>工作位置交换结果</a> · <a href='crossed_metrics.json'>交叉指标</a> · <a href='embedding_distances.json'>Embedding 距离</a> · <a href='summary.csv'>汇总 CSV</a> · <a href='verification.json'>完整性检查</a></p>
    <p>原模型、主代码与旧结果均保持原样，45 个主 Python 文件和 checkpoint 的 SHA-256 已核对。模型没有重训。</p>
    """
    style = "body{max-width:1200px;margin:36px auto;padding:0 24px;color:#172033;font:15px/1.7 system-ui,sans-serif}h1{font-size:30px;line-height:1.3}h2{font-size:22px;margin-top:38px}.subtitle{color:#64748b}.callout{background:#eff6ff;border-left:4px solid #2563eb;padding:18px 22px;margin:24px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;margin:18px 0}th,td{padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:left}th{background:#f1f5f9}svg{max-width:100%;height:auto}a{color:#2563eb}summary{cursor:pointer;font-weight:600}"
    (out / "report.html").write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
                                     "<title>Context path control</title><style>" + style + "</style><body>" + body + "</body></html>")
    print(out / "report.html")


if __name__ == "__main__":
    main()

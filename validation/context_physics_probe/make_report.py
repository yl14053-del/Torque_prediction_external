#!/usr/bin/env python3
"""Render auditable tables and static scientific plots from a completed probe run."""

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

NAMES = {
    "coulomb_Nm": ("库仑摩擦", "Nm", "Coulomb friction"),
    "viscous_Nms_per_rad": ("黏性系数", "Nm·s/rad", "Viscous coefficient"),
    "effective_delay_ms": ("实际执行延迟", "ms", "Effective delay"),
}
METHODS = ("embedding", "input_mean_std", "train_mean")
METHOD_LABELS = ("Embedding", "Input mean/std", "Training mean")
COLORS = ("#2563eb", "#0f766e", "#94a3b8")


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return "<div class='table-wrap'><table><thead><tr>" + "".join(
        f"<th>{html.escape(str(x))}</th>" for x in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>"
        for row in rows) + "</tbody></table></div>"


def save_figure(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue().split("?>", 1)[-1].replace(
        '<!DOCTYPE svg  PUBLIC "-//W3C//DTD SVG 1.1//EN"\n  "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">', "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    out = args.result
    scores, configs, records = (read(out / f) for f in ("metrics.json", "configs.json", "records.json"))
    protocol = read(out / "protocol.json")
    features = np.load(out / "features.npz")
    predictions = np.load(out / "predictions.npz")
    train_configs = [c for c in configs if c["split"] == "train"]
    primary = scores["all_contexts"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    summary = []
    for ax, (family, (name, unit, english)) in zip(axes, NAMES.items()):
        values = [primary[family][m]["scores"]["external"]["mae"] for m in METHODS]
        bars = ax.bar(np.arange(3), values, color=COLORS, width=0.64)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_xticks(np.arange(3), ["Embedding", "Input\nmean/std", "Training\nmean"])
        ax.set_title(english)
        ax.set_ylabel(f"Config-balanced MAE ({unit.replace('·', ' ')})")
        ax.set_ylim(0, max(values) * 1.25)
        improvement = (1 - values[0] / values[2]) * 100
        summary.append([name, unit, *(f"{v:.4f}" for v in values), f"{improvement:+.1f}%"])
    fig.suptitle("Five external physical configurations — frozen encoder / grouped ridge", fontsize=13)
    bars_svg = save_figure(fig, out, "external_mae")

    fig, axes = plt.subplots(2, 6, figsize=(16, 6), constrained_layout=True)
    for row, family in enumerate(("coulomb_Nm", "viscous_Nms_per_rad")):
        external = primary[family]["embedding"]["scores"]["external"]["per_config"]
        valid = primary[family]["embedding"]["scores"]["validation"]["per_config"]
        for j, ax in enumerate(axes[row]):
            truth = np.array([v["truth"][j] for v in external.values()])
            pred = np.array([v["prediction_mean"][j] for v in external.values()])
            std = np.array([v["prediction_std"][j] for v in external.values()])
            ax.errorbar(truth, pred, yerr=std, fmt="o", color=COLORS[0], label="External", capsize=3)
            for i, (t, p) in enumerate(zip(truth, pred)):
                ax.annotate(str(i), (t, p), xytext=(4, 4), textcoords="offset points", fontsize=8)
            v = next(iter(valid.values()))
            ax.scatter([v["truth"][j]], [v["prediction_mean"][j]], marker="D", color="#d97706", label="Val config 9")
            lo = min(truth.min(), pred.min(), v["truth"][j], v["prediction_mean"][j])
            hi = max(truth.max(), pred.max(), v["truth"][j], v["prediction_mean"][j])
            padding = max((hi - lo) * 0.18, 0.05)
            ax.plot([lo - padding, hi + padding], [lo - padding, hi + padding], "--", color="#64748b", lw=1)
            ax.set_xlim(lo - padding, hi + padding)
            ax.set_ylim(lo - padding, hi + padding)
            ax.set_title(f"Joint {j + 1}")
            ax.set_xlabel("Ground truth")
            if j == 0:
                ax.set_ylabel(f"{NAMES[family][2]}\nPrediction ({NAMES[family][1]})")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Per-joint probes: numbers identify external configs; error bars are recording SD", fontsize=13)
    scatter_svg = save_figure(fig, out, "friction_predictions")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for method, color, name in zip(METHODS, COLORS, METHOD_LABELS):
        rows = primary["effective_delay_ms"][method]["scores"]["external"]["per_config"]
        truth = [v["truth"][0] for v in rows.values()]
        pred = [v["prediction_mean"][0] for v in rows.values()]
        ax.scatter(truth, pred, color=color, label=name)
        if method == "embedding":
            for key, v in rows.items():
                ax.annotate(key.split("/")[-1], (v["truth"][0], v["prediction_mean"][0]),
                            xytext=(5, 6), textcoords="offset points", fontsize=9)
    delay_train = [c["effective_delay_ms"] for c in train_configs]
    ax.axvspan(min(delay_train), max(delay_train), color="#e2e8f0", alpha=0.45, label="Training delay range")
    ax.plot([0, 145], [0, 145], "--", color="#64748b", linewidth=1)
    ax.set(xlim=(10, 145), ylim=(10, 145), xlabel="Ground truth delay (ms)", ylabel="Predicted delay (ms)",
           title="Shared arm delay: one target per configuration")
    ax.legend(fontsize=9)
    delay_svg = save_figure(fig, out, "delay_predictions")

    csv_rows = []
    for key in predictions.files:
        protocol_name, family, method = key.split("/")
        for i, record in enumerate(records):
            for h, value in enumerate(predictions[key][i]):
                csv_rows.append(dict(protocol=protocol_name, parameter=family, method=method,
                                     config=record["config"], split=record["split"], kind=record["kind"],
                                     joint=h + 1 if family != "effective_delay_ms" else "shared",
                                     truth=float(features[family][i, h]), prediction=float(value),
                                     source=record["source"]))
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    val_rows, joint_rows, permutation_rows, stability_rows = [], [], [], []
    for family, (name, unit, _) in NAMES.items():
        val_rows.append([name, unit, *(f"{primary[family][m]['scores']['validation']['mae']:.4f}" for m in METHODS)])
        p = primary[family]["embedding"]["scores"]["external"]["permutation"]
        permutation_rows.append([name, f"{p['median_null_mae']:.4f}", f"{p['lower_tail_fraction']:.3f}",
                                 f"{p['bonferroni_three_families']:.3f}"])
        for j, r2 in enumerate(primary[family]["embedding"]["scores"]["external"]["config_mean_r2_per_output"]):
            joint_rows.append([name, "整臂共享" if family == "effective_delay_ms" else f"J{j + 1}",
                               *(f"{primary[family][m]['scores']['external']['mae_per_output'][j]:.4f}" for m in METHODS),
                               f"{r2:.3f}" if r2 is not None else "N/A"])
        for key, v in primary[family]["embedding"]["scores"]["validation"]["per_config"].items():
            stability_rows.append([name, " / ".join(f"{x:.3f}" for x in v["prediction_std"]),
                                   " / ".join(f"{x:.3f}" for x in v["mae"])])

    domain_rows = []
    for c in configs:
        if c["split"] == "external":
            domain_rows.append([c["key"], c["record_count"], c["unique_input_count"],
                                f"{c['effective_delay_ms']:.1f}", f"{c['nominal_delay_ms']:.3f}",
                                c["params"]["command_hz"], f"{c['params']['gravity_ff_scale']:.4f}"])
    secondary_rows = []
    for family, (name, unit, _) in NAMES.items():
        secondary_rows.append([name, unit, *(f"{scores['matched_three_speed'][family][m]['scores']['external']['mae']:.4f}"
                                            for m in METHODS)])
    config_prediction_rows = []
    for family, (name, unit, _) in NAMES.items():
        for split in ("validation", "external"):
            for key, v in primary[family]["embedding"]["scores"][split]["per_config"].items():
                config_prediction_rows.append([key, name, unit,
                                               " / ".join(f"{x:.3f}" for x in v["truth"]),
                                               " / ".join(f"{x:.3f}" for x in v["prediction_mean"])])

    conclusions = []
    for family, (name, unit, _) in NAMES.items():
        emb = primary[family]["embedding"]["scores"]["external"]["mae"]
        base = primary[family]["train_mean"]["scores"]["external"]["mae"]
        feature = primary[family]["input_mean_std"]["scores"]["external"]["mae"]
        conclusions.append(f"{name}：embedding MAE {emb:.3f} {unit}，"
                           f"{'优于' if emb < base else '未超过'}训练均值基线 {base:.3f}，"
                           f"{'优于' if emb < feature else '未超过'}输入统计基线 {feature:.3f}。")
    body = f"""
    <h1>Context embedding 的物理参数 probe</h1>
    <p class='subtitle'>2026-12-02 · 冻结第 {protocol['checkpoint_epoch']} epoch encoder · 9 个训练配置 · 1 个原验证配置 + 5 个外部配置</p>
    <div class='callout'><strong>本次结论</strong><ul>{''.join('<li>' + x + '</li>' for x in conclusions)}</ul>
    <p>当前结果不支持“embedding 已可靠地线性编码了可泛化的库仑摩擦和黏性系数”。延迟存在可读取信号，但外部配置仅 5 个，置乱检验也不足以给出稳健的显著性结论。这不等于证明模型完全没有物理信息，或只记住了配置修正。</p></div>
    <h2>1. 外部测试：主结果</h2>
    <p>同一 probe 在全部三种训练 calibration 上拟合。MAE 先在各配置内部平均，再在配置间等权平均；摩擦参数还对 6 个关节等权平均。R² 不跨关节混算。</p>
    {table(['参数', '单位', 'Embedding MAE', '输入 mean/std MAE', '训练均值 MAE', '相对均值改善'], summary)}
    {bars_svg}
    <h2>2. 标签与划分</h2>
    <p>标签来自每个 robot 的真实 params/servo 元数据。库仑摩擦是 coulomb_Nm（滑动摩擦基值），不是包含 Stribeck 的瞬时摩擦力；黏性系数是 viscous_Nms，对应 τᵥ = −b q̇；延迟是 delay_steps × dt。delay_s 原始抽样值保留作对照，实际延迟量化到 1 ms，且与 command_hz 的零阶保持效应区分。</p>
    <p>冻结模型与归一化。原训练 9 个配置 × 3 种 calibration = 27 条训练样本，但只有 9 个独立物理配置。每个摩擦参数用该关节的 48 维 embedding；整臂共享延迟用 6 × 48 维拼接 embedding。基线使用相同输入的逐关节时间均值和标准差（18 维；延迟拼接为 108 维）。</p>
    <p>Ridge 的 17 个 α 候选为 10⁻³ 至 10⁵。内部留一整个训练 config 调参，所有同配置记录始终一起移动；每折输入标准化与用于 CV 误差平衡的标签尺度只在训练折拟合。每个参数族共享一个 α。测试标签、外部统计及任务 history 均不参与拟合或选 α。没有裁剪增强、非线性 probe 或结果驱动的超参重选。</p>
    <p><strong>config_0009 曾用于 encoder 的 checkpoint 选择</strong>，因此是原验证集结果，不是完全未使用的最终测试集。外部 5 个完整物理参数签名与原 10 个配置均不同，也未参与任何本次拟合。未重训 encoder，不能把内部 CV 称为端到端的 leave-one-config-out。</p>
    <h2>3. 分布差异与重复记录</h2>
    {table(['外部配置', '记录数', '不同输入数', '执行延迟 ms', '原始设定 ms', 'command Hz', 'gravity_ff_scale'], domain_rows)}
    <p>原训练实际延迟范围 {min(delay_train):.0f}–{max(delay_train):.0f} ms；外部 config_2 的 129 ms 属于外推。原训练 gravity_ff_scale 全为 1，外部为 0.9176–0.9873，且 config_1 的 250 Hz 不在原训练采集候选中。外部 parameters.json 的随机范围写着 gravity_ff_scale=[1,1]，与逐机器人实际参数不一致；这里以逐机器人参数作为真值，未用随机范围替代。</p>
    <p>外部 500 条记录只有 50 个不同 calibration 输入，每配置 10 个。这些输入仍属于 5 个物理配置，不能作为 50 或 500 个独立配置计算置信度。每条只取任务之前连续、无接触、无限位、无自碰撞的 phase-0 前缀；采样率均核对为 200 Hz。额外检查全部 15 个配置的一条记录，τᵥ + b q̇ 的最大误差低于 10⁻⁶ Nm。</p>
    <h2>4. 逐关节误差与预测</h2>
    {table(['参数', '关节', 'Embedding MAE', '输入统计 MAE', '训练均值 MAE', 'Embedding 跨配置 R²'], joint_rows)}
    <p>R² 对外部 5 个配置的平均预测逐输出计算。散点误差棒是同配置记录间标准差，不是独立配置的置信区间。只有 5 个配置，R² 很不稳定；负值表示弱于用这 5 个测试真值的均值作常量预测。</p>
    {scatter_svg}{delay_svg}
    <h2>5. 原验证配置与 calibration 稳定性</h2>
    {table(['参数', '单位', 'Embedding MAE', '输入统计 MAE', '训练均值 MAE'], val_rows)}
    {table(['参数', '三种 calibration 的预测标准差（逐关节／共享）', '三种 calibration 的平均绝对误差'], stability_rows)}
    <p>不同 calibration 给出相近预测并不保证物理参数正确；强正则化或接近常量的预测同样可能稳定。config_0009 只有一个配置，因此不报告它的跨配置 R²。</p>
    <h2>6. 标签置乱与同运动对照</h2>
    <p>主 embedding probe 的训练标签按整个 config 置乱 {protocol['permutations']} 次，保持关节／参数的共同排列，每次重新选择 α。外部真实标签保持固定。下尾比例表示随机对应得到同样好或更低 MAE 的频率，使用 +1 校正；三参数族采用 Bonferroni 校正。它是小样本随机对应对照，不能替代更多未见配置的测试。</p>
    {table(['参数', '置乱 MAE 中位数', '下尾比例', '三族校正'], permutation_rows)}
    <p>预先指定的辅助实验仅用 three_speed_28s 拟合，匹配外部 air_pick 三速度标定；不按外部结果选模型。下表只比较外部数据。metrics.json 也保留它对其他 calibration 类型的跨类型预测，不能把那些当成同运动测试。</p>
    {table(['参数', '单位', 'Embedding MAE', '输入统计 MAE', '训练均值 MAE'], secondary_rows)}
    <h2>7. 如何解释与下一步</h2>
    <p>本实验直接检验当前 embedding 中物理参数的线性可读取性与跨配置迁移。9 个训练配置同时随机化了摩擦、Stribeck、伺服带宽、阻尼、积分和延迟，物理参数可辨识性可能受混杂影响。当前的负结果仅适用于这些线性 probe 与数据条件，不能排除非线性编码；正结果也不能证明 torque 网络因果地使用了该参数。</p>
    <p>若继续，应优先增加独立物理配置，并对摩擦、黏性、延迟和伺服参数做受控变化，在相同标定轨迹下验证。完整的 encoder 按配置外层留出重训可另做；本次没有重训，也没有修改训练、推理或模型主代码。</p>
    <details><summary>展开所有配置的真值／平均预测</summary>
    {table(['配置', '参数', '单位', '真值 J1–J6／共享', 'Embedding 平均预测'], config_prediction_rows)}</details>
    <h2>复现与原始结果</h2>
    <p>见上级 README.md。<a href='protocol.json'>协议与 SHA-256</a> · <a href='metrics.json'>完整指标与置乱分布</a> · <a href='predictions.csv'>逐记录预测</a> · <a href='configs.json'>物理配置</a> · <a href='records.json'>输入来源与校验</a> · <a href='probe_weights.npz'>可复用 probe 权重</a></p>
    <p class='small'>Checkpoint: {html.escape(protocol['checkpoint'])}<br>SHA-256: {protocol['checkpoint_sha256']}</p>
    """
    style = """body{max-width:1240px;margin:40px auto;padding:0 24px;color:#172033;background:#fff;font:15px/1.7 system-ui,sans-serif}h1{font-size:30px;line-height:1.3}h2{font-size:22px;margin-top:42px}.subtitle,.small{color:#64748b}.callout{background:#eff6ff;border-left:4px solid #2563eb;padding:18px 22px;margin:26px 0}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:18px 0}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #e2e8f0}th{background:#f1f5f9}svg{max-width:100%;height:auto;margin:12px 0}a{color:#2563eb}.small{font-size:12px;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:600}"""
    (out / "report.html").write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
                                     "<title>Context physics probe</title><style>" + style + "</style><body>" + body + "</body></html>")
    print(out / "report.html")


if __name__ == "__main__":
    main()

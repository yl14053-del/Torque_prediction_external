# Context embedding 物理参数验证

独立的冻结 encoder + Ridge probe 实验。仅导入项目模型与特征处理函数；不修改 `src/`、`scripts/`、`test/` 或 checkpoint，不重新训练 encoder。

当前结果见 [results_20261202/report.html](results_20261202/report.html)。主实验使用最新模型的 9 个训练 config 拟合 probe，按整个 config 内部留一调参，评估原验证 `config_0009` 和外部 `torque_5configs`。外部配置不参与任何拟合、归一化或超参选择。

## 复现

在项目根目录执行，输出目录必须是新目录：

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  /home/kjaebye/miniconda3/envs/neural_actuator/bin/python \
  validation/context_physics_probe/run_probe.py \
  --output validation/context_physics_probe/results_reproduce \
  --permutations 199

/home/kjaebye/miniconda3/envs/neural_actuator/bin/python \
  validation/context_physics_probe/make_report.py \
  validation/context_physics_probe/results_reproduce

/home/kjaebye/miniconda3/envs/neural_actuator/bin/python -m unittest discover \
  -s validation/context_physics_probe -p test_probe.py -v
```

依赖为 NumPy、PyTorch、Matplotlib，均已在 `neural_actuator` 环境中安装；无需安装 scikit-learn。用 `run_probe.py --help` 查看 checkpoint、主数据集、外部数据、随机种子与线程数参数。默认路径均为本次已验证数据。加载器目前针对同型号、同关节顺序的 staged 主数据和 legacy scene 外部数据，不会默默接受不兼容数据。

## 定义与实验规则

- 目标为每关节 `params.coulomb_Nm`、`params.viscous_Nms`，以及整臂共享的 `servo.delay_steps × dt`（ms）。保留原始 `delay_s`，但不能把未实际执行的小于一个仿真步的差异当成可观测真值。库仑标签不含额外 Stribeck 项；黏性单位为 Nm·s/rad。
- 主输入是每关节 48 维冻结 context code。摩擦使用该关节 code；共享延迟拼接 6 个关节 code。没有加入 task history、真实参数、力矩标签、`tau_viscous` 或 `q_cmd_servo`。
- 直接输入基线是同样 9 个模型输入的时间 mean/std，每关节 18 维；共享延迟拼接各关节。另有逐关节／共享训练标签均值基线。
- 训练集每个 config 有 3 条完整 calibration，主实验共 27 条记录、9 个独立配置。同配置全部一起划分，绝不把窗口或关节当成独立 config。预测参数不做范围裁剪。
- 内部留一训练 config 选择 Ridge α。输入标准化与 CV 中逐输出标签尺度只使用各折训练数据；一个参数族共享一个 α。按 17 个预先固定的 α（`logspace(-3, 5, 17)`）选择归一化 MAE 最小者。
- 主实验的 199 次置乱按 config 重排整个物理标签向量，保持关节与参数间的对应，每次重新调 α；外部真值保持固定。保存全部随机对应结果和 +1 校正后的下尾比例。
- 辅助实验仅用 `three_speed_28s` 的 9 条训练 calibration，匹配外部三速度 air-pick。它的外部结果单独报告，不据此挑选“最好”的最终模型；完整结果还含跨其他 calibration 类型的预测，应区分解读。
- 所有样本保留来源与特征 SHA-256。重复的 calibration 输入只编码一次，输出保留全部记录；指标按 config 等权，重复记录不增加独立配置数。R² 只沿外部配置轴逐目标计算，不跨关节混算。

## 输出

| 文件 | 内容 |
|---|---|
| `protocol.json` | 特征提取前写入的协议、划分、版本、源码与 checkpoint SHA-256 |
| `configs.json` / `records.json` | 物理参数、来源、配置签名、原始／实际延迟、输入摘要与重复数 |
| `features.npz` | 冻结 embedding、输入统计基线、真实参数，按 records 顺序对齐 |
| `metrics.json` | CV 曲线、α、训练拟合、原验证及外部误差、逐配置／关节结果、置乱分布 |
| `predictions.npz` / `predictions.csv` | 各协议、各方法的逐记录预测 |
| `probe_weights.npz` | 已还原到原始特征及标签单位的线性权重和截距 |
| `data_checks.json` | 实际记录对黏性定律的独立核对，未用于拟合 |
| `report.html` / `*.png` | 可独立打开的中文报告及可导出的图 |

`predictions.npz` 键为 `协议/参数/方法`。`probe_weights.npz` 对应键后追加 `/coef` 与 `/intercept`。参数键为 `coulomb_Nm`、`viscous_Nms_per_rad`、`effective_delay_ms`；方法为 `embedding`、`input_mean_std`，预测文件另有 `train_mean`。

权重已经吸收训练输入标准化，复用时不要再次对 code 做 StandardScaler。以下验证缓存特征与权重的预测一致性；新 calibration 需要先按 `run_probe.py` 使用相同 checkpoint 特征处理与 encoder：

```python
import numpy as np
from pathlib import Path

root = Path("validation/context_physics_probe/results_20261202")
code = np.load(root / "features.npz")["embedding"]  # [N, 6, 48]
weights = np.load(root / "probe_weights.npz")
key = "all_contexts/coulomb_Nm/embedding"
pred = np.einsum("njd,jd->nj", code, weights[key + "/coef"]) + weights[key + "/intercept"]
np.testing.assert_allclose(pred, np.load(root / "predictions.npz")[key], atol=1e-7)
# 延迟输入改为 code.reshape(len(code), 1, -1)，输出 [N, 1]，单位 ms。
```

## 解释边界

`config_0009` 没参与 encoder 梯度训练，但参与了 checkpoint 选择；独立性更强的是外部 5 个配置。当前实验不是端到端外层留一重训。内部 CV 也只是 probe 调参诊断，因为 encoder 见过这些训练配置。

外部数据存在重力前馈、指令频率及延迟分布变化。逐机器人真实 `gravity_ff_scale` 与外部 manifest 中的随机范围存在不一致，标签与分布分析使用逐机器人参数。外部 500 条记录仍只有 5 个独立物理配置。

线性 probe 成功表示信息可被线性读取，不证明 torque 预测因果地使用了这些参数。失败不能排除非线性信息或更充分数据下的可辨识性。仅 9 个训练配置时，不能把一次低误差或配置聚类当成可靠物理辨识。

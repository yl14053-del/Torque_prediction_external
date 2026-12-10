# UR10e：数据生成、训练、推理与 context mismatch 验证

本文对应 2026-12-02 使用的 **100 config 训练数据 + 35 config 推理数据**。命令从项目根目录执行；数据和 checkpoint 路径以实际保存的文件为准。

## 1. 环境与现有实验

```bash
cd /home/kjaebye/workspace/Torque_prediction

TRAIN_DATA=sim_data/torque_dataset/UR10e100config/run_20261202_133846
EVAL_DATA=sim_data/torque_dataset/UR10e35config/run_20261202_132540
INPUT_STATS=runs/torque/reference_stats/ur10e_100config_20261202_133846_exclude_scene_0009.json
CNN_RUN=runs/torque/shared_context_20261202_180409_424070
TRANSFORMER_RUN=runs/torque/shared_context_20261202_183531_584060
```

已有 Conda 环境：`mujoco` 用于采集；`neural_actuator` 用于训练、推理和报告。批量推理还需要 MuJoCo 来计算 Jacobian，报告需要 NumPy、Matplotlib。依赖定义见 [pyproject.toml](pyproject.toml)。如需在新环境安装，从项目根目录执行对应命令：

```bash
# 在采集环境中安装：
python -m pip install -e '.[collect]'
# 在训练、推理和报告环境中安装全部所需依赖：
python -m pip install -e '.[collect,train,plot]'
```

| 用途 | 实际数据 / checkpoint |
| --- | --- |
| 训练数据 | `UR10e100config/run_20261202_133846`：100 个 config，每个 20 条轨迹，共 2,000 条 |
| 训练 / 验证划分 | 99 个 config 训练，整个 `scene_0009` 留作验证 |
| 独立推理数据 | `UR10e35config/run_20261202_132540`：35 个 config，每个 20 条轨迹，共 700 条 |
| CNN history | `shared_context_20261202_180409_424070/best.pt`，保存于 epoch 6 |
| Transformer history | `shared_context_20261202_183531_584060/best.pt`，保存于 epoch 4 |

35-config 数据的 `parameters.json` 仍记录原计划 `scenes=100` 和原输出父目录；实际 `summary.json` 与文件是 35 个 scene、700 条轨迹，使用时以这些实际记录为准。两次训练都计划 20 epoch，当前日志分别记录到 CNN epoch 7、Transformer epoch 5；`best.pt` 的 epoch 不等于完整计划已经执行完。

## 2. 数据生成：当前实验使用 v1 格式

入口为 [scripts/collect_air_pick_dataset.py](scripts/collect_air_pick_dataset.py)，实际采集实现位于 [src/torque_collect](src/torque_collect)。本节使用不带 `--stage` 的 `air_pick` 模式，生成 `format_version=1` 数据。

每个 scene 对应一套机器人参数；同 scene 的 20 台机器人共享配置，各自执行任务轨迹。随机配置包括关节摩擦、指令更新频率、延迟和伺服参数；任务还随机化方块、目标位置、质量等。任务外力来自真实接触。

每条轨迹先执行无接触的空载标定，再执行抓放任务。默认标定包含 `0.8× / 1.0× / 1.3×` 三档运动，总时长约 28.058 秒；仿真步长 1 ms，记录频率 200 Hz。

生成训练数据（与现有 100-config 实验的主要采集参数对应）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n mujoco \
  python -u scripts/collect_air_pick_dataset.py \
  --mode air_pick \
  --scenes 100 \
  --robots-per-scene 20 \
  --seed 202612022 \
  --workers 8 \
  --output-dir sim_data/torque_dataset/UR10e100config
```

生成一套 35-config 推理数据（使用现有推理数据的基础 seed，显式只采集 35 个 scene）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n mujoco \
  python -u scripts/collect_air_pick_dataset.py \
  --mode air_pick \
  --scenes 35 \
  --robots-per-scene 20 \
  --seed 20261202 \
  --workers 4 \
  --output-dir sim_data/torque_dataset/UR10e35config
```

每次都会创建新的 `run_<时间戳>`。新采集完成后，将 `TRAIN_DATA` / `EVAL_DATA` 更新为终端输出的具体 run 目录。相同 seed 的逐数组复现还依赖源码、机器人模型和仿真版本一致。

保持默认三档标定时，不要额外传 `--context 28.058` 或 `--air-pick-repeats 1`：显式传这两个选项会切换到按时长构造标定的模式。`--workers` 是并行 scene 数量，`--robots-per-scene 20` 才是每个 config 的轨迹数量。

```text
run_<时间戳>/
  parameters.json           # 仿真配置、参数、字段定义
  summary.json              # 实际采集数量、失败场景、抓取和动力学闭合检查
  scene_0000/
    scene.json              # 配置、任务参数、文件列表
    robot_00.npz            # 标定前缀 + 任务 + 可能的等待尾段
    ...
    robot_19.npz
  ...
```

主要标签来自 [labels.py](src/torque_collect/labels.py)：`tau_motor` 是关节执行器力矩 `qfrc_actuator`；`tau_ext_tool` 是工具子树接触产生的关节广义力矩；`wrench_tool_flange` 是法兰传感器坐标系中的 `[Fx,Fy,Fz,Mx,My,Mz]`。

采集后检查 `summary.json` 的实际 scene 数量、失败项和闭合检查。可重放已有 scene，重新仿真并逐数组比较：

```bash
conda run --no-capture-output -n mujoco \
  python scripts/collect_air_pick_dataset.py \
  --replay "$EVAL_DATA/scene_0000"
```

项目也支持 `--stage contexts / episodes` 的 v2 独立标定格式，见 [采集说明](src/torque_collect/README.md)。当前的 `predict_torque_dataset.py` 和本文 mismatch 评估针对 v1；v2 单轨迹推理使用 `predict_torque.py --context-file ...`。

## 3. 模型输入、输出与训练目标

本文列出的已有 checkpoint 使用 9 维输入：关节轴方向 3 维、关节位置 3 维、`q_cmd - q`、`qd`、`tau_rigid_nominal`。当前训练入口默认加入实际关节角度 `q`，插在关节位置之后，变为 10 维；重力方向另走一个分支。Context、history 和当前帧使用相同的特征定义和固定归一化规则。

下方训练命令现在默认训练 10 维模型；复现原有 9 维设置时添加 `--no-include-q`。新 checkpoint 保存 `model_config.include_q`，推理自动选择对应特征；旧 checkpoint 缺少该字段时仍按 9 维加载。数据无需重新采集，新增 `q` 的标准化统计从训练集拟合。已有实验结果属于原有 9 维模型，不代表加入 `q` 后的效果。

**不输入时间戳、任务阶段、任务进度；允许历史顺序和历史窗口内位置编码。** `time_s` 用于采样率核对及绘图；`task_phase` 用于区分标定、任务和统计掩码，不进入模型输入。

两路网络输出为归一化后的：

1. 电机力矩残差：`r_motor = tau_motor - tau_rigid_nominal`。
2. 工具外力矩：`tau_ext_tool`。

反归一化后：

```text
pred_nm = output_mean + output_scale * pred_z
pred_tau_motor = tau_rigid_nominal + pred_nm[..., 0]
pred_tau_ext_tool = pred_nm[..., 1]
```

当前训练默认使用 Nm 空间逐点 Smooth L1，`beta=1 N·m`，每个有效关节帧计算基础损失 `L_motor + L_tool` 后取平均。Motor 的完整力矩误差与残差误差在相同 nominal 下相等。法兰外力由预测工具力矩和目标轨迹 Jacobian 的阻尼逆解得到。

四路 `[history, current, gravity, context]` 拼接为 128 维，然后经过关节间 Transformer 和双通道输出层。History 的两种实现：

| `--history-encoder` | 实现 |
| --- | --- |
| `cnn` | `Conv1d(input_dim,48,kernel_size=81)`，新训练 `input_dim=10`，9 维对照为 `9`，提取当前及过去 80 帧 |
| `transformer` | 81 帧逐帧投影、窗口位置编码、1 层 4-head 时间注意力，取最后 token 后 LayerNorm |

两者新训练默认都使用 81 帧 history，200 Hz 下首尾相隔 400 ms。可用 `--history-frames` 调整。Context encoder 均为膨胀 CNN，窗口 128 帧、步长 64 帧，编码后学习加权汇总。History Transformer 的注意力只读取该预测时刻已经观测的窗口。第 1 节列出的历史实验使用 41 帧 history 和 `1:1` loss 权重。

## 4. 归一化统计

现有实验直接使用第 1 节的 `INPUT_STATS`，它只从训练集的 99 个 scene 各取 `robot_00.npz` 的干净标定前缀，排除 `scene_0009`，共 555,553 帧。该文件记录输入 nominal torque 的逐关节均值和标准差，标准差下限为 1 N·m。

其余输入统计和两路输出统计由训练脚本从训练数据拟合，随 checkpoint 保存。验证及推理都复用这些统计，不在 35-config 数据上重新拟合。

如果重新采集了训练集或改变验证划分，应重建对应输入统计。以下示例仍留出 `scene_0009`，保存为一个新文件；不会覆盖原统计文件：

```bash
REFIT_STATS=runs/torque/reference_stats/ur10e_train_prefix_refit.json
conda run --no-capture-output -n neural_actuator \
  python - "$TRAIN_DATA" "$REFIT_STATS" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

root, output = map(Path, sys.argv[1:])
held_out = {"scene_0009"}  # 必须与训练的 --val-configs 一致
rows, references, slices = [], [], []
for path in sorted(root.glob("scene_*/robot_00.npz")):
    if path.parent.name in held_out:
        continue
    with np.load(path, allow_pickle=False) as data:
        task = np.flatnonzero(data["task_phase"] != 0)
        if not len(task) or task[0] == 0:
            raise ValueError(f"{path}: 缺少标定前缀或任务帧")
        end = int(task[0])
        for flag in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
            if data[flag][:end].any():
                raise ValueError(f"{path}: 标定前缀含 {flag}")
        rows.append(data["tau_rigid_nominal"][:end].astype(np.float64))
    references.append(str(path.resolve()))
    slices.append(dict(file=references[-1], start_frame=0, end_frame_exclusive=end))
if not rows:
    raise ValueError("没有可用的训练标定记录")
values = np.concatenate(rows)
if not np.isfinite(values).all():
    raise ValueError("nominal torque 含非有限值")
stats = dict(mean_nm=values.mean(0).tolist(),
             scale_nm=np.maximum(values.std(0), 1.0).tolist(),
             std_floor_nm=1.0, valid_frames=len(values),
             reference_files=references, reference_slices=slices)
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("x") as stream:
    json.dump(dict(format_version=1, robots={"ur10e": stats}), stream, indent=2)
    stream.write("\n")
print(f"{len(references)} configs / {len(values)} frames -> {output}")
PY

# 后续训练改用刚生成的文件：
INPUT_STATS="$REFIT_STATS"
```

通用的 `scripts/fit_torque_reference_stats.py` 不会自动只选 phase-0 前缀；直接传入完整 v1 任务记录会改变统计范围。要复现本实验的前缀统计，使用上面的显式切片方式。

## 5. 训练

下面是 Transformer history 的完整训练命令。运行后会创建新的 `runs/torque/shared_context_<时间戳>`：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n neural_actuator \
  python -u scripts/train_torque_shared_context.py \
  --data "$TRAIN_DATA" \
  --val-configs scene_0009 \
  --input-stats "$INPUT_STATS" \
  --fusion concat \
  --history-encoder transformer \
  --history-heads 4 \
  --history-layers 1 \
  --history-window-batch-size 512 \
  --context-type all \
  --context-encoder dilated_cnn \
  --context-window 128 \
  --context-stride 64 \
  --full-probability 0.5 \
  --crop-seconds 2 8 \
  --normalize-inputs \
  --epochs 20 \
  --steps-per-epoch 0 \
  --batch-size 8 \
  --chunk 64 \
  --lr 0.0001 \
  --min-lr 0.00001 \
  --lr-schedule cosine \
  --loss smooth_l1 \
  --loss-beta-nm 1.0 \
  --debug-every 1000 \
  --seed 42 \
  --threads 4 \
  --device cuda
```

**训练 CNN history：将上面 `--history-encoder transformer` 改成 `--history-encoder cnn`。** 三个 `--history-heads / --history-layers / --history-window-batch-size` 参数对 CNN 不生效，可以删除；其余参数保持一致。

- `--steps-per-epoch 0`：每个 epoch 遍历全部训练 chunks。
- `--chunk 64` 监督连续 64 帧，默认含 history 的输入长度是 144 帧。
- `--full-probability 0.5`：一半概率使用完整标定，否则随机裁剪 2–8 秒的标定片段。
- v1 数据从同配置的两条候选记录取标定 context；候选记录自身作为任务时使用另一条记录的标定。`--context-type all` 对 v2 表示三类独立标定，对当前 v1 不会额外生成三类 context。
- `--output` 可指定新的训练目录；目录必须不存在。未指定时自动按时间戳创建。
- 当前入口没有训练断点恢复参数；再次运行训练命令是从头训练。

主要输出：`config.json`（参数与划分）、`metrics.jsonl`（每轮训练 loss 和验证指标）、`debug.jsonl`（诊断）、`best.pt`（按 `val.loss_nm` 最低保存）。完整训练循环结束后还会生成 `context_comparison.json`；它是训练入口的验证集对照，不是下面的 35×35 mismatch 报告。

## 6. 批量推理与 MAE

选择要用的训练目录。以下复用已有 Transformer 模型；使用 CNN 时改成 `MODEL_RUN="$CNN_RUN"`，新训练时改成新目录：

```bash
MODEL_RUN="$TRANSFORMER_RUN"
INFER_OUT="$MODEL_RUN/inference"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n neural_actuator \
  python -u scripts/predict_torque_dataset.py \
  "$MODEL_RUN/best.pt" \
  "$EVAL_DATA" \
  "$INFER_OUT" \
  --device cuda \
  --workers 8 \
  --chunk 512
```

推理会自动恢复 CNN / Transformer 结构和归一化统计，以每条轨迹自身的完整干净标定前缀作为 context。`--workers` 用于 CPU 外力重建、统计和绘图；模型在 `--device` 指定设备上运行。无 GPU 时可选择 `--device cpu`，并使用一个新的推理输出目录。

输入可以是具体 run，也可以是只包含一个 run 的父目录；建议用具体 run，避免新增数据后产生歧义。重复相同命令会核对 `manifest.json` 并跳过已完成的 NPZ/PNG/JSON；模型、数据、设备、chunk 或受记录的脚本等发生变化导致 manifest 不一致时，需要新的输出目录。

```text
inference/
  manifest.json
  progress.json / inference.log
  summary.json
  metrics_by_config.csv
  metrics_by_trajectory.csv
  scene_0000/
    robot_00.npz             # 预测值及原始帧索引
    robot_00.json            # 本轨迹的指标
    robot_00.png             # 预测与真值对照
    ...
```

三个 MAE 的定义：

| 指标 | 比较对象 | 平均范围 |
| --- | --- | --- |
| Motor MAE，N·m | 还原后的预测 `tau_motor` 与数据集 `tau_motor` | 有效帧 × 6 个关节 |
| Tool MAE，N·m | 预测 `tau_ext_tool` 与数据集同名标签 | 有效帧 × 6 个关节 |
| Force MAE，N | Jacobian 阻尼逆解的 `[Fx,Fy,Fz]` 与真实法兰外力分量 | 有效帧 × 3 个分量 |

Force MAE 是分量绝对误差的平均，不是外力向量误差的模长。逆解使用目标轨迹的关节状态，阻尼为 `0.02`。

有效帧：`task_phase > 0` 且 `task_phase != 99`，排除 `limit_active` 和 `self_collision`。`contact` 是有效帧中 `ext_tool_active OR ext_link_active` 为真的部分，`free` 是其余有效帧，`all` 包含两者。绘图可以显示等待尾段，但 MAE 不统计这些帧。

`summary.json` 中 `pooled` 是汇总所有有效帧后的指标，等价于按各 config 有效帧数加权；`equal_config_mae` 是先算每个 config 的 MAE，再对 config 等权平均。本文及 mismatch 的跨配置主对比使用后者。

## 7. Context mismatch：重新评估

实现为 [evaluate.py](validation/context_mismatch_35/evaluate.py) 和 [report.py](validation/context_mismatch_35/report.py)。先完成第 6 节的普通推理，它提供一致性核对所需的 `manifest.json` 和每条轨迹的 NPZ/JSON。

对目标 config `i`，固定权重、归一化、任务 history、重力、nominal torque、目标 Jacobian、标签与有效帧，依次换入 35 个 config 的 context。每个 donor 固定选该配置 `robot_00.npz` 的完整标定前缀。

- 700 条任务轨迹 × 35 个 donor = 24,500 个交叉预测组合。
- 另外计算 `zero_code`、`same_config_other_record`、`own_prefix` 三种对照，共 38 种条件。
- 同配置换记录默认取 `robot_01.npz`；目标本身为 `robot_01.npz` 时取 `robot_00.npz`。
- 每条轨迹的 `own_prefix` 预测与原普通推理结果核对；预检查也对照缓存计算与原始 `model.predict`。
- 只保存误差统计和 context 等验证数据，不逐组合保存 24,500 份完整预测轨迹。

从头评估时使用新的输出目录，例如：

```bash
MISMATCH_OUT="$INFER_OUT/context_mismatch_rerun"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n neural_actuator \
  python -u validation/context_mismatch_35/evaluate.py \
  "$MODEL_RUN/best.pt" \
  "$EVAL_DATA" \
  "$INFER_OUT" \
  "$MISMATCH_OUT" \
  --workers 8 \
  --threads 2 \
  --chunk 256 \
  --donor-batch 4
```

四个位置参数依次是 `checkpoint dataset reference output`。**当前 mismatch evaluator 使用 CPU，没有 `--device cuda` 参数。** `workers` 是并行进程数，`threads` 是每进程的 PyTorch 线程数，`donor-batch` 是一次融合计算的 context 数量。上次主评估约 18 分钟，耗时依机器而变。

首次运行要求输出目录不存在。若中断，保持同一模型、数据、reference 和输出目录，在原命令末尾加 `--resume`；恢复使用 `protocol.json` 记录的并行参数，跳过已完成的 `scene_XXXX.json`，未完成的 config 从头评估。恢复会核对 checkpoint 和 evaluator 的哈希，不应在中途修改脚本。`--prepare-only` 可只构建 context bank 和执行预检查，之后用 `--resume` 继续评估。

**适用范围：当前这套 35 个 config 的 v1 数据、双输出 shared-context concat 模型。** CNN history 和 Transformer history 都可以评估，但各自需要先生成自己的普通推理 reference。自检固定读取 `scene_0000/0030/0034` 和特定 donor 索引，报告也按 35-config 实验编写；其他数量、命名或 v2 布局需要先修改脚本，不能只替换路径。

## 8. 生成 mismatch 差值图与报告

新评估完成后：

```bash
conda run --no-capture-output -n neural_actuator \
  python validation/context_mismatch_35/report.py "$MISMATCH_OUT"
```

如果只想重画已经完成的 Transformer 实验，直接运行这一条即可，不需要重新推理：

```bash
conda run --no-capture-output -n neural_actuator \
  python validation/context_mismatch_35/report.py \
  runs/torque/shared_context_20261202_183531_584060/inference/context_mismatch
```

差值矩阵定义为：

```text
M[i,j] = 目标 config i 使用 donor j 的 context 时，相对目标 i 真值的 MAE
ΔMAE[i,j] = M[i,j] - M[i,i]
```

行是任务 config，列是 context 来源；红色正值表示 MAE 增大，蓝色负值表示改善，绿色框对角线为零。C0–C34 对应 `scene_0000`–`scene_0034`。每格显示带符号的两位小数；力矩两张图共用以零为中心的对称色标，外力使用独立的 N 色标。

`M[i,i]` 使用同配置 `robot_00` 的 reference context。`own_prefix` 另指每条任务记录自己的标定前缀，两者分别保存并核对。每个 config 内合并 20 条轨迹的有效帧；跨 config 等权；“错配平均”只平均其余 34 个 donor，不含对角线。

| 输出 | 内容 |
| --- | --- |
| `protocol.json` | 数据、模型、条件、并行参数与哈希 |
| `contexts.npz` / `context_records.json` | Context 编码及来源映射 |
| `preflight.json` | 缓存推理与原实现、外力逆解的预检查 |
| `scene_XXXX.json` | 每个目标 config 的逐轨迹及汇总指标 |
| `progress.json` / `completion.json` | 进度与完成记录 |
| `summary.json` | 正确 / 错配 / 置零等汇总、逐配置结果与 bootstrap 区间 |
| `matrices.npz` | 原始 MAE 矩阵 |
| `mae_change_matrices.npz` | 相对对角线的 MAE 差值矩阵 |
| `mae_change_plot.json` | 差值公式、维度顺序和单位 |
| `mismatch_delta_motor.png/.svg` | 电机力矩差值图 |
| `mismatch_delta_tool.png/.svg` | 工具外力矩差值图 |
| `mismatch_delta_force.png/.svg` | 法兰外力差值图 |
| `mismatch_matrix.png` | 三张差值图的合图 |
| `comparison.png` | 正确 / 错配 / 置零的绝对 MAE 对比 |
| `report.html` | 完整报告，含可滚动差值表及单图链接 |

两个矩阵 NPZ 都有 `all/contact/free` 数组，形状为 `[35,35,3]`：`[任务配置, context来源, 信号]`。信号顺序固定为 `motor, tool, force`；行列配置顺序见 `protocol.json` 的 `configs`。

解释结果时注意：context 置零是推理干预，不等同于单独训练的无 context 模型；同配置记录使用相同的确定性标定运动，因此换记录对照不能证明换标定路径的稳健性；mismatch 能检验正确 context 是否帮助当前模型预测，不能单独证明编码已辨识出某个具体物理参数。

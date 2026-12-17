# Torque Estimation 模型与使用方案

EVT 启动脚本采用双时间轴模型。本目录也保留三种单历史分支基线，供训练和加载已有 checkpoint。

本文的结构和维度以 Python 训练入口默认的 10 维输入为准；加载已有模型时，以 checkpoint 中的 `architecture` 和 `model_config` 为准。下方命令均从项目根目录执行。

当前 [启动脚本](../../scripts/train_ur10e_val9.sh) 使用天机数据，每关节输入 `[q_cmd_servo - q, qd, tau_rigid_nominal]`，独立重力分支保留。双时间轴拼接后仍为 176 维，脚本配置了 4 层关节间 Transformer。

## EVT 双时间轴模型

| 分支 | 输入 | 每关节输出 |
| --- | --- | --- |
| 短历史 | 81 帧 @ 100 Hz，跨度 0.8 s | 48 维 |
| 长历史 | 81 帧 @ 20 Hz，跨度 4 s | 48 维 |
| 当前帧 | 最新 100 Hz 观测 | 24 维 |
| 重力 | 基座坐标系重力方向 | 8 维 |
| 标定 Context | 空载标定段 | 48 维 |

两条时间 Transformer 各用 2 层、4 heads、FFN 96，独立学习位置编码和权重。五路拼接为 176 维，由 2 层关节间 Transformer 融合，使用 4 heads 和 FFN 352。训练监督工具外力矩和电机残差。

200 Hz 任务录制的输入、标签和有效标记使用相同的原始帧索引对齐到 100 Hz。20 Hz 历史直接读取 100 Hz 网格的第 0、5、10 帧等，每五个预测时刻共用一个长分支特征。网格从轨迹开始计数，任务前的可用观测参与历史，起步缺帧用 attention mask 处理。差分监督使用 1 和 10 帧，覆盖 10 和 100 ms，默认权重为 2。

[EVT 启动脚本](../../scripts/train_ur10e_val9.sh) 使用 `--fusion concat --history-encoder dual-rate-transformer`。Checkpoint 记录预测频率 `sample_hz=100` 和长分支频率 `model_config.long_history_hz=20`。空载标定按训练录制的原频率编码，当前 EVT 数据为 `context_sample_hz=200`，窗口 128 帧、步长 64 帧。推理使用对应频率的标定数据。

离线单条和批量推理输出 100 Hz 的 `time_s`，`frame_index` 保留原始录制的索引。在线调用在每个 episode 的第一帧从相位零开始，复用缓存的标定向量。以推理模型为例：

```python
model.eval()
with torch.inference_mode():
    context_code = model.encode_context(calibration_features[None])
stream = model.stream(context_code, gravity[None])

# 每收到一帧 100 Hz 特征就调用一次，输入形状 [关节数, model.config.input_dim]。
tool_nm = stream.step(frame_features)  # [6]，N·m
```

`calibration_features` 和 `frame_features` 采用 checkpoint 的特征定义和名义力矩参考统计，见 `model_features()`。需要开始新轨迹时调用 `stream.reset()`。

## 1. 三版差异一览

| 项目 | 第一版：CNN + Add | 第二版：CNN + Concat | 第三版：History Transformer + Concat |
| --- | --- | --- | --- |
| 主要文件 | [model.py](model.py) | [model_concat.py](model_concat.py) | [model_transformer.py](model_transformer.py) |
| 配置类 | `ModelConfig` | `ConcatModelConfig` | `HistoryTransformerConfig` |
| history encoder | `Conv1d(10, 48, kernel_size=81)` | 与第一版相同 | 81 帧窗口内的时间 self-attention |
| history 输出 | 48 维 | 48 维 | 48 维 |
| 当前帧分支 | `Linear(10, 48)` | `Linear(10, 24)` | 与第二版相同 |
| 重力分支 | `Linear(3, 48)` | `Linear(3, 8)` | 与第二版相同 |
| context 输出 | 每个关节 48 维 | 每个关节 48 维 | 每个关节 48 维 |
| 融合方式 | 四路逐元素相加 | 按 `[history, current, gravity, context]` 拼接 | 与第二版相同 |
| 融合后维度 | 48 | `48 + 24 + 8 + 48 = 128` | 128 |
| 关节间 Transformer | `d_model=48`，4 heads，2 层，FFN=96 | `d_model=128`，4 heads，2 层，FFN=256 | 与第二版相同 |
| 输出头 | `LayerNorm(48) + Linear(48, 2)` | `LayerNorm(128) + Linear(128, 2)` | 与第二版相同 |
| 训练选项 | `--fusion add --history-encoder cnn` | `--fusion concat --history-encoder cnn` | `--fusion concat --history-encoder transformer` |
| 用途 | 复现相加基线 | 比较四路 concat 的效果 | 在 concat 基础上比较时间 encoder 的效果 |

三版默认的 context encoder 都是 dilated CNN。第三版只替换 history encoder，**没有把 context encoder 换成 Transformer，也没有引入 cross-attention**。

## 2. 共同的输入与输出

### 输入特征

新训练默认每帧、每个关节有 10 个输入特征，生成逻辑见 [data.py](data.py) 中的 `model_features()` / `joint_features()`：

| 特征 | 维数 | 含义 |
| --- | --- | --- |
| `joint_axis_base` | 3 | 基座坐标系中的关节轴方向 |
| `joint_pos_base` | 3 | 基座坐标系中的关节位置 |
| `q` | 1 | 实际关节角度，单位 rad |
| `q_cmd - q` 或 `q_cmd_servo - q` | 1 | 同帧指令位置与实际位置的差 |
| `qd` | 1 | 关节速度 |
| `tau_rigid_nominal` | 1 | 标称刚体力矩 |

重力方向 `gravity_dir_base` 是独立的 3 维输入，不包含在这 10 维特征中。真实电机力矩和工具端外力矩用于监督，不作为上述输入特征。

`scripts/train_ur10e_val9.sh` 使用 `--q-command-field q_cmd_servo`，取延迟队列输出的实际伺服指令。任务轨迹和空载标定都从同一帧计算位置误差。两个 Python 训练入口直接调用时默认使用 `q_cmd`。checkpoint 记录所选字段，旧 checkpoint 默认恢复为 `q_cmd`。

两个 Python 入口默认开启 `--include-joint-geometry` 和 `--include-q`。前者控制轴方向和关节位置共 6 维，后者控制绝对关节角 1 维。关闭两者后，当前帧、历史和标定只保留跟踪误差、速度和标称刚体力矩。重力分支始终保留。

`config.input_dim` 由这两个开关推导，特征顺序随 `input_feature_names` 保存。推理按 checkpoint 自动选择特征，缺少 `include_joint_geometry` 的旧模型仍使用关节轴和位置。直接调用 `joint_features()` 默认 9 维，推荐使用 `model_features()` 按配置生成输入。更换输入维度需重新训练。

令 `B` 为 batch size、`J` 为关节数、`H=81` 为默认历史窗口长度、`T` 为连续预测帧数：

| 张量 | 形状 |
| --- | --- |
| history 输入 | `[B, T + H - 1, J, 10]` |
| 当前帧分支输入 | history 最后 `T` 帧，即 `[B, T, J, 10]` |
| gravity 输入 | `[B, 3]` |
| 编码后的 context `z` | `[B, J, 48]` |
| 网络输出 | `[B, T, J, 2]` |

默认训练 `--chunk 64` 表示预测 64 帧，需要输入 `64 + 81 - 1 = 144` 帧。每个预测时刻 `t` 默认读取 `[t-80, t]`，在 200 Hz 下首尾相隔 400 ms。可用 `--history-frames` 调整窗口长度，推理时按 checkpoint 的配置恢复。

### 输出含义与归一化

新训练的三版模型都输出两个通道：

1. motor residual：`tau_motor - tau_rigid_nominal`。
2. tool external torque：`tau_ext_tool`。

训练和验证在 N·m 空间计算每个有效关节帧的基础损失 `L_motor + L_tool`，再对有效关节帧取平均。每路默认使用 Smooth L1，最优 checkpoint 按这个验证损失选择。

大力矩对照实验可在训练命令中添加 `--tool-high-torque-weight 2`。它让真实 `|tau_ext_tool| ≥ 15 N·m` 的关节样本使用 2 倍工具外力矩损失系数，其余关节样本使用基础系数 1。该参数默认为 `1`。验证和 checkpoint 选择使用 `L_motor + L_tool`。日志中的 `val.tool_high_torque` 记录大力矩样本数量及外力矩 MAE。

单历史 shared-context 基线可加 `--tool-delta-loss-weight 0.5` 启用工具外力矩差分监督。间隔为 2 帧和 20 帧（200 Hz 下为 10 ms 和 100 ms），分别对同块内连续有效帧的预测变化量与真值变化量计算 Smooth L1，再取两项平均乘 0.5，加入逐点 loss。`--chunk` 需要大于 20，单历史训练默认关闭差分项。`debug.jsonl` 记录逐点 loss 和两个尺度的差分 loss，checkpoint 按 `val.loss_nm` 选择。

默认训练使用输入归一化和输出 Z-score。网络直接返回的数值不是 N·m，应调用模型实例的 `model.torques_nm(pred, nominal, rated)`，使用 checkpoint 的统计量还原：

```text
网络输出 [..., 2]
    → 输出反归一化
    → residual_nm、tool_nm
    → motor_nm = tau_rigid_nominal + residual_nm
```

输入的参考力矩统计、其他特征统计及输出统计都随 checkpoint 保存；推理不能在验证轨迹上重新拟合这些统计量。训练入口默认 `normalize_inputs=True`，但直接实例化配置类时默认是 `False`，手动构建模型需显式指定。

旧 checkpoint 可能有 3 个输出通道，顺序为 residual、total external torque、tool external torque，并使用旧归一化方案。统一加载器保留兼容处理；当前两通道模型不能直接提供 total external torque。

法兰外力 `Fx/Fy/Fz` 由预测的工具端关节力矩与法兰 Jacobian 做阻尼逆解得到，见 [model.py](model.py) 的 `flange_wrench()`；它不是网络直接输出的第三个通道。

## 3. 三版的计算流程

### 第一版：CNN history + 相加融合

```text
history [81, 10] ─ Conv1d ────────── [48] ──┐
当前帧 [10] ────── Linear(10, 48) ── [48] ──┤
重力 [3] ───────── Linear(3, 48) ──── [48] ──┼─ sum → [48]
context ────────── context encoder ─ [48] ──┘           │
                                                     ↓
                              关节间 Transformer：48 / 4 heads / 2 层
                                                     ↓
                                     LayerNorm(48) + Linear(48, 2)
```

四路分支被投影到相同维度后相加。History CNN 默认按时间顺序处理 81 帧。

### 第二版：CNN history + 四路 concat

```text
history [81, 10] ─ 原 Conv1d ────── [48] ──┐
当前帧 [10] ────── Linear(10, 24) ── [24] ──┤
重力 [3] ───────── Linear(3, 8) ──── [ 8] ──┼─ concat → [128]
context ────────── 原 context 编码 ─ [48] ──┘              │
                                                        ↓
                              关节间 Transformer：128 / 4 heads / 2 层
                                                        ↓
                                     LayerNorm(128) + Linear(128, 2)
```

拼接后，四路特征占据不同的通道区间，再由关节间 Transformer 混合。history encoder 与 context encoder 的结构保持不变，当前帧和重力投影分别改为 24 维和 8 维。

128 来自用户选定的四路维度之和，不要求输入维度一定是 2 的幂。配置中的关系是：

```text
d_model = 2 * width + current_width + gravity_width
d_model % heads == 0
```

`width` 同时控制 history 和 context 的输出宽度。当前训练 CLI 没有暴露这些分支宽度参数；若需调整，应修改配置构造并从头训练对应模型。

### 第三版：时间 Transformer history + 四路 concat

第三版沿用第二版的融合、context 编码、关节间 Transformer 和输出头，只替换 `self.history`：

```text
每个关节、每个预测时刻的 history [81, 10]
    ↓ Linear(10, 48)
时间 tokens [81, 48]
    ↓ 加可学习的位置编码 [81, 48]
时间 Transformer encoder
    d_model=48，4 heads，1 层，FFN=96，dropout=0
    ↓ 取最后一个 token
LayerNorm(48)
    ↓
history 特征 [48]
    ↓ 与 current[24]、gravity[8]、context[48] 拼接
后续结构与第二版相同
```

底层 encoder 沿用 CNN 的接口 `[B*J, 10, L] → [B*J, 48, L-H+1]`。

每个目标帧独立构建一个截止于该帧的 `H` 帧窗口。窗口内 self-attention 可以双向读取已观测帧，预测保持因果。位置编码表示帧在窗口内的位置，因此推理 chunk 的划分不影响预测结果。

| 可配置参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--history-heads` | 4 | 时间 attention 的 head 数，需整除 `width=48` |
| `--history-layers` | 1 | 时间 Transformer 层数 |
| `--history-window-batch-size` | 512 | 一次时间 encoder 调用最多处理的历史窗口数 |

这些参数控制 history encoder，不控制后面的关节间 Transformer。`--history-window-batch-size` 也不等于训练的 `--batch-size` 或 `--chunk`。

例如 batch=8、chunk=64、6 个关节，共有 `8 × 64 × 6 = 3072` 个 history 窗口，默认分 6 次编码。分批可降低临时内存占用，但训练反向传播仍需保留各分批的计算图，不能将它视为等价缩小训练 batch。时间 Transformer 对重叠窗口重复计算，计算与显存开销需要实测。

### 两种 attention 与 cross-attention

| 模块 | token 对应什么 | 作用范围 |
| --- | --- | --- |
| 第三版 history Transformer | 一个关节的 81 个窗口内时刻 | 时间维度 |
| 三版共有的关节间 Transformer | 同一时刻的各个关节 | 关节维度，输入形状为 `[B*T, J, d_model]` |

context 在融合前已压缩为每个关节的 48 维 `z`。当前方案通过 sum 或 concat 使用它，没有 history/context 的 cross-attention。第三版用于单独研究 history encoder 的变化；若以后研究 cross-attention，应作为另一个结构实验。

## 4. 普通 context 与 shared context

这是三版模型各自都有的两种 context 使用方式，不是额外的模型版本：

| 版本 | 普通 context 模型类 | shared context 模型类 |
| --- | --- | --- |
| 第一版 | `TorqueTransformer` | `SharedContextTransformer` |
| 第二版 | `TorqueTransformerConcat` | `SharedContextTransformerConcat` |
| 第三版 | `TorqueTransformerHistory` | `SharedContextTransformerHistory` |

普通模型从标定数据中采样固定窗口，分别编码后平均汇总。默认输入为 `[B, 12, 128, J, 10]`；`context_windows=0` 是旧的单段采样方式。

shared context 的实现见 [shared_context.py](shared_context.py)：接收 `[B, C, J, 10]` 或多个变长 `[C_i, J, 10]` 标定段，按默认 128 帧窗口、64 帧 stride 编码，再通过 `window_score` 为每个关节学习窗口权重，得到 `[B, J, 48]`。这里 `context_windows=0` 不代表把标定段均匀降采样到 128 帧；shared 类有自己的窗口汇总实现。

当前 `scripts/train_ur10e_val9.sh` 调用的是 **shared-context 训练入口**。对于旧格式 scene 数据，训练从相同物理配置的其他轨迹获取标定 context；单轨迹推理可以使用自身任务开始前的干净标定前缀，也可以通过 `--context-file` 提供同一物理配置的独立标定数据。

## 5. 训练使用方案

### 选择版本

两个 Python 入口 [train_torque_estimator.py](../../scripts/train_torque_estimator.py) 和 [train_torque_shared_context.py](../../scripts/train_torque_shared_context.py) 都支持三版选择，直接调用时默认 `--fusion add --history-encoder cnn`。

启动脚本默认启动双时间轴版本。下方单历史分支基线通过追加 `--history-encoder cnn` 或 `--history-encoder transformer` 选择，时间 Transformer 需配合 `--fusion concat`。

下面三条命令是**可选的三个独立实验**。在 GPU 空闲时选择需要的一条执行。

先进入项目根目录：

```bash
cd /home/kjaebye/workspace/Torque_prediction
```

第一版，相加基线：

```bash
bash scripts/train_ur10e_val9.sh \
  --data sim_data/torque_dataset/UR10e100config/run_20261202_133846 \
  --val-configs scene_0009 \
  --input-stats runs/torque/reference_stats/ur10e_100config_20261202_133846_exclude_scene_0009.json \
  --fusion add \
  --history-encoder cnn \
  --output runs/torque/ur10e_val9_add \
  --device cuda
```

第二版，CNN + concat：

```bash
bash scripts/train_ur10e_val9.sh \
  --data sim_data/torque_dataset/UR10e100config/run_20261202_133846 \
  --val-configs scene_0009 \
  --input-stats runs/torque/reference_stats/ur10e_100config_20261202_133846_exclude_scene_0009.json \
  --fusion concat \
  --history-encoder cnn \
  --output runs/torque/ur10e_val9_cnn_concat \
  --device cuda
```

第三版，时间 Transformer + concat：

```bash
bash scripts/train_ur10e_val9.sh \
  --data sim_data/torque_dataset/UR10e100config/run_20261202_133846 \
  --val-configs scene_0009 \
  --input-stats runs/torque/reference_stats/ur10e_100config_20261202_133846_exclude_scene_0009.json \
  --fusion concat \
  --history-encoder transformer \
  --history-heads 4 \
  --history-layers 1 \
  --history-window-batch-size 512 \
  --output runs/torque/ur10e_val9_history_transformer \
  --device cuda
```

上述命令均使用 `neural_actuator` 环境，沿用脚本的 20 epochs、batch size 8、chunk 64、`--steps-per-epoch 0`、学习率 `1e-4 → 1e-5` 的 cosine 调度。`steps-per-epoch=0` 表示每轮遍历全部训练 chunks；直接调用 Python shared-context 入口的默认值是 1188，并非完整遍历。

指定的输入统计文件来自排除 `scene_0009` 后的 99 个配置的标定前缀。更换数据划分时，需要使用与新训练集合一致、未包含验证配置的统计文件。

EVT 启动脚本有固定的输出目录，运行对照实验时用 `--output` 指定一个新目录。直接运行 shared-context Python 入口且省略 `--output` 时，会创建带时间戳的 `runs/torque/shared_context_*` 目录。`config.json` 的 `architecture` 记录实际版本。

### 比较方法

先保留第二版作为当前 concat 基线，再用相同数据划分、统计量、context 设置和训练预算训练第三版。第一版用于比较原相加结构。不能预先认定 Transformer encoder 一定更好；应比较未参与训练的配置上的误差与推理成本。

第一版到第二版同时改变融合方式和关节 Transformer 的宽度，因此两者的结果不能单独归因于 concat。第二版到第三版保留其余结构，更适合评估 history encoder 的变化，但参数量和计算量仍有变化。

模型选择使用验证集最优 `best.pt`，同时关注电机力矩、工具端外力矩，以及接触段/无接触段的 MAE。若某个外部数据集被反复用于选结构和调参，应将其视为验证集，另留测试集做最终评估。

Shared-context 训练每 10 轮保存一个编号 checkpoint，例如 `epoch_0010.pt`。每个保存点也会写入截至该轮验证损失最低的 `best.pt`，如果最优轮次有更新。最后一轮即使未满间隔也会保存。可用 `--checkpoint-every` 调整间隔。

## 6. Checkpoint 加载与推理

### 结构标记与兼容性

统一使用 [model_loading.py](model_loading.py) 的 `model_from_checkpoint()`。不要仅凭目录名称选择模型类。

| 版本 | 普通模型 `architecture` | shared-context 模型 `architecture` |
| --- | --- | --- |
| 第一版 | `None` 或缺省 | `scene_shared_context_v1` |
| 第二版 | `torque_concat_v1` | `scene_shared_context_concat_v1` |
| 第三版 | `torque_concat_history_transformer_v1` | `scene_shared_context_concat_history_transformer_v1` |
| EVT 双时间轴 | — | `scene_shared_context_dual_rate_history_transformer_v1` |

加载器会恢复匹配的配置类和模型类，并严格加载权重。三版的参数结构不同，不能通过改文件名、改结构标记或使用 `strict=False` 当作等价转换。当前训练入口从头训练，没有实现跨版本权重迁移。

在已配置 `PYTHONPATH=src` 的 Python 环境中：

```python
import torch
from torque_estimation.model_loading import model_from_checkpoint

checkpoint = torch.load(
    "runs/torque/shared_context_20261202_180409_424070/best.pt",
    map_location="cpu",
    weights_only=True,
)
model = model_from_checkpoint(checkpoint).eval()
print(checkpoint["architecture"])
print(model.config)
```

这个现有 checkpoint 属于第二版 shared-context CNN + concat。模型实例的 `encode_context()` 可缓存 `z`，随后对每个轨迹 chunk 调用 `predict()`，无需每次重新编码同一个标定段。

### 单条轨迹

[predict_torque.py](../../scripts/predict_torque.py) 按结构标记恢复 checkpoint，在 CPU 上推理。以下示例使用旧模型，输出文件必须尚不存在：

```bash
conda run --no-capture-output -n neural_actuator \
  python scripts/predict_torque.py \
  runs/torque/shared_context_20261202_180409_424070/best.pt \
  sim_data/torque_dataset/UR10e35config/run_20261202_132540/scene_0000/robot_00.npz \
  runs/torque/manual_prediction/scene_0000_robot_00.npz \
  --plot
```

NPZ 保存 `frame_index`、`time_s` 和还原到 N·m 的预测力矩；`--plot` 生成同名 PNG。有 MuJoCo 和机器人元数据时，当前两通道模型的图包含电机力矩、工具端外力矩、法兰三轴外力。

### 整个旧格式数据集

[predict_torque_dataset.py](../../scripts/predict_torque_dataset.py) 支持 **shared-context** checkpoint。旧格式轨迹使用自身干净的标定前缀，EVT 轨迹使用对应配置的独立标定。下面是旧模型的 CUDA 示例：

```bash
conda run --no-capture-output -n neural_actuator \
  python scripts/predict_torque_dataset.py \
  runs/torque/shared_context_20261202_180409_424070/best.pt \
  sim_data/torque_dataset/UR10e35config \
  runs/torque/shared_context_20261202_180409_424070/inference \
  --device cuda --workers 4 --chunk 512
```

每条轨迹保存 `scene_XXXX/robot_XX.npz`、`.png`、`.json`；全部完成后生成 `summary.json`、`metrics_by_config.csv`、`metrics_by_trajectory.csv`。误差统计排除 phase 99 尾部补帧、关节限位和自碰撞，并区分接触段与无接触段。

批量脚本可以恢复中断任务：checkpoint、数据路径、设备、chunk 和脚本版本等 manifest 信息一致时，跳过已有完整 NPZ/PNG/JSON 的轨迹。若 checkpoint 已被后续训练更新，应为新的 checkpoint 使用新的输出目录。

## 7. 修改时应查看的文件

| 文件 | 负责内容 |
| --- | --- |
| [model.py](model.py) | 第一版、公共归一化/力矩还原、法兰 wrench 逆解 |
| [model_concat.py](model_concat.py) | 四路 concat、分支维度和对应关节 Transformer |
| [model_transformer.py](model_transformer.py) | 时间 history encoder、时间位置编码、窗口分批 |
| [shared_context.py](shared_context.py) | 变长标定窗口加权汇总、同配置 context 配对 |
| [model_loading.py](model_loading.py) | checkpoint 结构识别与兼容加载 |
| [data.py](data.py) | 可选关节特征、数据切片、有效帧和目标构造 |
| [normalization.py](normalization.py) | 参考力矩统计与校验 |
| [train.py](train.py) | 普通训练入口实现、公共训练选项和 loss |
| [train_torque_shared_context.py](../../scripts/train_torque_shared_context.py) | shared-context 训练与最优模型保存 |

对应结构检查可参考 [test_torque_concat.py](../../test/test_torque_concat.py)、[test_torque_transformer.py](../../test/test_torque_transformer.py) 和 [test_torque_training.py](../../test/test_torque_training.py)。

[test_torque_q.py](../../test/test_torque_q.py) 检查新增角度的特征顺序、训练统计、各分支梯度、因果预测和旧 9 维 checkpoint 兼容性。

# Torque_prediction

从 `Mujoco_data_collecting` 提取的独立源码项目，用于生成 MuJoCo 力矩数据、训练 context torque estimator、推理和绘图。

当前 100-config 训练、35-config 推理实验的完整操作流程，见 [UR10e 数据生成、训练、推理与 mismatch README](README_UR10e_workflow.md)，包含 CNN / Transformer history 选择、MAE 口径和差值报告生成命令。

项目从原源码独立迁移，原项目保留作备份。当前训练采用按机器人型号、关节统计的输入力矩 Z-score、共享输出 Z-score，以及反归一化后 Nm 空间的 loss。`migration_manifest.json` 记录迁移时的原文件及 SHA-256，不代表后续修改后的文件。

## 目录

```text
Torque_prediction/
  src/torque_collect/       # 配置、运动规划、伺服、仿真、标签、记录器
  src/torque_estimation/    # 数据加载、context encoder、预测网络、训练、诊断
  src/mujoco_robot/         # 采集器依赖的 Kinematics / Mink DLS
  scripts/                 # 采集、训练、推理、绘图和查看入口
  robot/ur10e/             # 独立复制的 XML、网格、许可证
  robot/gripper/robotiq_2f85/
  test/                    # 原有 torque 与采集相关检查
  sim_data/torque_dataset/  # 后续新采集数据的默认位置
  runs/torque/             # 后续新训练结果的默认位置
```

数据集已复制到当前项目，旧 checkpoint 仍保留在原项目：

- 数据集：`sim_data/torque_dataset/run_20261129_193307_853685`（2,073 个文件，已逐文件验证 SHA-256 与源数据一致）
- checkpoint：`/home/kjaebye/workspace/Mujoco_data_collecting/runs/torque/shared_context_fix_full_prob/best.pt`

源码、机器人模型、网格和训练数据均在新目录内，不需要从原项目导入 Python 模块。源数据保留；使用旧 checkpoint 时仍需提供它在原项目中的路径。

## 环境

先进入项目根目录：

```bash
cd /home/kjaebye/workspace/Torque_prediction
```

这台机器已有 `mujoco`（采集）和 `neural_actuator`（训练、推理）Conda 环境，可继续使用。

新环境按功能以 editable 模式安装；源码目录内包含相对定位的机器人资源，运行脚本无需额外设置 `PYTHONPATH`：

```bash
python -m pip install -e '.[collect]'       # 数据生成 / MuJoCo 重放
python -m pip install -e '.[train,plot]'    # 训练、推理、绘图
# 同一个环境安装全部功能：
python -m pip install -r requirements.txt
```

采集代码使用 MuJoCo 4 的多项 damping 和 `qfrc_damper` API；已有数据记录的 MuJoCo 运行版本为 4.0.1。精确重放还需保持原仿真版本和配置，迁移代码本身不改变这些设置。

## 使用现有数据训练

从项目根目录执行，新实验写入 `runs/torque`：

```bash
bash scripts/train_ur10e_val9.sh --output runs/torque/my_run
```

### 训练中断后继续

启动脚本在第 1 次优化器更新、之后每 2,000 次更新和每轮结束时写入 `latest.pt`。用 `--checkpoint-steps` 调整步数间隔。每轮验证后保存 `epoch_XXXX.pt`，验证 loss 创新低时立即更新 `best.pt`。所有权重都先同步临时文件，再原子替换。

如果目录里有 `latest.pt`，在项目根目录使用 `--resume`。它会沿用原参数、模型和归一化统计，恢复 AdamW、学习率调度器、采样顺序、随机裁剪和轮内进度。保留原目录中的 `config.json`、日志及最佳权重，使用相同的数据与运行环境。程序会回退日志中超出断点的部分，并从下一批数据继续。训练中的目录会加锁，避免重复启动。

```bash
bash scripts/train_ur10e_val9.sh --resume runs/torque/my_run
```

恢复时可以追加 `--threads 8` 调整 PyTorch 的 CPU 线程数，也可以用 `--load-workers 12` 调整读取进程数。覆盖值随下一份 `latest.pt` 保存，其余训练参数沿用断点。

旧实验只有 `epoch_XXXX.pt` 或 `best.pt` 时，用 `--init-checkpoint` 加载权重和归一化统计，另选新目录。优化器和学习率调度器会重新初始化，`--epochs` 表示还要训练多少轮。例如已完成 1 轮，计划总共训练 30 轮，可以执行

```bash
bash scripts/train_ur10e_val9.sh --init-checkpoint runs/torque/my_run/epoch_0001.pt \
  --output runs/torque/my_run_from_ep1 --epochs 29 --seed 43
```

### 训练设置

启动脚本默认用 `--load-workers 12` 并行读取和解压任务 NPZ，按原顺序构建训练和验证窗口。加载结束后释放这些进程，训练阶段仍使用 `--threads 16` 和 `--device cuda`。内存紧张时可减少读取进程，用 `--load-workers 0` 恢复串行读取。直接调用 shared-context Python 入口默认串行。

启动脚本默认使用 `--no-include-joint-geometry --no-include-q --q-command-field q_cmd_servo`。每关节只输入 `[q_cmd_servo - q, qd, tau_rigid_nominal]`，短历史、长历史、当前帧和空载标定都使用这三维。重力方向仍由独立分支编码。绝对角度仅用于计算跟踪误差，标称刚体力矩仍包含姿态相关的动力学信息。

追加 `--include-joint-geometry` 可恢复 9 维，再加 `--include-q` 可恢复 10 维。两个 Python 训练入口直接调用时仍默认使用 10 维和 `q_cmd`。切换特征需要新开训练，`--resume` 沿用原模型。

启动脚本默认选择 `--fusion concat --history-encoder dual-rate-transformer`。任务输入和标签对齐到 100 Hz，短历史读取 81 帧，长历史每 5 帧直接取 1 帧并编码最近 81 帧。两路分别使用 2 层时间 Transformer。工具力矩差分以 1 帧和 10 帧计算。架构、在线接口和旧模型选项见 [模型说明](src/torque_estimation/README.md)。

新 checkpoint 保存 `model_config.include_joint_geometry`、`model_config.include_q`、`model_config.q_command_field` 和实际 `input_feature_names`。推理自动恢复这些设置。旧 checkpoint 缺少 `include_joint_geometry` 时保留关节轴和位置。详细结构见 [模型说明](src/torque_estimation/README.md)。

CNN-concat 基线位于 `src/torque_estimation/model_concat.py`。它按 `[history, 当前帧, 重力, context]` 拼接得到 128 维，再进关节间 Transformer（4 heads、2 层、FFN=256）和双通道输出头。

两个 Python 训练入口均支持 `--fusion add|concat`，直接调用时融合方式默认 `add`。用 `bash scripts/train_ur10e_val9.sh --fusion add --history-encoder cnn --output runs/torque/evt_add_baseline` 可运行相加基线。

新 checkpoint 和 `config.json` 保存分支维度与独立结构标记：普通 concat 为 `torque_concat_v1`，shared-context concat 为 `scene_shared_context_concat_v1`。`model_loading.py` 统一按标记恢复模型，供推理和 context 分析脚本使用；旧 shared-context 标记和无结构标记的旧普通模型仍按原实现加载。新结构需重新训练，不能直接完整加载相加模型的权重。

单历史 Transformer 位于 `src/torque_estimation/model_transformer.py`。两个 Python 训练入口通过 `--fusion concat --history-encoder transformer` 选择。它将每个关节的 `[81,10]` 窗口投影为 `[81,48]`，加入可学习的窗口内时间位置编码，再执行时间 self-attention。

每个预测时刻默认读取 `[t-80,t]`。在 200 Hz 下首尾相隔 400 ms，覆盖 EVT 数据集配置的最长 350 ms 指令延迟。两个训练入口均可用 `--history-frames` 调整窗口，推理读取 checkpoint 中保存的长度。窗口内的 attention 可以双向读取已观测帧。默认每个训练 chunk 预测 64 帧，输入为 144 帧。Batch size 为 8 且每台机器人有 6 个关节时，共有 3072 个 history 窗口。`--history-window-batch-size 512` 限制每次时间 attention 的窗口数，训练反向传播仍保留各分批的计算图。可用 `--history-heads`、`--history-layers` 调整时间 encoder。

该版本的结构标记分别为 `torque_concat_history_transformer_v1` 和 `scene_shared_context_concat_history_transformer_v1`，推理入口自动识别。使用本地 100 个 scene 数据、留出 `scene_0009` 时，可执行下面的命令；指定的输入统计文件来自其余 99 个 scene 的标定前缀：

```bash
bash scripts/train_ur10e_val9.sh \
  --data sim_data/torque_dataset/UR10e100config/run_20261202_133846 \
  --val-configs scene_0009 \
  --input-stats runs/torque/reference_stats/ur10e_100config_20261202_133846_exclude_scene_0009.json \
  --history-encoder transformer \
  --output runs/torque/ur10e_val9_history_transformer \
  --device cuda
```

启动脚本使用 `--data` 指定的数据集，整组留出 `config_0009`。默认训练 30 个完整 epoch，batch size 为 16，PyTorch CPU 线程数为 16，学习率由 `1e-4` 余弦降到 `1e-5`。Context 使用独立的 `three_speed_28s` 标定，full probability 为 0.5。

可向脚本追加参数覆盖设置，例如 `bash scripts/train_ur10e_val9.sh --epochs 10`。训练入口新增 `--val-configs config_0009`，支持指定多个 config/scene 名称，并一并排除其他数据目录中具有相同采集 seed 的配置；不能与 `--val-fraction`、`--val-robot-types` 同用。直接运行 Python 训练入口而未指定划分方式时，仍默认留出 `config_0000`，保留旧实验的复现方式。

需要固定输出目录时添加 `--output runs/torque/新的实验名`（该目录必须尚不存在）。新实验写入独立目录，checkpoint 会保存实际训练/验证配置列表。更换划分后的验证分数用于本次实验，不能直接与旧 `config_0000` 验证分数比较。新训练仅输出 motor residual（`tau_motor - tau_rigid_nominal`，保留外力影响）和 tool external torque，不再监督 total external torque。

归一化和 loss 的处理如下：

- 输入 `tau_rigid_nominal`：`(tau_nom - mean_in[type,j]) / std_in[type,j]`，不再除以 `tau_max`。同一型号共用一套逐关节统计量；不会按 `config_XXXX` 或 episode 单独拟合。默认从训练配置的独立 `three_speed_28s` calibration 汇总，验证配置不参与；context/history 共用且训练开始后固定。
- 其余启用的特征：保留位置除以臂展、速度除以 `qd_max` 的物理缩放，`q` 使用弧度值，再使用训练 episode 有效帧的逐通道共享 mean/std；标准差下限为 `1e-4`。已做 Z-score 的力矩通道不会再参与这一步标准化。
- 输出：residual/tool 各一组共享 mean/std，汇总全部训练型号和真实关节，仅使用有效任务帧，排除 calibration/history 前缀、限位、自碰撞、phase 99 尾部等待和批次 padding。网络输出为 Z-score，`pred_nm = output_mean + output_scale * pred_z`。
- **训练、验证及最优 checkpoint 选择均使用 Nm 空间 loss**。先反归一化预测，再与原始 Nm 标签计算每个有效关节帧上的基础损失 `L_motor + 3 × L_tool`，最后对有效关节帧取平均。每路默认使用 Smooth L1，`--loss-beta-nm` 默认 `1.0` Nm。输入/输出标准差下限分别由 `--input-std-floor-nm`、`--output-std-floor-nm` 控制，均默认 `1.0` Nm。启动脚本还在训练时加入工具力矩差分损失，按验证指标 `val.loss_nm` 选择最佳权重。

统计量和来源随 `config.json` / checkpoint 保存，推理直接恢复，不从待预测 episode 重新拟合。完整电机力矩为 `tau_nom + pred_residual_nm`。旧 checkpoint 缺少新版标记时仍按原 `tau_max` 方案还原，应用新方案需要重新训练。

当前使用现有独立 calibration 作为参考。将来有专门的统一参考仿真，可生成 JSON 后用 `--input-stats` 指定；该参数可接受多个型号的文件。示例（将 NPZ 路径换成参考仿真记录）：

```bash
conda run -n neural_actuator python scripts/fit_torque_reference_stats.py \
  --robot-type ur10e --reference REFERENCE_SIMULATION.npz \
  --std-floor-nm 1.0 --output runs/ur10e_reference_stats.json
```

型号默认取 `parameters.json` 中机器人 XML 的父目录名，也可在 `config.robot.model_type` 显式设置。多型号训练可用 `--val-robot-types 型号名` 整型号留出；留出的新型号需通过 `--input-stats` 提供独立参考统计量，输出统计仍只来自训练型号。新型号推理同样支持 `--robot-type`、`--input-stats` 和 `--reach-m`，不修改模型权重或输出统计量。

普通训练入口为 `scripts/train_torque_estimator.py`；查看完整参数可加 `--help`。

## 使用现有 checkpoint 推理

```bash
conda run -n neural_actuator python scripts/predict_torque.py \
  /home/kjaebye/workspace/Mujoco_data_collecting/runs/torque/shared_context_fix_full_prob/best.pt \
  sim_data/torque_dataset/run_20261129_193307_853685/config_0000/episodes/episode_00000.npz \
  runs/torque/inference_config_0000_episode_00000/prediction.npz \
  --context-file sim_data/torque_dataset/run_20261129_193307_853685/config_0000/contexts/three_speed_28s.npz \
  --plot
```

`prediction.npz` 必须是新文件，避免覆盖之前的推理结果。新模型保存 `tau_motor`（加回 nominal 后的完整电机力矩）和 `tau_ext_tool`；旧三输出模型还保存 `tau_ext`。`--plot` 使用 Matplotlib；如同一环境可导入 MuJoCo，会同时绘制法兰外力。已有 checkpoint 的模型结构、归一化统计和臂展信息按原实现自动恢复。

## 生成新的两阶段数据

```bash
conda run -n mujoco python scripts/collect_air_pick_dataset.py \
  --stage contexts --configs 10 --seed 42

# 将 RUN_DIRECTORY 换成上一条命令实际生成的目录
conda run -n mujoco python scripts/collect_air_pick_dataset.py \
  --stage episodes --config-dir RUN_DIRECTORY \
  --episodes-per-config 100 --workers 4
```

未指定 `--output-dir` 时，新数据保存在本项目 `sim_data/torque_dataset/run_<时间戳>`。采集器还支持继续向已有数据集补采，需显式指定原数据集的 `--config-dir`。详细的阶段、字段、随机参数和重放规则见 [采集说明](src/torque_collect/README.md)。其中旧实验记录保留历史路径，新命令以本 README 为准。

## EVT 吸盘批量采集

EVT 使用独立的 v4 采集器，默认 100 个配置、每配置 100 条任务（顶吸/正面各 50 条），每配置独立保存一个含慢/正常/快三档运动的 28s 空载 context。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n mujoco python -u -m suction_collection \
  --configs 100 --episodes-per-config 100 --seed 42 \
  --robots-per-scene 1 --workers 4
```

配置总数不决定场景大小：默认单场景一台机器人，多个 CPU worker 分担小场景。每个配置的六关节摩擦、100Hz 指令频率、150–350ms 延迟及 EVT 惯量计算的伺服增益固定；每条任务重新采样箱子和目标。支持规划/数值失败重采、断点续采及精确重放。新版本需新建运行目录。高度定义、记录字段和参数详见 [EVT 采集说明](suction_collection/README.md)。

使用现有 EVT v4 数据训练，留出整个 `config_0009` 验证。

```bash
bash scripts/train_ur10e_val9.sh \
  --data sim_data/evt_dataset_100/run_20261203_213202_124259 \
  --context-type three_speed_28s \
  --device auto \
  --output runs/torque/evt_100x100_val9
```

输入名义力矩统计使用训练配置的 28 秒标定段，输出目录的 `config.json` 和 `best.pt` 保存本次归一化参数。

## 迁移检查

训练侧原有检查可在 `neural_actuator` 环境执行：

```bash
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_context.py'
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_shared_context.py'
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_training.py'
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_normalization.py'
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_concat.py'
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_transformer.py'
conda run -n neural_actuator python -m unittest discover -s test -p 'test_torque_q.py'
```

采集侧使用 `mujoco` 环境，原检查为 `test_air_pick_timing.py`、`test_air_pick_placements.py`、`test_staged_collection.py`。`test_torque_collect.py` 是完整仿真检查工具，运行时会按参数生成仿真，不属于普通单元测试。

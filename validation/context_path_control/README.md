# 同配置、等时长三段速换路径对照

用同一个机器人 config 执行另一条完整三段速标定，保留速度倍率及时间安排，比较冻结模型在相同任务轨迹上的预测。

当前报告：[results_20261202/report.html](results_20261202/report.html)。结果支持对两种局部平移和虚拟工作位置交换的一定稳定性，不证明任意轨迹不变性。

## 固定内容与干预

- 使用前面 `torque_5configs` 外部数据的 5 个 config，完整保留其真实参数、伺服增益、初始姿态和重力设置。
- 完整三段速仍为 0.8×、1.0×、1.3×，规划时长 28.058 s，速度段边界和动作顺序完全相同。
- `path_plus`：将五个虚拟标定目标平移 (+5 cm,+4 cm,0)。
- `path_minus`：将五个虚拟标定目标平移 (−5 cm,−4 cm,0)。
- 仅移动标定路径，home/start、目标朝向、关节换向偏移与原运动时序保持一致。改变路径也会改变实际关节运动分布，这是所检验的变化之一。
- 两个方向在任务预测评估前固定，不按任务误差挑路径。
- 查看平移结果后，另追加一条更强的探索性路径：交换 (0.10,−0.64) 与 (−0.14,−0.70) 两处虚拟工作位置，目标高度与朝向保持原样，最大关节指令变化约 0.327 rad。其协议与结果位于 `results_20261202/station_swap/`，不按结果选择路径，不用于调参。
- 原路径也重新仿真一次，作为生成流程对照。标定生成脚本在进程内临时替换 planner 回调并恢复，不修改项目源码。
- 旧数据的 context 前缀因指令保持边界而有 5,611 或 5,612 帧，分别到 28.055 或 28.060 s。新 context 精确匹配对应原始帧数和时间戳，后者通过额外 2 ms 末尾 home hold 实现，不重采样、不移除速度段。

## 评估

checkpoint 是 `shared_context_20261201_213430_377475/best.pt`，第 20 epoch。输入和输出统计量均从它恢复，没有重新拟合。

每个 config 使用原数据十个 scene 的 `robot_00`，共 50 条固定任务轨迹。首轮四种记录（原始、重放、两条平移）× 五个 donor config，共 1,000 组预测。追加实验为原路径／工作位置交换两种记录 × 五个 donor config，共 500 组。总计 1,500 次预测，其中原路径对照在两轮中重复。任务 history、重力、真值和有效帧 mask 都不随 context 改变。

主结果在每个物理配置内按有效任务帧汇总，再对五个 config 等权平均。`crossed_metrics.json` 还保留全部交叉配对及逐关节指标。`free` 与此前 mismatch 定义一致，表示未检测到 tool/link 外部接触；没有额外筛成只含空夹爪帧。

本次没有执行无 context 重训，因而不回答“是否优于只用 history 的模型”。

## 复现

从项目根目录运行，采集输出目录必须尚不存在：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/kjaebye/miniconda3/envs/mujoco/bin/python \
  validation/context_path_control/collect.py \
  --output validation/context_path_control/results_reproduce

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  /home/kjaebye/miniconda3/envs/neural_actuator/bin/python \
  validation/context_path_control/evaluate.py \
  validation/context_path_control/results_reproduce

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/kjaebye/miniconda3/envs/mujoco/bin/python \
  validation/context_path_control/station_swap.py collect \
  validation/context_path_control/results_reproduce

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  /home/kjaebye/miniconda3/envs/neural_actuator/bin/python \
  validation/context_path_control/station_swap.py evaluate \
  validation/context_path_control/results_reproduce

MPLCONFIGDIR=/tmp/torque-path-control-matplotlib \
  /home/kjaebye/miniconda3/envs/neural_actuator/bin/python \
  validation/context_path_control/report.py \
  validation/context_path_control/results_reproduce
```

采集如果中断，可给相同的 `collect.py` 命令添加 `--resume`，它只跳过已提交的完整标定文件，并核对协议与主源码哈希。评估入口保留已完成结果，拒绝覆盖 `metrics.json`。

## 输出文件

| 文件 | 内容 |
|---|---|
| `protocol.json` | 采集前固定的路径变化、时长、配置、代码和 checkpoint 哈希 |
| `calibrations/config_*/` | 每配置四种标定 NPZ；三条新记录另附完整场景和检查 JSON |
| `collection_checks.json` | 真实参数、帧数、时刻、运动范围、速度与跟踪误差、重放差异 |
| `evaluation_protocol.json` | 任务选择、mask 和指标定义 |
| `input_checks.json` | 每条 context 的特征和 NPZ SHA-256 |
| `embeddings.npz` / `embedding_labels.json` | 二十个 `[6,48]` code 和顺序标签 |
| `predictions/config_*/scene_*.npz` | 四种同配置 context 的预测，顺序为 `recorded_original,replayed_original,path_plus,path_minus`，形状 `[4,T,6,2]`，通道顺序 motor/tool，单位 Nm |
| `config_*_cases.json` | 逐任务、逐路径、逐 donor 的 all/contact/free 指标 |
| `crossed_metrics.json` | 以配置、路径、donor 和任务子集汇总的全部指标 |
| `metrics.json` | 同配置主结果，五个 config 等权平均 |
| `embedding_distances.json` | 同配置换路径与不同配置同路径的逐关节 code 距离 |
| `verification.json` | 原 50 组指标复现、45 个主代码文件与 checkpoint 完整性 |
| `report.html` / `*.png` / `summary.csv` | 独立报告、可导出图表和汇总 |

工作位置交换子实验也保存同样定义的指标与预测。其 `prediction_nm` 第一维只有两个条件，依次为原始标定和 `station_swap`。报告会自动合并子实验的结果。

没有改动 `src/`、`scripts/`、`test/`，也没有修改旧模型或推理结果。两条新路径均通过原采集器的速度、碰撞及运行期标定检查。

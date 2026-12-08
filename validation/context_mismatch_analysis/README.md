# Context mismatch MAE 降低的诊断

分析对象：`runs/torque/shared_context_20261201_213430_377475/inference/torque_5configs/context_mismatch`。

本次没有修改模型、训练代码、checkpoint 或原始预测。新增文件全部位于当前验证目录。

## 结论

正确 context 在总体上有用，但当前模型没有保证正确 context 在每个输出、关节和运动阶段都最优。部分错配 code 可以补偿随状态变化的预测误差。降低一个汇总 MAE 不等于恢复了更准确的物理参数，也不等于两路输出同时改善。

原实验全部错配的平均 motor MAE 比匹配增加 **19.79%**，tool MAE 增加 **47.68%**。因此不能据局部收益判定模型忽略了 context。

## 复核

- 从原始轨迹和 50 个预测文件重新计算 all/contact/free 的 motor/tool MAE、RMSE：与 `results.json` 的最大差异 **0 Nm**。
- 所有对比使用相同任务帧、真值和 mask。有效任务帧排除限位、自碰撞、phase 99。
- 用当前 checkpoint 重新推理 config_2、config_4 的 scene_0000，分别用匹配 context 和原表中最佳 motor donor：四组预测与保存文件的最大差异均为 **0 Nm**。
- 未修改模型权重、特征归一化、输出归一化、重力、history 或标签。

## 原来两条轨迹的结果

箭头表示“目标配置 ← context 来源”。数字均为 Nm；MAE 越低越好。

| 配对 | motor：匹配 → 错配 | tool：匹配 → 错配 | Smooth L1：匹配 → 错配 |
|---|---:|---:|---:|
| config_1 ← config_0 | 1.685 → 1.678 | 1.088 → 1.246 | 1.099 → 1.174 |
| config_2 ← config_1 | 3.072 → 2.849 | 2.554 → 2.570 | 2.478 → 2.372 |
| config_3 ← config_1 | 2.194 → 1.885 | 1.042 → 1.480 | 1.338 → 1.392 |
| config_4 ← config_0 | 1.860 → 1.639 | 0.752 → 0.734 | 1.008 → 0.885 |

motor 指标并不是训练目标的全部：训练优化的是 motor residual 与 tool 两路等权的 Nm Smooth L1。因为 nominal 相同，motor residual 的预测误差等于完整 motor torque 的预测误差。

### 阶段间抵消：config_2 ← config_1

| 阶段 | motor：匹配 → 错配 | tool：匹配 → 错配 |
|---|---:|---:|
| 接触 | 4.828 → 3.636 | 4.417 → 3.479 |
| 无接触 | 1.502 → 2.145 | 0.890 → 1.759 |

该配对在接触阶段降低两路误差，但无接触阶段同时恶化。接触样本占 47.20%，所以 motor 总收益为约 `0.472 × 1.192 − 0.528 × 0.643 = 0.223 Nm`。正确 context 在无接触阶段更好；错配后的总体下降来自两种状态的加权合并。

### 输出与关节间抵消：config_3 ← config_1

motor 总 MAE 降低 0.309 Nm，但 tool 增加 0.438 Nm，原两条轨迹的联合 Smooth L1 反而上升。

motor 的逐关节 MAE 改善（正数表示改善）为：

`J1 +1.727，J2 +2.024，J3 −1.774，J4 −0.128，J5 +0.004，J6 +0.002 Nm`。

所以“motor MAE 降低”也掩盖了 J3 明显恶化。收益主要发生在无接触状态：motor 2.048 → 1.333 Nm；接触状态则 2.361 → 2.513 Nm。

### 不只是常量偏置：config_4 ← config_0

主要 motor 收益在 J1/J2，分别约 1.007/0.871 Nm；J3/J4 分别恶化约 0.265/0.285 Nm。

诊断性地只保留每关节预测变化的时间均值（固定平移），motor MAE 会从 1.860 变为 **1.881**，不能复现实际错配后的 **1.639**。config_3 的固定平移同样不能复现收益。因此应描述为随运动状态变化的条件修正，而不是简单的常量 bias 修正。此分解只用于事后诊断，没有据测试标签拟合新的部署模型。

### 两路预测的反向联动

config_2 ← config_1 的 motor/tool 预测变化在 J2/J3 上相关系数分别约 **−0.952/−0.978**；config_3 ← config_1 分别约 **−0.902/−0.986**。变化呈明显反向联动，与网络在电机力矩和外力解释之间调整的现象一致。

这是输出变化的观察，不能单靠相关性宣称已经定位了某个物理参数的因果作用，也不是代码里施加了两路输出严格相反的约束。

## 额外 8 个 scene 的验证

先仅从原表选择每个目标的最佳 motor donor，固定 donor 后再评估其余 scene_0001/2/3/4/6/7/8/9 的 robot_00，共 32 条新轨迹，每条分别使用匹配与已选错配 code。没有根据新增结果重新挑 donor。

| 固定配对 | motor：匹配 → 错配 | motor 改善 scene 数 | tool：匹配 → 错配 | tool 改善 scene 数 |
|---|---:|---:|---:|---:|
| config_1 ← config_0 | 1.928 → 1.789 | 6/8 | 1.360 → 1.403 | 4/8 |
| config_2 ← config_1 | 2.975 → 2.730 | 5/8 | 2.428 → 2.464 | 4/8 |
| config_3 ← config_1 | 2.112 → 1.773 | 8/8 | 0.924 → 1.270 | 0/8 |
| config_4 ← config_0 | 2.011 → 1.783 | 8/8 | 0.807 → 0.814 | 4/8 |

MAE 按有效关节帧数汇总；scene 胜率逐 scene 计算。config_3/config_4 的 motor 收益可在额外轨迹稳定复现，不能全部归为原两条轨迹的偶然最小值。但 config_4 原表中很小的 tool 改善没有在其余 scene 的汇总中保持；config_3 的 tool 则每个新 scene 都变差。

这些是同物理配置下的新轨迹，不是新的独立 config，不能扩充物理配置层面的样本量。

## 对根因的判断边界

数据直接支持：阶段／关节／输出之间的误差抵消，以及某些配对上可复现的条件预测修正。

模型层面的合理解释是：context 分支只受力矩损失训练，学到的是与 history 共同作用的条件表示；正确配置的表示在有限数据和分布变化下不一定让近似预测器达到最小误差。另一配置的 code 可以在某些任务状态上提供更合适的修正，即使它的真实参数不匹配。

此前物理 probe 未验证出库仑摩擦和黏性系数的可靠跨配置线性可读性，与上述结果一致，但它不证明 embedding 完全没有这些信息。外部 gravity_ff_scale 为 0.9176–0.9873，而训练为 1；config_2 延迟为 129 ms，超过原训练实际 20–95 ms。这些是泛化误差的可能来源，尚不能据错配矩阵分离各因素的因果贡献。要定位具体物理成因，需要保持其余参数固定的干预或更多受控配置。

## 复现与原始结果

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  /home/kjaebye/miniconda3/envs/neural_actuator/bin/python \
  validation/context_mismatch_analysis/analyze.py \
  --output validation/context_mismatch_analysis/results_reproduce
```

输出目录必须尚不存在。结果文件：

- [protocol.json](results_20261202/protocol.json)：数据路径、原 checkpoint 校验值、固定 donor 与追加 scene。
- [saved_prediction_analysis.json](results_20261202/saved_prediction_analysis.json)：原预测复核、逐关节／阶段误差、固定平移分解、两路预测变化相关性。
- [additional_scenes.json](results_20261202/additional_scenes.json)：四组原预测重现核对、32 条额外轨迹逐 scene 指标及汇总。

`gain_nm` 定义为 matched MAE − swapped MAE，正数表示改善。数组的输出顺序均为 motor、tool；逐关节矩阵为 `[output, joint]`。

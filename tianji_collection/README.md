# Tianji 右臂力矩采集

从仓库根目录运行。采集只加载 `robot/tianji` 中的双臂 CAD 模型和碰撞网格，两套 AG95 资产放在 `robot/tianji/gripper`。运行时不依赖 ROS、遥操作工程或 UR10e 代码。可使用现有的 `mujoco` Conda 环境，独立依赖列在 [requirements.txt](requirements.txt)。

```bash
# 查看一条带障碍的横抓、推移和放回
conda run --no-capture-output -n mujoco python -m tianji_collection --stage demo --case 5 --render

# 查看一次 +Y 横移中松爪掉落
conda run --no-capture-output -n mujoco python -m tianji_collection \
  --stage demo --case 1 --drop-probability 1 --render

# 两套独立的伺服配置，每套 3 条 context 和 16 条抓推轨迹
conda run --no-capture-output -n mujoco python -m tianji_collection \
  --configs 2 --episodes-per-config 16 --workers 4

# 续采或增加条数
conda run --no-capture-output -n mujoco python -m tianji_collection --stage episodes \
  --run sim_data/tianji_torque_dataset/run_实际时间戳 --episodes-per-config 36

# 重放任一 context 或 episode，逐数组核对
conda run --no-capture-output -n mujoco python -m tianji_collection --stage replay \
  --replay sim_data/tianji_torque_dataset/run_实际时间戳/config_0000/episodes/episode_00002.npz
```

`--stage contexts` 只采空载校准。`--stage episodes --run …` 读取同一运行目录的配置，跳过已提交记录。`--output` 指定新运行目录的父目录，默认是 `sim_data/tianji_torque_dataset`。NPZ 和 JSON 分别原子写入，JSON 最后提交。运行锁避免同时写同一个目录。续采和重放会检查采集代码、模型资产和数值库版本。

## 场景与采样

- 默认 `horizontal` 布局用 `candy` 固定左臂。右臂直接初始化在横抓姿态、方块中心沿世界 `−X` 退 **4.5 cm** 的张爪位置。接近并夹取 50 mm 方块后抬起 5 cm，从抓取点沿 `+X` 持物前进 **30 cm**。方块朝向在 ±15° 内采样，质量在 **300–700 g** 内均匀采样。
- 推完先沿 `−X` 撤回，再沿世界 Y 移动 **5–15 cm**。横移期间 TCP 的 X、高度保持固定，目标 Y 在 **−0.50 至 −0.12 m** 内采样。持物回合在目标停留 **0.5 秒**，沿原关节路径撤回并在原台座放下，最后回张爪起始位。
- 沿 `−Y` 横移时同时绕世界 `+Y` 轴转 **15–50°**。遇到腕部限位时会尝试缩短 X 回撤，或重抽目标和角度。沿 `+Y` 横移保持朝向，每组布置默认有 **25%** 的概率在移出台座后松爪，方块在仿真中自由下落，夹爪继续走完横移并张爪返回。用 `--drop-probability` 调整概率，`0` 关闭，`1` 强制在 `+Y` 回合触发。同组无障碍和有障碍记录共享轨迹及松爪时机。
- 方块台座比桌面高 **4–20 cm**，按四个高度区间抽样。取物点在世界系 `X = 0.38–0.42 m`、`Y = −0.44 至 −0.18 m` 内采样。障碍自由放在同高的独立滑台上，方块能够在较高处抓取并碰到障碍侧面。
- 障碍物保持 **20 × 30 × 12 cm**，近侧面中心位于取物点前方 **11.5–14.5 cm**，左右偏移不超过 4.5 cm。朝向默认取 `−30°、0°、+30°`，可用 `--obstacle-yaws` 指定 ±30° 内的角度。方块与障碍面的相对夹角限制在 25° 以内，让方块有空间先于夹爪接触障碍。前进段的 Y 固定。
- 每种布置生成一条无障碍对照，并在 **320–500 g**、**650–800 g**、**1000–1500 g** 三档里各采一条障碍记录。同一布置的四条轨迹共享参考。首批 16 条覆盖四个高度区间。规划会筛掉不可达和会碰撞的布置，再按同一种子重抽。
- `--empty-pair-probability` 可以给抽中的完整布置组补采四条无方块对照。默认 `0`，设为 `0.25` 时，长期平均约每四组补一组空载对照，约占总回合的 20%。对照复用同一伺服配置、台座、障碍及关节和夹爪指令，包括原定的松爪动作。夹爪仍可能直接碰到障碍，接触照常记录。文件名带 `_empty`，JSON 和 NPZ 中的 `cube_present` 为 `false`。
- 方块或右夹爪接触障碍时继续跟踪参考。臂体或腕部碰到障碍、双臂自碰撞、意外掉落或提起失败会结束该回合。结构碰撞只排除了 CAD 中常态重叠的右肩轴承和右腕两层壳体，双臂相互碰撞保持启用。
- 提起判定按 1 kHz 的实际伺服阶段执行。在抬升和随后的持物停顿内，双指同时接触方块、方块最低角点高于支撑面且方块与支撑物没有接触，连续满足 50 ms 就记录 `lift_s` 和 `lifted`。最低角点按方块实际朝向计算。允许低刚度下抬升不足 22 mm 的稳定夹持继续运行。到接近障碍阶段仍未确认提起时中止。
- 提起后至放回或计划松爪前，连续 20 ms 失去双指夹持，或脱手后触及支撑物，判为意外掉落。仍夹持时方块重新接触支撑物，按碰撞中止，保留 `dropped=false`。抬升及搬运时右夹爪碰到支撑物也会中止。支撑物包括桌面、取物台座和推移滑台。计划松爪和正常放回沿用各自的判定。
- `--layout vertical` 采原有的桌面竖抓任务，障碍质量档位仍为 0.8、1.5、3 kg。这次布局更新需要新建运行目录，已有数据仍可由训练加载器读取。
- 仿真以 1 kHz 运行、200 Hz 记录。空载 context 仍从 `candy` 起步，为 3 秒及 28 秒多正弦波和 28 秒三档往返。同一配置的任务与 context 使用相同伺服参数。夹爪力限、惯量和摩擦是仿真参数，真机迁移时需要校准。

## 输出与坐标系

运行目录保留 `parameters.json`、`summary.json` 和各 `config_*/contexts`、`config_*/episodes`。文件格式兼容现有力矩训练的 v2 加载器。训练时至少采两套有任务记录的配置，例如将新运行目录传给 `scripts/train_torque_shared_context.py --data`。

- 训练坐标系是固定在机身上的**右肩安装系**，使用 J1 在零角度时的安装朝向和安装原点。实测模型世界与机身的单位重力沿 `−Z`，右肩安装系沿 `−Y`。`gravity_dir_world`、`gravity_dir_chassis`、`gravity_dir_base` 分别保存这三个向量。`joint_axis_base`、`joint_pos_base` 与 `gravity_dir_base` 使用同一个右肩系。
- `wrench_tool_world`、`wrench_tool_chassis`、`wrench_tool_base`、`wrench_tool_flange` 都是环境作用在工具上的六维力，力矩均关于右法兰原点。比较水平受力方向时用机身系的 `Fx、Fy、Mz`。方块施加在障碍物上的力另存为 `force_cube_on_obstacle_world`，不重复加到手臂力矩上。
- `tau_motor` 是七轴电机力矩。名义刚体项用原机器人和实测夹爪开合状态计算，不计夹爪开合的速度和加速度，不把抓住的方块焊入机器人。外力按工具、连杆和内部接触拆分。逐帧检查动力学闭合和法兰雅可比映射，任一最大误差超过 0.001 N·m 会拒绝提交。
- JSON 保留实际布置、`forward_target_x_m`、`transfer_y`、`transfer_pitch_deg`、实测横移俯仰和回合结果，也保存接触时刻和实际位移。计划松爪记录 `drop_fraction` 和 `intentional_release_s`，检测到方块离开夹爪并下落后记录 `intentional_drop` 和 `drop_s`。每帧分别保存 `cube_obstacle_contact`、`tool_obstacle_contact`、`arm_obstacle_contact` 和 `self_collision`。成功推动要求方块碰到障碍，且障碍沿 +X 走了至少 5 mm。横抓回合另检查右夹爪是否到达 30 cm 前进终点。

```bash
conda run -n mujoco python -m unittest discover -s tianji_collection/tests -v
```

## 200 组偏低刚度采集

从仓库根目录执行。脚本用 Conda 的 `mujoco` 环境，默认 8 个进程，种子 42。首次运行会打印新建的运行目录。中断后使用该目录续采。

```bash
bash scripts/collect_tianji_200.sh

# 续采时把路径替换为第一次运行打印的 Run 目录
bash scripts/collect_tianji_200.sh --run sim_data/tianji_torque_dataset/run_实际时间戳
```

脚本选用 `--gain-profile low-heavy`，每 20 组分别采 8、6、4、2 组，200 组中四档分别为 80、60、40、20 组。沿用下文的倍率区间和逐轴扰动。采样比例按配置数计算。低刚度下若出现重新触台或未提起，采集器会记录中止原因并保留已采帧，最终训练帧数占比可能低于配置占比。

每组包含 1 条 `three_speed_28s` 校准、100 条有方块任务和 10 条配对无方块任务，合计 200 条校准和 22,000 条任务。默认沿用横抓布局、300–700 g 方块和原有障碍物质量档位。不同配置共用任务参考，扩大的是伺服参数覆盖。运行目录的 `summary.json` 中，`aborted` 统计物理中止，`failed` 记录采集异常。

## Kp、Kd 分档试采和实机覆盖率

新建采集时传入 `--gain-profile wide`。默认 `legacy` 保持原有标量采样。已有运行仍受采集代码指纹检查，更新采集代码前的目录可读、可训练，续采或重放要使用原版本代码。新版本续采直接从各配置的 JSON 恢复参数。

```bash
# 一个完整采样块。每个配置采同一条抓取和一条无方块对照
python -m tianji_collection --gain-profile wide --configs 20 --seed 42 \
  --context three_speed_28s --episodes-per-config 1 --empty-episodes-per-config 1 \
  --workers 8 --output sim_data/tianji_gain_scan

# RUN 指向上一步输出的 run_... 子目录。使用已经对齐的实机 NPZ
REAL=../Sim_real_gap/runs/tianji/zero_delay
python scripts/scan_tianji_gains.py "$RUN" --real-context "$REAL/context.npz" \
  --real-task "$REAL/prediction.npz" --replay-unloaded --output runs/torque/tianji_gain_scan/wide
```

`wide` 每 20 组按低、中低、中高、高四档分配 4、7、6、3 组，Kp 倍率区间依次为 0.10–0.25、0.25–0.50、0.50–0.80、0.80–1.20。每档将 Kp 倍率和 Kd 相对倍率分别等分后随机配对，各抽一个整臂中心，各轴在中心 ±10% 与本档边界交集内抽样。设逐轴 Kp 倍率为 s，Kd 最终倍率为 sqrt(s) 乘 0.7–1.3 的相对倍率，Ki 仍为 0.35 Kp。配置文件中的 gain_scale 和 damping_scale 都是最终倍率，按 J1–J7 排列。两种分档模式的第 0 组也参与抽样。相同种子和配置编号下，各模式的初始参考、指令频率、延迟与摩擦设置一致。

扫描需要 matplotlib。校准用 200 Hz 的 three_speed_28s，任务用 100 Hz 有效帧，排除无方块副本，默认保留中止前的有效数据。加 `--require-placed` 时只保留至少成功放回一次的配置和成功放回的任务。包含计划松爪的任务也会被该筛选排除。只扫校准可省略 `--real-task`。给不同筛选使用不同输出目录。

- configs.csv 记录逐轴倍率、误差 RMS、提起、放回、中止及饱和计数。任务计数覆盖选中配置的所有有方块回合。
- context、task 的 PNG 是逐轴累积分布，CSV 给出均值、标准差、RMS、P1、P99 和分速度区间的误差覆盖率。覆盖率指实机样本落在对应仿真 P1–P99 内的比例，按轴取平均。无样本的速度区间留空。
- 可选的 `--replay-unloaded` 另做空载仿真，不修改采集轨迹。读取实机 context.npz 的 q_cmd_raw，按 100 Hz 回放，用九点三阶 Savitzky–Golay 求目标速度。仅此次诊断从记录首条指令起步，稳定 0.6 s，固定默认延迟、摩擦和指令频率，只替换增益。比较仿真内部伺服误差与实机已对齐误差，不再拟合延迟。输出 replay.csv、replay.png。此结果不能代替带载任务验证。

# EVT 吸盘单箱批量采集（v4）

入口：从仓库根目录运行 `python -m suction_collection`。依赖见 `requirements.txt`，使用已有 `mujoco` Conda 环境。当前默认任务为随机布局、法兰朝下放置。

## 100 个配置 × 每配置 100 条任务

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n mujoco python -u -m suction_collection \
  --configs 100 --episodes-per-config 100 --seed 42 \
  --robots-per-scene 1 --workers 4
```

`--configs` 是整个数据集的配置数，**不是单个场景的机器人数量**。默认一个场景仅一台机器人；`--robots-per-scene` 可指定 1–8 台，与配置总数无关。`--workers` 控制 CPU 进程数，每个进程同时只运行一个小场景。无窗口采集不创建渲染上下文；并行规模仍受系统内存和 CPU 限制。需要观察时使用 `--render --workers 1`。

默认生成 100 套固定配置、100 条独立三档 context、10,000 条任务。每个配置的任务槽位交替分配顶吸/正面吸附，每类各 50 条。每类初始高度分成 10 个等宽区间，每配置每区间 5 条；重采保持抓取类别和高度区间，避免困难高度的配额被容易高度替代。`--episodes-per-config` 必须为偶数。小规模验证可用 `--configs 2 --episodes-per-config 2`。

## 固定机器人配置

每个关节独立均匀采样正的耗散幅值：

| 关节 | 黏性系数 N·m·s/rad | 库仑摩擦 N·m |
| --- | --- | --- |
| J1–J3 | 60–100 | 10–50 |
| J4–J6 | 20–50 | 2–10 |

指令频率固定 100Hz，指令延迟在 150–350ms 均匀采样并取整到 1ms。延迟作用于最新发出的关节与底盘参考，伺服反馈本身仍以 1kHz 更新。吸附开关由任务状态机控制。

伺服设计采用 UR10e 采集器的方法，但重新在 **EVT 自身模型**上计算：固定种子采样 256 个关节限位内姿态，取每个关节质量矩阵对角线的最小值 `I`（含 armature）；独立采样带宽 `wn=20–60 rad/s`、阻尼比 `zeta=0.6–1.2`、积分比例 `r=0.1–0.2`：

```text
kp = I * wn²
kd = 2 * zeta * wn * I
ki = kp * wn * r
```

积分力矩限于关节力矩上限的 5%，保留模型偏置力前馈。采样参数、设计惯量和实际 `kp/kd/ki` 全部写入 `robot_config.json`，同一 config 的 context 和全部任务复用它们。没有对新摩擦额外添加 Stribeck 项。

`config.py` 中的力矩、速度、加速度、jerk 限制是显式仿真假设，不是 EVT 厂商额定参数。

## 三段式空载 context

每个配置保存一个 `contexts/three_speed_28s.npz`，内含同一条 EVT 空载关节参考路径的三个速度段：0.8×、1.0×、1.3×。整个参考运动 28s，200Hz 下共 5600 帧；另外保留 1s 初始稳定段和 0.85s 延迟响应尾段。三档路径每个关节都有正、反向运动，各档首尾回到共同起始姿态。

所有配置使用相同的参考运动，与任务种子、箱子和 worker 无关。`context_round` 为 −1（稳定/尾段）、0/1/2（三档运动）。JSON 保存三档时间边界、参考关节点、每档四个参考事件；`context_anchor_frames` 指向完整 NPZ 中的事件帧（包括稳定段偏移）。

Context 与任务分开存储。仿真每步检查外部接触，记录帧检查限位、自碰撞和动力学闭合；context 失败时保留该配置，报告错误，不通过重抽机器人参数来掩盖问题。

## DVT 速度伺服采集

```bash
python scripts/collect_dvt_suction_dataset.py --configs 3 --episodes-per-config 2 --workers 3
```

DVT 以位置、速度作为关节指令。原生 MuJoCo 速度执行器跟踪 `v_target = Kff * qd_cmd + Kpos * (q_cmd - q_sim)`，速度内环含积分、动力学偏置补偿和抗饱和，`tau_motor` 记录执行器实际施加的力矩。`q_cmd` / `qd_cmd` 保存 100 Hz 发出的参考，`q_cmd_servo` / `qd_cmd_servo` 保存逐轴延迟后以 1 kHz 匀加速外推的参考。底盘用独立的伺服。

`config_0000` 使用 DVT-03 空载标定值。其余配置逐轴均匀随机化 `Kpos`、`Kv`（±5%）和黏性、库仑摩擦（±10%）。`Kff = 1`、积分速率、附加惯量和逐轴延迟固定，实际参数随配置保存。空载标定使用三档六轴周期轨迹，沿用 `contexts/three_speed_28s.npz`。每条任务独立采样 0.42–0.65 倍的手臂运动时长系数，用于接近、抬升、搬运和撤离的规划，实际时长由关节速度、加速度和 jerk 限制。实机伺服标定依据为空载记录。

DVT 的吸盘先接近到距箱面 20 mm，再用标称 0.36 s 贴近、0.25 s 下压。下压开始时开启吸附，满足接触和贴合角度后才建立吸力。下压运动完成且仿真吸力连续 35 ms 达到该任务设定吸力的 95% 后才抬升。确认窗口从下压开始计时，限时 0.80 s。超时时结束抓取并记录原因。时序参数与任务一起保存，JSON 中 `suction_confirmed` / `suction_timeout` 事件给出从下压起的耗时和吸力。

抓放节奏参考 DVT-03 `20261210_se-dvt-03_sf_container_unloading_poc_01` 的 30 Hz 实机数据。41 条记录里有 100 个完整的吸附开启到关闭区间，其中 58 个在 5–8 s 范围内，全部区间的中位数为 7.48 s。仿真缩短搬运和放置前的等待，并给释放保留 0.28 s。顶吸优先规划直达放置上方的轨迹，侧吸在载荷和整机扫掠无碰撞时让底盘与手臂同时搬运。`--layout flat --motion arm` 可生成平放箱子的顶吸场景。

平放、底盘静止的正常抓放可用 `--blend-transfer --layout flat --motion arm` 试采连续轨迹。抬升、搬运和下降共用一条曲线，基准时长为 1.25 s，按任务速度系数和关节运动约束调整。规划检查整机和箱体的扫掠，并用带载吸盘的预计挠度修正释放高度。扫掠或逆运动学不通过时，该条任务回退到分段轨迹，原因随事件保存。

### DVT 批量启动

```bash
bash scripts/collect_dvt_300.sh
```

启动文件默认采集 300 组机器人配置。每组保存 75 条顶吸、75 条侧吸的成功放置轨迹、10 条配对零负载回放和一条 28 s 空载标定。取放位置、姿态和高度分层使用下文的 EVT 随机布局。箱重从 1.5 kg 起抽，顶吸上限为 15 kg 和体积密度上限中的较小值，侧吸上限为 7.5 kg 和对应体积密度上限中的较小值。`config_0000` 为标定基准，其他配置的 `Kpos`、`Kv` 逐轴均匀扰动 ±25%，黏性和库仑摩擦扰动 ±10%。

接近和贴近共用一条路径。吸附确认后连续抬升、搬运及下降，按关节和底盘运动约束逐段定时。侧吸先查找固定底盘的解，再按底盘平移距离从小到大尝试。规划检查机械臂、底盘和所持箱体的扫掠。记录的 `continuous_transfer` 事件包含规划时长、底盘平移距离以及是否采用等价的半转放置朝向。释放前按实际间隙、姿态和箱子速度检查，需要时修正一次。规划失败或未放稳的尝试进入日志，并在相同抓取方式和源箱高度层内重采。

零负载任务从每组成功的加载轨迹中选取不同的指令，使用同一组伺服参数重新模拟。`source_episode` 指向同目录的配对文件，`robot.payload_mass_kg` 为 0。两类任务都保存在 `episodes/`，空载标定保存在 `contexts/`。

```bash
# 每组试采覆盖顶吸、侧吸的全部高度层
bash scripts/collect_dvt_300.sh --configs 4 --episodes-per-config 20 --empty-episodes-per-config 2 --workers 8

# 平放顶吸的连续路径
bash scripts/collect_dvt_300.sh --layout flat --motion arm --configs 2 --episodes-per-config 2 --empty-episodes-per-config 1 --workers 2

# 续采已有运行目录，可按机器调整 worker 数
bash scripts/collect_dvt_300.sh --run sim_data/dvt_suction_dataset/run_YYYYMMDD_HHMMSS_ffffff --workers 8
```

## 每条任务的随机条件

箱子底面积均匀采自 0.0575–0.1725m²，长宽比 1–2，局部高度 0.05–0.30m，质心居中。先确定顶吸/正面吸附，再按箱体体积 `V = L W H` 条件均匀采样质量：

| 抓取方式 | 质量采样（kg） | 密度上限 |
| --- | --- | --- |
| 顶吸 | `[0.5, min(15, 1000 V)]` | 1000kg/m³ |
| 正面吸附 | `[0.5, min(7.5, 800 V)]` | 800kg/m³，即 0.8g/cm³ |

两种抓取的整组吸力均匀采样于 **400–500N**，每条任务独立采样。固定场景的 `suction_collection.demo` 使用中值 **450N**。

| 项目 | 范围 | 定义 |
| --- | --- | --- |
| 顶吸初始高度 | 0–1.35m | 箱体与托板整体最低点距地面高度 |
| 正面吸附初始高度 | 1.35–1.85m | 箱体与托板整体最低点距地面高度 |
| 目标高度 | 0.05–0.70m | 目标承托面距地面高度 |
| 目标释放间隙 | 0–0.10m | 实际箱底到目标承托面的垂直距离 |

初始高度不包含支撑立柱。依据箱子姿态、三个边长和 3.5cm 厚托板的真实几何，反算箱子中心高度；JSON 的 `source_bottom` 保存采样的整体最低点高度，`height` 保存反算的箱子中心高度。支撑柱底部不低于地面。

任务还重新采样初始 XY、roll/pitch/yaw、抓取偏移、目标 XY/yaw、速度、接触摩擦和吸力。初始 roll ±10°、pitch ±12°、yaw ±45°。目标 yaw 为 ±180°。顶吸由机械臂搬运，正面吸附采用机械臂提离、底盘抽箱和搬运、机械臂转姿及下降的协调策略；该策略优先于平面模式的 `--motion`。

默认 `--outcome mixed` 每次以 90% 概率采样 `normal`、10% 概率采样 `forced_drop`，不再生成弱吸力任务，也不再支持 `--outcome weak`。这是随机采样概率，不保证每个配置恰好 90/10 条。`forced_drop` 在搬运中关闭吸附；`normal` 发生的实际抓取失败或滑落仍完整保留。可用 `--outcome normal` 专门验证正常任务。

吸具是 5×10 个原尺寸吸盘的阵列，使用匹配杯口中心的接触代理、轴向弹簧阻尼和有限 adhesion；不会将箱子刚性焊接在工具上。密封倾角上限 25°，提离后失去吸附不再重吸。

默认 `flange_down` 将法兰 +Z 转向世界 −Z，正面吸附的箱子可翻转换面落地。释放位置按实际工具—箱体相对姿态计算。下降后等待延迟指令到达并稳定，最多两次缓慢修正实际间隙；检查法兰偏差不超过 5°、箱底间隙 0–10cm（2mm 数值容差）。`planned_release` 保存实际值。

## 重采、续采和重放

```bash
# 可分阶段采集
python -m suction_collection --stage contexts --configs 100 \
  --episodes-per-config 100 --robots-per-scene 1 --workers 4 --seed 42
python -m suction_collection --stage episodes --run RUN_DIRECTORY --workers 4

# 中断后补齐，或增加到每配置 200 条；worker 数可以改变
python -m suction_collection --run RUN_DIRECTORY --workers 2
python -m suction_collection --stage episodes --run RUN_DIRECTORY \
  --episodes-per-config 200 --workers 4

# 重放记录实际所在的小场景，逐数组精确比较
python -m suction_collection --stage replay \
  --replay RUN_DIRECTORY/config_0000/episodes/episode_00000.npz
```

完整的抓取失败、滑落和掉落保留为任务数据，记录事件、状态及逐帧诊断。`result` 区分 `grasp_failed`、`dropped`、`placed`、`placement_failed`。`slipped` 表示提起后仍在吸附时，箱子相对实际吸盘 TCP 的位移超过 2cm 或转动超过 5°；这是已声明的标注阈值，不把弹簧轴向位移计为滑动。规划失败、数值异常不写成完成记录，不占任务配额；用 `(run_seed, config_index, episode_index, attempt)` 派生新任务种子。重采不会更换 config 参数。

默认每个缺失槽位每次调用最多尝试 30 次，可用 `--max-attempts-per-record` 调整。用尽后非零退出并留下缺口，不宣称采满；重跑从持久化的 `next_attempt` 接着尝试。Context 不随机重抽。多机器人场景失败时拆成单台检查，以免一个失败布局强迫其他配置重采。

NPZ 临时文件原子替换，JSON 最后提交；目录锁阻止并发写同一个 run。Ctrl+C 后完整记录保留。场景容量写入 manifest，续采保持不变；worker 数可改变。代码、资产和 MuJoCo 版本均校验，**v4 应新建目录，不能向旧 v3 目录续采**。

```text
run_.../
  parameters.json, summary.json, .collection.lock
  config_0000/
    robot_config.json
    contexts/three_speed_28s.npz, three_speed_28s.json
    episodes/episode_00000.npz, episode_00000.json
    attempts/episode_00000.json  # 有拒绝尝试时才出现，包含参数、原因和重试序号
```

`summary.json` 统计每配置完成数量、缺口、顶吸/正面数量、高度区间、拒绝次数、提起/掉落/放置数量和闭合误差。`complete=true` 表示目标数量及 context 均已齐全。

## 给已有训练集补采空载任务

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
conda run --no-capture-output -n mujoco python -u scripts/collect_evt_unloaded.py \
  --source sim_data/evt_depth_ab_10x100_val9 \
  --output sim_data/evt_depth_ab_10x100_val9_plus_unloaded \
  --val-config config_0009 --per-grasp 10 --workers 10
```

每个训练配置分别从顶吸和侧吸成功轨迹中取指令，优先覆盖各源台高度区间。空载仿真保留机器人参数、台面和支撑，关闭吸附，移开箱子，并用原伺服重新执行已记录的关节和底盘指令。所有力矩由仿真重新计算。有机器人对环境接触的回放拒收。原数据通过链接保留在新训练目录，验证配置完整保留。中断后可用同一命令继续。

新记录用 `robot.result=unloaded` 和 `robot.payload_mass_kg=0` 标记，`source_episode` 指向配对的带箱记录。原任务参数用于重建布局，箱子几何作为工作区外的无碰撞占位保留，以兼容现有 NPZ 字段。训练时可直接把新目录传给 `--data`。

用 `python scripts/collect_evt_unloaded.py --replay RECORD.npz` 可重新模拟一条空载记录并逐数组核对。

## 数据与验证

仿真步长 1ms，以 200Hz 记录同一积分前状态和受力，浮点数组存 float32。任务保留稳定段，`task_start_frame` 指向首个任务帧。主要输入为 `q, qd, q_cmd, qd_cmd`，另存实际延迟后命令、底盘状态、箱体位姿和吸附状态。

- `tau_motor` 仅为六关节电机贡献；adhesion 从 MuJoCo 的执行器广义力中独立取出。
- `tau_ext_tool = tau_contact_tool + tau_suction`。
- `wrench_tool_flange` 是环境作用于工具的六维合力，法兰坐标系表达，力矩关于法兰原点，不含工具自身重力和惯性。
- 每帧检查动力学闭合和 `Jᵀ wrench = tau_ext_tool`；脱离且无新接触时外载归零。
- `valid` 标记无关节限位、自碰撞、非预期连杆接触；抓取失败不直接使帧无效。
- `tau_rigid_nominal` 与 `tau_rigid_true` 当前采用同一套已声明刚体参数、真实仿真加速度，属于诊断真值。

```bash
conda run -n mujoco python -m unittest discover -s suction_collection/tests -v
conda run --no-capture-output -n mujoco python -m suction_collection.demo \
  --case both --place-orientation flange_down --render
```

`validation_results` 中此前的录像与报告属于旧配置，不能用来声称新摩擦/延迟分布已全部通过。训练侧 `src/torque_estimation/data.py` 尚未适配 EVT v4 manifest，本次改动只涉及采集器。

历史 v4 小规模验收见 [v4_batch_checks.json](validation_results/v4_batch_checks.json)：2 个配置各 20 条任务，顶吸/正面各覆盖全部 10 个高度区间；40 条完整记录全部帧有效，21 次规划拒绝已重采。三档 context 无外载且参考指令一致；15 次计划释放间隙为 0.57–9.36cm，最大法兰朝下偏差约 0.15°。该验收早于本次碰撞体、吸力和质量分布更新，不代表当前采样分布已经通过完整的 100 配置、10,000 条正式采集。


本次采样规则验收见 [sampling_update_validation.json](../reports/evt_collision_audit/sampling_update_validation.json)：24 项测试通过；顶吸/正面各检查 10,000 次采样；2 个配置、4 条任务及对应 context 均完整保存，记录帧有效且无自碰撞，一条任务的动力学重放逐数组一致。新采样规则须新建运行目录，不能向旧参数的 run 续采。

## 凸碰撞体与自碰撞规划

外观使用 `robot/sculptor_EVT/meshes/`；碰撞使用从 `collision_meshes/` 离线生成的多块凸几何，位于 `suction_collection/assets/collision/`。每个部件的 JSON 保存来源、生成参数和校验值；收集时只需要 NumPy 和 MuJoCo，不需要分解工具。原始 link 惯量沿用 URDF，新增碰撞几何质量为零。

重新生成资产（仅开发时需要 `scipy`、`trimesh` 和 `vhacdx==0.1.1`）：

```bash
python scripts/build_evt_collision_assets.py
```

规划使用私有模型检查机器人内部 3cm、环境障碍物 1cm 的安全间隙，不修改真实仿真的接触起点或吸附力。空中转姿会尝试不同腕部 IK 分支及两条关节空间绕行，每条轨迹均检查携箱扫掠和关节运动限制。规划拒绝日志中的距离为正表示间隙不足，为负才表示穿透。抓取/放置只允许与对应源托板/目标承托面接触，不能借此放行支撑柱、地面或其他障碍物。

执行中每个 1ms 物理步检查实际自碰撞，记录帧另检查自碰撞、关节限位及非预期连杆接触；发生异常则拒绝本次任务并自动重采，不计入每配置 100 条完成配额。正常物理抓取失败及掉落仍保留。

碰撞模型和规划规则变更会改变运行指纹，旧目录不能直接续采；应新建运行目录。旧 NPZ 中的力矩包含旧碰撞模型的反力，不能仅修改接触标记将其视为新模型数据。

`python scripts/replay_evt_collision.py --hulls` 可查看当前凸碰撞体，按 H 切换外观与碰撞显示。对旧记录进行位姿回放时，关节/箱体姿态来自原 NPZ，碰撞几何来自当前模型；这不属于新动力学的精确重放。

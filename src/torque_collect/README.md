# 两阶段配置采集（格式 v2）

`collect_air_pick_dataset.py --stage contexts --configs N` 在一个 MuJoCo scene 内放置 N 台机器人，每台绑定一套独立配置。配置的指令频率从 `[100, 200, 500]` Hz 等概率抽取，延迟在 `[0.020, 0.100]` s 内均匀抽取并取整到 1 ms。摩擦、伺服参数按 `config.py` 的范围采样，重力前馈倍率为 1.0。配置种子与任务种子分别生成，任务条数不会改变配置参数。

每台先后记录三条独立 context，各轮重新初始化状态和伺服控制器。稳定时间额外占 0.5 秒，context NPZ 从稳定结束后开始，以 200 Hz 采样。

| 文件名 | 校准内容 | 时长与帧数 |
| --- | --- | --- |
| `multisine_3s` | 多关节多正弦 | 3 秒，600 帧 |
| `multisine_28s` | 多关节多正弦 | 28 秒，5,600 帧 |
| `three_speed_28s` | 慢速、正常、动态三档空载运动 | 28 秒，5,600 帧 |

两条多正弦使用固定参考种子 0，频率、相位和幅值相同，各自首尾平滑启停。28 秒轨迹按全长检查速度和碰撞间隙。三档运动将原 28.058 秒路径统一缩放至 28 秒，在 JSON 内保存缩放比例、三档边界和 12 个事件，NPZ 内保存事件对应的 `context_anchor_frames`。所有配置使用相同参考轨迹，实际指令保持和延迟由各自配置决定。运行中的外部接触、采样帧限位或自碰撞会使校准批次失败。

`--stage episodes --config-dir RUN --episodes-per-config M` 加载上述配置，在同一个编译后的 scene 中同步运行 M 批。每批为每台独立采样 cube 和 target 的 XY、yaw、cube 质量、下压距离和 A/B/C 结尾，按当前范围生成任务。每批共享阶段时长系数与前移距离。短分支完成后保持姿态，标记为 phase 99。整批结束后统一重置，并更新每个 cube 的质量、惯量、初始位姿和模型派生量。

Episode NPZ 额外保留稳定段，以 phase −1、`time_s <= 0` 标记。`task_start_frame` 是第一帧任务监督目标的索引，训练加载器从稳定段取历史，任务帧从时间 0 后开始。每次重置重新创建 MuJoCo 数据和伺服器，清空速度、积分、延迟历史与接触求解状态。

```text
run_<时间>/
  parameters.json
  summary.json
  config_0000/
    robot_config.json
    contexts/
      multisine_3s.npz / multisine_3s.json
      multisine_28s.npz / multisine_28s.json
      three_speed_28s.npz / three_speed_28s.json
    episodes/
      episode_00000.npz / episode_00000.json
      episode_00001.npz / episode_00001.json
  config_0001/
    ...
```

`robot_config.json` 保存采样值、伺服增益、实际延迟和配置种子。每条记录的 JSON 保存 `config_id`、机器人槽位、完整批次场景输入、该台的结果和统计。Episode JSON 的 `task` 保存本条实际采样参数，`context_files` 指向同一配置的三条校准。`parameters.json` 保存物理设置、字段含义、MuJoCo 版本和阶段定义，`summary.json` 汇总完整文件数量、失败批次、抓取成功率和最大动力学平衡误差。

NPZ 使用临时文件写入，JSON 在 NPZ 完成后提交。重复同一阶段命令会跳过完整记录并重试缺失批次，增大 `--episodes-per-config` 可以追加任务。阶段设置、参考定义和 MuJoCo 版本需与运行记录一致。运行目录内的 `.collection.lock` 用于避免两个采集进程同时写入。关闭查看窗口会停止当前批次，重启原命令可续采。

```bash
python scripts/collect_air_pick_dataset.py --stage contexts --configs 10 --seed 42
python scripts/collect_air_pick_dataset.py --stage episodes \
    --config-dir sim_data/torque_dataset/run_实际时间戳 --episodes-per-config 100

# 单条文件重放，会重新运行其所在的完整批次并逐项比较目标文件
python scripts/collect_air_pick_dataset.py --stage replay \
    --replay sim_data/torque_dataset/run_实际时间戳/config_0000/episodes/episode_00000.npz \
    --render --render-speed 1
```

重放在窗口内显示该记录所属批次的全部机器人，结束后对指定 NPZ 逐数组校验。省略 `--render` 可直接运行无窗口校验。关闭重放窗口会提前停止校验。

两个采集阶段均支持 `--render --render-speed 1`。Context 阶段可通过 `--config-dir RUN` 续采。Episode 阶段可用 `--seed` 单独指定任务种子，后续续采复用该种子。

Episode 阶段可以加 `--workers 4`，同时运行 4 个独立 scene。每个 scene 含完整的 N 套机器人配置，分别处理不同的 episode 批次。每个 worker 复用自己的编译模型，完成的 NPZ/JSON 由该 worker 写入对应批次文件，主进程统一更新汇总。种子只由任务种子和批次编号决定，因此切换 worker 数量可以直接续采，文件编号与配置关联保持一致。`--episodes-per-config 100` 在 4 个 worker 下总共仍采 100 批。渲染时使用单 worker。

```bash
python scripts/collect_air_pick_dataset.py --stage episodes \
    --config-dir sim_data/torque_dataset/run_实际时间戳 \
    --episodes-per-config 100 --workers 4
```

进度行的时间包含本批次的构建、仿真和写盘。并行进程可按任意顺序完成批次，末行报告本次调用的总墙钟时间。Ctrl+C 后，已完成的文件保留，重新执行相同命令会补齐未完成批次。

训练入口同时支持旧格式和 v2 格式。v2 默认留出 `config_0000` 做验证，整个 config 的任务和 context 属于同一组。共享 context 入口的 `--context-type` 支持三种类型或 `all`，后者在训练时随机选择，验证配对固定，并在 `context_comparison.json` 中逐类型比较相同任务帧的误差。原训练入口默认使用 `three_speed_28s`，可用同名选项切换。预测 v2 episode 时通过 `--context-file` 指定同一配置的校准 NPZ，两个训练入口的权重均支持。


当前训练默认使用四层膨胀 context CNN，kernel=5，dilation=1/2/4/8，感受野为 61 帧（200 Hz 下跨度为 300 ms）。共享 context 入口默认使用 128 帧窗口、64 帧步长，末窗贴齐记录末尾，短于一窗的输入按实际长度编码。配置项 `context_encoder`、`context_samples`、`context_stride` 随权重保存，预测时恢复。旧权重自动恢复两层 CNN 和原分窗方式。

```bash
python scripts/train_torque_shared_context.py \
    --data sim_data/torque_dataset/run_20261129_193307_853685 \
    --context-encoder dilated_cnn --context-window 128 --context-stride 64 \
    --context-type all --full-probability 1
```


共享 context 入口默认启用归一化，按臂展/额定量缩放后，仅从训练 episode 拟合统一均值和标准差，两条输入分支共用统计。权重保存统计与臂展，预测自动恢复。默认学习率按实际优化器更新次数从 `3e-4` 余弦退火至 `1e-5`，可通过 `--lr`、`--min-lr` 和 `--lr-schedule` 调整。`metrics.jsonl` 记录各轮学习率。`debug.jsonl` 记录梯度、输入尺度、逐关节 context 激活与编码差异，默认间隔为 200 次更新，可用 `--debug-every` 调整。每轮结束后，终端输出最大 GELU 近零比例和跨配置编码标准差的最小值。

---

# UR10e 力矩数据采集 · 三轮空载校准与抓放

本文记录 2026-11-29 这轮 `air_pick` 采集。一条数据是**一台机器人从空载校准到抓放结束的完整时间序列**，保存为一个 `robot_XX.npz`。先让机器人执行已知的无接触运动，给模型提供辨识延迟、摩擦和伺服响应的 context，再用同一套动力学参数执行有接触的抓放。本轮共 5 种配置，每种 100 条。[采集入口](../../scripts/collect_air_pick_dataset.py) · [本轮数据](../../sim_data/torque_5configs/)

## 配置、场景和轨迹

| 层级 | 本轮数量 | 代码如何处理 |
| --- | --- | --- |
| 机器人配置 | 5 种 | 从源数据集前 5 个场景各取 `robots[0].params`，分别作为 `config_0`～`config_4`。同组的指令频率、延迟、关节摩擦和伺服参数固定。 |
| MuJoCo 场景 | 每种配置 10 个 | 每个场景独立抽取方块质量（0.1～2.0 kg）、放置下压量、前移距离和任务阶段时长系数。场景种子为 `--seed × 100003 + 场景编号`，从编号 0 开始。 |
| 机器人与轨迹 | 每个场景 10 台 | 在同一模型中为每台机器人建立独立桌子和方块。每台在自己的基座坐标系里独立抽取抓取和放置位姿，生成一条轨迹。 |

方块起点和放置目标的 X 都在 −0.30～0.30 m，Y 都在 −0.90～−0.40 m（−Y 为正前方）。先抽起点，再抽目标，若两点水平距离小于 0.15 m 就重抽目标。两个 yaw 分别在 −45°～45° 内独立采样。桌面高 0.50 m，方块边长 0.05 m，平放时中心高 0.525 m。每台的四个采样值保存在 `scene.json` 的 `scene.cube_placements[i]`，下标对应机器人编号。[参数采样](params.py) · [场景构建](scene.py) · [数值范围](config.py)

## 一条轨迹如何生成

| 阶段 | 动作 | 规划依据 |
| --- | --- | --- |
| 稳定段（−1） | 机械臂保持起始姿态 0.5 s，让方块在桌面上稳定。 | 从后面的校准段开始写入采样帧。 |
| 空载校准（0） | 夹爪张开，在两个固定的虚拟抓放点之间接近、下降、抬升、搬运、换向并返回。 | 各配置使用相同参考路径，含六关节换向。每个仿真步检查外部接触，记录帧上还检查关节限位和自碰撞。违反条件会使场景失败。 |
| 首次抓放（1～10） | 先前移，再接近各自的方块、下降、闭爪、抬升、搬运、下压、保持、松爪、撤离。 | 前移指令在场景内共享。从接近方块起，每台跟踪自己的位姿，搬运时转到目标 yaw。 |
| 结尾（11～19、99） | A 二次抓取并放回起点。B 二次抓取，在返回起点的水平中点处从搬运高度松爪。C 空手返回。最后保持姿态（99）。 | 第一次放置并撤离后，读取方块的**实际位姿**再规划。每 10 台计划分配 A/B/C 各 5/2/3 台。方块超出再抓取范围或结尾规划失败时可改为 C，原因记入 `ending_plan.fallback_reason`。 |

**默认空载段共 28.058 s。** 同一条路径依次走三遍，慢速 0.8× 用 11.616 s，正常 1.0× 用 9.293 s，加速 1.3× 用 7.149 s。每遍标出启动、匀速、换向、停止四个指令事件。采集器保存完整校准序列和 12 个事件帧索引 `context_anchor_frames`，训练加载器默认从这些位置附近各取 64 个连续的 200 Hz 采样帧。要复现本轮速度，运行时省略 `--context` 和 `--air-pick-repeats`。显式传入任一参数会启用按总时长分配的旧模式。[校准路径](motions/air_pick.py) · [抓放规划](motions/task.py) · [训练侧取窗](../torque_estimation/data.py)

## 从关节指令到力矩标签

1. **规划。** 抓放轨迹的末端位置和 yaw 按最小急动度曲线插值。密集 IK 每 1 ms 用上一点的关节解求下一点，生成连续的关节指令表。遥操作 IK 独立校验关键位姿的关节解是否落在同一分支。[两层 IK](ik.py)
2. **控制。** MuJoCo 以 1 kHz 步进。指令按该机器人配置的频率更新并保持，`q_cmd` 是最新发出的指令，`q_cmd_servo` 是计入延迟后伺服器实际跟踪的指令，`q` 是关节实际位置。伺服器根据位置和速度误差、积分项及重力前馈算出电机力矩，再按额定力矩限幅。仿真同时施加库仑、Stribeck 和黏性摩擦。[伺服与摩擦](controller.py) · [仿真主循环](runner.py)
3. **记录。** 每 5 个仿真步写一帧，即 200 Hz。关节状态、力矩和方块位姿以物理单位写入 NPZ，训练侧再按配置做归一化。空载要求的是机器人与环境无接触，电机仍然产生加速、克服摩擦和补偿重力所需的力矩。[标签定义](labels.py)

| 常用字段 | 用途 |
| --- | --- |
| `q_cmd`、`q_cmd_servo`、`q`、`qd`、`qdd` | 对齐已发指令、延迟后的伺服参考和实测关节响应。 |
| `tau_motor`、`tau_rigid_nominal`、`tau_friction` | 分别查看电机输出、无方块名义模型的刚体逆动力学力矩，以及作用于关节的摩擦力矩。 |
| `tau_ext_tool`、`tau_ext_link` | 区分夹爪等工具部分接触造成的关节外力矩，以及其他机械臂连杆接触造成的关节外力矩。 |
| `task_phase`、`cube_pos`、`cube_quat`、`cube_in_hand` | 把力矩变化与动作阶段、方块实际位姿和双指接触对齐。 |
| `closure_err` | 逐关节检查动力学平衡式左右两侧的力矩差。运行汇总以最大绝对误差小于 0.001 N·m 为通过。 |

## 本轮运行命令

在仓库根目录、已激活的 `mujoco` 环境中运行。外层循环依次采 5 种配置，`--robot-params-from` 让每一组的 10 个场景复用指定机器人的参数。省略该参数时，`air_pick` 会在每个场景重新抽取一组机器人参数。[命令行调度](cli.py)

```bash
src=sim_data/torque_dataset/run_20261127_221011
out=sim_data/torque_5configs

for i in 0 1 2 3 4; do
    python scripts/collect_air_pick_dataset.py \
        --robot-params-from "$src/scene_000${i}/scene.json" \
        --scenes 10 --robots-per-scene 10 --workers 4 \
        --seed "$((i + 1))" --output-dir "$out/config_${i}" || break
done
```

并行单位是场景。上述命令最多同时运行 4 个场景，每场景 10 台。此前每场景 100 台且开启 8 个 worker 时，系统内存耗尽并终止了 Python 进程。需要实时观察时可用 `--render`，采集器会切换到单 worker。[实时查看](viewer.py)

## 输出、重放与本轮结果

每次命令在 `config_i/run_<时间戳>/` 下写入以下文件。[写盘与汇总](recorder.py)

| 相对运行目录的路径 | 查看内容 |
| --- | --- |
| `parameters.json` | 命令行参数、物理配置、随机范围、阶段定义、字段单位和力矩符号约定。 |
| `scene_XXXX/scene.json` | 场景种子、每台的位姿和动力学参数、校准事件、关键位姿 IK 校验、计划与实际结尾、抓取结果。 |
| `scene_XXXX/robot_YY.npz` | 一台机器人的时间序列，包含空载校准及其后的任务帧。 |
| `summary.json` | 每个场景完成后更新。包含失败场景及种子、抓取成功率、实际结尾分布和最大力矩平衡误差。 |

本轮曾在 `config_0/scene_0009`（种子 `100012`）遇到 `r2/carry` 规划错误。校验 IK 从搬运起点直接解终点时，与密集轨迹相差 2.479 rad。现在首次抓放段遇到这类校验失败时，会沿原轨迹先独立解中点，再从该解校验终点。该场景修复后的终点差为 0.00118 rad，通过原有 0.05 rad 阈值。按原种子补采了缺失的 10 条，前 90 条继续使用原文件。[修复实现](motions/task.py) · [回归测试](../../test/test_air_pick_placements.py) · [补采记录](../../sim_data/torque_5configs/config_0/run_20261129_144450/scene_0009/scene.json)

可从仓库根目录重放该场景。命令读取其保存的配置重新仿真，并将每台机器人的数组与已有 NPZ 逐项比较。

```bash
python scripts/collect_air_pick_dataset.py \
    --replay sim_data/torque_5configs/config_0/run_20261129_144450/scene_0009
```

**最终结果为 50 个场景、500 条完整轨迹，每种配置 100 条。** 首次抓取 500/500 成功。计划二次抓取的 350 条中，336 条实际执行并成功，14 条转为空手返回。抓取成功按搬运阶段结束时双指仍接触方块、且方块底部高于桌面 3 cm 判定。本轮最大的关节力矩平衡误差为 0.0001231 N·m。

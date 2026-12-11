# Sculptor DVT 1208 模型与验证记录

输入为机械导出 `SE01-A0-000 Sculptor_DVT-A_2-3#样机_DVT-B桅杆(T261208-D)`。制作标准为 main `176c004`，上一运行包为 DVT `f2916fb`。复建按提交读取上一版本，避免依赖本地与远端指向可能不同的 1124 标签。[原始输入哈希](verification/upstream_SHA256SUMS) · [工具与基线](verification/input_hashes.json) · [当前资源清单](SHA256SUMS)

## 机械与运行约定

- [逐关节对照](verification/joint_comparison.json)记录 CAD、1124 与派生结果。六轴在父坐标下正方向一致。采用新 CAD 的安装位姿和轴，包括 J6 的 +Z 与 0.2353 m。轮组按 1124 运行正方向，四个转向轴及右侧滚动轴与导出符号不同。地面偏移取 75 mm，四轮轴在 CAD Z=0，轮胎下缘距 −75 mm 不足 1 mm。运行模型仅加一次偏移，底盘前相机沿用空 frame，地面 Z=0.482 m。
- CAD 给出的零速度、零力矩不是驱动能力。沿用 1124 速度字段，位置逐侧取新 CAD 与 1124 交集。下表单位为 rad。驱动硬限位和实机组合约束尚未核定。

| 轴 | T261208-D | 1124 | 本包 |
| --- | --- | --- | --- |
| J1 | ±3.14 | ±6.2832 | ±3.14 |
| J2 | −1 至 2.15 | −1.3963 至 2.0944 | −1 至 2.0944 |
| J3 | −1.05 至 2.83 | −1.5708 至 2.8274 | −1.05 至 2.8274 |
| J4 | ±3.14 | ±3.1852 | ±3.14 |
| J5 | −2.26 至 1.6 | −1.658 至 1.658 | −1.658 至 1.6 |
| J6 | −1.8 至 2.05 | ±π | −1.8 至 2.05 |

- 新吸盘距法兰 54.7 mm。CAD 将电磁阀并入法兰。按 1124 的安装位姿和两块独立连通域的包围盒匹配，从 6,110 个法兰面中分出 334 面到 `solenoid_valve_link`，组合惯量仍归法兰。逐顶点还原最大偏差低于 4 nm。上吸盘相机沿用局部 Z 半转约定，同时反向变换几何及惯性坐标。胸部相机使用新肩部外参 (0.215, 0, 0.18) m。
- 五台桅杆相机按语义直接映射。新增 `mast_lidar_link`，相对桅杆 XYZ 为 (0, 0, 1.1116) m，RPY 为 (−3.1416, 0, 1.5708) rad，地面高度 1.9977 m。运行与碰撞模型固定桅杆自身零位，随 J1 转动。五台相机及雷达保留 frame，碰撞几何仅在桅杆组放置一次。两台底盘雷达并入底盘。四轮使用全转角包络。沿用 [17 对安装豁免和 4 个接地轮组](collision_model.json)，未改变判定阈值。
- [网格处理](verification/mesh_generation.json)保留导出轮廓与重合面，底盘 57 个过小面逐处用球或细圆柱补偿。交付 STL 共 184,456 面。原始 CAD 对照保留零角度轮组、去除补偿体，读取原始三角面并跳过零面积面。法兰和阀体采用经原始顶点复核的同一拆分。

## 球化范围

[预览](preview.png)的最后一排隐藏网格桅杆外壳以显示内部雷达与相机。详见[逐 link 球数、半径和预算](verification/sphere_generation.json)、[原始三角面覆盖证明](verification/surface_proof.json)及[部分覆盖抽样](verification/geometry_audit.json)。

| 部位 | 球数 | 覆盖与取舍 |
| --- | ---: | --- |
| 吸盘 | 153 | 延续分区包球、运动间隙约束和冗余剪枝。上限 220 球、半径上限 47 mm，实际 14.63–46.89 mm。全部 52,380 面通过递归细分表面证明 |
| 法兰、阀体、末端相机 | 163 / 69 / 29+27 | 法兰和阀体联合复核原始法兰表面。局部细分阀体，保留对上臂、前臂和腕部的检查 |
| 腕、肩、胸部相机 | 140 / 10 / 1 | 表面覆盖。重新约束腕部线缆侧外扩与 J6 扫掠 |
| 上臂、肘、前臂 | 6 / 3 / 104 | 继承部分覆盖，可能漏掉连杆边缘及附件 |
| 桅杆总成 | 23 | 按底座、非对称杆身、顶部和雷达分段，雷达用 3 球。相机外壳、线束、顶部外缘及杆身部分未覆盖，环境检测同样受限 |
| 底盘及双雷达、四轮 | 102 / 16 | 底盘局部覆盖，前上部为收臂间隙重新分块。双雷达与轮组表面覆盖 |

整机预算 864 球，被测 Next 容量 1,024。比 1124 的 662 球增加 184 球，主要用于法兰新外壳、底盘前上部和阀体间隙。17 份 CAD 网格通过表面证明。桅杆总成按三角面面积加权的重心命中率约 13.65%，该抽样指标不代表实体覆盖率。球化结果仅适合按此限制评估，不能独立用于确认桅杆净空。

## 回归结果

[逐对桅杆报告](verification/mast_report.json)覆盖 33,091 个输入。对桅杆与 11 个非豁免组做包围盒排除和 FCL 窄相复查，同时检查全部相关球对。按姿态及连杆对计，CAD 与网格均有 144 项接触，网格零额外拦截、零漏检。球模型检出 30 项，零额外拦截，漏检 114 项，其中 111 项在本包限位内，81 项涉及前臂。J4 零姿态锚点扫描中有 58 项前臂与桅杆接触漏检。历史桅杆反例三种模型均放行。离散样本未覆盖所有连续运动。

| 输入集合 | 数量 | 球额外拦截 / CAD 接触漏检，按整机放行结果计 |
| --- | ---: | ---: |
| 零位、中点、ready、伸展四组锚点，逐轴全限位，步长 ≤1° | 6,140 | 0 / 60 |
| J5 × J6，97 × 181 | 17,557 | 0 / 0 |
| J2 × J3，25 × 31 | 775 | 0 / 3 |
| 独立限位内随机，种子 26120801 | 5,000 | 24 / 40 |
| 历史输入，含超限诊断 | 3,551 | 58 / 7 |
| 历史反例与拟合姿态 | 68 | 1 / 1 |

[三模型逐样本记录](verification/fcl_cases.jsonl.gz)与[差异、间隙及重点对](verification/fcl_report.json)区分首个碰撞与逐对结果。指定放行 2,543 项、指定接触 8 项均符合预期。全模型网格对 CAD 多拦截 3 次，均由[全轮角包络](verification/wheel_differences.json)复现，无漏检。264 组 FK 对照通过。腕部对旋转工具按实际 J6 轴检查全圈，前臂对电磁阀按 748 个 J5 位置及采样间位移上界验证。另有 [96 项锚点与 58 个文件的独立复建检查](verification/rebuild_smoke.json)。

[消费端记录](verification/consumer_provenance.json)来自 Next `072f6fb`，使用本包描述符编译离线探针。运行探针未调整容量或 payload 名称。该版本控制配置仍使用较宽的 1124 范围，投影配置和 SE-DVT-02 Quest 记录仍指向 `311c8a25…`，与[当前运行哈希](provenance.json)不一致。未更新 Next、平台制品或车辆。实机方向、限位、标定、桅杆非零角和目标周期尚未验收。

## 复建

从本目录执行。需要 Python 3、NumPy、SciPy、VTK、PyYAML、matplotlib、g++、Eigen、OpenSSL、tinyxml2、FCL、urdfdom 和 ROS 2 Jazzy。将 `CORE` 设为上述 Next 检出中的 `sculptor_robot_core` 绝对路径。

```bash
source /opt/ros/jazzy/setup.bash
REPO=$(mktemp -d)
git -C .. archive DVT-1111 DVT_model_1110 | tar -x -C "$REPO"
git -C .. show f2916fb:model/urdf/sculptor.origin.urdf > "$REPO/previous.urdf"
git -C .. show f2916fb:model/urdf/sculptor_spheres.urdf > "$REPO/previous_spheres.urdf"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 verification/generate.py --repo "$REPO"
python3 ../tools/derive_dvt_1208.py
python3 verification/geometry_audit.py --repo "$REPO"
python3 verification/prove_surfaces.py --repo "$REPO"
python3 verification/preview.py --repo "$REPO"
AUDIT=$(mktemp -d)
python3 verification/build_probes.py --repo "$REPO" --core "$CORE" --build "$AUDIT/runtime"
python3 verification/build_probes.py --repo "$REPO" --core "$CORE" --build "$AUDIT/raw" --raw-audit
python3 verification/raw_reference.py "$AUDIT/cad"
for mode in mesh spheres raw report; do
  probe="$AUDIT/runtime/probe"
  if [ "$mode" = raw ]; then probe="$AUDIT/raw/probe"; fi
  python3 verification/replay.py --repo "$REPO" --mode "$mode" --probe "$probe" \
    --pair-probe "$AUDIT/runtime/pair_probe" --raw-dir "$AUDIT/cad" \
    --raw-pair-probe "$AUDIT/raw/pair_probe" --work "$AUDIT/logs" || exit 1
done
python3 verification/verify_wheels.py --raw-dir "$AUDIT/cad" --raw-pair-probe "$AUDIT/raw/pair_probe"
mkdir -p "$AUDIT/rebuilt/tools" "$AUDIT/rebuilt/config"
cp ../tools/derive_dvt_1208.py "$AUDIT/rebuilt/tools/"
python3 verification/generate.py --repo "$REPO" --output "$AUDIT/rebuilt/model"
python3 "$AUDIT/rebuilt/tools/derive_dvt_1208.py"
python3 verification/check_release.py --rebuilt "$AUDIT/rebuilt/model" \
  --probe "$AUDIT/runtime/probe" --raw-probe "$AUDIT/raw/probe" --raw-dir "$AUDIT/cad"
python3 verification/mast_audit.py --pair-probe "$AUDIT/runtime/pair_probe" \
  --raw-dir "$AUDIT/cad" --raw-pair-probe "$AUDIT/raw/pair_probe"
python3 verification/record_consumer.py --audit "$AUDIT" --core "$CORE"
python3 ../tools/derive_dvt_1208.py
python3 ../test/test_dvt_description.py
sha256sum --check SHA256SUMS
```

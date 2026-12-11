# Sculptor DVT 1208 机器人描述

机械输入为 DVT-A 2–3 号样机配 DVT-B 桅杆的 T261208-D 导出件。基于 DVT `f2916fb`，按 main `176c004` 派生。详见[几何与回归记录](model/README.md)和[整机、吸盘及桅杆预览](model/preview.png)。

## 相比 DVT 1124 的主要变化

本次以 DVT 1124（`f2916fb`）为对照。换用 DVT-B 桅杆后，五台相机的安装外参和机械臂的可用关节范围都发生了变化。

| 部位 | 1124 → 1208 |
| --- | --- |
| 桅杆与传感器 | 桅杆顶部新增激光雷达 `mast_lidar_link`，其坐标原点离地 1.9977 m。五台相机沿桅杆 Z 轴下移约 26.6–31.4 mm，保留原有相机名称。 |
| 吸盘与法兰 | 更新吸盘、法兰外壳和电磁阀几何。吸盘原点距法兰仍为 54.7 mm，沿用完整表面覆盖规则，吸盘由 136 球增至 153 球。新 CAD 将阀体并入法兰，派生时拆出阀体，保留 `solenoid_valve_link` 及其碰撞检查。 |
| 机械臂 | 六轴正方向不变，按新 CAD 更新安装位姿，J6 轴向微调为局部 +Z。J1 从 ±6.2832 rad 收紧至 ±3.14 rad，J6 从 ±π rad 收紧至 −1.8 至 2.05 rad。J2 至 J5 的变化见[六轴限位对照](model/README.md#机械与运行约定)。 |
| 碰撞模型 | 网格碰撞体由 37 个增至 86 个，三角面由 232,243 个减至 184,456 个。整机球数由 662 增至 846，其中桅杆由 16 球改为 23 球，含 3 个雷达球。保留原有 17 对安装接触豁免和 4 个接地轮组。 |

## 模型文件与使用限制

| 模型 | 用途 |
| --- | --- |
| [归档派生模型](model/urdf/sculptor.origin.urdf) | 轮轴基准、活动桅杆和轮组。原始 XML 及 STL 见 [source.urdf](model/verification/source.urdf) 和 [source_meshes](model/source_meshes) |
| [运行整车](model/urdf/sculptor.urdf) | 地面基准，带平面底盘关节，供 FK、显示、相机投影和录制使用 |
| [网格碰撞模型](model/urdf/sculptor_collision.urdf) | 86 个碰撞体。保留桅杆、五台相机和顶部雷达的 CAD 轮廓 |
| [球化模型](model/urdf/sculptor_spheres.urdf) | 846 球。吸盘完整表面覆盖，桅杆部分覆盖 |

**使用限制**　桅杆自身固定在零位，随 J1 运动。33,091 个离线输入中，两种碰撞模型均未观察到桅杆误报。CAD 桅杆接触共 144 个姿态与连杆对组合，网格全部检出，球模型仅检出 30 个。桅杆近场复核请使用网格模型。球模型有漏检风险，尚未完成实机安全验收。

六轴位置范围取新 CAD 与 1124 运行限位的交集，包含 J1 和 J6 收紧。Next 的控制限制、相机投影哈希、Quest 标定和目标机周期需要在部署前复核。本包未修改这些外部配置。

[完整重建](model/README.md#复建)后，在包根执行以下命令。仅运行派生脚本不会重新拟合碰撞几何。

```bash
python3 tools/derive_dvt_1208.py
python3 test/test_dvt_description.py
(cd model && sha256sum --check SHA256SUMS)
source /opt/ros/jazzy/setup.bash
colcon build --packages-select sculptor_description
source install/setup.bash
ros2 pkg prefix --share sculptor_description
```

# Copyright (c) 2022-2025
# SPDX-License-Identifier: BSD-3-Clause
"""Isaac Lab articulation config for the 1010 simplified EVT asset.

The EVT articulation uses the project control interface:

* chassis: ``base_x_joint`` / ``base_y_joint`` / ``base_theta_joint``;
* arm: ``elfin_joint1`` … ``elfin_joint6``;
* mast: ``mast_link``;
* the eight wheel joints remain fixed, as in the legacy URDF.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg


EVT_V1_BASE_JOINT_NAMES = ("base_x_joint", "base_y_joint", "base_theta_joint")
EVT_V1_ARM_JOINT_NAMES = (
    "elfin_joint1",
    "elfin_joint2",
    "elfin_joint3",
    "elfin_joint4",
    "elfin_joint5",
    "elfin_joint6",
)
EVT_V1_CAMERA_JOINT_NAMES = ("mast_link",)

_THIS_DIR = Path(__file__).resolve().parent
EVT_USD_PATH = (
    _THIS_DIR
    / "urdf"
    / "SE01-A0-000 Sculptor EVT_URDF_1010(simplified).SLDASM"
    / "SE01-A0-000 Sculptor EVT_URDF_1010(simplified).SLDASM.usd"
)

# ---- PhysX joint velocity limits (rad/s) ----
_VEL_BASE_XY = 1.0
_VEL_BASE_YAW = 0.5
_VEL_ARM_SHOULDER = 4.0
_VEL_ARM_OTHER = 3.996
_VEL_CAMERA_NECK = 4.0

# ---- Implicit PD defaults ----
_BASE_PRISMATIC_STIFFNESS = 140_000.0
_BASE_PRISMATIC_DAMPING = 11_000.0
_BASE_PRISMATIC_EFFORT = 120_000.0
_BASE_YAW_STIFFNESS = 95_000.0
_BASE_YAW_DAMPING = 8_500.0
_BASE_YAW_EFFORT = 80_000.0
_ARM_J1_STIFFNESS = 72_000.0
_ARM_J1_DAMPING = 7_800.0
_ARM_J1_EFFORT = 55_000.0
_ARM_J2_STIFFNESS = 78_000.0
_ARM_J2_DAMPING = 8_200.0
_ARM_J2_EFFORT = 60_000.0
_ARM_J3_STIFFNESS = 82_000.0
_ARM_J3_DAMPING = 8_600.0
_ARM_J3_EFFORT = 62_000.0
_ARM_J4_STIFFNESS = 76_000.0
_ARM_J4_DAMPING = 8_000.0
_ARM_J4_EFFORT = 58_000.0
_ARM_J5_STIFFNESS = 64_000.0
_ARM_J5_DAMPING = 6_900.0
_ARM_J5_EFFORT = 48_000.0
_ARM_J6_STIFFNESS = 58_000.0
_ARM_J6_DAMPING = 6_400.0
_ARM_J6_EFFORT = 42_000.0
_CAMERA_STIFFNESS = 48_000.0
_CAMERA_DAMPING = 5_200.0
_CAMERA_EFFORT = 25_000.0


EVT_V1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(EVT_USD_PATH),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=2.0,
            enable_gyroscopic_forces=True,
            disable_gravity=False,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.005,
            rest_offset=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=48,
            solver_velocity_iteration_count=12,
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "base_x_joint": 0.0,
            "base_y_joint": 0.0,
            "base_theta_joint": 0.0,
            "elfin_joint1": -1.518436,
            "elfin_joint2": -0.104720,
            "elfin_joint3": 2.356194,
            "elfin_joint4": -0.017453,
            "elfin_joint5": -0.837758,
            "elfin_joint6": 0.383972,
            "mast_link": 0.0,  # zero relative to shoulder_Link; follows elfin_joint1
            "perception_cam_8_link": 0.0,
        },
    ),
    actuators={
        # Camera 8 remains a zero-travel prismatic joint, without motor force.
        "camera_8_passive": ImplicitActuatorCfg(
            joint_names_expr=["perception_cam_8_link"],
            effort_limit_sim=0.0,
            velocity_limit_sim=0.0,
            stiffness=0.0,
            damping=0.0,
        ),
        "base_x_actuator": ImplicitActuatorCfg(
            joint_names_expr=["base_x_joint"],
            effort_limit_sim=_BASE_PRISMATIC_EFFORT,
            velocity_limit_sim=_VEL_BASE_XY,
            stiffness=_BASE_PRISMATIC_STIFFNESS,
            damping=_BASE_PRISMATIC_DAMPING,
        ),
        "base_y_actuator": ImplicitActuatorCfg(
            joint_names_expr=["base_y_joint"],
            effort_limit_sim=_BASE_PRISMATIC_EFFORT,
            velocity_limit_sim=_VEL_BASE_XY,
            stiffness=_BASE_PRISMATIC_STIFFNESS,
            damping=_BASE_PRISMATIC_DAMPING,
        ),
        "base_theta_actuator": ImplicitActuatorCfg(
            joint_names_expr=["base_theta_joint"],
            effort_limit_sim=_BASE_YAW_EFFORT,
            velocity_limit_sim=_VEL_BASE_YAW,
            stiffness=_BASE_YAW_STIFFNESS,
            damping=_BASE_YAW_DAMPING,
        ),
        "elfin_joint1_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elfin_joint1"],
            effort_limit_sim=_ARM_J1_EFFORT,
            velocity_limit_sim=_VEL_ARM_SHOULDER,
            stiffness=_ARM_J1_STIFFNESS,
            damping=_ARM_J1_DAMPING,
        ),
        "elfin_joint2_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elfin_joint2"],
            effort_limit_sim=_ARM_J2_EFFORT,
            velocity_limit_sim=_VEL_ARM_OTHER,
            stiffness=_ARM_J2_STIFFNESS,
            damping=_ARM_J2_DAMPING,
        ),
        "elfin_joint3_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elfin_joint3"],
            effort_limit_sim=_ARM_J3_EFFORT,
            velocity_limit_sim=_VEL_ARM_OTHER,
            stiffness=_ARM_J3_STIFFNESS,
            damping=_ARM_J3_DAMPING,
        ),
        "elfin_joint4_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elfin_joint4"],
            effort_limit_sim=_ARM_J4_EFFORT,
            velocity_limit_sim=_VEL_ARM_OTHER,
            stiffness=_ARM_J4_STIFFNESS,
            damping=_ARM_J4_DAMPING,
        ),
        "elfin_joint5_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elfin_joint5"],
            effort_limit_sim=_ARM_J5_EFFORT,
            velocity_limit_sim=_VEL_ARM_OTHER,
            stiffness=_ARM_J5_STIFFNESS,
            damping=_ARM_J5_DAMPING,
        ),
        "elfin_joint6_actuator": ImplicitActuatorCfg(
            joint_names_expr=["elfin_joint6"],
            effort_limit_sim=_ARM_J6_EFFORT,
            velocity_limit_sim=_VEL_ARM_OTHER,
            stiffness=_ARM_J6_STIFFNESS,
            damping=_ARM_J6_DAMPING,
        ),
        "mast_link_actuator": ImplicitActuatorCfg(
            joint_names_expr=["mast_link"],
            effort_limit_sim=_CAMERA_EFFORT,
            velocity_limit_sim=_VEL_CAMERA_NECK,
            stiffness=_CAMERA_STIFFNESS,
            damping=_CAMERA_DAMPING,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

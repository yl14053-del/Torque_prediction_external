"""All defaults of the task-scene collector (task_scene_collection_plan.md, sections 2-5).

Everything here is plain data so that `as_dict()` can be written verbatim into
parameters.json. Lengths are in m, angles in rad, times in s, unless noted.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------- simulation
SIM = {
    "dt": 0.001,
    "integrator": "implicitfast",
    "cone": "elliptic",
    "impratio": 10.0,
    # Tight solver: M qacc = qfrc_smooth + J'f only holds exactly at convergence.
    "iterations": 200,
    "tolerance": 1e-12,
    "ls_iterations": 50,
    "gravity": [0.0, 0.0, -9.81],  # floor mount
    "sample_hz": 200,
    "settle_s": 0.5,  # unrecorded: cubes settle on the tables, arms hold the start pose
}

# --------------------------------------------------------------------------- robot
ROBOT = {
    "xml": "robot/ur10e/ur10e_2f85.xml",
    "joints": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
               "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
    "arm_actuators": ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"],
    "gripper_actuator": "fingers_actuator",
    "gripper_drivers": ["right_driver_joint", "left_driver_joint"],
    "base_body": "ur10e/base",
    # F-T sensor at the flange: bodies in this subtree are the "tool" (the whole gripper).
    "tool_body": "attachment",
    "ft_site": "ft_sensor_site",
    "tcp_site": "pinch",
    # Finger bodies (for cube_in_hand: the cube must touch both sides).
    "finger_prefix": {"right": "right_", "left": "left_"},
    # Collision capsules of these bodies reach below z = 0 (T4): no contact with the floor.
    "no_floor_contact": ["ur10e/base", "shoulder_link"],
    "tau_max": [330.0, 330.0, 150.0, 56.0, 56.0, 56.0],
    "qd_max": [2.094, 2.094, 3.142, 3.142, 3.142, 3.142],
    "home": [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0],
    # Start pose: TCP at the XY of UR home, 30 cm above the table top, tool pointing down.
    "start_q": [-1.571, -1.694, 1.208, -1.085, -1.571, 0.0],
    "gripper_open": 0.0,
    "gripper_closed": 255.0,
}

# --------------------------------------------------------------------------- scene layout
SCENE = {
    "grid_cols": 5,
    "spacing": 3.0,
    "table_top_z": 0.50,
    # Table box in the robot base frame ("front" is -y).
    "table_center_xy": [0.0, -0.70],
    "table_half_xy": [0.40, 0.35],
    "cube_half": 0.025,
    "cube_friction": [1.0, 0.005, 0.0001],
    "cube_condim": 4,
    "floor_collision": True,
}

# --------------------------------------------------------------------------- task motion
TASK = {
    "start_above_table": 0.30,  # TCP height of the start pose above the table top
    "above": 0.12,  # approach / retreat height above the cube rest height
    "carry": 0.20,  # carry height above the cube rest height
    # Phase id -> (name, base duration). Durations are multiplied by the scene's speed factor.
    "phases": {
        0: ("context", 3.0),
        1: ("forward", 1.5),
        2: ("approach", 2.0),
        3: ("descend", 1.5),
        4: ("close", 1.0),
        5: ("lift", 1.2),
        6: ("carry", 2.0),
        7: ("lower", 1.5),
        8: ("hold", 1.0),
        9: ("release", 0.8),
        10: ("retreat", 1.0),
        11: ("approach_2", 1.5),
        12: ("descend_2", 1.2),
        13: ("close_2", 1.0),
        14: ("lift_2", 1.0),
        15: ("carry_2", 1.8),
        16: ("lower_2", 1.2),
        17: ("release_2", 0.8),
        18: ("retreat_2", 0.8),
        19: ("return", 2.5),
        99: ("idle", None),
    },
    # Ending type -> phase sequence after phase 10.
    "endings": {
        "A": [11, 12, 13, 14, 15, 16, 17, 18, 19],  # re-grasp, put back at the initial spot, return
        "B": [11, 12, 13, 14, 15, 17, 19],  # re-grasp, drop half-way back, return
        "C": [19],  # return empty-handed
    },
    "ending_ratio": {"A": 0.5, "B": 0.2, "C": 0.3},
    "tail_s": 1.0,  # idle after the longest ending (covers command delay)
    # Grasp check: cube touches both fingers and its bottom is this far above the table.
    "grasp_lift_min": 0.03,
    # Re-grasp only if the cube lies inside this box (base frame) and above the table top.
    "regrasp_box_x": [-0.38, 0.38],
    "regrasp_box_y": [-1.02, -0.38],
}

# Context motion: small multisine around the start pose, no contact.
CONTEXT = {
    "duration_s": 3.0,
    "fade_s": 0.5,
    "n_sines": 3,
    "freq_hz": [0.4, 1.6],
    "reversals": [4, 7],  # velocity sign changes per joint
    "amp_max": [0.10, 0.08, 0.10, 0.20, 0.20, 0.30],  # rad, sum of the sine amplitudes per joint
    "speed_frac": [0.15, 0.4],  # of qd_max
    "clearance": 0.05,  # m, links/gripper vs table, floor and self
}

AIR_PICK_LEGACY_DURATION_S = 30.0
AIR_PICK_NORMAL_ROUND_S = 9.293  # measured command duration of the normal pass in the original 30 s plan
AIR_PICK_SPEEDS = {"slow": 0.8, "normal": 1.0, "dynamic": 1.3}
AIR_PICK_DURATION_S = round(sum(AIR_PICK_NORMAL_ROUND_S / speed for speed in AIR_PICK_SPEEDS.values())
                            / SIM["dt"]) * SIM["dt"]

# --------------------------------------------------------------------------- randomization
SCENE_RANDOM = {
    "forward_d": [0.05, 0.20],
    "cube_x": [-0.30, 0.30],
    "cube_y": [-0.90, -0.40],
    "cube_yaw": [-np.pi / 4, np.pi / 4],
    "cube_mass": [0.1, 2.0],
    "target_min_dist": 0.15,
    "press_r": [-0.01, 0.05],  # cube bottom commanded to table_top - r
    "speed": [0.8, 1.2],
}

ROBOT_RANDOM = {
    "coulomb_frac_tau_max": [0.01, 0.04],
    "stribeck_ratio": [1.0, 1.6],
    "stribeck_vel": [0.005, 0.05],
    "viscous_frac": [0.01, 0.08],  # x tau_max / qd_max
    "command_hz": [100, 200, 500],
    "delay_s": [0.020, 0.100],
    "servo_bandwidth": [20.0, 60.0],  # rad/s on the minimum workspace inertia
    "servo_damping_ratio": [0.6, 1.2],
    "gravity_ff_scale": [1.0, 1.0],  # fixed full nominal compensation (incl. gripper, without cube)
    "integral_ratio": [0.1, 0.2],  # integral corner frequency / bandwidth
    "integral_limit_frac": 0.05,  # |integral torque| <= this x tau_max
}

# Servo gain design: minimum diagonal of M over random poses (incl. gripper and armature).
GAIN_DESIGN = {"n_poses": 256, "seed": 0, "span": np.pi, "limit_margin": np.deg2rad(5.0)}

IK = {
    "dense_damping": 1e-4,
    "dense_tol": 1e-7,
    "dense_iters": 50,
    "key_branch_tol": 0.05,  # rad: dense solution must end near the key-pose solution
}

CONFIG_CONTEXTS = {"multisine_3s": 3.0, "multisine_28s": 28.0, "three_speed_28s": 28.0}
CONTEXT_REFERENCE_SEED = 0


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def as_dict(*, context_motion: str = "multisine", context_s: float | None = None,
            air_pick_fixed_speeds: bool = False) -> dict[str, Any]:
    config = _jsonable(copy.deepcopy({
        "sim": SIM, "robot": ROBOT, "scene": SCENE, "task": TASK, "context": CONTEXT,
        "scene_random": SCENE_RANDOM, "robot_random": ROBOT_RANDOM, "gain_design": GAIN_DESIGN, "ik": IK,
    }))
    if context_motion == "air_pick":
        duration = AIR_PICK_DURATION_S if context_s is None else context_s
        config["context"] = {"motion": context_motion, "duration_s": duration, "clearance": CONTEXT["clearance"]}
        if air_pick_fixed_speeds:
            config["context"].update(speed_multipliers=dict(AIR_PICK_SPEEDS), normal_round_s=AIR_PICK_NORMAL_ROUND_S)
        config["task"]["phases"]["0"] = ["air_pick", duration]
    return config


def phase_name(pid: int) -> str:
    return TASK["phases"][pid][0]

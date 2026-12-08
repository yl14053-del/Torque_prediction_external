# This code builds upon following:
# https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm_ik.py
# https://github.com/ccrpRepo/mocap_retarget/blob/master/src/mocap/src/robot_ik.py

import numpy as np
import pinocchio as pin

from .robot_kinematics_dls import MinkDlsIK

class Kinematics:
    def __init__(self, ee_frame) -> None:
        self.frame_name = ee_frame # 末端执行器的frame名称

    def buildFromMJCF(self, mcjf_file):
        self.arm = pin.RobotWrapper.BuildFromMJCF(mcjf_file)
        self.createSolver(mcjf_file)

    def buildFromURDF(self, urdf_file):
        self.arm = pin.RobotWrapper.BuildFromURDF(urdf_file)
        self.createSolver(urdf_file)

    def createSolver(self, model_path):
        self.model = self.arm.model
        self.data = self.arm.data
        self.ee_id = self.model.getFrameId(self.frame_name)
        if self.ee_id >= self.model.nframes:
            raise ValueError(f"Pinocchio model is missing end-effector frame {self.frame_name!r}.")
        self.init_data = np.zeros(self.model.nq)
        self.ik_solver = MinkDlsIK(model_path, self.frame_name, self.model)

    def fk(self, q):
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        # tf = pin.SE3ToXYZQUAT(self.data.oMf[self.ee_id])
        se3_obj = self.data.oMf[self.ee_id]
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = se3_obj.rotation
        tf[:3, 3] = se3_obj.translation
        return tf
      
    def ik(self, pose, current_arm_motor_q=None, current_arm_motor_dq=None):
        """Solve the target pose with damped differential IK.

        ``current_arm_motor_dq`` is retained for API compatibility. The
        returned gravity torque uses zero joint velocity and acceleration,
        matching the previous behavior.
        """
        pose_array = np.asarray(pose, dtype=np.float64)
        if pose_array.shape == (4, 4):
            T = pose_array
        elif pose_array.size == 6:
            T = Kinematics.pose_to_transform(*pose_array.reshape(-1))
        else:
            raise ValueError("IK pose must be six [x, y, z, roll, pitch, yaw] values or a 4x4 transform.")
        sol_q, info = self.ik_solver.solve(T, current_arm_motor_q, self.init_data)
        self.init_data = sol_q.copy()

        zero_velocity = np.zeros(self.model.nv)
        sol_tauff = pin.rnea(self.model, self.data, sol_q, zero_velocity, zero_velocity)
        sol_tauff = np.concatenate([sol_tauff, np.zeros(self.model.nq - sol_tauff.shape[0])], axis=0)
        info["sol_tauff"] = sol_tauff
        return sol_q, info

    @staticmethod
    def pose_to_transform( x, y, z, roll, pitch, yaw):
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        return np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr, x],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr, y],
            [-sp,   cp*sr,            cp*cr,            z],
            [0,     0,                0,                1]
        ])


import numpy as np

def quat2rotmat(quat):
    """
    四元数（[w, x, y, z]）转换为旋转矩阵（3x3）。
    
    参数：
        quat: 长度为4的数组，格式为[w, x, y, z]（需归一化）
    
    返回：
        R: 3x3旋转矩阵
    """
    w, x, y, z = quat
    # 计算旋转矩阵各元素
    R = np.array([
        [1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]
    ])
    return R

def euler2rotmat(roll, pitch, yaw):
    """
    将欧拉角（roll, pitch, yaw）转换为旋转矩阵（3x3）。
    旋转顺序：Z-Y-X（先绕Z轴yaw，再绕Y轴pitch，最后绕X轴roll），与用户提供的公式一致。
    
    参数：
        roll: 绕X轴旋转角度（弧度）
        pitch: 绕Y轴旋转角度（弧度）
        yaw: 绕Z轴旋转角度（弧度）
    
    返回：
        R: 3x3旋转矩阵
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr],
    ])
    return R

def transform2mat(x, y, z, roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr, x],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr, y],
        [-sp,   cp*sr,            cp*cr,            z],
        [0,     0,                0,                1]
    ])

def euler2quat(roll, pitch, yaw):
    """
    将欧拉角（roll, pitch, yaw）转换为四元数（[w, x, y, z]）。    
    参数：
        roll: 绕X轴旋转角度（弧度）
        pitch: 绕Y轴旋转角度（弧度）
        yaw: 绕Z轴旋转角度（弧度）
    
    返回：
        quat: 长度为4的数组，格式为[w, x, y, z]
    """
    # 计算半角的正弦和余弦
    cr = np.cos(roll / 2)
    sr = np.sin(roll / 2)
    cp = np.cos(pitch / 2)
    sp = np.sin(pitch / 2)
    cy = np.cos(yaw / 2)
    sy = np.sin(yaw / 2)
    
    w = cy * cp * cr + sy * sp * sr
    x = cy * cp * sr - sy * sp * cr
    y = cy * sp * cr + sy * cp * sr
    z = -cy * sp * sr + sy * cp * cr
    return np.array([w, x, y, z])


if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    arm = Kinematics("wrist_3_link")
    arm.buildFromMJCF("./robot/ur10e/ur10e.xml")
    tf = transform2mat(0.1, 0.0, 0.3, np.pi, 0, 0)
    dof, info = arm.ik(tf)
    print(f"DoF: {dof}, Info: {info}")
    print(f"FK: {arm.fk(dof)}")

    # arm2 = Kinematics("link7")
    # arm2.buildFromMJCF("../model/franka_emika_panda/panda.xml")
    # tf = transform2mat(0.7, 0.0, 0.3, np.pi, 0, 0)
    # dof, info = arm2.ik(tf)
    # print(f"DoF: {dof}, Info: {info}")
    # print(f"FK: {arm2.fk(dof)}")

"""Damped differential IK backed by Mink and MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mink
import mujoco
import numpy as np


@dataclass(frozen=True)
class _JointMap:
    name: str
    pin_q_index: int
    mujoco_q_index: int
    mujoco_v_index: int
    velocity_limit: float


class MinkDlsIK:
    """Iterative, damped task-space IK for a named end-effector frame.

    The solver uses Mink's weighted least-squares QP, LM damping, a joint
    damping task, hard position/velocity limits, and hard freezing of every
    non-arm degree of freedom. Arm joints are selected from the end-effector
    ancestry and matched by name to the Pinocchio model used by Kinematics.
    """

    _MAX_ITERATIONS = 120
    _STEP_DT_SEC = 0.1
    _MAX_HINGE_VELOCITY_RAD_S = 1.5
    _MAX_SLIDE_VELOCITY_M_S = 0.5
    _POSITION_TOLERANCE_M = 2.0e-3
    _ORIENTATION_TOLERANCE_RAD = 2.0e-2

    def __init__(self, model_path: str | Path, frame_name: str, pin_model) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.configuration = mink.Configuration(self.model)
        self.frame_name = frame_name
        self.frame_type, self.frame_body_id = self._find_frame(frame_name)

        chain_joint_names = self._get_ancestor_joint_names(self.frame_body_id)
        self._controlled_joints, self._pin_joint_maps = self._map_arm_joints(
            pin_model, chain_joint_names
        )
        if not self._controlled_joints:
            raise ValueError(
                f"No scalar arm joints from the Pinocchio model are in the "
                f"kinematic chain to frame {frame_name!r}."
            )

        controlled_dofs = {joint.mujoco_v_index for joint in self._controlled_joints}
        frozen_dofs = [index for index in range(self.model.nv) if index not in controlled_dofs]
        self.constraints = (
            [mink.DofFreezingTask(self.model, dof_indices=frozen_dofs)]
            if frozen_dofs
            else []
        )

        self.limits = [
            mink.ConfigurationLimit(self.model),
            mink.VelocityLimit(
                self.model,
                {joint.name: joint.velocity_limit for joint in self._controlled_joints},
            ),
        ]
        self.frame_task = mink.FrameTask(
            frame_name=self.frame_name,
            frame_type=self.frame_type,
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0e-3,
        )
        self.damping_task = mink.DampingTask(self.model, cost=2.0e-2)
        self.posture_task = mink.PostureTask(self.model, cost=1.0e-2)
        self.tasks = [self.frame_task, self.posture_task, self.damping_task]

    @property
    def arm_dof(self) -> int:
        return len(self._controlled_joints)

    @property
    def arm_joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self._controlled_joints)

    def solve(
        self,
        target_transform: np.ndarray,
        seed: np.ndarray | None,
        pin_reference: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Solve toward a world-frame transform and return a Pinocchio q vector."""
        target_transform = np.asarray(target_transform, dtype=np.float64)
        pin_reference = np.asarray(pin_reference, dtype=np.float64)
        if target_transform.shape != (4, 4) or not np.isfinite(target_transform).all():
            raise ValueError("IK target must be a finite 4x4 transform.")
        if pin_reference.shape != (self._pin_nq,) or not np.isfinite(pin_reference).all():
            raise ValueError(
                f"Pinocchio reference must be a finite vector of length {self._pin_nq}."
            )

        q = self.configuration.q.copy()
        # Carry model joints that are not part of the end-effector chain (for
        # example the SO101 gripper jaw) through the existing Pinocchio state.
        for joint in self._pin_joint_maps:
            q[joint.mujoco_q_index] = pin_reference[joint.pin_q_index]

        if seed is not None:
            seed = np.asarray(seed, dtype=np.float64)
            if not np.isfinite(seed).all():
                raise ValueError("IK seed contains non-finite values.")
            if seed.shape == (self.arm_dof,):
                for joint, value in zip(self._controlled_joints, seed):
                    q[joint.mujoco_q_index] = value
            elif seed.shape == (self._pin_nq,):
                for joint in self._pin_joint_maps:
                    q[joint.mujoco_q_index] = seed[joint.pin_q_index]
            else:
                raise ValueError(
                    f"IK seed must contain {self.arm_dof} arm joints or "
                    f"{self._pin_nq} Pinocchio configuration values; got {seed.size}."
                )

        self.configuration.update(q)
        target = mink.SE3.from_matrix(target_transform)
        self.frame_task.set_target(target)
        self.posture_task.set_target_from_configuration(self.configuration)

        best_q = self.configuration.q.copy()
        best_position_error, best_orientation_error = self._pose_residual(target_transform)
        best_score = self._residual_score(best_position_error, best_orientation_error)
        solver_error: str | None = None
        iterations = 0

        for iterations in range(1, self._MAX_ITERATIONS + 1):
            if (
                best_position_error <= self._POSITION_TOLERANCE_M
                and best_orientation_error <= self._ORIENTATION_TOLERANCE_RAD
            ):
                iterations -= 1
                break
            try:
                velocity = mink.solve_ik(
                    self.configuration,
                    self.tasks,
                    dt=self._STEP_DT_SEC,
                    solver="daqp",
                    damping=1.0e-4,
                    limits=self.limits,
                    constraints=self.constraints,
                )
            except mink.MinkError as error:
                solver_error = str(error)
                break

            self.configuration.integrate_inplace(velocity, self._STEP_DT_SEC)
            position_error, orientation_error = self._pose_residual(target_transform)
            score = self._residual_score(position_error, orientation_error)
            if score < best_score:
                best_q = self.configuration.q.copy()
                best_position_error = position_error
                best_orientation_error = orientation_error
                best_score = score

            if (
                position_error <= self._POSITION_TOLERANCE_M
                and orientation_error <= self._ORIENTATION_TOLERANCE_RAD
            ):
                best_q = self.configuration.q.copy()
                best_position_error = position_error
                best_orientation_error = orientation_error
                break

        self.configuration.update(best_q)
        result = pin_reference.copy()
        for joint in self._pin_joint_maps:
            result[joint.pin_q_index] = best_q[joint.mujoco_q_index]

        success = (
            best_position_error <= self._POSITION_TOLERANCE_M
            and best_orientation_error <= self._ORIENTATION_TOLERANCE_RAD
        )
        # Geometric Jacobian of the returned configuration, before damping or
        # task weighting. Exclude the gripper and every frozen degree of freedom.
        jacobian = self.configuration.get_frame_jacobian(self.frame_name, self.frame_type)
        arm_dofs = [joint.mujoco_v_index for joint in self._controlled_joints]
        singular_values = np.linalg.svd(jacobian[:, arm_dofs], compute_uv=False)
        info: dict[str, object] = {
            "success": success,
            "position_error_m": best_position_error,
            "orientation_error_rad": best_orientation_error,
            "iterations": iterations,
            "solver": "mink_dls",
            "singular_values": singular_values,
            "sigma_min": float(singular_values[-1]),
        }
        if solver_error:
            info["solver_error"] = solver_error
        return result, info

    def _find_frame(self, frame_name: str) -> tuple[str, int]:
        candidates = (
            ("site", mujoco.mjtObj.mjOBJ_SITE),
            ("body", mujoco.mjtObj.mjOBJ_BODY),
            ("geom", mujoco.mjtObj.mjOBJ_GEOM),
        )
        for frame_type, object_type in candidates:
            frame_id = mujoco.mj_name2id(self.model, object_type, frame_name)
            if frame_id < 0:
                continue
            if frame_type == "site":
                return frame_type, int(self.model.site_bodyid[frame_id])
            if frame_type == "body":
                return frame_type, int(frame_id)
            return frame_type, int(self.model.geom_bodyid[frame_id])
        raise ValueError(f"MuJoCo model is missing end-effector frame {frame_name!r}.")

    def _get_ancestor_joint_names(self, body_id: int) -> set[str]:
        names: set[str] = set()
        while body_id > 0:
            joint_start = int(self.model.body_jntadr[body_id])
            joint_count = int(self.model.body_jntnum[body_id])
            for joint_id in range(joint_start, joint_start + joint_count):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
                if name:
                    names.add(name)
            body_id = int(self.model.body_parentid[body_id])
        return names

    def _map_arm_joints(self, pin_model, chain_joint_names: set[str]):
        controlled: list[_JointMap] = []
        all_mapped: list[_JointMap] = []
        for pin_joint_id in range(1, pin_model.njoints):
            pin_joint = pin_model.joints[pin_joint_id]
            if pin_joint.nq != 1 or pin_joint.nv != 1:
                continue
            joint_name = pin_model.names[pin_joint_id]
            mujoco_joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if mujoco_joint_id < 0:
                continue
            joint_type = int(self.model.jnt_type[mujoco_joint_id])
            if joint_type == mujoco.mjtJoint.mjJNT_HINGE:
                velocity_limit = self._MAX_HINGE_VELOCITY_RAD_S
            elif joint_type == mujoco.mjtJoint.mjJNT_SLIDE:
                velocity_limit = self._MAX_SLIDE_VELOCITY_M_S
            else:
                continue
            mapped = _JointMap(
                name=joint_name,
                pin_q_index=int(pin_joint.idx_q),
                mujoco_q_index=int(self.model.jnt_qposadr[mujoco_joint_id]),
                mujoco_v_index=int(self.model.jnt_dofadr[mujoco_joint_id]),
                velocity_limit=velocity_limit,
            )
            all_mapped.append(mapped)
            if joint_name in chain_joint_names:
                controlled.append(mapped)
        self._pin_nq = int(pin_model.nq)
        return controlled, all_mapped

    def _pose_residual(self, target_transform: np.ndarray) -> tuple[float, float]:
        actual = self.configuration.get_transform_frame_to_world(
            self.frame_name, self.frame_type
        ).as_matrix()
        position_error = float(np.linalg.norm(target_transform[:3, 3] - actual[:3, 3]))
        relative_rotation = actual[:3, :3].T @ target_transform[:3, :3]
        cosine = np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
        orientation_error = float(np.arccos(cosine))
        return position_error, orientation_error

    def _residual_score(self, position_error: float, orientation_error: float) -> float:
        return max(
            position_error / self._POSITION_TOLERANCE_M,
            orientation_error / self._ORIENTATION_TOLERANCE_RAD,
        )

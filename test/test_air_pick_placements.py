"""Check the sampled poses against MuJoCo spawn positions and commanded TCP poses."""

import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_collect import config as C
from torque_collect.ik import DenseIK, KeyPoseIK, tcp_rot
from torque_collect.motions.task import TaskPlanner
from torque_collect.params import sample_robot, sample_scene
from torque_collect.scene import build_nominal, build_scene, yaw_quat


class AirPickPlacementTest(unittest.TestCase):
    def test_large_carry_rotation_verifies_on_the_continuous_branch(self):
        rng = np.random.default_rng(0)
        scene, _ = sample_scene(100012, 10, sample_robot(rng), context_motion="air_pick")
        p = scene.placement(2)
        ik = DenseIK(build_nominal())
        planner = TaskPlanner(scene, ik, KeyPoseIK(ik), None, 0, rng)
        tabs = planner.plan_common(scene.n_robots)
        carry = np.flatnonzero(tabs.phase[2] == 6)
        target = np.array([*p.target_xy, planner.cz + C.TASK["carry"]])
        q_direct, _ = planner.key_ik.solve(target, tcp_rot(p.target_yaw), tabs.q[2, carry[0] - 1])
        self.assertGreater(np.abs(q_direct - tabs.q[2, carry[-1]]).max(), 2.0)
        verified = [k for k in planner.key_poses if k["label"] in ("r2/carry/mid", "r2/carry")]
        self.assertEqual(len(verified), 2)
        for k in verified:
            self.assertLess(k["key_vs_dense_rad"], C.IK["key_branch_tol"])

    def test_per_robot_spawn_pick_and_place(self):
        scene, robots = sample_scene(0, 2, context_motion="air_pick")
        p0, p1 = scene.cube_placements
        self.assertEqual(robots[0], robots[1])
        self.assertNotEqual(p0.cube_xy, p1.cube_xy)
        self.assertNotEqual(p0.target_xy, p1.target_xy)
        self.assertNotEqual(p0.cube_yaw, p1.cube_yaw)
        self.assertNotEqual(p0.target_yaw, p1.target_yaw)

        model, index = build_scene(scene, robots)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        ik = DenseIK(build_nominal())
        scene.air_pick_fixed_speeds = True
        planner = TaskPlanner(scene, ik, None, None, C.AIR_PICK_DURATION_S, np.random.default_rng(0))
        tabs = planner.plan_common(2)
        common = tabs.phase[0] <= 1
        np.testing.assert_array_equal(tabs.q[0, common], tabs.q[1, common])
        for i, (r, p) in enumerate(zip(index.robots, scene.cube_placements)):
            self.assertGreaterEqual(np.linalg.norm(np.subtract(p.target_xy, p.cube_xy)), C.SCENE_RANDOM["target_min_dist"])
            np.testing.assert_allclose(data.xpos[r.cube] - r.offset, [*p.cube_xy, planner.cz])
            np.testing.assert_allclose(data.xquat[r.cube], yaw_quat(p.cube_yaw))
            for pid, xy, z, yaw in [(3, p.cube_xy, planner.cz, p.cube_yaw),
                                    (7, p.target_xy, planner.cz - scene.press_r, p.target_yaw)]:
                end = np.flatnonzero(tabs.phase[i] == pid)[-1]
                pos, rot = ik.fk(tabs.q[i, end])
                np.testing.assert_allclose(pos, [*xy, z], atol=1e-6)
                np.testing.assert_allclose(rot, tcp_rot(yaw), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

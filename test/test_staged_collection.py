"""Regressions for independent tasks and resetting a compiled multi-config scene."""

import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_collect import config as C
from torque_collect.ik import DenseIK
from torque_collect.motions.task import TaskPlanner
from torque_collect.params import sample_config_batch, sample_robot
from torque_collect.scene import build_nominal, build_scene, reset_scene
from torque_collect.staged import batch_seed


class StagedCollectionTest(unittest.TestCase):
    def setUp(self):
        self.robots = [sample_robot(np.random.default_rng(seed)) for seed in (10, 11)]

    def test_reset_matches_fresh_cube_dynamics(self):
        first = sample_config_batch(batch_seed(42, 0), self.robots)
        second = sample_config_batch(batch_seed(42, 1), self.robots)
        second.cube_masses = [0.1, 2.0]
        reused, index = build_scene(first, self.robots)
        reset_scene(reused, index, second)
        fresh, fresh_index = build_scene(second, self.robots)
        for i, r in enumerate(index.robots):
            self.assertEqual(reused.body_mass[r.cube], second.cube_masses[i])
            self.assertEqual(reused.body_subtreemass[r.cube], second.cube_masses[i])
            np.testing.assert_allclose(reused.body_inertia[r.cube], fresh.body_inertia[fresh_index.robots[i].cube])
        old_data, new_data = mujoco.MjData(reused), mujoco.MjData(fresh)
        for _ in range(30):
            mujoco.mj_step(reused, old_data)
            mujoco.mj_step(fresh, new_data)
        np.testing.assert_allclose(old_data.qpos, new_data.qpos, atol=1e-10, rtol=0)
        np.testing.assert_allclose(old_data.qvel, new_data.qvel, atol=1e-10, rtol=0)

    def test_press_distance_is_independent_per_robot(self):
        scene = sample_config_batch(batch_seed(42, 0), self.robots)
        scene.press_distances = [-0.01, 0.05]
        ik = DenseIK(build_nominal())
        planner = TaskPlanner(scene, ik, None, None, 0, np.random.default_rng(0))
        tables = planner.plan_common(2)
        for i in range(2):
            last = np.flatnonzero(tables.phase[i] == 7)[-1]
            position, _ = ik.fk(tables.q[i, last])
            self.assertAlmostEqual(position[2], planner.cz - scene.press_distances[i], places=6)

    def test_multisine_durations_share_excitation_parameters(self):
        scene = sample_config_batch(batch_seed(42, 0), self.robots)
        ik = DenseIK(build_nominal())
        metadata = []
        for duration in (3.0, 28.0):
            planner = TaskPlanner(scene, ik, None, None, duration, np.random.default_rng(99), context_only=True)
            tables = planner.plan_common(2)
            metadata.append(planner.context)
            self.assertEqual(tables.q.shape[1], round((duration + C.SIM["settle_s"]) / C.SIM["dt"]))
            np.testing.assert_array_equal(tables.q[0], tables.q[1])
        for name in ("q_c", "amp", "w_rad_s", "phi", "fade"):
            self.assertEqual(metadata[0][name], metadata[1][name])


if __name__ == "__main__":
    unittest.main()

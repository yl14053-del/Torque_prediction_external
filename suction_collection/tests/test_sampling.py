"""Sampling contracts, actual model inertia and planner rejection checks."""
import unittest
from collections import Counter
from dataclasses import replace
from io import StringIO
from unittest.mock import patch
import mujoco
import numpy as np
from suction_collection import config as C
from suction_collection.params import child_seed, sample_episode, sample_robot
from suction_collection.model import build_scene, nominal_model
from suction_collection.kinematics import IK, CollisionChecker, down
from suction_collection.pose_scene import sample_pose_episode


class SamplingTests(unittest.TestCase):
    def test_physical_sampling_bounds(self):
        for seed in range(1000):
            ep = sample_episode(seed)
            l, w, h = ep.size
            self.assertTrue(.5*C.FLANGE_AREA <= l*w <= 1.5*C.FLANGE_AREA)
            self.assertTrue(1 <= l/w <= 2)
            self.assertTrue(.05 <= h <= .30)
            self.assertTrue(.5 <= ep.mass <= min(15., 1000.*l*w*h))

    def test_mixed_outcomes_have_no_weak_tasks_and_ninety_percent_normal(self):
        episodes = [sample_episode(seed) for seed in range(10000)]
        counts = Counter(ep.outcome for ep in episodes)
        self.assertEqual(set(counts), {'normal', 'forced_drop'})
        self.assertAlmostEqual(counts['normal']/len(episodes), .9, delta=.01)
        with self.assertRaisesRegex(ValueError, 'unknown outcome'):
            sample_episode(0, 'weak')
        from suction_collection.cli import _main
        with patch('sys.stderr', new=StringIO()), self.assertRaises(SystemExit) as exc:
            _main(['--outcome', 'weak'])
        self.assertEqual(exc.exception.code, 2)

    def test_mass_and_force_sampling_follow_the_selected_grasp(self):
        for mode, cap, density in [('top', 15., 1000.), ('front', 7.5, 800.)]:
            masses = []
            for seed in range(1000):
                ep = sample_pose_episode(seed, grasp=mode)
                self.assertTrue(.5 <= ep.mass <= min(cap, density*np.prod(ep.size))+1e-9)
                self.assertTrue(400. <= ep.suction_force <= 500.)
                ep.validate(sampling=True)
                masses.append(ep.mass)
            # Guard against applying the restricted front mass cap to top grasps.
            if mode == 'top':
                self.assertGreater(max(masses), 14.)
        front = sample_pose_episode(42, grasp='front')
        with self.assertRaisesRegex(ValueError, 'mass/density'):
            replace(front, mass=7.6).validate(sampling=True)
        # A historical/manual 8kg episode remains physically replayable.
        replace(front, size=[.5, .4, .2], mass=8.).validate()
        with self.assertRaisesRegex(ValueError, 'mass/density'):
            replace(front, size=[.5, .4, .2], mass=8.).validate(sampling=True)

    def test_task_count_does_not_change_robot_config(self):
        first = sample_robot(child_seed(42, 0, 0))
        for batch in range(20):
            sample_episode(child_seed(42, 1, batch, 0))
        self.assertEqual(first, sample_robot(child_seed(42, 0, 0)))

    def test_model_centre_inertia_and_adhesion(self):
        ep = sample_episode(42)
        m, indices = build_scene([ep], [sample_robot(5)])
        r = indices[0]
        self.assertAlmostEqual(m.body_mass[r.box], ep.mass)
        np.testing.assert_array_equal(m.body_ipos[r.box], 0)
        l, w, h = ep.size
        expected = ep.mass/12*np.array([w*w+h*h, l*l+h*h, l*l+w*w])
        np.testing.assert_allclose(np.sort(m.body_inertia[r.box]), np.sort(expected))
        self.assertAlmostEqual(m.body_mass[r.pad], .1)

    def test_ik_and_collision_rejection(self):
        ep = sample_episode(42)
        m, indices = build_scene([ep], [sample_robot(5)])
        nm, ni = nominal_model()
        ik = IK(nm, ni)
        p = np.array([1.05, 0., .9])
        q = ik.solve(p, down(), np.asarray(C.START_SEED))
        np.testing.assert_allclose(ik.fk(q)[0], p, atol=1e-8)
        below = np.r_[ep.box_xy, C.SUPPORT_Z-.1]
        q_bad = ik.solve(below, down(), q)
        self.assertTrue(CollisionChecker(m, indices).check(indices[0], q_bad))

    def test_base_servo_force_is_not_clipped_by_urdf_effort(self):
        m, r = nominal_model()
        d = mujoco.MjData(m)
        d.ctrl[r.base_act] = [300., -300., 200.]
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(d.qfrc_actuator[r.vb], [300., -300., 200.])

    def test_free_wrist_turn_retimes_to_motion_limits(self):
        m, r = nominal_model()
        ik = IK(m, r)
        start = np.array([0., .3, 1.8, 1.5, .8, 0.])
        goal = np.array([.2, .6, 1.2, 0., -1.2, .8])
        qs, qd = ik.joint_segment(start, goal, .01)
        np.testing.assert_allclose(qs[[0, -1]], [start, goal], atol=1e-12)
        np.testing.assert_allclose(qd[[0, -1]], 0., atol=1e-12)
        self.assertTrue(np.all((qs >= ik.lo) & (qs <= ik.hi)))
        qdd = np.gradient(qd, C.DT, axis=0)
        jerk = np.gradient(qdd, C.DT, axis=0)
        self.assertLessEqual(float(np.max(np.abs(qd)/C.QD_MAX)), 1.0001)
        self.assertLessEqual(float(np.max(np.abs(qdd)/C.QDD_MAX)), 1.0001)
        self.assertLessEqual(float(np.max(np.abs(jerk)/C.JERK_MAX)), 1.0001)


if __name__ == "__main__":
    unittest.main()

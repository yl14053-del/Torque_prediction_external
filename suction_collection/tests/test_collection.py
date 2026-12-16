"""Contracts for the EVT 100 x 100 dataset and interrupted bounded collection."""
import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import mujoco
import numpy as np
from suction_collection import config as C
from suction_collection.cli import create_run, load_run, task_episode, pending_jobs, collect_job, worker_run
from suction_collection.context import reference
from suction_collection.control import Servo
from suction_collection.model import build_scene, nominal_model
from suction_collection.params import sample_robot
from suction_collection.pose_scene import box_rotation, assembly_bottom_offset
from suction_collection.storage import complete, read_json, save_record
from suction_collection.task import Task
from suction_collection.unloaded import collect_unloaded_config


class CollectionTests(unittest.TestCase):
    def make_run(self, root, configs=2, size=1):
        return create_run(SimpleNamespace(output=Path(root), seed=42, configs=configs,
            episodes_per_config=100, robots_per_scene=size, outcome='normal', motion=None,
            layout=None, place_orientation=None))

    def test_fixed_robot_ranges_and_evt_gain_design(self):
        for seed in range(100):
            r = sample_robot(seed)
            self.assertEqual(r, sample_robot(seed))
            self.assertEqual(r.command_hz, 100)
            self.assertTrue(150 <= r.delay_steps <= 350)
            for name, ranges in [('viscous', C.VISCOUS_RANGE), ('coulomb', C.COULOMB_RANGE)]:
                values = np.array(getattr(r, name))
                self.assertTrue(np.all(values >= np.array(ranges)[:, 0]))
                self.assertTrue(np.all(values <= np.array(ranges)[:, 1]))
            np.testing.assert_allclose(r.kp, np.array(r.design_inertia)*np.array(r.servo_bandwidth)**2)
            np.testing.assert_allclose(r.kd, 2*np.array(r.servo_damping_ratio)*r.servo_bandwidth*r.design_inertia)
            np.testing.assert_allclose(r.ki, np.array(r.kp)*r.servo_bandwidth*r.integral_ratio)

    def test_delay_is_applied_after_100hz_hold(self):
        robot = sample_robot(4)
        m, r = nominal_model()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        initial = (np.zeros(6), np.zeros(6), np.zeros(3), np.zeros(3))
        servo = Servo(robot, initial)
        for k in range(robot.delay_steps+25):
            ref = (np.full(6, float(k)), *initial[1:])
            issued, delayed = servo.step(m, d, r, ref)
            self.assertEqual(issued[0][0], k//10*10)
            self.assertEqual(delayed[0][0], max(0, (k-robot.delay_steps)//10*10))

    def test_stationary_arm_table_covers_the_whole_base_move(self):
        task = Task.__new__(Task)
        task.phase, task.duration, task.command_latency = 6, 5., .35
        task.ep = SimpleNamespace(pick_place_timing=None)
        task.table, task.velocity = np.zeros((1, 6)), np.zeros((1, 6))
        task.hold_for_latency()
        self.assertAlmostEqual(task.duration, 5.55)
        self.assertEqual(len(task.table), round(task.duration/C.DT)+1)

    def test_100_slots_are_balanced_and_height_stratified(self):
        manifest = {'seed': 42, 'layout': 'randomized', 'outcome': 'mixed', 'motion': 'mixed',
                    'place_orientation': 'flange_down'}
        for config in (0, 1, 99):
            episodes = [task_episode(manifest, config, i, 0) for i in range(100)]
            for mode in ('top', 'front'):
                group = [ep for ep in episodes if ep.layout['grasp'] == mode]
                self.assertEqual(len(group), 50)
                self.assertEqual([sum(ep.layout['height_bin'] == b for ep in group) for b in range(10)], [5]*10)
                for ep in group:
                    low, high = C.SOURCE_BOTTOM_RANGE[mode]
                    self.assertTrue(low <= ep.layout['source_bottom'] <= high)
                    self.assertTrue(.05 <= ep.layout['target_height'] <= .70)
                    self.assertAlmostEqual(ep.layout['height']+assembly_bottom_offset(ep.size, box_rotation(ep.layout)), ep.layout['source_bottom'])
                    ep.validate()
            retry = task_episode(manifest, config, 0, 1)
            self.assertEqual(retry.layout['grasp'], episodes[0].layout['grasp'])
            self.assertEqual(retry.layout['height_bin'], episodes[0].layout['height_bin'])
            self.assertNotEqual(retry.seed, episodes[0].seed)

    def test_zero_source_bottom_matches_compiled_box_and_plate(self):
        manifest = {'seed': 0, 'layout': 'randomized', 'outcome': 'normal', 'motion': 'arm',
                    'place_orientation': 'flange_down'}
        corners = np.array(list(itertools.product((-1, 1), repeat=3)))
        for slot in (0, 1):
            ep = task_episode(manifest, 0, slot, 0)
            ep.layout['source_bottom'] = 0.
            ep.layout['height'] = -assembly_bottom_offset(ep.size, box_rotation(ep.layout))
            m, rs = build_scene([ep], [sample_robot(0)])
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            minima = []
            for name in ('r0/box', 'r0/source'):
                g = m.geom(name).id
                world = (corners*m.geom_size[g])@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                minima.append(world[:, 2].min())
            self.assertAlmostEqual(min(minima), 0., places=10)

    def test_context_three_rounds_and_joint_reversals(self):
        q, qd, meta = reference()
        self.assertEqual(len(q), 28000)
        self.assertEqual([x['speed_multiplier'] for x in meta['rounds']], [.8, 1., 1.3])
        self.assertEqual(len(meta['anchors']), 12)
        for rnd in meta['rounds']:
            a, b = [round(rnd[key]/C.DT) for key in ('start_s', 'end_s')]
            self.assertTrue(np.all(qd[a:b].max(axis=0) > 0))
            self.assertTrue(np.all(qd[a:b].min(axis=0) < 0))
            np.testing.assert_allclose(q[a], q[0])
        self.assertTrue(np.all(np.abs(qd) <= C.QD_MAX))

    def test_100_configs_do_not_make_a_100_robot_scene(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, configs=100, size=2)
            manifest, _ = load_run(run)
            jobs = list(pending_jobs(run, manifest, 'episodes', 100))
            self.assertEqual(len(jobs), 5000)
            self.assertEqual(sum(len(j[4]) for j in jobs), 10000)
            self.assertTrue(all(len(j[4]) <= 2 for j in jobs))

    def test_ten_unloaded_pairs_resume_with_distinct_sources(self):
        with tempfile.TemporaryDirectory() as root:
            folder = self.make_run(root, configs=1)/"config_0000"
            manifest = {"episodes_per_config": 12, "empty_episodes_per_config": 10}
            arrays = {"time_s": np.zeros(2)}
            for i in range(12):
                save_record(folder/"episodes"/f"episode_{i:05d}", arrays, {"complete": True})
            result = {"stopped_by_user": False, "simulation_s": 1., "wall_s": 1., "robots": [{}]}
            stopped = {"stopped_by_user": True}
            with patch("suction_collection.unloaded.replay_unloaded",
                       side_effect=[(arrays, result), (arrays, result), (arrays, stopped)]):
                self.assertEqual(collect_unloaded_config(folder, manifest), (2, True))
            responses = [ValueError("unexpected contact"), *[(arrays, result)]*8]
            with patch("suction_collection.unloaded.replay_unloaded", side_effect=responses):
                self.assertEqual(collect_unloaded_config(folder, manifest), (8, False))
            paired = [read_json(folder/"episodes"/f"episode_{i:05d}.json") for i in range(12, 22)]
            self.assertEqual(len({record["source_episode"] for record in paired}), 10)
            self.assertTrue(all(record["robot"]["payload_mass_kg"] == 0. for record in paired))

    @staticmethod
    def fake_scene(episodes, robots, **kwargs):
        # A complete failed grasp is still a committed training record.
        return [{'time_s': np.array([0.], np.float32)} for _ in episodes], {
            'stopped_by_user': False, 'simulation_s': 1., 'wall_s': .01,
            'robots': [{'complete': True, 'episode': ep.to_dict(), 'lifted': False,
                        'dropped': False, 'placed': False} for ep in episodes]}, None

    def test_retry_journal_survives_resume_and_keeps_failed_grasp(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, configs=1)
            manifest, _ = load_run(run)
            job = next(pending_jobs(run, manifest, 'episodes', 100, max_attempts=2))
            with patch('suction_collection.cli.run_scene', side_effect=ValueError('IK failed')):
                self.assertFalse(collect_job(job)['ok'])
            stem = run/'config_0000/episodes/episode_00000'
            self.assertFalse(complete(stem))
            self.assertEqual(read_json(run/'config_0000/attempts/episode_00000.json')['next_attempt'], 2)
            def simulated(*args, **kwargs):
                a, m, _ = self.fake_scene(*args, **kwargs)
                return a, m
            with patch('suction_collection.cli.run_scene', side_effect=simulated):
                self.assertTrue(collect_job(job)['ok'])
            self.assertTrue(complete(stem))
            meta = read_json(stem.with_suffix('.json'))
            self.assertEqual(meta['attempt'], 2)
            self.assertFalse(meta['robot']['lifted'])
            self.assertEqual(meta['robot']['episode']['seed'], task_episode(manifest, 0, 0, 2).seed)
            self.assertEqual(len(list(pending_jobs(run, manifest, 'episodes', 100))), 99)
            worker_run.cache_clear()

    def test_failed_group_isolated_without_resampling_neighbour(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, configs=2, size=2)
            manifest, _ = load_run(run)
            job = next(pending_jobs(run, manifest, 'episodes', 100))
            def simulated(episodes, robots, **kwargs):
                if len(episodes) > 1:
                    raise ValueError('one neighbour failed planning')
                a, m, _ = self.fake_scene(episodes, robots, **kwargs)
                return a, m
            with patch('suction_collection.cli.run_scene', side_effect=simulated):
                self.assertTrue(collect_job(job)['ok'])
            for i in (0, 1):
                meta = read_json(run/f'config_{i:04d}/episodes/episode_00000.json')
                self.assertEqual(meta['attempt'], 0)
                self.assertEqual(meta['scene_config_ids'], [f'config_{i:04d}'])
                self.assertEqual(meta['robot_slot'], 0)
            worker_run.cache_clear()


if __name__ == '__main__':
    unittest.main()

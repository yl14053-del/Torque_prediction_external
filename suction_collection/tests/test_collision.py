"""Collision assets, nonzero planning clearance and physical self-contact gates."""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest
import mujoco
import numpy as np
from suction_collection import config as C
from suction_collection.model import nominal_model, collision_parts, robot_xml
from suction_collection.kinematics import CollisionChecker
from suction_collection.runner import reject_self_contacts


def fixture(obstacle_x=.105):
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body name="moving"><joint name="arm"/><geom name="arm" type="box" size=".05 .05 .05" mass="1"/></body>
      <body name="obstacle" pos="{obstacle_x} 0 0"><geom name="obstacle" type="box" size=".05 .05 .05"/></body>
      <body name="source_column" pos="0 1 0"><geom name="source_column" type="box" size=".1 .1 .1"/></body>
      <body name="source" pos="1 1 0"><geom name="source" type="box" size=".1 .1 .1"/></body>
      <body name="target" pos="2 1 0"><geom name="target" type="box" size=".1 .1 .1"/></body>
      <body name="box" pos="3 1 0"><freejoint name="box"/><geom name="box" type="box" size=".1 .1 .1" mass="1"/></body>
      </worldbody></mujoco>''')
    r = SimpleNamespace(qa=np.array([0]), qb=np.array([], int), pad_q=0,
                        bodies={m.body('moving').id, m.body('obstacle').id},
                        prefix='', box=m.body('box').id, box_q=1, pad=-1)
    return m, r


class CollisionTests(unittest.TestCase):
    def test_clearance_rejects_a_gap_without_changing_physics(self):
        m, r = fixture()
        data = mujoco.MjData(m)
        mujoco.mj_forward(m, data)
        self.assertEqual(data.ncon, 0)
        checker = CollisionChecker(m, [r])
        errors = checker.check(r, np.array([0.]), base=np.empty(0))
        self.assertTrue(any(0 < d < C.PLANNING_CLEARANCE for _, _, d in errors))
        np.testing.assert_array_equal(m.geom_margin, 0.)
        far_model, far_index = fixture(.13)
        self.assertFalse(CollisionChecker(far_model, [far_index]).check(far_index, np.array([0.]), base=np.empty(0)))

    def test_allow_support_does_not_ignore_columns_or_wrong_platform(self):
        m, r = fixture(.3)
        checker = CollisionChecker(m, [r])
        # A carried box through the column must be rejected even if support is allowed.
        pose = np.array([0., 1., 0., 1., 0., 0., 0.])
        self.assertTrue(checker.check(r, np.array([0.]), base=np.empty(0), box_pose=pose, allow_box_support=True))
        # Source contact is permitted only within the declared penetration tolerance.
        pose[0], pose[2] = 1., .199
        self.assertFalse(checker.check(r, np.array([0.]), base=np.empty(0), box_pose=pose, allow_box_support='source'))
        self.assertTrue(checker.check(r, np.array([0.]), base=np.empty(0), box_pose=pose, allow_box_support='target'))
        pose[2] = .15
        self.assertTrue(checker.check(r, np.array([0.]), base=np.empty(0), box_pose=pose, allow_box_support='source'))

    def test_self_clearance_exceeds_environment_clearance(self):
        m, r = fixture(.12)  # 20mm: unsafe for self-contact, clear for the environment.
        checker = CollisionChecker(m, [r])
        self.assertTrue(checker.check(r, np.array([0.]), base=np.empty(0)))
        r.bodies = {m.body('moving').id}
        self.assertFalse(checker.check(r, np.array([0.]), base=np.empty(0)))

    def test_runtime_rejects_robot_contact_but_keeps_environment_contact(self):
        m, r = fixture(.09)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        owner = np.full(m.nbody, -1, int)
        owner[list(r.bodies)] = 0
        with self.assertRaisesRegex(RuntimeError, 'actual self-collision'):
            reject_self_contacts(m, d, owner, .5)
        owner[m.body('obstacle').id] = -1
        reject_self_contacts(m, d, owner, .5)

    def test_colliders_use_generated_parts_and_preserve_original_inertias(self):
        m, r = nominal_model()
        original = mujoco.MjSpec.from_string(robot_xml()).compile()
        for i in range(1, original.nbody):
            b = m.body(original.body(i).name).id
            np.testing.assert_allclose(m.body_mass[b], original.body_mass[i], atol=1e-12)
            np.testing.assert_allclose(m.body_inertia[b], original.body_inertia[i], atol=1e-12)
            np.testing.assert_allclose(m.body_ipos[b], original.body_ipos[i], atol=1e-12)
        parts = collision_parts()
        self.assertEqual(len(parts), 19)
        for name, vertices in parts.items():
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(name).id and
                     (m.geom_contype[g] or m.geom_conaffinity[g])]
            self.assertEqual(len(geoms), len(vertices))
            self.assertTrue(all('_collision_' in m.geom(g).name for g in geoms))
        self.assertGreater(len(parts['lower_arm_Link']), 1)

    def test_offline_parts_cover_source_triangles(self):
        # This build-time check is independent of MuJoCo contacts: every
        # source triangle must lie inside one generated convex part.
        try:
            from scipy.spatial import ConvexHull
        except ImportError:
            self.skipTest('optional SciPy build dependency unavailable')
        dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
        for name, parts in collision_parts().items():
            source = C.ROOT/'robot/sculptor_EVT/collision_meshes'/(name+'.STL')
            raw = source.read_bytes()
            triangles = np.frombuffer(raw, dtype=dtype, offset=84)['vertices'].astype(float)
            covered = np.zeros(len(triangles), bool)
            for vertices in parts:
                eq = ConvexHull(vertices).equations
                points = triangles[~covered].reshape(-1, 3)
                errors = np.max(points@eq[:, :3].T+eq[:, 3], axis=1).reshape(-1, 3).max(axis=1)
                covered[np.flatnonzero(~covered)[errors < 2e-7]] = True
                if covered.all():
                    break
            self.assertTrue(covered.all(), f'{name}: uncovered source triangles')

    def test_former_false_collision_frame_is_not_a_penetration(self):
        root = C.ROOT/'sim_data/evt_dataset_100/run_20261203_191628_141968'
        path = root/'config_0029/episodes/episode_00004.npz'
        if not path.exists():
            self.skipTest('local recorded regression fixture unavailable')
        from suction_collection.params import Episode, RobotConfig
        from suction_collection.model import build_scene
        meta = json.loads(path.with_suffix('.json').read_text())
        m, rs = build_scene([Episode(**meta['robot']['episode'])], [RobotConfig(**meta['robot']['robot_config'])])
        r, d = rs[0], mujoco.MjData(m)
        with np.load(path) as a:
            for i in np.flatnonzero(a['self_collision'])[::100]:
                d.qpos[r.qa], d.qpos[r.qb], d.qpos[r.pad_q] = a['q'][i], a['base_q'][i], -a['pad_compression'][i]
                d.qpos[r.box_q:r.box_q+7] = np.r_[a['box_pos_world'][i], a['box_quat_world'][i]]
                mujoco.mj_forward(m, d)
                hits = [(m.body(int(m.geom_bodyid[c.geom1])).name, m.body(int(m.geom_bodyid[c.geom2])).name)
                        for c in d.contact if c.dist < -1e-6]
                self.assertFalse(any('lower_arm_Link' in b1 and 'perception_sensors_link' in b2 or
                                     'perception_sensors_link' in b1 and 'lower_arm_Link' in b2 for b1,b2 in hits))


if __name__ == '__main__':
    unittest.main()

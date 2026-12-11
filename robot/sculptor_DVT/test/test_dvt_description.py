"""Validate DVT source ownership, ground-frame derivation and shared FK."""

import hashlib
import importlib.util
import json
import math
import random
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

DESCRIPTION = Path(__file__).resolve().parents[1]
MODEL = DESCRIPTION / 'model'
CANONICAL = MODEL / 'urdf/sculptor.urdf'
IK = DESCRIPTION / 'config/elfin_kinematic_chain.urdf'


def identity():
    return [[float(i == j) for j in range(4)] for i in range(4)]


def multiply(left, right):
    return [[sum(left[i][k] * right[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def rotation(axis, angle):
    length = math.sqrt(sum(value * value for value in axis))
    x, y, z = [value / length for value in axis]
    cosine, sine, rest = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    result = identity()
    result[0][:3] = [x * x * rest + cosine, x * y * rest - z * sine, x * z * rest + y * sine]
    result[1][:3] = [y * x * rest + z * sine, y * y * rest + cosine, y * z * rest - x * sine]
    result[2][:3] = [z * x * rest - y * sine, z * y * rest + x * sine, z * z * rest + cosine]
    return result


def forward_kinematics(robot, tip, values):
    parents = {joint.find('child').get('link'): joint for joint in robot.findall('joint')}
    chain = []
    while tip != 'base_link':
        joint = parents[tip]
        chain.append(joint)
        tip = joint.find('parent').get('link')
    transform = identity()
    for joint in reversed(chain):
        origin = joint.find('origin')
        xyz = [float(value) for value in origin.get('xyz', '0 0 0').split()]
        roll, pitch, yaw = [float(value) for value in origin.get('rpy', '0 0 0').split()]
        local = identity()
        for i in range(3):
            local[i][3] = xyz[i]
        local = multiply(
            local,
            multiply(
                rotation([0, 0, 1], yaw),
                multiply(rotation([0, 1, 0], pitch), rotation([1, 0, 0], roll)),
            ),
        )
        if joint.get('type') in ('revolute', 'continuous'):
            axis = [float(value) for value in joint.find('axis').get('xyz').split()]
            local = multiply(local, rotation(axis, values.get(joint.get('name'), 0)))
        transform = multiply(transform, local)
    return transform


class DvtDescriptionTest(unittest.TestCase):
    def test_source_and_installed_resource_hashes(self):
        provenance = json.loads((MODEL / 'provenance.json').read_text())
        self.assertEqual(provenance['baseline_commit'], 'f2916fb7072226034e01c418e3ddb3338da9c747')
        self.assertEqual(
            hashlib.sha256((MODEL / 'urdf/sculptor.origin.urdf').read_bytes()).hexdigest(),
            provenance['source_urdf_sha256'],
        )
        for line in (MODEL / 'verification/upstream_SHA256SUMS').read_text().splitlines():
            expected, relative = line.split(maxsplit=1)
            self.assertEqual(hashlib.sha256((MODEL / relative).read_bytes()).hexdigest(), expected)
        audit = json.loads((MODEL / 'verification/consumer_provenance.json').read_text())
        for relative, expected in audit['verified_inputs_sha256'].items():
            self.assertEqual(
                hashlib.sha256((DESCRIPTION / relative).read_bytes()).hexdigest(), expected, relative
            )
        for line in (MODEL / 'SHA256SUMS').read_text().splitlines():
            expected, relative = line.split(maxsplit=1)
            self.assertEqual(
                hashlib.sha256((MODEL / relative).read_bytes()).hexdigest(), expected, relative
            )
        self.assertEqual(
            hashlib.sha256(CANONICAL.read_bytes()).hexdigest(), provenance['runtime_urdf_sha256']
        )

    def test_ground_shift_is_applied_once_and_mast_is_fixed(self):
        source = ET.parse(MODEL / 'urdf/sculptor.origin.urdf').getroot()
        robot = ET.parse(CANONICAL).getroot()
        for original in source.findall('joint'):
            derived = robot.find(f"joint[@name='{original.get('name')}']")
            self.assertIsNotNone(derived)
            before = [float(value) for value in original.find('origin').get('xyz').split()]
            after = [float(value) for value in derived.find('origin').get('xyz').split()]
            delta = 0.075 if original.find('parent').get('link') == 'base_link' else 0
            for i in range(3):
                self.assertAlmostEqual(after[i], before[i] + (delta if i == 2 else 0), places=13)
            if original.get('name') == 'perception_neck_y':
                self.assertEqual(derived.get('type'), 'fixed')
                self.assertIsNone(derived.find('axis'))
                self.assertIsNone(derived.find('limit'))
            else:
                self.assertEqual(derived.get('type'), original.get('type'))
                for tag in ('axis', 'limit'):
                    a, b = original.find(tag), derived.find(tag)
                    self.assertEqual(
                        None if a is None else a.attrib, None if b is None else b.attrib
                    )
        for name in ('base_x_joint', 'base_y_joint', 'base_theta_joint'):
            self.assertEqual(robot.find(f"joint[@name='{name}']/origin").get('xyz'), '0 0 0')
        self.assertEqual(robot.find("joint[@name='elfin_joint1']/parent").get('link'), 'base_link')
        for tag in ('visual', 'collision', 'inertial'):
            original = source.find(f"link[@name='base_link']/{tag}/origin")
            derived = robot.find(f"link[@name='base_link']/{tag}/origin")
            self.assertAlmostEqual(
                float(derived.get('xyz').split()[2]) - float(original.get('xyz').split()[2]),
                0.075,
                places=13,
            )

    def test_chest_cad_position_preserves_shoulder_attachment(self):
        robot = ET.parse(CANONICAL).getroot()
        joint = robot.find("joint[@name='cam_chest_link']")
        self.assertEqual(joint.get('type'), 'fixed')
        self.assertEqual(joint.find('parent').get('link'), 'shoulder_link')
        expected = [0.215, 0, 0.77]
        zero = forward_kinematics(robot, 'cam_chest_link', {})
        for i in range(3):
            self.assertAlmostEqual(zero[i][3], expected[i], places=12)
        # A nonzero first axis must still rotate this shoulder-mounted camera.
        angle = 0.7
        moved = forward_kinematics(robot, 'cam_chest_link', {'elfin_joint1': angle})
        self.assertAlmostEqual(
            moved[0][3], math.cos(angle) * expected[0] - math.sin(angle) * expected[1], places=12
        )
        self.assertAlmostEqual(
            moved[1][3], math.sin(angle) * expected[0] + math.cos(angle) * expected[1], places=12
        )
        self.assertAlmostEqual(moved[2][3], expected[2], places=12)

    def test_meshes_and_description_srdf_resolve(self):
        robot = ET.parse(CANONICAL).getroot()
        names = {link.get('name') for link in robot.findall('link')}
        joints = {joint.get('name') for joint in robot.findall('joint')}
        prefix = 'package://sculptor_description/'
        for mesh in robot.findall('.//mesh'):
            uri = mesh.get('filename')
            self.assertTrue(uri.startswith(prefix), uri)
            self.assertTrue((DESCRIPTION / uri.removeprefix(prefix)).is_file(), uri)
        srdf = ET.parse(DESCRIPTION / 'config/teleop_arm.srdf').getroot()
        self.assertEqual(srdf.get('name'), robot.get('name'))
        for chain in srdf.findall('group/chain'):
            self.assertIn(chain.get('base_link'), names)
            self.assertIn(chain.get('tip_link'), names)
        for joint in srdf.findall('group_state/joint'):
            self.assertIn(joint.get('name'), joints)
        expected = {
            'cam_mast_left_link',
            'cam_mast_right_link',
            'cam_mast_side_left_link',
            'cam_mast_side_right_link',
            'cam_mast_rear_link',
            'cam_suction_bottom_link',
            'cam_suction_top_link',
            'cam_chest_link',
            'cam_chassis_front_link',
        }
        self.assertTrue(expected <= names)

    def test_ik_and_collision_share_runtime_ground_fk(self):
        robot = ET.parse(CANONICAL).getroot()
        ik = ET.parse(IK).getroot()
        collisions = [
            ET.parse(MODEL / 'urdf' / name).getroot()
            for name in ('sculptor_collision.urdf', 'sculptor_spheres.urdf')
        ]
        self.assertEqual(len(ik.findall('joint')), 6)
        rng = random.Random(421)
        poses = [[0] * 6, [-0.002, -0.217, 2.185, -0.005, -1.169, -0.005]]
        poses += [[rng.uniform(-0.7, 0.7) for _ in range(6)] for _ in range(40)]
        for pose in poses:
            values = {f'elfin_joint{i + 1}': value for i, value in enumerate(pose)}
            expected = forward_kinematics(robot, 'flange_link', values)
            for candidate in [ik, *collisions]:
                actual = forward_kinematics(candidate, 'flange_link', values)
                for i in range(4):
                    for j in range(4):
                        self.assertAlmostEqual(actual[i][j], expected[i][j], places=12)
            for candidate in collisions:
                for tip in (
                    'suction_cup_link',
                    'cam_suction_top_link',
                    'solenoid_valve_link',
                    'mast_lidar_link',
                    'cam_mast_left_link',
                    'cam_mast_right_link',
                    'cam_mast_side_left_link',
                    'cam_mast_side_right_link',
                    'cam_mast_rear_link',
                    'cam_chest_link',
                    'cam_chassis_front_link',
                ):
                    before = forward_kinematics(robot, tip, values)
                    after = forward_kinematics(candidate, tip, values)
                    for i in range(4):
                        for j in range(4):
                            self.assertAlmostEqual(before[i][j], after[i][j], places=12)

    def test_collision_descriptors_resolve(self):
        for filename, urdf_name in (
            ('collision_model.json', 'sculptor_collision.urdf'),
            ('sphere_collision_model.json', 'sculptor_spheres.urdf'),
        ):
            descriptor = json.loads((MODEL / filename).read_text())
            self.assertEqual(descriptor['urdf_path'], f'urdf/{urdf_name}')
            self.assertTrue(descriptor['model_id'].endswith('-next-ground'))
            robot = ET.parse(MODEL / descriptor['urdf_path']).getroot()
            names = {link.get('name') for link in robot.findall('link')}
            self.assertEqual(len(descriptor['allowed_self_collision_pairs']), 17)
            self.assertEqual(len(descriptor['allowed_ground_contact_links']), 4)
            for pair in descriptor['allowed_self_collision_pairs']:
                self.assertTrue(set(pair) <= names)
            self.assertTrue(set(descriptor['allowed_ground_contact_links']) <= names)
            for joint in robot.findall('joint'):
                self.assertEqual(
                    joint.get('type'),
                    'revolute' if joint.get('name').startswith('elfin_joint') else 'fixed',
                )

    def test_mast_and_tool_regressions(self):
        report = json.loads((MODEL / 'verification/mast_report.json').read_text())
        checks = json.loads((MODEL / 'verification/fcl_report.json').read_text())
        self.assertFalse(checks['violations'])
        self.assertFalse(checks['historical_failures'])
        self.assertEqual(report['rows'], checks['rows'])
        self.assertGreater(report['raw_pairs'], 0)
        self.assertGreater(report['sphere_pairs'], 0)
        for key in ('mesh_extra', 'mesh_missed', 'sphere_extra'):
            self.assertEqual(report[key], [])
        for key, file in [('mesh_sha256', 'sculptor_collision.urdf'),
                          ('sphere_sha256', 'sculptor_spheres.urdf')]:
            self.assertEqual(report[key], hashlib.sha256((MODEL / 'urdf' / file).read_bytes()).hexdigest())
        mesh = ET.parse(MODEL / 'urdf/sculptor_collision.urdf')
        mast = mesh.find("link[@name='mast_link']")
        self.assertEqual(len(mast.findall('collision')), 7)
        self.assertIsNotNone(mast.find("collision[@name='mast_lidar_link']/geometry/mesh"))
        self.assertFalse(mesh.findall("link[@name='mast_lidar_link']/collision"))
        self.assertAlmostEqual(forward_kinematics(mesh, 'mast_lidar_link', {})[2][3], 1.9977)
        proof = json.loads((MODEL / 'verification/surface_proof.json').read_text())
        self.assertEqual(proof['sphere_sha256'], report['sphere_sha256'])
        self.assertEqual(proof['complete_cad_surfaces']['suction_cup_Link']['triangles'], 52380)

    def test_derivation_is_reproducible(self):
        path = DESCRIPTION / 'tools/derive_dvt_1208.py'
        spec = importlib.util.spec_from_file_location('derive_dvt_1208', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        robot = module.runtime_robot(ET.parse(module.SOURCE).getroot())
        self.assertEqual(
            module.xml_bytes(robot, 'DVT 1208 runtime model; ground base_link, fixed mast.'),
            CANONICAL.read_bytes(),
        )
        self.assertEqual(
            module.xml_bytes(
                module.ik_robot(robot),
                'Six-axis IK chain derived from sculptor_description/model/urdf/sculptor.urdf.',
            ),
            IK.read_bytes(),
        )


if __name__ == '__main__':
    unittest.main()

#!/usr/bin/env python3
"""Derive the runtime robot and IK chain in the DVT ground base_link frame."""

from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

DESCRIPTION = Path(__file__).resolve().parents[1]
MODEL = DESCRIPTION / 'model'
SOURCE = MODEL / 'urdf/sculptor.origin.urdf'
OUTPUT = MODEL / 'urdf/sculptor.urdf'
IK_OUTPUT = DESCRIPTION / 'config/elfin_kinematic_chain.urdf'
GROUND_OFFSET_M = 0.075
COLLISION_IDS = {
    'collision_model.json': 'sculptor-dvt-1208-collision-1-next-ground',
    'sphere_collision_model.json': 'sculptor-dvt-1208-spheres-1-next-ground',
}


def shift_origin(element: ET.Element, height: float) -> None:
    origin = element.find('origin')
    if origin is None:
        origin = ET.Element('origin', {'rpy': '0 0 0'})
        element.insert(0, origin)
    xyz = [float(value) for value in origin.get('xyz', '0 0 0').split()]
    xyz[2] += height
    origin.set('xyz', ' '.join(format(value, '.17g') for value in xyz))


def xml_bytes(robot: ET.Element, note: str) -> bytes:
    ET.indent(robot, space='  ')
    return (
        b'<?xml version="1.0" encoding="utf-8"?>\n'
        + f'<!-- {note} -->\n'.encode()
        + ET.tostring(robot, encoding='utf-8')
        + b'\n'
    )


def runtime_robot(source: ET.Element) -> ET.Element:
    robot = copy.deepcopy(source)
    robot.set('name', 'sculptor')
    base = robot.find("link[@name='base_link']")
    if base is None:
        raise ValueError('DVT source missing base_link')
    for item in base:
        if item.tag in ('visual', 'collision', 'inertial'):
            shift_origin(item, GROUND_OFFSET_M)
    for joint in robot.findall('joint'):
        if joint.find('parent').get('link') == 'base_link':
            shift_origin(joint, GROUND_OFFSET_M)
    mast = robot.find("joint[@name='perception_neck_y']")
    if mast is None:
        raise ValueError('DVT source missing mast joint')
    mast.set('type', 'fixed')
    for tag in ('axis', 'limit'):
        child = mast.find(tag)
        if child is not None:
            mast.remove(child)
    virtual = ET.fromstring("""<robot>
      <link name="odom"/>
      <link name="base_x_link"/>
      <link name="base_y_link"/>
      <joint name="base_x_joint" type="prismatic">
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <parent link="odom"/><child link="base_x_link"/>
        <axis xyz="1 0 0"/>
        <limit lower="-5.0" upper="10.0" effort="100" velocity="1.0"/>
      </joint>
      <joint name="base_y_joint" type="prismatic">
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <parent link="base_x_link"/><child link="base_y_link"/>
        <axis xyz="0 1 0"/>
        <limit lower="-5.0" upper="10.0" effort="100" velocity="1.0"/>
      </joint>
      <joint name="base_theta_joint" type="continuous">
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <parent link="base_y_link"/><child link="base_link"/>
        <axis xyz="0 0 1"/><limit effort="100" velocity="0.5"/>
      </joint>
    </robot>""")
    for index, element in enumerate(virtual):
        robot.insert(index, element)
    for mesh in robot.findall('.//mesh'):
        relative = Path(mesh.get('filename'))
        asset = (SOURCE.parent / relative).resolve()
        if not asset.is_file():
            raise FileNotFoundError(asset)
        mesh.set(
            'filename', 'package://sculptor_description/' + str(asset.relative_to(DESCRIPTION))
        )
    return robot


def ik_robot(robot: ET.Element) -> ET.Element:
    ik = ET.Element('robot', {'name': 'sculptor_elfin_kinematic_chain'})
    ET.SubElement(ik, 'link', {'name': 'base_link'})
    for index in range(1, 7):
        joint = robot.find(f"joint[@name='elfin_joint{index}']")
        if joint is None:
            raise ValueError(f'DVT source missing elfin_joint{index}')
        ik.append(copy.deepcopy(joint))
        ET.SubElement(ik, 'link', {'name': joint.find('child').get('link')})
    return ik


def derive() -> None:
    robot = runtime_robot(ET.parse(SOURCE).getroot())
    OUTPUT.write_bytes(xml_bytes(robot, 'DVT 1208 runtime model; ground base_link, fixed mast.'))
    IK_OUTPUT.write_bytes(
        xml_bytes(
            ik_robot(robot),
            'Six-axis IK chain derived from sculptor_description/model/urdf/sculptor.urdf.',
        )
    )
    # Upstream collision bodies already use the ground datum. Its newly added
    # empty camera frame still carries the CAD-relative value and is aligned here.
    front = robot.find("joint[@name='cam_chassis_front_joint']/origin")
    for filename in ('sculptor_collision.urdf', 'sculptor_spheres.urdf'):
        path = MODEL / 'urdf' / filename
        collision = ET.parse(path).getroot()
        collision.find("joint[@name='cam_chassis_front_joint']/origin").attrib.update(front.attrib)
        chest_origin = robot.find("joint[@name='cam_chest_link']/origin")
        collision.find("joint[@name='cam_chest_link']/origin").attrib.update(chest_origin.attrib)
        path.write_bytes(
            xml_bytes(
                collision,
                'DVT 1208 collision bodies; front and chest camera frames aligned to runtime.',
            )
        )
    for filename, model_id in COLLISION_IDS.items():
        path = MODEL / filename
        descriptor = json.loads(path.read_text())
        descriptor['model_id'] = model_id
        path.write_text(json.dumps(descriptor, indent=2) + '\n')
    provenance_path = MODEL / 'provenance.json'
    provenance = {
        'cad_version': 'T261208-D',
        'cad_urdf_sha256': hashlib.sha256((MODEL / 'verification/source.urdf').read_bytes()).hexdigest(),
        'baseline_commit': 'f2916fb7072226034e01c418e3ddb3338da9c747',
        'source_urdf_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'runtime_urdf_sha256': hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        'ik_urdf_sha256': hashlib.sha256(IK_OUTPUT.read_bytes()).hexdigest(),
        'ground_offset_m': GROUND_OFFSET_M,
        'derived_changes': [
            'T261208-D arm axes and mounting poses, arm position limits intersected with DVT 1124.',
            'Valve split from flange by component, combined inertia remains on flange.',
            'Upper suction camera local Z half-turn compensated in geometry and inertia.',
            'Ground base_link; fixed mast; planar odom joints in runtime only.',
            'Collision camera frames aligned to the same ground runtime model.',
        ],
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
    paths = sorted(
        path
        for path in MODEL.rglob('*')
        if path.is_file() and path.name != 'SHA256SUMS' and '__pycache__' not in path.parts
    )
    (MODEL / 'SHA256SUMS').write_text(
        ''.join(
            f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(MODEL)}\n'
            for path in paths
        )
    )


if __name__ == '__main__':
    derive()

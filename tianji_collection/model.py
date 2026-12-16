"""Assemble the independent Tianji arm and AG95 assets into a MuJoCo scene."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import config as C

ROBOT_COLLISION = 1
SCENE_COLLISION = 2


def fixed_left(robot: ET.Element) -> None:
    for name, angle in zip((f"Joint{i}_L" for i in range(1, 8)), C.CANDY_LEFT):
        joint = robot.find(f"./joint[@name='{name}']")
        origin = joint.find("origin")
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        mount = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        at_home = mount * Rotation.from_rotvec(axis * angle)
        origin.set("rpy", " ".join(map(str, at_home.as_euler("xyz"))))
        joint.set("type", "fixed")
    for side in ("pos", "neg"):
        robot.find(f"./joint[@name='left_gripper_finger_{side}_joint']").set("type", "fixed")


def add_motor(spec, name, joint, force):
    motor = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    motor.forcelimited = True
    motor.forcerange = [-force, force]
    return motor


@lru_cache(maxsize=1)
def robot_spec():
    robot = ET.parse(C.ASSETS / "tianji.urdf").getroot()
    gripper = ET.parse(C.ASSETS / "gripper/ag95.urdf").getroot()
    for tree, root in ((robot, C.ASSETS), (gripper, C.ASSETS / "gripper")):
        for mesh in tree.iter("mesh"):
            mesh.set("filename", str(root / mesh.get("filename")))
    robot.extend(gripper)
    mount = robot.find("./joint[@name='Joint1_R']/origin")
    mount_pos = np.fromstring(mount.get("xyz"), sep=" ")
    mount_quat = Rotation.from_euler("xyz", np.fromstring(mount.get("rpy"), sep=" ")).as_quat(scalar_first=True)
    fixed_left(robot)
    options = ET.SubElement(robot, "mujoco")
    ET.SubElement(options, "compiler", {
        "strippath": "false", "discardvisual": "false", "fusestatic": "false", "balanceinertia": "true",
    })
    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
    spec.option.timestep = C.DT
    spec.option.gravity = C.GRAVITY_WORLD
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 150
    spec.option.tolerance = 1e-11
    spec.option.ls_iterations = 40

    base = spec.body("base_link")
    base.add_site(name="right_arm_mount", pos=mount_pos, quat=mount_quat, size=[.004] * 3)
    for side, prefix in (("R", "right"), ("L", "left")):
        body = spec.body(f"camera_{side}")
        fingers = sum(spec.body(f"{prefix}_gripper_finger_{sign}").mass for sign in ("pos", "neg"))
        scale = (C.TOOL_MASS - fingers) / body.mass
        body.mass *= scale
        body.fullinertia *= scale
    spec.body("camera_R").add_site(name="right_tcp", pos=[0, -.2671, 0], size=[.003] * 3)
    spec.body("Joint7_R").add_site(name="right_flange", size=[.004] * 3)

    for geom in list(spec.geoms):
        if not (geom.contype or geom.conaffinity):
            continue
        parts = []
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = Path(spec.mesh(geom.meshname).file)
            parts = sorted((mesh.parent.parent / "collision").glob(f"{mesh.stem}_cvx*.obj"))
        friction = (1.45, .006, .0001) if "_gripper_finger_" in geom.parent.name else (.55, .005, .0001)
        if parts:
            for part in parts:
                spec.add_mesh(name=part.stem, file=str(part))
                geom.parent.add_geom(
                    name=part.stem, type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=part.stem, pos=geom.pos, quat=geom.quat, group=3, density=0.,
                    contype=ROBOT_COLLISION, conaffinity=ROBOT_COLLISION | SCENE_COLLISION, friction=friction,
                )
            spec.delete(geom)
        else:
            geom.name = f"{geom.parent.name}_collision"
            geom.group = 3
            geom.contype = ROBOT_COLLISION
            geom.conaffinity = ROBOT_COLLISION | SCENE_COLLISION
            geom.friction = friction
            if "_gripper_finger_" in geom.parent.name:
                geom.priority = 1
                geom.solref = [.004, 1.]
                geom.solimp = [.97, .995, .001, .5, 2.]

    # The shoulder bearing and cross-wrist housings overlap in the imported
    # collision meshes. All other pairs, including the two arms, stay enabled.
    for a, b in (("base_link", "Joint1_R"), ("Joint5_R", "Joint7_R")):
        spec.add_exclude(bodyname1=a, bodyname2=b)

    for name, inertia, lower, upper, limit in zip(
        C.RIGHT_JOINTS, C.ARMATURE, C.JOINT_LOWER, C.JOINT_UPPER, C.TAU_MAX
    ):
        joint = spec.joint(name)
        joint.armature = inertia
        joint.range = [lower, upper]
        add_motor(spec, f"{name}_motor", name, limit)

    for name in C.FINGERS:
        joint = spec.joint(name)
        joint.armature = .015
        joint.damping = [.4, 0, 0]
        # The CAD export has a 1 N placeholder prismatic effort limit.
        joint.actfrcrange = [-45., 45.]
        motor = add_motor(spec, f"{name}_motor", name, 45.)
        motor.set_to_position(kp=3800., kv=38.)
        motor.ctrllimited = True
        motor.ctrlrange = [0., .0475]

    spec.worldbody.add_light(pos=[.4, -.4, 2.6], dir=[0., 0., -1.])
    table = spec.worldbody.add_body(name="table", pos=[*C.TABLE_CENTER, C.TABLE_TOP - C.TABLE_SIZE[2] / 2])
    table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=np.asarray(C.TABLE_SIZE) / 2,
                   contype=SCENE_COLLISION, conaffinity=ROBOT_COLLISION | SCENE_COLLISION,
                   rgba=[.55, .49, .39, 1.], friction=C.TABLE_FRICTION)
    return spec


def add_box(spec, name, position, half_size, mass, angle_deg, friction, color):
    body = spec.worldbody.add_body(name=name, pos=position,
                                 quat=Rotation.from_euler("z", angle_deg, degrees=True).as_quat(scalar_first=True))
    if mass is not None:
        body.add_freejoint(name=f"{name}_free")
    geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=half_size, rgba=color,
                         contype=SCENE_COLLISION, conaffinity=ROBOT_COLLISION | SCENE_COLLISION,
                         friction=friction)
    if mass is not None:
        geom.mass = mass
    return body


@dataclass
class Index:
    qpos: np.ndarray
    dof: np.ndarray
    joint: np.ndarray
    motor: np.ndarray
    finger_qpos: np.ndarray
    finger_dof: np.ndarray
    grip: np.ndarray
    chassis: int
    base: int
    tcp: int
    flange: int
    robot_bodies: np.ndarray
    right_bodies: np.ndarray
    tool_bodies: np.ndarray
    finger_bodies: tuple[int, int]
    cube: int
    obstacle: int
    support_bodies: np.ndarray


def index(model):
    arm = [model.joint(n) for n in C.RIGHT_JOINTS]
    fingers = [model.joint(n) for n in C.FINGERS]
    chassis = model.body("base_link").id

    def subtree(name):
        root = model.body(name).id
        mask = np.zeros(model.nbody, dtype=bool)
        mask[root] = True
        for body in range(root + 1, model.nbody):
            mask[body] = mask[model.body_parentid[body]]
        return mask

    names = {model.body(i).name: i for i in range(model.nbody)}
    support = np.zeros(model.nbody, dtype=bool)
    for name in ("table", "pickup_stand", "push_shelf"):
        if name in names:
            support[names[name]] = True
    return Index(
        np.array([j.qposadr[0] for j in arm]), np.array([j.dofadr[0] for j in arm]),
        np.array([j.id for j in arm]), np.array([model.actuator(f"{n}_motor").id for n in C.RIGHT_JOINTS]),
        np.array([j.qposadr[0] for j in fingers]), np.array([j.dofadr[0] for j in fingers]),
        np.array([model.actuator(f"{n}_motor").id for n in C.FINGERS]),
        chassis, model.site("right_arm_mount").id, model.site("right_tcp").id, model.site("right_flange").id,
        subtree("base_link"), subtree("Joint1_R"), subtree("camera_R"),
        tuple(model.body(name.removesuffix("_joint")).id for name in C.FINGERS),
        names.get("cube", -1), names.get("obstacle", -1), support,
    )


def build(task=None, params=C.RobotParams(), *, planning=False):
    spec = robot_spec().copy()
    for i, name in enumerate(C.RIGHT_JOINTS):
        joint = spec.joint(name)
        joint.damping = [params.friction_scale * (.22 if i < 4 else .07), 0., 0.]
        joint.frictionloss = params.friction_scale * (.32 if i < 4 else .11)
    if task is not None:
        if task.stand_height:
            half_z = task.stand_height / 2
            center_z = C.TABLE_TOP + half_z
            add_box(spec, "pickup_stand", [*task.pick_xy, center_z], [.020, .020, half_z],
                    None, 0., C.TABLE_FRICTION, [.47, .48, .53, 1.])
            # The obstacle slides freely on a matching-height shelf. The gap
            # leaves the approach side of the pickup pedestal open.
            start_x, end_x = task.pick_x + .040, task.forward_x + .30
            add_box(spec, "push_shelf", [(start_x + end_x) / 2, task.pick_y, center_z],
                    [(end_x - start_x) / 2, .265, half_z],
                    None, 0., C.TABLE_FRICTION, [.62, .64, .68, 1.])
        if task.cube_present:
            cube_half = C.CUBE_HALF + (.0015 if planning else 0.)
            add_box(spec, "cube", [*task.pick_xy, task.support_z + C.CUBE_HALF],
                    [cube_half] * 3, None if planning else task.cube_mass,
                    task.cube_yaw_deg, (.48, .005, .0001), [.78, .26, .16, 1.])
        if task.obstacle_mass:
            half = np.asarray(C.OBSTACLE_SIZE) / 2
            center = np.array([task.face_x, task.face_y]) + task.obstacle_normal * half[0]
            obstacle = add_box(spec, "obstacle", [*center, task.support_z + half[2]], half,
                               None if planning else task.obstacle_mass, task.obstacle_yaw_deg,
                               C.TABLE_FRICTION, [.22, .45, .64, 1.])
            if planning:
                obstacle.mocap = True
    model = spec.compile()
    return model, index(model)

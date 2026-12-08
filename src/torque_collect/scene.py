"""Build the multi-robot scene with MjSpec (plan section 10.2, T3).

N copies of UR10e + 2F-85 (prefix r0/ ... r{N-1}/) on a 5 x k grid, each with its
own table and cube. The arm position servos of the MJCF are replaced by torque
motors; the gripper actuator is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from . import config as C
from .params import RobotParams, SceneParams

OBJ = mujoco.mjtObj

# geom roles
LINK, TOOL, CUBE, TABLE, FLOOR, OTHER = 0, 1, 2, 3, 4, 5


@dataclass
class RobotIndex:
    prefix: str
    offset: np.ndarray  # base position in world (bases are not rotated)
    jnt: np.ndarray
    qadr: np.ndarray
    dof: np.ndarray
    act: np.ndarray  # arm torque motors
    grip_act: int
    driver_qadr: np.ndarray
    hand_qadr: np.ndarray  # all gripper joints (qpos addresses)
    hand_dof: np.ndarray
    base: int
    tool: int
    ft_site: int
    tcp_site: int
    cube: int
    cube_qadr: int
    cube_dof: int
    table_geom: int
    bodies: set
    tool_bodies: set


@dataclass
class SceneIndex:
    robots: list[RobotIndex]
    geom_robot: np.ndarray  # robot index owning the geom (robot, its cube, its table); -1 = floor / other
    geom_role: np.ndarray  # LINK / TOOL / CUBE / TABLE / FLOOR / OTHER
    geom_side: np.ndarray  # +1 right finger, -1 left finger, 0 otherwise
    floor_geom: int


def _set_options(spec: mujoco.MjSpec) -> None:
    s = C.SIM
    spec.option.timestep = s["dt"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = s["impratio"]
    spec.option.iterations = s["iterations"]
    spec.option.tolerance = s["tolerance"]
    spec.option.ls_iterations = s["ls_iterations"]
    spec.option.gravity = list(s["gravity"])


def _robot_spec(rp: RobotParams | None) -> mujoco.MjSpec:
    """Arm + gripper with the arm position servos removed. rp=None: nominal (no damping/friction)."""
    child = mujoco.MjSpec.from_file(str(C.ROOT / C.ROBOT["xml"]))
    arm_act = set(C.ROBOT["arm_actuators"])
    for a in list(child.actuators):
        if a.name in arm_act:
            child.delete(a)
    for i, name in enumerate(C.ROBOT["joints"]):
        j = child.joint(name)
        # MuJoCo >= 4: damping is [linear, higher-order...]; keep it purely linear.
        j.damping = [0.0 if rp is None else rp.viscous_Nms[i], 0.0, 0.0]
        j.frictionloss = 0.0 if rp is None else rp.coulomb_Nm[i]
    return child


def _add_motors(spec: mujoco.MjSpec, prefix: str) -> None:
    for i, name in enumerate(C.ROBOT["joints"]):
        act = spec.add_actuator()
        act.name = f"{prefix}{name}_motor"
        act.target = f"{prefix}{name}"
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-C.ROBOT["tau_max"][i], C.ROBOT["tau_max"][i]]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE


def robot_offset(i: int) -> np.ndarray:
    cols, s = C.SCENE["grid_cols"], C.SCENE["spacing"]
    return np.array([(i % cols) * s, (i // cols) * s, 0.0])


def yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def build_scene(scene: SceneParams, robots: list[RobotParams]) -> tuple[mujoco.MjModel, SceneIndex]:
    spec = mujoco.MjSpec()
    _set_options(spec)
    spec.visual.global_.offwidth = 1280
    wb = spec.worldbody
    light = wb.add_light()
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.dir = [0.3, 0.5, -1.0]
    light.pos = [6.0, 1.5, 6.0]
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.1]
    floor.rgba = [0.3, 0.35, 0.4, 1.0]
    if not C.SCENE["floor_collision"]:
        floor.contype, floor.conaffinity = 0, 0

    S, top, half = C.SCENE, C.SCENE["table_top_z"], C.SCENE["cube_half"]
    for i, rp in enumerate(robots):
        pre, o = f"r{i}/", robot_offset(i)
        frame = wb.add_frame()
        frame.pos = o.tolist()
        frame.attach_body(_robot_spec(rp).body(C.ROBOT["base_body"]), pre, "")
        _add_motors(spec, pre)
        for b in C.ROBOT["no_floor_contact"]:
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = "world", pre + b

        # Static table body: a world-body geom would be hit by the world/shoulder exclude.
        table = wb.add_body()
        table.name = pre + "table"
        table.pos = [o[0] + S["table_center_xy"][0], o[1] + S["table_center_xy"][1], top / 2]
        tg = table.add_geom()
        tg.name = pre + "table"
        tg.type = mujoco.mjtGeom.mjGEOM_BOX
        tg.size = [S["table_half_xy"][0], S["table_half_xy"][1], top / 2]
        tg.rgba = [0.6, 0.5, 0.4, 1.0]

        cube = wb.add_body()
        cube.name = pre + "cube"
        placement = scene.placement(i)
        cube.pos = [o[0] + placement.cube_xy[0], o[1] + placement.cube_xy[1], top + half]
        cube.quat = yaw_quat(placement.cube_yaw)
        fj = cube.add_freejoint()
        fj.name = pre + "cube_free"
        cg = cube.add_geom()
        cg.name = pre + "cube"
        cg.type = mujoco.mjtGeom.mjGEOM_BOX
        cg.size = [half] * 3
        cg.mass = scene.mass(i)
        cg.friction = list(S["cube_friction"])
        cg.condim = S["cube_condim"]
        cg.rgba = [0.8, 0.2, 0.2, 1.0]

    m = spec.compile()
    return m, _index(m, len(robots))


def reset_scene(model: mujoco.MjModel, index: SceneIndex, scene: SceneParams) -> None:
    """Update cube properties between synchronized batches, retaining the compiled scene."""
    if len(index.robots) != scene.n_robots:
        raise ValueError("cannot change robot count in a compiled scene")
    half = C.SCENE["cube_half"]
    for i, r in enumerate(index.robots):
        placement = scene.placement(i)
        position = r.offset + [*placement.cube_xy, C.SCENE["table_top_z"] + half]
        quat = yaw_quat(placement.cube_yaw)
        model.body_pos[r.cube] = position
        model.body_quat[r.cube] = quat
        model.qpos0[r.cube_qadr:r.cube_qadr + 7] = [*position, *quat]
        model.body_mass[r.cube] = scene.mass(i)
        model.body_inertia[r.cube] = scene.mass(i) * (2 * half) ** 2 / 6.0
    # Recompute subtree masses and reference inertias before constructing fresh MjData.
    mujoco.mj_setConst(model, mujoco.MjData(model))


def _subtree(m: mujoco.MjModel, root: int) -> set[int]:
    out = {root}
    for b in range(root + 1, m.nbody):
        if int(m.body_parentid[b]) in out:
            out.add(b)
    return out


def _index(m: mujoco.MjModel, n: int) -> SceneIndex:
    geom_robot = np.full(m.ngeom, -1, int)
    geom_role = np.full(m.ngeom, OTHER, int)
    geom_side = np.zeros(m.ngeom, int)
    floor = mujoco.mj_name2id(m, OBJ.mjOBJ_GEOM, "floor")
    geom_role[floor] = FLOOR
    robots = []
    R = C.ROBOT
    for i in range(n):
        pre = f"r{i}/"

        def jid(name: str) -> int:
            return mujoco.mj_name2id(m, OBJ.mjOBJ_JOINT, pre + name)

        def bid(name: str) -> int:
            return mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, pre + name)

        jnt = np.array([jid(j) for j in R["joints"]])
        base, tool, cube = bid(R["base_body"]), bid(R["tool_body"]), bid("cube")
        bodies, tool_bodies = _subtree(m, base), _subtree(m, tool)
        hand_j = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in tool_bodies]
        cube_j = mujoco.mj_name2id(m, OBJ.mjOBJ_JOINT, pre + "cube_free")
        table = mujoco.mj_name2id(m, OBJ.mjOBJ_GEOM, pre + "table")
        ri = RobotIndex(
            prefix=pre, offset=robot_offset(i), jnt=jnt, qadr=m.jnt_qposadr[jnt].copy(), dof=m.jnt_dofadr[jnt].copy(),
            act=np.array([mujoco.mj_name2id(m, OBJ.mjOBJ_ACTUATOR, f"{pre}{j}_motor") for j in R["joints"]]),
            grip_act=mujoco.mj_name2id(m, OBJ.mjOBJ_ACTUATOR, pre + R["gripper_actuator"]),
            driver_qadr=np.array([m.jnt_qposadr[jid(j)] for j in R["gripper_drivers"]]),
            hand_qadr=m.jnt_qposadr[hand_j].copy(), hand_dof=m.jnt_dofadr[hand_j].copy(),
            base=base, tool=tool,
            ft_site=mujoco.mj_name2id(m, OBJ.mjOBJ_SITE, pre + R["ft_site"]),
            tcp_site=mujoco.mj_name2id(m, OBJ.mjOBJ_SITE, pre + R["tcp_site"]),
            cube=cube, cube_qadr=int(m.jnt_qposadr[cube_j]), cube_dof=int(m.jnt_dofadr[cube_j]),
            table_geom=table, bodies=bodies, tool_bodies=tool_bodies,
        )
        robots.append(ri)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in bodies:
                geom_robot[g] = i
                geom_role[g] = TOOL if b in tool_bodies else LINK
                name = mujoco.mj_id2name(m, OBJ.mjOBJ_BODY, b)[len(pre):]
                if b in tool_bodies:
                    if name.startswith(R["finger_prefix"]["right"]):
                        geom_side[g] = 1
                    elif name.startswith(R["finger_prefix"]["left"]):
                        geom_side[g] = -1
            elif b == cube:
                geom_robot[g], geom_role[g] = i, CUBE
        geom_robot[table], geom_role[table] = i, TABLE
    return SceneIndex(robots=robots, geom_robot=geom_robot, geom_role=geom_role, geom_side=geom_side,
                      floor_geom=floor)


@dataclass
class NominalModel:
    """Single arm + gripper (no cube, no table): rigid-body nominal model, gravity ff and IK."""
    m: mujoco.MjModel
    qadr: np.ndarray
    dof: np.ndarray
    hand_qadr: np.ndarray  # same joint order as RobotIndex.hand_qadr
    hand_dof: np.ndarray
    tcp_site: int
    ft_site: int
    tool: int


def build_nominal() -> NominalModel:
    spec = _robot_spec(None)
    _set_options(spec)
    _add_motors(spec, "")
    m = spec.compile()
    jnt = [mujoco.mj_name2id(m, OBJ.mjOBJ_JOINT, j) for j in C.ROBOT["joints"]]
    tool = mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, C.ROBOT["tool_body"])
    tb = _subtree(m, tool)
    hand_j = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in tb]
    return NominalModel(
        m=m, qadr=m.jnt_qposadr[jnt].copy(), dof=m.jnt_dofadr[jnt].copy(),
        hand_qadr=m.jnt_qposadr[hand_j].copy(), hand_dof=m.jnt_dofadr[hand_j].copy(),
        tcp_site=mujoco.mj_name2id(m, OBJ.mjOBJ_SITE, C.ROBOT["tcp_site"]),
        ft_site=mujoco.mj_name2id(m, OBJ.mjOBJ_SITE, C.ROBOT["ft_site"]), tool=tool,
    )

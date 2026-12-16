"""Convert the EVT URDF, retain its cup mesh, and add a compliant contact proxy."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import hashlib
import mujoco
import numpy as np
from . import config as C


@lru_cache(maxsize=1)
def robot_xml():
    path = C.ROOT / "robot/sculptor_EVT/urdf/SE01-A0-000 Sculptor EVT_URDF_1010(simplified).SLDASM.urdf"
    root = ET.parse(path).getroot()
    for joint in root.findall("joint"):
        if joint.get("name") in ("mast_link", "perception_cam_8_link"):
            joint.set("type", "fixed")
    # Visual meshes remain untouched. A single convex hull of a CAD assembly
    # fills empty space between its parts; collision geoms are added separately
    # below from offline decompositions of collision_meshes, never these visuals.
    for link in root.findall("link"):
        for element in list(link.findall("collision")):
            link.remove(element)
    cup = root.find("link[@name='suction_cup_Link']")
    meshdir = C.ROOT / "robot/sculptor_EVT/meshes"
    for mesh in root.iter("mesh"):
        mesh.set("filename", str(meshdir / Path(mesh.get("filename")).name))
    # One original cup, reused at every array position without scaling its shape.
    cup.find("visual/geometry/mesh").set("filename", str(C.ROOT/"suction_collection/assets/suction_cup_single.STL"))
    mu = ET.SubElement(root, "mujoco")
    # Two virtual chassis links have no inertias in the URDF.
    ET.SubElement(mu, "compiler", discardvisual="false", fusestatic="false",
                  meshdir=str(meshdir), boundmass="0.0001", boundinertia="0.000001")
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=1)
def collision_parts():
    folder = C.ROOT/'suction_collection/assets/collision'
    # Derive the registry from the original URDF so a missing link can never
    # silently lose collision coverage.
    path = C.ROOT/'robot/sculptor_EVT/urdf/SE01-A0-000 Sculptor EVT_URDF_1010(simplified).SLDASM.urdf'
    out = {}
    for link in ET.parse(path).getroot().findall('link'):
        name = link.get('name')
        if link.find('collision') is None or name == 'suction_cup_Link':
            continue
        asset = folder/(name+'.npz')
        if not asset.is_file():
            raise ValueError(f'missing collision asset {asset}; run scripts/build_evt_collision_assets.py')
        manifest = json.loads(asset.with_suffix('.json').read_text())
        source = C.ROOT/manifest['source']
        if (hashlib.sha256(asset.read_bytes()).hexdigest() != manifest['asset_sha256'] or
                hashlib.sha256(source.read_bytes()).hexdigest() != manifest['source_sha256']):
            raise ValueError(f'collision asset/source changed: {asset}; regenerate collision assets')
        with np.load(asset, allow_pickle=False) as data:
            parts = tuple(data[k].copy() for k in sorted(data.files))
        if not parts or len(parts) != manifest['parts']:
            raise ValueError(f'incomplete collision asset {asset}')
        out[name] = parts
    return out


def add_collision_geometry(spec):
    for name, parts in collision_parts().items():
        body = spec.body(name)
        for i, vertices in enumerate(parts):
            mesh = spec.add_mesh(name=f'{name}_convex_{i:03d}', uservert=vertices.ravel().tolist(),
                                 maxhullvert=-1)
            body.add_geom(name=f'{name}_collision_{i:03d}', type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=mesh.name, mass=0, contype=1, conaffinity=1,
                          group=3, rgba=[.2, .6, 1., .3])


def add_motor(spec, name, joint, limit):
    a = spec.add_actuator()
    a.name, a.target = name, joint
    a.trntype = mujoco.mjtTrn.mjTRN_JOINT
    a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    a.forcerange = [-limit, limit]
    return a


def robot_spec(params=None, episode=None):
    s = mujoco.MjSpec.from_string(robot_xml())
    add_collision_geometry(s)
    armature = getattr(params, "armature", (.04,) * len(C.ARM_JOINTS))
    velocity_gains = getattr(params, "kv", None)
    for i, name in enumerate(C.ARM_JOINTS):
        j = s.joint(name)
        j.armature = armature[i]
        j.damping = [0 if params is None else params.viscous[i], 0, 0]
        j.frictionloss = 0 if params is None else params.coulomb[i]
        actuator = add_motor(s, name + "_motor", name, C.TAU_MAX[i])
        if velocity_gains is not None:
            actuator.set_to_velocity(velocity_gains[i])
    for i, name in enumerate(C.BASE_JOINTS):
        # URDF effort=100 also becomes a joint-level aggregate actuator cap.
        # Match it to the declared planar servo limit, or it silently clips
        # the larger motor force and the chassis drifts under suction loads.
        s.joint(name).actfrcrange = [-C.BASE_FORCE_MAX[i], C.BASE_FORCE_MAX[i]]
        add_motor(s, name + "_motor", name, C.BASE_FORCE_MAX[i])
    flange = s.body("flange_Link")
    site = flange.add_site(name="ft_site", size=[.008, .008, .008])
    site.rgba = [.1, .8, .1, 1]
    pad = flange.add_body(name="suction_pad", pos=[0, 0, C.PAD_OFFSET])
    pad.mass = .1
    pad.inertia = [.0002, .0002, .0002]
    pad.explicitinertial = True
    j = pad.add_joint(name="pad_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                      axis=[0, 0, 1], range=list(C.PAD_TRAVEL))
    damping = C.FRONT_PAD_DAMPING if episode is not None and episode.layout and episode.layout["grasp"]=="front" else C.PAD_DAMPING
    j.stiffness, j.damping = [C.PAD_STIFFNESS, 0, 0], [damping, 0, 0]
    cup = s.body("suction_cup_Link")
    # Use the native array when it already contains all cups. A single-cup
    # mesh is replicated at the proxy positions. Both follow the pad slide.
    visual_positions = ((0., 0.),) if C.CUP_VISUAL_IS_ARRAY else C.PAD_POINTS
    for i, visual in enumerate(list(cup.geoms)):
        offset, quat = np.empty(3), np.empty(4)
        mujoco.mju_rotVecQuat(offset, visual.pos, cup.quat)
        mujoco.mju_mulQuat(quat, cup.quat, visual.quat)
        for k, (x, y) in enumerate(visual_positions):
            pad.add_geom(name=f"suction_cup_visual_{k}" if i == 0 else f"suction_cup_visual_{k}_{i}",
                         type=visual.type, meshname=visual.meshname,
                         pos=cup.pos+offset+[x, y, -C.PAD_OFFSET],
                         quat=quat, rgba=visual.rgba, contype=0, conaffinity=0, mass=0, group=1)
        s.delete(visual)
    for i, (x, y) in enumerate(C.PAD_POINTS):
        g = pad.add_geom(name=f"pad_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                         pos=[x, y, 0], size=[C.PAD_RADIUS, 0, 0])
        g.group, g.rgba = 3, [0, 0, 0, 0]
        g.condim, g.friction = 6, [1., .008, .003]
        g.gap = C.PAD_GAP
        g.solref = [.008, 1]
        if episode is not None and episode.layout is not None:
            from .pose_scene import box_rotation, face_frame
            Rb = box_rotation(episode.layout)
            _, _, _, face_normal = face_frame(np.r_[episode.box_xy, episode.layout["height"]],
                Rb, np.asarray(episode.size), episode.layout["grasp"], episode.grasp_offset)
            axis = int(np.argmax(np.abs(face_normal)))
            dims = (episode.size[1], episode.size[0]) if axis==2 else (episode.size[2], episode.size[1-axis])
            # Body-adhesion acts at every contact on this body. Exclude edge
            # proxies that cannot seal on the selected face; otherwise corner
            # normals introduce spurious lateral attraction during front grasps.
            margin = C.PAD_RADIUS+.002
            if (abs(x+episode.grasp_offset[0]) > dims[0]/2-margin or
                    abs(y+episode.grasp_offset[1]) > dims[1]/2-margin):
                g.contype, g.conaffinity = 0, 0
    pad.add_site(name="tcp", pos=[0, 0, C.PAD_RADIUS], size=[.002]*3, rgba=[0, 0, 0, 0])
    a = s.add_actuator()
    a.name, a.target = "suction", "suction_pad"
    a.set_to_adhesion(1.)
    a.trntype = mujoco.mjtTrn.mjTRN_BODY
    a.ctrlrange = [0., 1000.]
    return s


@dataclass
class RobotIndex:
    prefix: str
    offset: np.ndarray
    arm_joints: np.ndarray
    qa: np.ndarray
    va: np.ndarray
    arm_act: np.ndarray
    qb: np.ndarray
    vb: np.ndarray
    base_act: np.ndarray
    pad_q: int
    pad_v: int
    suction: int
    base: int
    flange: int
    pad: int
    tcp: int
    ft: int
    bodies: set
    tool_bodies: set
    box: int = -1
    box_q: int = -1
    box_v: int = -1


def subtree(m, root):
    bodies = {root}
    for b in range(root + 1, m.nbody):
        if m.body_parentid[b] in bodies:
            bodies.add(b)
    return bodies


def index_robot(m, prefix="", offset=None, with_box=False):
    aj = np.array([m.joint(prefix+n).id for n in C.ARM_JOINTS])
    bj = np.array([m.joint(prefix+n).id for n in C.BASE_JOINTS])
    pj = m.joint(prefix+"pad_slide").id
    base, flange, pad = [m.body(prefix+n).id for n in ("base_link", "flange_Link", "suction_pad")]
    ix = RobotIndex(prefix, np.zeros(3) if offset is None else np.asarray(offset), aj,
                    m.jnt_qposadr[aj].copy(), m.jnt_dofadr[aj].copy(),
                    np.array([m.actuator(prefix+n+"_motor").id for n in C.ARM_JOINTS]),
                    m.jnt_qposadr[bj].copy(), m.jnt_dofadr[bj].copy(),
                    np.array([m.actuator(prefix+n+"_motor").id for n in C.BASE_JOINTS]),
                    int(m.jnt_qposadr[pj]), int(m.jnt_dofadr[pj]), m.actuator(prefix+"suction").id,
                    base, flange, pad, m.site(prefix+"tcp").id, m.site(prefix+"ft_site").id,
                    subtree(m, m.body(prefix+"odom").id), subtree(m, flange))
    if with_box:
        ix.box = m.body(prefix+"box").id
        j = m.joint(prefix+"box_free").id
        ix.box_q, ix.box_v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    return ix


def options(s):
    s.option.timestep = C.DT
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.iterations, s.option.tolerance = 200, 1e-12
    s.option.impratio = 10


@lru_cache(maxsize=1)
def nominal_model():
    s = robot_spec()
    options(s)
    m = s.compile()
    return m, index_robot(m)


def build_scene(episodes, robots):
    if not episodes or len(episodes) != len(robots):
        raise ValueError("one episode per robot is required")
    s = mujoco.MjSpec()
    options(s)
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 720
    s.visual.headlight.ambient = [.4, .4, .4]
    s.visual.headlight.diffuse = [.7, .7, .7]
    w = s.worldbody
    w.add_light(pos=[2, -2, 5], dir=[-.2, .2, -1])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
               size=[0, 0, .1], rgba=[.25, .28, .3, 1])
    offsets = []
    for i, (ep, robot) in enumerate(zip(episodes, robots)):
        ep.validate()
        pre = f"r{i}/"
        offset = np.array([(i % 4)*5., (i//4)*5., 0.])
        offsets.append(offset)
        frame = w.add_frame(pos=offset)
        frame.attach_body(robot_spec(robot, ep).body("odom"), pre, "")
        if ep.layout is not None:
            from .pose_scene import add_environment
            add_environment(w, pre, offset, ep)
            names = [l.get("name") for l in ET.fromstring(robot_xml()).findall("link")]
            for name in [n for n in names if n == "base_link" or n.startswith("wheel_")]:
                ex = s.add_exclude()
                ex.bodyname1, ex.bodyname2 = "world", pre+name
            continue
        for label, xy in (("source", ep.box_xy), ("target", ep.target_xy)):
            body = w.add_body(name=pre+label, pos=offset+[xy[0], xy[1], C.SUPPORT_Z/2])
            body.add_geom(name=pre+label, type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=[ep.size[0]/2+.025, ep.size[1]/2+.025, C.SUPPORT_Z/2],
                           rgba=[.45, .5, .4, 1])
            if label == "target":
                body.add_site(name=pre+"target_spot", pos=[0, 0, C.SUPPORT_Z/2+.002],
                              type=mujoco.mjtGeom.mjGEOM_BOX, size=[.10, .10, .001], rgba=[.1, .8, .2, .5])
        box = w.add_body(name=pre+"box", pos=offset+[*ep.box_xy, C.SUPPORT_Z+ep.size[2]/2],
                         quat=[np.cos(ep.box_yaw/2), 0, 0, np.sin(ep.box_yaw/2)])
        box.add_freejoint(name=pre+"box_free")
        box.add_geom(name=pre+"box", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=np.asarray(ep.size)/2, mass=ep.mass, condim=6,
                     friction=ep.friction, priority=1, rgba=[.75, .38, .12, 1], solref=[.008, 1])
        # Wheels/chassis are planar guided, not simulated tyre contacts.
        names = [l.get("name") for l in ET.fromstring(robot_xml()).findall("link")]
        for name in [n for n in names if n == "base_link" or n.startswith("wheel_")]:
            ex = s.add_exclude()
            ex.bodyname1, ex.bodyname2 = "world", pre+name
    m = s.compile()
    indices = [index_robot(m, f"r{i}/", o, True) for i, o in enumerate(offsets)]
    return m, indices

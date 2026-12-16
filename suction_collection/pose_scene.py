"""Tilted free boxes with local supports and randomized destination poses."""
import mujoco
import numpy as np
from . import config as C
from .kinematics import down, rotation, rotmat
from .params import child_seed, sample_episode


def box_rotation(layout):
    r, p, y = np.deg2rad(layout["rpy_deg"])
    return rotation(y) @ rotmat(np.array([0., p, 0.])) @ rotmat(np.array([r, 0., 0.]))


def quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def face_frame(p, R, size, mode, offset):
    if mode == "top":
        axis, sign = 2, 1
        normal = R[:, 2]
        # Long axis of the head follows the long box dimension.
        U, V = R[:, 1], R[:, 0]
        tool = np.column_stack((U, V, -normal))
    else:
        towards = -np.r_[p[:2], 0.]
        _, axis, sign = max((float(sign*R[:, a]@towards), a, sign) for a in (0, 1) for sign in (-1, 1))
        normal = sign*R[:, axis]
        U, V = R[:, 2], np.cross(-normal, R[:, 2])
        tool = np.column_stack((U, V, -normal))
    face = p+normal*size[axis]/2
    local_normal = np.zeros(3)
    local_normal[axis] = sign
    return face+U*offset[0]+V*offset[1], tool, normal, local_normal


def flange_down_rotation(layout):
    # Head's long axis follows target yaw; its outward/tool +Z points down.
    return down(layout["target_yaw"]-np.pi/2)


def nominal_placement_rotation(ep):
    if ep.layout.get("place_orientation", "box_upright") == "box_upright":
        return rotation(ep.layout["target_yaw"])
    Rb = box_rotation(ep.layout)
    _, Rt, _, _ = face_frame(np.r_[ep.box_xy, ep.layout["height"]], Rb,
                             np.asarray(ep.size), ep.layout["grasp"], ep.grasp_offset)
    return flange_down_rotation(ep.layout)@Rt.T@Rb


def support_geometry(size):
    size = np.asarray(size)
    half = np.array([max(.035, size[0]/2-.04), max(.035, size[1]/2-.025), C.SUPPORT_THICKNESS/2])
    return half, np.array([0., 0., -(size[2]/2+C.SUPPORT_THICKNESS/2)])


def assembly_bottom_offset(size, R):
    """Lowest box/plate point relative to box centre; excludes the support column."""
    half, offset = support_geometry(size)
    return float(min(-np.abs(R[2])@(np.asarray(size)/2), R[2]@offset-np.abs(R[2])@half))


def sample_pose_episode(seed, outcome="mixed", motion="mixed", grasp="auto", place_orientation="flange_down",
                        height_bin=None, height_bins=10, *, min_mass_kg=C.MASS_MIN):
    rng = np.random.default_rng(child_seed(seed, 3))
    if grasp == "auto":
        grasp = str(rng.choice(["top", "front"]))
    ep = sample_episode(seed, outcome, motion, grasp=grasp, min_mass_kg=min_mass_kg)
    lo, hi = C.SOURCE_BOTTOM_RANGE[grasp]
    if height_bin is not None:
        if not 0 <= height_bin < height_bins:
            raise ValueError("invalid source-height stratum")
        width = (hi-lo)/height_bins
        lo, hi = lo+height_bin*width, lo+(height_bin+1)*width
    bottom = float(rng.uniform(lo, hi))
    ep.box_xy = [float(rng.uniform(.9, 1.15)), float(rng.uniform(-.25, .25))]
    rpy = [float(rng.uniform(-10, 10)), float(rng.uniform(-12, 12)), float(rng.uniform(-45, 45))]
    ep.box_yaw = float(np.deg2rad(rpy[2]))
    # Face-local offsets: short/long axes of the suction head.
    dims = [ep.size[1], ep.size[0]] if grasp == "top" else [ep.size[2], ep.size[1]]
    ep.grasp_offset = (rng.uniform(-.15, .15, 2)*dims).tolist()
    side = float(rng.choice([-1, 1]))
    radius, theta = rng.uniform(.9, 1.15), side*rng.uniform(np.deg2rad(65), np.deg2rad(95))
    ep.target_xy = [float(radius*np.cos(theta)), float(radius*np.sin(theta))]
    ep.layout = {"source_bottom": bottom, "source_height_definition": "minimum of box and support plate; excludes column",
                 "height_bin": height_bin, "height_bins": height_bins, "rpy_deg": rpy, "grasp": grasp,
                 "target_height": float(rng.uniform(*C.TARGET_HEIGHT_RANGE)), "target_yaw": float(rng.uniform(-np.pi, np.pi)),
                 "release_gap": float(rng.uniform(0, .1)), "place_orientation": place_orientation}
    ep.layout["height"] = bottom-assembly_bottom_offset(ep.size, box_rotation(ep.layout))
    # This layout uses a coordinated extraction/transport policy. Preserve the
    # actual motion type in metadata rather than the flat-scene sampler choice.
    ep.motion = "combined" if grasp == "front" else "arm"
    ep.validate(sampling=True)
    return ep


def demo_episode(mode, place_orientation="box_upright"):
    ep = sample_episode(42 if mode == "top" else 43, "normal", "arm", grasp=mode)
    ep.size, ep.mass, ep.suction_force, ep.grasp_offset = [.42, .30, .20 if mode=="top" else .23], 6., C.SUCTION_FORCE_DEFAULT, [0., 0.]
    ep.press_depth, ep.friction, ep.speed_scale = .007, [.9, .008, .003], 1.
    ep.box_xy = [1.02, -.08] if mode == "top" else [1.03, .12]
    ep.target_xy = [.30, -.94] if mode == "top" else [.30, .94]
    ep.layout = {"height": .95 if mode=="top" else 1.65,
                 "rpy_deg": [6., -10., 18.] if mode=="top" else [-7., 12., -20.],
                 "grasp": mode, "target_height": .55 if mode=="top" else .70,
                 "target_yaw": float(np.deg2rad(35 if mode=="top" else -30)), "release_gap": .05,
                 "place_orientation": place_orientation}
    ep.box_yaw = float(np.deg2rad(ep.layout["rpy_deg"][2]))
    ep.motion = "combined" if mode == "front" else "arm"
    ep.validate(sampling=True)
    return ep


def add_environment(w, prefix, offset, ep):
    layout = ep.layout
    p = offset+[*ep.box_xy, layout["height"]]
    size = np.asarray(ep.size)
    R = box_rotation(layout)
    thickness = C.SUPPORT_THICKNESS
    plate_half, plate_offset = support_geometry(size)
    centre = p+R@plate_offset
    source = w.add_body(name=prefix+"source", pos=centre, quat=quat(R))
    source.add_geom(name=prefix+"source", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=plate_half,
                    friction=[1., .008, .003], rgba=[.47, .53, .59, 1])
    if layout["grasp"] == "front":
        # Neighbouring cargo supplies rear support during horizontal preload.
        # This low stop is cleared by the first 14cm upward extraction move.
        _, _, _, local_normal = face_frame(p-offset, R, size, "front", [0., 0.])
        axis = int(np.argmax(np.abs(local_normal)))
        centre_local = -local_normal*(size[axis]/2+.012)
        centre_local[2] = .035+thickness/2
        stop_half = [size[0]*.4, size[1]*.4, .035]
        stop_half[axis] = .012
        source.add_geom(name=prefix+"rear_stop", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=centre_local, size=stop_half, rgba=[.47, .53, .59, .7])
    # A narrow column reaches the underside at its highest corner, without
    # poking through a tilted plate or extending below ground for low boxes.
    column_xy = np.minimum([.04, .03], plate_half[:2]*.5)
    top = centre[2]-thickness/(2*R[2, 2])+np.abs(R[:2, 2])@column_xy/R[2, 2]
    if top > 1e-6:
        column = w.add_body(name=prefix+"source_column", pos=[centre[0], centre[1], top/2])
        column.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[*column_xy, top/2], rgba=[.5, .56, .62, .3])
    target = w.add_body(name=prefix+"target", pos=offset+[*ep.target_xy, layout["target_height"]-.02],
                        quat=quat(rotation(layout["target_yaw"])))
    # Inset support gives an overhanging front suction head space to detach.
    if layout.get("place_orientation", "box_upright") == "flange_down":
        # A front-grasped box lands on another face after a downward rotation.
        Rtarget = rotation(layout["target_yaw"]).T@nominal_placement_rotation(ep)
        extent = np.abs(Rtarget)@(size/2)
        half = [max(.035, extent[0]-.025), max(.035, extent[1]-.025), .02]
    else:
        half = [max(.035, size[0]/2-.04), max(.035, size[1]/2-.025), .02]
    target.add_geom(name=prefix+"target", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=half, rgba=[.25, .48, .34, 1])
    target.add_site(name=prefix+"target_spot", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0, 0, .021], size=[half[0]*.96, half[1]*.96, .001], rgba=[.15, .95, .35, .5])
    column = w.add_body(pos=offset+[*ep.target_xy, (layout["target_height"]-.04)/2])
    column.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.06, .06, (layout["target_height"]-.04)/2], rgba=[.3, .39, .36, 1])
    box = w.add_body(name=prefix+"box", pos=p, quat=quat(R))
    box.add_freejoint(name=prefix+"box_free")
    box.add_geom(name=prefix+"box", type=mujoco.mjtGeom.mjGEOM_BOX, size=size/2, mass=ep.mass,
                 friction=ep.friction, condim=6, priority=1, solref=[.008, 1],
                 rgba=[.23, .48, .72, 1] if layout["grasp"]=="front" else [.82, .43, .13, 1])

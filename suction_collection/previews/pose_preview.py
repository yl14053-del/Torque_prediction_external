"""Render proposed tilted-box top/front grasps and elevated release poses.

MUJOCO_GL=egl python -m suction_collection.previews.pose_preview
This previews stable layouts and collision-checked IK poses, not a grasp rollout.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .. import config as C
from ..model import options, robot_spec, robot_xml, index_robot, nominal_model
from ..kinematics import IK, CollisionChecker
from ..storage import write_json


def rotation_xyz(roll, pitch, yaw):
    r, p, y = np.deg2rad([roll, pitch, yaw])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


CASES = [
    {"name": "low_top", "position": [1.02, -.08, .95], "size": [.42, .30, .20],
     "rpy_deg": [6., -10., 18.], "grasp": "top", "mass": 6.,
     "target_xy": [.30, -.94], "target_z": .55, "target_yaw": 35.},
    {"name": "high_front", "position": [1.03, .12, 1.65], "size": [.42, .30, .23],
     "rpy_deg": [-7., 12., -20.], "grasp": "front", "mass": 6.,
     "target_xy": [.30, .94], "target_z": .70, "target_yaw": -30.},
    {"name": "release", "position": [.48, -.90, .75], "size": [.42, .30, .20],
     "rpy_deg": [0., 0., 25.], "grasp": "top", "mass": 6.,
     "target_xy": [.48, -.90], "target_z": .60, "target_yaw": 25., "release_gap": .05},
]


def environment(case):
    s = mujoco.MjSpec()
    options(s)
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 900
    s.visual.headlight.ambient, s.visual.headlight.diffuse = [.55]*3, [.7]*3
    w = s.worldbody
    w.add_light(pos=[1, -2, 5], dir=[-.1, .2, -1], diffuse=[.8]*3)
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1], rgba=[.30, .33, .37, 1])
    p, size = np.asarray(case["position"]), np.asarray(case["size"])
    R = rotation_xyz(*case["rpy_deg"])
    if "release_gap" not in case:
        # Undersized tilted support leaves the exposed front face accessible.
        thickness = .035
        centre = p-R[:, 2]*(size[2]/2+thickness/2)
        body = w.add_body(name="r0/source_support", pos=centre, quat=quat(R))
        half = [size[0]/2-.04, size[1]/2-.025, thickness/2]
        body.add_geom(name="r0/support", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=half, friction=[1., .008, .003], rgba=[.47, .53, .59, 1])
        # A subdued column denotes the missing stack; only this local proxy is built.
        top = centre[2]-.015
        post = w.add_body(name="r0/support_column", pos=[centre[0], centre[1], top/2])
        post.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.09, .07, top/2], rgba=[.5, .56, .62, .30])
    tyaw = rotation_xyz(0, 0, case["target_yaw"])
    target = w.add_body(name="r0/target", pos=[*case["target_xy"], case["target_z"]-.02], quat=quat(tyaw))
    target.add_geom(name="r0/target", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[size[0]/2+.065, size[1]/2+.065, .02], rgba=[.25, .48, .34, 1])
    target.add_site(name="r0/target_spot", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0, 0, .021], size=[size[0]/2, size[1]/2, .001], rgba=[.15, .95, .35, .5])
    for x in [-.16, .16]:
        post = w.add_body(pos=[case["target_xy"][0]+x, case["target_xy"][1], (case["target_z"]-.04)/2])
        post.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.025, .07, (case["target_z"]-.04)/2], rgba=[.3, .39, .36, 1])
    box = w.add_body(name="r0/box", pos=p, quat=quat(R))
    box.add_freejoint(name="r0/box_free")
    box.add_geom(name="r0/box", type=mujoco.mjtGeom.mjGEOM_BOX, size=size/2, mass=case["mass"],
                 friction=[.9, .008, .003], condim=6, priority=1, solref=[.008, 1],
                 rgba=[.23, .48, .72, 1] if case["grasp"]=="front" else [.82, .43, .13, 1])
    return s


def settle(spec, case):
    if "release_gap" in case:
        return {"held_release_pose": True, "release_gap_m": case["release_gap"]}
    m = spec.compile()
    d = mujoco.MjData(m)
    bid = m.body("r0/box").id
    for _ in range(1000):
        mujoco.mj_step(m, d)
    p0, q0 = d.xpos[bid].copy(), d.xquat[bid].copy()
    for _ in range(500):
        mujoco.mj_step(m, d)
    dp = float(np.linalg.norm(d.xpos[bid]-p0))
    angle = 2*np.arccos(np.clip(abs(np.dot(q0, d.xquat[bid])), 0, 1))
    if dp > .002 or angle > np.deg2rad(1) or np.linalg.norm(d.qvel) > .02:
        raise ValueError(f"unstable support: {case['name']}, drift={dp}, rotation={np.rad2deg(angle)}")
    body = spec.body("r0/box")
    body.pos, body.quat = d.xpos[bid].copy(), d.xquat[bid].copy()
    return {"stable": True, "drift_over_last_0_5s_m": dp, "rotation_over_last_0_5s_deg": float(np.rad2deg(angle))}


def frame_for_box(p, R, size, mode, clearance):
    if mode == "top":
        normal = R[:, 2]
        face = p+normal*size[2]/2
        tool = np.column_stack((R[:, 1], R[:, 0], -normal))
    else:
        # Choose the side face pointing most towards the robot origin.
        towards = -p.copy()
        towards[2] = 0
        choices = [(float(np.dot(sign*R[:, a], towards)), a, sign) for a in (0, 1) for sign in (-1, 1)]
        _, axis, sign = max(choices)
        normal = sign*R[:, axis]
        face = p+normal*size[axis]/2
        short = R[:, 2]
        long = np.cross(-normal, short)
        tool = np.column_stack((short, long, -normal))
    return face+normal*clearance, tool, face, normal


def build(case):
    s = environment(case)
    stable = settle(s, case)
    s.worldbody.add_frame().attach_body(robot_spec().body("odom"), "r0/", "")
    names = [l.get("name") for l in ET.fromstring(robot_xml()).findall("link")]
    for name in names:
        if name == "base_link" or name.startswith("wheel_"):
            ex = s.add_exclude()
            ex.bodyname1, ex.bodyname2 = "world", "r0/"+name
    m = s.compile()
    ix = index_robot(m, "r0/", with_box=True)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p, R = d.xpos[ix.box].copy(), d.xmat[ix.box].reshape(3, 3).copy()
    clearance = .001 if "release_gap" in case else .015
    tcp, tool, face, normal = frame_for_box(p, R, np.asarray(case["size"]), case["grasp"], clearance)
    nm, ni = nominal_model()
    ik = IK(nm, ni)
    checker = CollisionChecker(m, [ix])
    bearing = np.arctan2(tcp[1], tcp[0])
    seeds = [np.asarray(C.START_SEED)]
    seeds += [np.array([bearing, q2, q3, q4, q5, q6])
              for q2, q3 in ((.3, 1.8), (-.3, 1.2), (.7, .5), (1.2, 1.), (-.6, 2.))
              for q4, q5, q6 in ((0., -.8, 0.), (0., .8, 1.57), (1., -.8, -1.57))]
    errors = []
    for seed in seeds:
        try:
            q = ik.solve(tcp, tool, seed)
            collisions = checker.check(ix, q)
            if collisions:
                errors.append(str(collisions[:2]))
                continue
            d.qpos[ix.qa] = q
            mujoco.mj_forward(m, d)
            break
        except ValueError as exc:
            errors.append(str(exc))
    else:
        raise ValueError(f"No collision-free IK pose for {case['name']}: {errors[:3]}")
    meta = {**case, **stable, "actual_box_position": p.tolist(), "actual_box_quaternion": quat(R).tolist(),
            "tcp_position": tcp.tolist(), "face_centre": face.tolist(), "face_normal": normal.tolist(),
            "arm_q": q.tolist(), "collision_free_ik": True,
            "preview_only": "stable layout and IK snapshot; complete motion/adhesion rollout not implemented here"}
    return m, d, ix, meta


def add_gap_arrow(scene, case):
    p = np.array([case["position"][0]+case["size"][0]/2+.10, case["position"][1]-.08, case["target_z"]])
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1., .88, .1, 1.], np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .004, p, p+[0, 0, case["release_gap"]])
    scene.ngeom += 1


def render(m, d, case, closeup=False):
    cam = mujoco.MjvCamera()
    if closeup:
        cam.lookat[:] = np.asarray(case["position"])+[-.10, 0, -.03]
        cam.distance, cam.azimuth, cam.elevation = 1.65, 105, -12
    elif "release_gap" in case:
        cam.lookat[:] = case["position"]
        cam.distance, cam.azimuth, cam.elevation = 2.1, 135, -12
    else:
        cam.lookat[:] = [.45, 0, 1.05]
        cam.distance, cam.azimuth, cam.elevation = 4.2, 135, -20
    with mujoco.Renderer(m, height=720, width=960) as renderer:
        renderer.update_scene(d, camera=cam)
        if "release_gap" in case:
            add_gap_arrow(renderer.scene, case)
        return Image.fromarray(renderer.render())


def caption(image, title, subtitle):
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    panel = Image.new("RGB", (960, 810), "#f5f7fa")
    panel.paste(image, (0, 90))
    draw = ImageDraw.Draw(panel)
    draw.text((24, 8), title, fill="#172635", font=ImageFont.truetype(font, 30))
    draw.text((24, 53), subtitle, fill="#445567", font=ImageFont.truetype(font, 20))
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("artifacts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    panels, metadata = [], []
    for case in CASES:
        m, d, ix, meta = build(case)
        metadata.append(meta)
        image = render(m, d, case)
        image.save(args.output/(case["name"]+".png"))
        if case["name"] == "low_top":
            panels.append(caption(image, "① 低位箱：顶面接近", "中心高度 0.95m｜yaw +18° / pitch −10° / roll +6°"))
        elif case["name"] == "high_front":
            panels.append(caption(image, "② 高位箱：正面接近", "中心高度 1.65m｜yaw −20° / pitch +12° / roll −7°"))
            close = render(m, d, case, closeup=True)
            close.save(args.output/"front_closeup.png")
            panels.append(caption(close, "③ 正面抓取局部", "吸盘对齐箱面法向；局部托面留出正面接近空间"))
        else:
            panels.append(caption(image, "④ 释放位置示意", "箱底距目标面 5cm｜目标 yaw +25°｜静态摆位预览"))
        print(case["name"], "IK collision-free;", meta.get("stable", "held release pose"), flush=True)
    sheet = Image.new("RGB", (1920, 1620), "white")
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i%2)*960, (i//2)*810))
    sheet.save(args.output/"pose_preview.png")
    write_json(args.output/"poses.json", metadata)
    print(args.output/"pose_preview.png")


if __name__ == "__main__":
    main()

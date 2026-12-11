#!/usr/bin/env python3
"""Collect v4 suction data with the Sculptor DVT 1208 simulation model."""

from copy import deepcopy
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suction_collection import cli, config, model, storage

DESCRIPTION = ROOT / "robot/sculptor_DVT/model"
RUNTIME_URDF = DESCRIPTION / "urdf/sculptor.urdf"
COLLISION_URDF = DESCRIPTION / "urdf/sculptor_collision.urdf"
COLLISION_CONFIG = DESCRIPTION / "collision_model.json"
BODY_NAMES = {"flange_link": "flange_Link", "suction_cup_link": "suction_cup_Link"}
CUP_OFFSET_M = 0.0547
CUP_LIP_Z_M = 0.0599
CUP_PITCH_M = 0.0545

_create_run = cli.create_run
_worker_init = cli._worker_init


def mesh_path(uri, urdf):
    if uri.startswith("package://sculptor_description/"):
        return DESCRIPTION.parent / uri.removeprefix("package://sculptor_description/")
    return (urdf.parent / uri).resolve()


@lru_cache(maxsize=1)
def dvt_xml():
    root = ET.parse(RUNTIME_URDF).getroot()
    collision_links = {link.get("name"): link.findall("collision")
                       for link in ET.parse(COLLISION_URDF).getroot().findall("link")}
    for link in root.findall("link"):
        name = link.get("name")
        for node in link.findall("collision"):
            link.remove(node)
        for mesh in link.findall("visual/geometry/mesh"):
            mesh.set("filename", str(mesh_path(mesh.get("filename"), RUNTIME_URDF)))
        if name == "suction_cup_link":
            # The shared simulator adds its calibrated compliant pad under the flange.
            for node in link.findall("visual"):
                link.remove(node)
        else:
            for node in collision_links.get(name, ()):
                node = deepcopy(node)
                mesh = node.find("geometry/mesh")
                if mesh is not None:
                    mesh.set("filename", str(mesh_path(mesh.get("filename"), COLLISION_URDF)))
                link.append(node)
        link.set("name", BODY_NAMES.get(name, name))
    for joint in root.findall("joint"):
        if joint.get("name").startswith("wheel_"):
            joint.set("type", "fixed")
        for node in (joint.find("parent"), joint.find("child")):
            node.set("link", BODY_NAMES.get(node.get("link"), node.get("link")))
    compiler = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    compiler.attrib.update(discardvisual="false", fusestatic="false",
                           boundmass="0.0001", boundinertia="0.000001")
    return ET.tostring(root, encoding="unicode")


def add_collision_exclusions(spec):
    for first, second in storage.read_json(COLLISION_CONFIG)["allowed_self_collision_pairs"]:
        exclude = spec.add_exclude()
        exclude.bodyname1 = BODY_NAMES.get(first, first)
        exclude.bodyname2 = BODY_NAMES.get(second, second)


@lru_cache(maxsize=1)
def dvt_fingerprint():
    files = {Path(__file__).resolve(), RUNTIME_URDF, COLLISION_URDF, COLLISION_CONFIG}
    files.update(Path(__file__).resolve().parent.parent.glob("suction_collection/*.py"))
    for urdf in (RUNTIME_URDF, COLLISION_URDF):
        files.update(mesh_path(mesh.get("filename"), urdf) for mesh in ET.parse(urdf).getroot().iter("mesh"))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def create_dvt_run(args):
    run = _create_run(args)
    path = run / "parameters.json"
    manifest = storage.read_json(path)
    manifest.update(
        robot="sculptor_DVT; 1208; planar guided chassis; fixed relative mast; original link inertias",
        robot_description={
            "runtime_urdf": RUNTIME_URDF.relative_to(ROOT).as_posix(),
            "collision_urdf": COLLISION_URDF.relative_to(ROOT).as_posix(),
            "collision": "MuJoCo convex hulls of the DVT collision meshes and the supplied collision primitives",
            "cup": "DVT 5 by 10 cup positions and lip plane with the shared compliant spherical pad proxy",
        },
        simulation_limits="EVT collector control bounds and randomized servo assumptions; not DVT hardware ratings",
    )
    storage.write_json(path, manifest)
    for config_id in manifest["config_ids"]:
        path = run / config_id / "robot_config.json"
        robot = storage.read_json(path)
        robot["gain_design"] = ("min diagonal DVT M over fixed bounded poses, including armature; "
                                "kp=I*wn^2, kd=2*zeta*wn*I, ki=kp*wn*integral_ratio")
        storage.write_json(path, robot)
    return run


def configure_dvt():
    # These hooks are local to this entry point and its spawned workers.
    model.robot_xml = dvt_xml
    model.add_collision_geometry = add_collision_exclusions
    storage.fingerprint = cli.fingerprint = dvt_fingerprint
    cli.create_run = create_dvt_run
    config.CUP_LINK_Z = CUP_OFFSET_M
    config.CUP_CONTACT_Z = CUP_LIP_Z_M
    config.PAD_OFFSET = CUP_OFFSET_M + CUP_LIP_Z_M - config.PAD_RADIUS
    config.PAD_POINTS = tuple((CUP_PITCH_M * (i - 2), CUP_PITCH_M * (j - 4.5))
                              for i in range(5) for j in range(10))
    config.CUP_GRID_X, config.CUP_GRID_Y = (tuple(sorted({point[i] for point in config.PAD_POINTS}))
                                          for i in (0, 1))


def init_dvt_worker():
    configure_dvt()
    _worker_init()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not any(value == "--output" or value.startswith("--output=") for value in args):
        args = ["--output", str(ROOT / "sim_data/dvt_suction_dataset"), *args]
    configure_dvt()
    cli._worker_init = init_dvt_worker
    return cli.main(args)


if __name__ == "__main__":
    raise SystemExit(main())

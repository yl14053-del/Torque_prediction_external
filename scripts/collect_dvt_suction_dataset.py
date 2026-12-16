#!/usr/bin/env python3
"""Collect v4 suction data with the Sculptor DVT 1208 simulation model."""

from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache, partial
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suction_collection import cli, config, model, storage
from suction_collection.dvt_control import RELATIVE_SPREAD, sample_dvt_robot
from suction_collection.dvt_trajectory import TRAVEL_TIME_SCALE
from suction_collection.params import PickPlaceTiming, SuctionTiming

DESCRIPTION = ROOT / "robot/sculptor_DVT/model"
RUNTIME_URDF = DESCRIPTION / "urdf/sculptor.urdf"
COLLISION_URDF = DESCRIPTION / "urdf/sculptor_collision.urdf"
COLLISION_CONFIG = DESCRIPTION / "collision_model.json"
BODY_NAMES = {"flange_link": "flange_Link", "suction_cup_link": "suction_cup_Link"}
CUP_OFFSET_M = 0.0547
CUP_LIP_Z_M = 0.0599
CUP_PITCH_M = 0.0545
SUCTION_TIMING = SuctionTiming(descent_s=.36, press_s=.25, settle_s=.045, ready_fraction=.95,
                              ready_hold_s=.035, press_timeout_s=.80, approach_clearance_m=.02)
PICK_PLACE_TIMING = PickPlaceTiming(lower_time_scale=.55, motion_settle_s=.08, carry_hold_s=.12,
                                   place_hold_s=.14, release_s=.28, gap_adjustment_s=.50)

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
            # Match the DVT model preview and distinguish the cups from the flange.
            link.find("visual/material/color").set("rgba", "0.071 0.427 0.475 1")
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
    gain_spread = getattr(args, "gain_spread", None)
    spread = dict(RELATIVE_SPREAD)
    if gain_spread is not None:
        spread.update(kpos=gain_spread, kv=gain_spread)
    run = _create_run(args, config_sampler=partial(sample_dvt_robot, relative_spread=spread))
    path = run / "parameters.json"
    manifest = storage.read_json(path)
    manifest.update(
        robot="sculptor_DVT; 1208; planar guided chassis; fixed relative mast; original link inertias",
        robot_description={
            "runtime_urdf": RUNTIME_URDF.relative_to(ROOT).as_posix(),
            "collision_urdf": COLLISION_URDF.relative_to(ROOT).as_posix(),
            "collision": "MuJoCo convex hulls of the DVT collision meshes and the supplied collision primitives",
            "cup": "Native DVT 5 by 10 visual array on the compliant pad with spherical contact proxies",
        },
        simulation_limits="Collector torque, velocity, acceleration and jerk bounds used in simulation",
        controller={
            "type": "position_velocity_pi",
            "target": "Kff * qd_cmd + Kpos * (q_cmd - q_sim)",
            "calibration": "DVT-03 unloaded, DVT_gap_ana results/kinematic/unit_ff.csv and results/delay.csv",
            "commands": "100 Hz; per-axis delay with 1 kHz constant-acceleration extrapolation",
            "relative_sampling_spread": spread,
            "nominal_config_id": manifest["config_ids"][0],
        },
        context_kind="dvt_three_speed",
        arm_travel_time_scale=TRAVEL_TIME_SCALE,
        suction_timing=asdict(SUCTION_TIMING),
        pick_place_timing=asdict(PICK_PLACE_TIMING),
        blend_transfer=bool(getattr(args, "blend_transfer", False)),
    )
    if manifest["blend_transfer"] and manifest["layout"] == "flat":
        manifest["blend_transfer_s"] = 1.25
    elif manifest["blend_transfer"]:
        manifest["transfer_policy"] = "continuous arm path and minimum feasible sampled chassis translation"
        manifest["front_outward_lift"] = True
    if (mass_floor := getattr(args, "min_payload_kg", None)) is not None:
        manifest["min_payload_kg"] = mass_floor
        manifest["settings"]["MASS_MIN"] = mass_floor
    if (empty_count := getattr(args, "empty_episodes_per_config", None)):
        manifest["empty_episodes_per_config"] = empty_count
        manifest["retry_policy"] = ("require successful loaded placement; in blend mode require continuous transfer; "
                                    "save rejected attempts for resume; pair distinct placements with unloaded replays")
    for key in ("DELAY_S", "VISCOUS_RANGE", "COULOMB_RANGE", "INTEGRAL_LIMIT_FRAC"):
        del manifest["settings"][key]
    for key in list(manifest["settings"]):
        if key.startswith(("GAIN_DESIGN_", "SERVO_")):
            del manifest["settings"][key]
    manifest["fields"]["q_cmd_servo / qd_cmd_servo"] = (
        "Per-axis delayed arm position and velocity references extrapolated to the physics step"
    )
    storage.write_json(path, manifest)
    for config_id in manifest["config_ids"]:
        path = run / config_id / "robot_config.json"
        robot = storage.read_json(path)
        robot["gain_design"] = "DVT-03 unloaded position outer loop and velocity PI calibration"
        robot["effective_delay_s"] = max(robot["params"]["delay_s"])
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
    config.CUP_VISUAL_IS_ARRAY = True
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
    return cli.main(args, allow_blend_transfer=True)


if __name__ == "__main__":
    raise SystemExit(main())

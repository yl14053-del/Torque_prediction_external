"""Atomic records, format provenance, resumable manifests and replay validation."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from . import config as C


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint():
    folder = Path(__file__).parent
    urdf = C.ROOT/"robot/sculptor_EVT/urdf/SE01-A0-000 Sculptor EVT_URDF_1010(simplified).SLDASM.urdf"
    files = set(folder.glob("*.py")) | {urdf}
    files.update((folder/"assets").glob("*.STL"))
    files.update((folder/'assets/collision').glob('*.npz'))
    files.update((folder/'assets/collision').glob('*.json'))
    files.update((C.ROOT/'robot/sculptor_EVT/collision_meshes').glob('*.STL'))
    for mesh in ET.parse(urdf).getroot().iter("mesh"):
        files.add(C.ROOT/"robot/sculptor_EVT/meshes"/Path(mesh.get("filename")).name)
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(str(path.relative_to(C.ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def compatible_fingerprint(saved):
    current = fingerprint()
    if saved == current:
        return True
    path = Path(__file__).with_name("compatible_fingerprints.json")
    if not path.is_file():
        return False
    # Explicit source/asset hash pairs, admitted only after exact numeric replay.
    # Any further source or model change invalidates the pair automatically.
    return current in read_json(path).get("compatible", {}).get(saved, [])


def complete(stem):
    stem = Path(stem)
    return (stem.with_suffix(".npz").is_file() and stem.with_suffix(".json").is_file()
            and read_json(stem.with_suffix(".json")).get("complete", False))


def save_record(stem, arrays, meta):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    tmp = stem.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(stem.with_suffix(".npz"))
    write_json(stem.with_suffix(".json"), meta)  # commit marker last


def compare_record(path, actual):
    with np.load(path, allow_pickle=False) as expected:
        if set(expected.files) != set(actual):
            raise ValueError("replay field names differ")
        for name in expected.files:
            a, b = expected[name], actual[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"replay shape/dtype mismatch: {name}")
            if not np.array_equal(a, b):
                error = float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
                raise ValueError(f"replay differs: {name}, max error {error}")


def summary(run):
    run = Path(run)
    manifest = read_json(run/"parameters.json")
    empty_count = manifest.get("empty_episodes_per_config", 0)
    configs = {}
    counts = dict(lifted=0, dropped=0, slipped=0, grasp_failed=0, placed=0)
    worst_closure, worst_projection = 0., 0.
    for folder in sorted(run.glob("config_*")):
        contexts = {p.stem: read_json(p) for p in (folder/"contexts").glob("*.json")
                    if p.with_suffix(".npz").is_file()}
        contexts = {name: record for name, record in contexts.items() if record.get("complete")}
        records = [read_json(p) for p in sorted((folder/"episodes").glob("*.json")) if p.with_suffix(".npz").is_file()]
        records = [record for record in records if record.get("complete")]
        robots = [record["robot"] for record in records]
        unloaded = sum(r["result"] == "unloaded" for r in robots) if empty_count else 0
        loaded = [r for r in robots if not empty_count or r["result"] != "unloaded"]
        for robot in loaded:
            for field in ("lifted", "dropped", "slipped", "placed"):
                counts[field] += bool(robot.get(field, False))
            counts["grasp_failed"] += not robot["lifted"]
        for record in (*records, *contexts.values()):
            stats = record["robot"]["stats"]
            worst_closure = max(worst_closure, stats["max_closure_err_Nm"])
            worst_projection = max(worst_projection, stats["max_wrench_projection_err_Nm"])
        flat_layout = {"grasp": "top"} if empty_count else {}
        layouts = [r["episode"].get("layout") or flat_layout for r in loaded]
        grasp_counts = {mode: sum(layout.get("grasp") == mode for layout in layouts) for mode in ("top", "front")}
        height_counts = {mode: [sum(layout.get("grasp") == mode and layout.get("height_bin") == b
                                    for layout in layouts) for b in range(10)] for mode in grasp_counts}
        configs[folder.name] = {"contexts": list(contexts), "episodes": len(records), "grasps": grasp_counts,
                                "source_height_bins": height_counts,
                                "missing_episodes": manifest["episodes_per_config"]+empty_count-len(records)}
        if empty_count:
            configs[folder.name].update(loaded_episodes=len(loaded), unloaded_episodes=unloaded)
    rejected = sum(len(read_json(p)["rejected"]) for p in run.glob("config_*/attempts/*.json"))
    totals = {"configs": len(configs), "episodes": sum(c["episodes"] for c in configs.values()),
              "target_episodes": len(configs)*(manifest["episodes_per_config"]+empty_count),
              "contexts": sum(len(c["contexts"]) for c in configs.values()), "rejected_attempts": rejected,
              "grasps": {mode: sum(c["grasps"][mode] for c in configs.values()) for mode in ("top", "front")},
              **counts, "worst_closure_err_Nm": worst_closure, "worst_wrench_projection_err_Nm": worst_projection}
    totals["complete"] = all(c["missing_episodes"] == 0 and len(c["contexts"]) == len(manifest["contexts"])
                              for c in configs.values())
    if empty_count:
        totals.update(loaded_episodes=sum(c["loaded_episodes"] for c in configs.values()),
                      unloaded_episodes=sum(c["unloaded_episodes"] for c in configs.values()),
                      target_loaded_episodes=len(configs)*manifest["episodes_per_config"],
                      target_unloaded_episodes=len(configs)*empty_count)
        totals["complete"] &= all(c["unloaded_episodes"] == empty_count and
                                  c["loaded_episodes"] == manifest["episodes_per_config"] for c in configs.values())
    write_json(run/"summary.json", {"totals": totals, "configs": configs})
    return totals


FIELD_NOTES = {
    "context_round": "context only: -1 settle/tail; 0 slow 0.8x, 1 normal 1x, 2 dynamic 1.3x",
    "context_anchor_frames": "indices in the full context NPZ including settling; four reference events per speed round",
    "time_s": "pre-integration snapshot time, seconds; includes settle/context",
    "task_phase": "planner phase; may lead physical execution due to command latency; see events",
    "q / qd / qdd": "six arm joint positions rad / velocities rad/s / solver accelerations rad/s^2",
    "q_cmd / qd_cmd": "latest issued arm position / velocity command, zero-order held",
    "q_cmd_servo / qd_cmd_servo": "delayed command actually tracked by the joint PID",
    "base_q / base_qd / base_qdd": "planar x,y,yaw coordinates, derivatives; m,m,rad and corresponding SI derivatives",
    "base_cmd / base_velocity_cmd / base_cmd_servo": "issued base position/velocity reference and delayed position reference",
    "base_pos_world / base_quat_world": "actual chassis pose in world; quaternion wxyz",
    "flange_pos_world / flange_quat_world": "flange origin pose in world; quaternion wxyz",
    "box_pos_world / box_quat_world": "box centre pose in world; quaternion wxyz",
    "box_pos_base / box_quat_base": "box centre pose in current chassis frame; quaternion wxyz",
    "box_velocity": "free-joint qvel: world linear velocity m/s followed by box-local angular velocity rad/s",
    "pad_compression / pad_velocity": "negative pad slide position m (positive compression) / slide velocity m/s",
    "tau_motor": "six joint MOTOR contributions only; adhesion excluded; Nm",
    "tau_contact_tool / tau_suction / tau_ext_tool": "contact / active adhesion / sum external generalized loads on arm, Nm",
    "tau_ext_link": "environmental contact generalized load on links above tool boundary, Nm",
    "tau_rigid_true / tau_rigid_nominal": "RNE excluding armature; same declared physical parameters, including measured base/pad motion; diagnostic oracle",
    "tau_armature": "joint rotor inertia times acceleration, Nm",
    "tau_coulomb / tau_viscous / tau_friction": "generalized friction contributions, acting ON joints, Nm",
    "tau_limit / tau_self / tau_equality / tau_other": "joint limit / internal contact / equality / remaining passive and applied contributions, Nm",
    "closure_err": "RNE + armature minus all recorded force contributions, Nm",
    "wrench_tool_flange": "environment ON tool [Fx,Fy,Fz,Mx,My,Mz], flange coordinates, moment about flange origin; N,Nm; includes contact torque and adhesion",
    "wrench_tool_world": "same resultant in world axes, moment still about flange origin",
    "wrench_projection_err": "flange Jacobian-transpose times external world wrench minus tau_ext_tool, Nm",
    "joint_axis_base / joint_pos_base": "current joint axes / anchors in current chassis frame; unit vectors / metres",
    "gravity_dir_base": "unit gravity in current chassis frame",
    "sigma_min": "minimum singular value of the flange 6x6 arm Jacobian (mixed translational/angular units)",
    "suction_cmd / suction_active / suction_force": "requested on/off / adhesion acting at box contacts / adhesion actuator total attractive force N, not net EE force",
    "contact_tool_box / lifted / dropped": "box-pad geometric contact / ever lifted / detached while airborne during transport",
    "slipped": "ever exceeded 2cm translation or 5deg rotation relative to the actual pad TCP after lifting, while adhesion remained active",
    "slip_translation_m / slip_rotation_deg": "current box motion relative to its first lifted attachment pose; zero when not attached; excludes pad spring displacement",
    "valid": "no arm limit, self collision or unexpected link/environment contact in this frame",
    "limit_active / self_collision / contact_link / torque_saturated": "diagnostic flags",
    "tau_max / qd_max": "simulation actuator limits and planning speed bounds, NOT manufacturer ratings",
    "task_start_frame": "first frame after unloaded settle/context; scalar index",
    "task_finished": "this robot has finished and holds while other instances finish",
}

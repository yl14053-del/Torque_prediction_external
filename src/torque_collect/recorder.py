"""Output files of a run (plan section 8).

    run_<stamp>/
      parameters.json     fixed values, random ranges, mode settings, phases, fields, conventions
      summary.json        per scene and robot: closure, grasps, ending, max contact force, saturation
      scene_0000/
        scene.json        sampled scene + robot parameters, endings, grasp results, key poses
        robot_00.npz ...
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C
from .labels import FIELDS
from .params import CubePlacement, RobotParams, SceneParams

FORMAT_VERSION = 1


def _default(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serializable: {type(x)}")


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
    tmp.replace(path)  # never leave a half-written file behind


def scene_dir(run_dir: Path, scene_idx: int) -> Path:
    return run_dir / f"scene_{scene_idx:04d}"


def write_parameters(run_dir: Path, args: dict[str, Any], extra: dict[str, Any]) -> None:
    air_pick = args["mode"] == "air_pick"
    config = C.as_dict(context_motion="air_pick" if air_pick else "multisine", context_s=args["context"],
                       air_pick_fixed_speeds=args.get("air_pick_fixed_speeds", False))
    phases = {k: {"name": v[0], "base_duration_s": v[1]} for k, v in config["task"]["phases"].items()}
    phases["0"]["base_duration_s"] = args["context"]
    fields = dict(FIELDS)
    if air_pick:
        fields["context_anchor_frames"] = "zero-based calibration frame indices for contiguous context windows"
    write_json(run_dir / "parameters.json", {
        "format_version": FORMAT_VERSION,
        "created": datetime.now().astimezone().isoformat(),
        "args": args,
        "config": config,
        "phases": phases,
        "fields": fields,
        "frames": {
            "base": "robot base frame (bases are translated copies on a grid, not rotated); 'front' is -y",
            "tool": f"subtree of body '{C.ROBOT['tool_body']}' (whole gripper, below the F-T sensor)",
            "ft_sensor": f"site '{C.ROBOT['ft_site']}' (flange)",
            "tcp": f"site '{C.ROBOT['tcp_site']}'",
        },
        "sign_convention": "all tau_* are generalized forces acting on the joint (MuJoCo convention)",
        "balance": "tau_rigid_true + tau_armature = tau_motor + tau_friction + tau_ext_tool + tau_ext_link "
                   "+ tau_limit + tau_self + tau_equality + tau_other",
        **extra,
    })


def write_scene(run_dir: Path, scene_idx: int, arrays: list[dict[str, np.ndarray]], meta: dict[str, Any]) -> Path:
    out = scene_dir(run_dir, scene_idx)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for i, a in enumerate(arrays):
        if not len(a.get("time_s", [])):
            continue
        if meta["scene"].get("context_motion") == "air_pick" and not np.any(a["task_phase"] > 0):
            continue  # viewer closed before this file had a complete calibration and task target
        name = f"robot_{i:02d}.npz"
        np.savez_compressed(out / name, **a)
        files.append(name)
    write_json(out / "scene.json", {"format_version": FORMAT_VERSION, "scene_index": scene_idx, "files": files, **meta})
    return out


def summary_entry(scene_idx: int, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene": scene_idx,
        "seed": meta["scene"]["seed"],
        "wall_time_s": meta["timing_s"]["total"],
        "stopped_by_user": meta["stopped_by_user"],
        "robots": [{
            "robot": r["robot"],
            "ending": r["ending"],
            "ending_executed": (r["ending_plan"] or {}).get("executed"),
            "grasp_ok_1": r["grasp_ok_1"],
            "grasp_ok_2": r["grasp_ok_2"],
            "max_abs_closure_err_Nm": r["stats"].get("max_abs_closure_err_Nm"),
            "max_tool_force_N": r["stats"].get("max_tool_force_N"),
            "max_f_cube_table_N": r["stats"].get("max_f_cube_table_N"),
            "frac_saturated": r["stats"].get("frac_saturated"),
            "frac_link_table": r["stats"].get("frac_link_table"),
        } for r in meta["robots"]],
    }


def write_summary(run_dir: Path, entries: list[dict[str, Any]], failed: list[dict[str, Any]]) -> dict[str, Any]:
    robots = [r for e in entries for r in e["robots"]]
    closures = [r["max_abs_closure_err_Nm"] for r in robots if r["max_abs_closure_err_Nm"] is not None]
    g1 = [r["grasp_ok_1"] for r in robots if r["grasp_ok_1"] is not None]
    g2 = [r["grasp_ok_2"] for r in robots if r["grasp_ok_2"] is not None]
    totals = {
        "scenes": len(entries),
        "scenes_failed": len(failed),
        "robots": len(robots),
        "worst_closure_err_Nm": max(closures, default=None),
        "closure_pass": bool(closures) and max(closures) < 1e-3,
        "grasp_ok_1_rate": float(np.mean(g1)) if g1 else None,
        "grasp_ok_2_rate": float(np.mean(g2)) if g2 else None,
        "endings": {k: sum(r["ending"] == k for r in robots) for k in C.TASK["endings"]},
        "endings_executed": {k: sum(r["ending_executed"] == k for r in robots) for k in C.TASK["endings"]},
        "max_frac_saturated": max((r["frac_saturated"] or 0 for r in robots), default=None),
    }
    summary = {"totals": totals, "failed": failed, "scenes": sorted(entries, key=lambda e: e["scene"])}
    write_json(run_dir / "summary.json", summary)
    return totals


def load_scene_params(scene_json: Path) -> tuple[SceneParams, list[RobotParams], float]:
    """Rebuild the inputs of a recorded scene from its scene.json (for replay / reproduction)."""
    meta = json.loads(scene_json.read_text(encoding="utf-8"))
    values = meta["scene"]
    if values.get("cube_placements") is not None:
        if len(values["cube_placements"]) != values["n_robots"]:
            raise ValueError("expected one cube placement per robot")
        values["cube_placements"] = [CubePlacement(**p) for p in values["cube_placements"]]
    scene = SceneParams(**values)
    robots = [RobotParams(**r["params"]) for r in meta["robots"]]
    context_s = meta["context"]["duration"] if meta["context"] else 0.0
    return scene, robots, context_s

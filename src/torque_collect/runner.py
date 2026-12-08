"""One scene: N robots in one model, 1 kHz control, labels at SIM['sample_hz'] (plan section 10.4)."""

from __future__ import annotations

import time
from typing import Any, Callable

import mujoco
import numpy as np

from . import config as C
from .controller import NominalDynamics, ServoBank, min_workspace_inertia
from .ik import DenseIK, KeyPoseIK
from .labels import BOOL_FIELDS, FIELDS, INT_FIELDS, PER_FILE, ContactSummary, LabelComputer
from .motions.collision import CollisionChecker
from .motions.task import SETTLE, TaskPlanner
from .params import RobotParams, SceneParams
from .scene import LINK, TOOL, SceneIndex, build_nominal, build_scene, reset_scene

# Grasp checks: evaluated when the servo's phase leaves these phases.
GRASP_CHECKS = {6: "grasp_ok_1", 15: "grasp_ok_2"}

_SHARED: dict[str, Any] = {}


def _shared() -> dict[str, Any]:
    """Nominal model, IK solvers and gain-design inertia: built once per process."""
    if not _SHARED:
        nom = build_nominal()
        dense = DenseIK(nom)
        _SHARED.update(nom=nom, dense=dense, key=KeyPoseIK(dense), inertia=min_workspace_inertia(nom))
    return _SHARED


def run_scene(scene: SceneParams, robots: list[RobotParams], context_s: float,
              probe: Callable[..., None] | None = None, viewer_cb: Callable[..., bool] | None = None,
              *, context_only: bool = False, world: tuple[mujoco.MjModel, SceneIndex] | None = None,
              record_settle: bool = False,
              ) -> tuple[list[dict[str, np.ndarray]], dict[str, Any], Any]:
    """Simulate one scene. Returns per-robot arrays, the scene meta (scene.json content) and the command tables.

    probe(m, d, sidx, labels, contacts, labeler, k): optional test hook after each recorded frame
    (labeler.rne_out holds the full-model inverse dynamics of the frame).
    viewer_cb(m, d, state) -> keep_running: optional per-step render hook.
    """
    air_pick = scene.context_motion == "air_pick"
    if not robots or len(robots) != scene.n_robots:
        raise ValueError("robot parameter count must match the number of robots in the scene")
    if air_pick:
        if not np.isfinite(context_s) or context_s <= 0:
            raise ValueError("air_pick requires a positive finite calibration duration")
        if not context_only and any(params != robots[0] for params in robots[1:]):
            raise ValueError("air_pick requires the same robot parameters throughout each scene")
    t_wall = time.time()
    sh = _shared()
    nom, dense, key = sh["nom"], sh["dense"], sh["key"]
    dyn = NominalDynamics(nom)
    m, sidx = build_scene(scene, robots) if world is None else world
    if world is not None:
        reset_scene(m, sidx, scene)
    N = len(robots)
    dt = C.SIM["dt"]

    checker = CollisionChecker(m, sidx, np.asarray(C.ROBOT["start_q"]), C.CONTEXT["clearance"])
    planner = TaskPlanner(scene, dense, key, checker, context_s, np.random.default_rng(scene.seed + 1_000_003),
                          context_only=context_only)
    tabs = planner.plan_common(N)
    t_plan = time.time() - t_wall

    servo = ServoBank(robots, sh["inertia"])
    labels = LabelComputer(m, sidx, dyn)
    d = mujoco.MjData(m)
    QA = np.array([r.qadr for r in sidx.robots])
    DOF = np.array([r.dof for r in sidx.robots])
    ACT = np.array([r.act for r in sidx.robots])
    GRIP = np.array([r.grip_act for r in sidx.robots])
    HAND = [r.hand_qadr for r in sidx.robots]
    for r, params in zip(sidx.robots, robots):
        d.qpos[r.qadr] = planner.q_start
        m.dof_frictionloss[r.dof] = params.coulomb_Nm
    mujoco.mj_forward(m, d)

    rows = np.arange(N)
    stride = int(round(1.0 / (C.SIM["sample_hz"] * dt)))
    rec: list[dict[str, list]] = [{k: [] for k in FIELDS if k not in PER_FILE} for _ in range(N)]
    prev_phase = np.full(N, SETTLE)
    grasp: list[dict[str, Any]] = [{"grasp_ok_1": None, "grasp_ok_2": None} for _ in range(N)]
    max_closure = np.zeros(N)
    max_f_tool = np.zeros(N)
    stopped = False
    t_endings = 0.0
    arm_owner = np.where(np.isin(sidx.geom_role, [LINK, TOOL]), sidx.geom_robot, -1)

    for k in range(planner.n_total):
        if k == planner.k_end_common:  # first release done: plan every robot's ending from its cube
            t0 = time.time()
            for i, r in enumerate(sidx.robots):
                planner.plan_ending(tabs, i, scene.endings[i], d.xpos[r.cube] - r.offset, d.xquat[r.cube].copy())
            t_endings = time.time() - t0

        mujoco.mj_step1(m, d)
        q_snap, qd_snap = d.qpos.copy(), d.qvel.copy()
        q, qd = q_snap[QA], qd_snap[DOF]
        i_cmd, i_srv = servo.indices(k)
        q_ref, qd_ref = tabs.q[rows, i_srv], tabs.qd[rows, i_srv]
        g_ff = np.array([dyn.rne(q[i], q_snap[HAND[i]]) for i in range(N)])
        ctrl = servo.torque(q, qd, q_ref, qd_ref, g_ff)
        d.ctrl[ACT] = ctrl
        d.ctrl[GRIP] = tabs.grip[rows, i_srv]
        m.dof_frictionloss[DOF] = servo.frictionloss(qd)
        mujoco.mj_step2(m, d)

        if (air_pick or context_only) and np.any(tabs.phase[rows, i_cmd] == 0):
            pair = arm_owner[d.contact.geom[:d.ncon]]
            if np.any(pair[:, 0] != pair[:, 1]):
                raise ValueError(f"external contact during calibration at step {k}")

        srv_phase = tabs.phase[rows, i_srv]
        changed = np.nonzero(srv_phase != prev_phase)[0]
        if len(changed):
            cs = None
            for i in changed:
                name = GRASP_CHECKS.get(int(prev_phase[i]))
                if name is None:
                    continue
                cs = cs or ContactSummary(m, d, sidx)
                bottom = d.xpos[sidx.robots[i].cube][2] - C.SCENE["cube_half"] - C.SCENE["table_top_z"]
                grasp[i][name] = bool(cs.in_hand[i] and bottom > C.TASK["grasp_lift_min"])
            prev_phase = srv_phase

        if viewer_cb is not None and not viewer_cb(m, d, {"k": k, "tabs": tabs, "i_cmd": i_cmd, "grasp": grasp,
                                                           "scene": scene, "sidx": sidx}):
            stopped = True
            break

        kr = k - planner.n_settle
        if (kr < 0 and not record_settle) or (kr + 1) % stride:
            continue
        lab, cs = labels.compute(d, q_snap, qd_snap)
        if probe is not None:
            probe(m, d, sidx, lab, cs, labels, k)
        for i in range(N):
            L, R = lab[i], rec[i]
            L["time_s"] = (kr + 1) * dt
            L["task_phase"] = int(tabs.phase[i, i_cmd[i]])
            if (air_pick or context_only) and L["task_phase"] == 0 and (L["limit_active"] or L["self_collision"]):
                raise ValueError(f"joint limit or self-collision during calibration at step {k}")
            L["q_cmd"] = tabs.q[i, i_cmd[i]]
            L["q_cmd_servo"] = q_ref[i]
            L["gripper_cmd"] = float(tabs.grip[i, i_cmd[i]])
            for f, v in L.items():
                R[f].append(v)
            max_closure[i] = max(max_closure[i], float(np.abs(L["closure_err"]).max()))
            max_f_tool[i] = max(max_f_tool[i], float(np.linalg.norm(L["wrench_tool_flange"][:3])))

    arrays = []
    for i in range(N):
        a: dict[str, np.ndarray] = {}
        for f, v in rec[i].items():
            x = np.asarray(v)
            a[f] = x.astype(bool) if f in BOOL_FIELDS else x.astype(np.int16) if f in INT_FIELDS else x.astype(np.float32)
        a["tau_max"] = np.asarray(C.ROBOT["tau_max"], np.float32)
        a["qd_max"] = np.asarray(C.ROBOT["qd_max"], np.float32)
        a["gravity_dir_base"] = (np.asarray(C.SIM["gravity"]) / np.linalg.norm(C.SIM["gravity"])).astype(np.float32)
        if record_settle:
            starts = np.flatnonzero(a["task_phase"] > 0)
            a["task_start_frame"] = np.asarray(starts[0] if len(starts) else len(a["time_s"]), np.int32)
        if air_pick:
            # Recorded time_s starts at one recording interval (index zero).
            times = [anchor["time_s"] for anchor in planner.context["anchors"]]
            a["context_anchor_frames"] = np.rint(np.asarray(times) * C.SIM["sample_hz"]).astype(np.int32) - 1
        arrays.append(a)

    gains = servo.gains()
    robots_meta = []
    for i in range(N):
        a = arrays[i]
        n_fr = len(a.get("time_s", []))
        ending = planner.endings_planned[i] if i < len(planner.endings_planned) else None
        robots_meta.append({
            "robot": i, "params": robots[i].to_dict(),
            "servo": {k: v[i] for k, v in gains.items()},
            "ending": scene.endings[i], "ending_plan": ending, **grasp[i],
            "stats": {} if not n_fr else {
                "frames": n_fr,
                "max_abs_closure_err_Nm": float(max_closure[i]),
                "max_tool_force_N": float(max_f_tool[i]),
                "max_f_cube_table_N": float(a["f_cube_table"].max()),
                "frac_saturated": float(a["torque_saturated"].mean()),
                "frac_limit": float(a["limit_active"].mean()),
                "frac_link_table": float(a["contact_link_table"].mean()),
                "frac_self_collision": float(a["self_collision"].mean()),
                "max_tracking_err_rad": float(np.abs(a["q_cmd_servo"] - a["q"]).max()),
            },
        })
    meta = {
        "scene": scene.to_dict(),
        "q_start": planner.q_start.tolist(),
        "context": planner.context,
        "context_rejected": planner.context_rejected,
        "key_poses": planner.key_poses,
        "robots": robots_meta,
        "stopped_by_user": stopped,
        "timing_s": {"plan_common": t_plan, "plan_endings": t_endings, "total": time.time() - t_wall},
        "steps": {"settle": planner.n_settle, "end_common": planner.k_end_common, "total": planner.n_total},
    }
    return arrays, meta, tabs

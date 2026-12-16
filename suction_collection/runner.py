"""One independent multi-instance MuJoCo scene; no training dependencies."""
import time
import mujoco
import numpy as np
from . import config as C
from .control import Suction, pad_contacts
from .kinematics import IK, CollisionChecker
from .labels import Labels
from .model import nominal_model, build_scene
from .task import Task
from .pose_task import PoseTask
from .dvt_pose_task import DvtPoseTask


class UnloadedReplay:
    """Replay saved arm and base commands through the original delayed servo."""

    command_fields = ("q_cmd", "qd_cmd", "base_cmd", "base_velocity_cmd")

    def __init__(self, recording, q_start):
        self.stride = round(1/(C.DT*C.SAMPLE_HZ))
        self.q_start = np.asarray(q_start, dtype=float)
        self.phases = recording["task_phase"]
        times = recording["time_s"]
        shapes = [(len(times), width) for width in (6, 6, 3, 3)]
        self.commands = tuple(recording[name] for name in self.command_fields)
        if (self.q_start.shape != (6,) or not np.isfinite(self.q_start).all()
                or self.phases.shape != times.shape or self.phases.ndim != 1 or len(times) < 2
                or not np.array_equal(times, (np.arange(len(times))*self.stride*C.DT).astype(times.dtype))
                or any(cmd.shape != shape or not np.isfinite(cmd).all()
                       for cmd, shape in zip(self.commands, shapes))):
            raise ValueError("unloaded replay requires a complete recording on the original sample grid")
        self.phase = int(self.phases[0])
        self.lifted = self.dropped = self.finished = False
        boundaries = np.flatnonzero(np.r_[True, np.diff(self.phases) != 0])
        self.events = [{"time_s": float(i*self.stride*C.DT), "phase": int(self.phases[i]),
                        "event": C.PHASES[self.phases[i]]} for i in boundaries]

    def update(self, step):
        frame = step//self.stride
        self.finished = step > (len(self.phases)-1)*self.stride
        frame = min(frame, len(self.phases)-1)
        self.phase = int(self.phases[frame])
        return (*[command[frame] for command in self.commands], False)


def reject_self_contacts(m, d, owner, time_s):
    for contact in d.contact:
        if contact.dist >= -C.RUNTIME_SELF_PENETRATION_TOL:
            continue
        b1, b2 = (int(b) for b in m.geom_bodyid[contact.geom])
        if owner[b1] >= 0 and owner[b1] == owner[b2]:
            raise RuntimeError(f"actual self-collision at {time_s:.3f}s: "
                               f"{m.body(b1).name} / {m.body(b2).name}, "
                               f"penetration {-contact.dist*1000:.3f}mm")


def run_scene(episodes, robots, *, context_s=0., context_only=False, context_kind="multisine",
              render=False, render_speed=1., probe=None, unloaded_replay=None):
    started = time.monotonic()
    m, indices = build_scene(episodes, robots)
    if unloaded_replay is None:
        nm, ni = nominal_model()
        checker = CollisionChecker(m, indices)
        from .context import ContextTask
        if context_only and context_kind in ("three_speed", "dvt_three_speed"):
            tasks = [ContextTask(ep, IK(nm, ni), checker, r, context_s, context_only, kind=context_kind)
                     for ep, r in zip(episodes, indices)]
        else:
            tasks = [(DvtPoseTask if ep.layout and ep.blend_transfer else PoseTask if ep.layout else Task)(
                         ep, IK(nm, ni), checker, r, context_s, context_only)
                     for ep, r in zip(episodes, indices)]
        for task, robot in zip(tasks, robots):
            task.command_latency = robot.delay_steps*C.DT
    else:
        if len(indices) != 1 or context_only or context_s:
            raise ValueError("unloaded replay requires exactly one task without an embedded context")
        if round(1/(robots[0].command_hz*C.DT)) % unloaded_replay.stride:
            raise ValueError("recording rate does not capture every command update")
        tasks = [unloaded_replay]
        checker = None
        # Keep an inert placeholder for the box fields in the existing file format.
        box = indices[0].box
        geoms = m.geom_bodyid == box
        m.geom_contype[geoms] = 0
        m.geom_conaffinity[geoms] = 0
        m.body_gravcomp[box] = 1
    d = mujoco.MjData(m)
    if unloaded_replay is not None:
        d.qpos[indices[0].box_q+2] += 5
    for task, r in zip(tasks, indices):
        d.qpos[r.qa] = task.q_start
    mujoco.mj_forward(m, d)
    servos = [p.create_servo((t.q_start, np.zeros(6), np.zeros(3), np.zeros(3)))
              for p, t in zip(robots, tasks)]
    suction = [Suction(ep.suction_force, getattr(task, "face_normal_local", None))
               for ep, task in zip(episodes, tasks)]
    source_bodies = [{b for b in range(m.nbody) if (m.body(b).name or "").startswith(r.prefix+"source")}
                     for r in indices]
    labels = Labels(m, indices)
    attachment = [None for _ in indices]
    slipped = [False for _ in indices]
    buffers = [{} for _ in indices]
    latest, delayed, enabled = [], [], []
    viewer, stopped = None, False
    if render:
        from .viewer import SceneViewer
        viewer = SceneViewer(m, d, indices, episodes)
    max_steps = int((context_s+80)/C.DT)
    stride = round(1/(C.DT*C.SAMPLE_HZ))
    sim_started = time.monotonic()
    steps_done = 0
    try:
        for k in range(max_steps):
            mujoco.mj_step1(m, d)
            q, v = d.qpos.copy(), d.qvel.copy()
            # A reference path with clearance is not a guarantee that a delayed
            # frictional servo follows it. Reject actual robot self-penetration
            # on every 1ms step, including settling and failed-grasp recovery.
            reject_self_contacts(m, d, labels.owner, k*C.DT)
            if checker is not None:
                checker.snapshot = q.copy()
            latest, delayed, enabled = [], [], []
            for i, (r, task, servo, cup) in enumerate(zip(indices, tasks, servos, suction)):
                if unloaded_replay is not None:
                    reference = task.update(k)
                else:
                    contacts = pad_contacts(m, d, r)
                    contact = any(r.box in m.geom_bodyid[d.contact[c].geom] for c in contacts)
                    task.source_contact = any(r.box in m.geom_bodyid[c.geom] and
                                              any(int(b) in source_bodies[i] for b in m.geom_bodyid[c.geom])
                                              for c in d.contact)
                    # Actual box bottom for tipped boxes, not simply centre minus half height.
                    Rbox = d.xmat[r.box].reshape(3, 3)
                    bottom = d.xpos[r.box, 2]-np.abs(Rbox[2])@(np.asarray(episodes[i].size)/2)
                    Rt = d.site_xmat[r.tcp].reshape(3, 3)
                    # IK uses the unloaded pad pose. Keep actual spring extension in the
                    # carried-box offset, rather than shifting the box through the flange.
                    virtual_tcp = d.site_xpos[r.tcp]-Rt[:, 2]*q[r.pad_q]
                    task.actual_box = (virtual_tcp.copy(), Rt.copy(), d.xpos[r.box].copy(), Rbox.copy())
                    task.pad_slide = q[r.pad_q]
                    task.actual_active = cup.force > 0 and contact
                    task.actual_suction_force = d.actuator_force[r.suction]
                    if isinstance(task, DvtPoseTask) and task.phase == 7:
                        task.box_speed = np.linalg.norm(v[r.box_v:r.box_v+3])
                    if not task.finished:
                        reference = task.update(contact, bottom, task.actual_active)
                    else:
                        reference = (task.q, np.zeros(6), getattr(task, "base_hold", np.zeros(3)), np.zeros(3), False)
                issued, srv = servo.step(m, d, r, reference[:4])
                cup.step(m, d, r, reference[4])
                latest.append(issued)
                delayed.append(srv)
                enabled.append(reference[4])
            if all(t.finished for t in tasks):
                break
            mujoco.mj_step2(m, d)
            for servo, r in zip(servos, indices):
                servo.integrate(m, d, r)
            steps_done += 1
            if (not np.isfinite(d.qpos).all() or not np.isfinite(d.qacc).all()
                    or np.max(np.abs(d.qacc)) > 1e7 or abs(d.time-steps_done*C.DT) > 1e-6):
                raise FloatingPointError(f"unstable simulation at step {k}")
            if context_only or unloaded_replay is not None:
                for c in d.contact:
                    b1, b2 = m.geom_bodyid[c.geom]
                    if labels.owner[b1] != labels.owner[b2]:
                        kind = "replay" if unloaded_replay is not None else "context"
                        raise ValueError(f"external contact during unloaded {kind} at step {k}")
            if k % stride == 0:
                records = labels.compute(d, q, v)
                for i, (r, task, record) in enumerate(zip(indices, tasks, records)):
                    slip_m = slip_deg = 0.
                    if task.lifted and record["suction_active"]:
                        Rt = d.site_xmat[r.tcp].reshape(3, 3)
                        relative = (Rt.T@(d.xpos[r.box]-d.site_xpos[r.tcp]), Rt.T@d.xmat[r.box].reshape(3, 3))
                        if attachment[i] is None:
                            attachment[i] = tuple(x.copy() for x in relative)
                        slip_m = float(np.linalg.norm(relative[0]-attachment[i][0]))
                        slip_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(relative[1]@attachment[i][1].T)-1)/2, -1, 1))))
                        if not slipped[i] and (slip_m > C.SLIP_TRANSLATION_M or slip_deg > C.SLIP_ROTATION_DEG):
                            slipped[i] = True
                            task.events.append({"time_s": k*C.DT, "event": "slipped",
                                                "relative_translation_m": slip_m, "relative_rotation_deg": slip_deg})
                    record.update(time_s=k*C.DT, task_phase=task.phase,
                                  q_cmd=latest[i][0], qd_cmd=latest[i][1],
                                  q_cmd_servo=delayed[i][0], qd_cmd_servo=delayed[i][1],
                                  base_cmd=latest[i][2], base_velocity_cmd=latest[i][3],
                                  base_cmd_servo=delayed[i][2], suction_cmd=bool(enabled[i]),
                                  lifted=task.lifted, dropped=task.dropped, task_finished=task.finished,
                                  slipped=slipped[i], slip_translation_m=slip_m, slip_rotation_deg=slip_deg)
                    if np.max(np.abs(record["closure_err"])) > 1e-3:
                        raise ValueError(f"dynamics closure failed at step {k}: {record['closure_err']}")
                    if np.max(np.abs(record["wrench_projection_err"])) > 1e-3:
                        raise ValueError(f"wrench projection failed at step {k}: {record['wrench_projection_err']}")
                    if (context_only or task.phase == 0) and (record["contact_tool_box"] or not record["valid"]):
                        raise ValueError("unloaded context has external contact, self collision or joint limit")
                    if record['self_collision'] or record['limit_active'] or record['contact_link']:
                        raise RuntimeError(f"invalid robot contact/limit at {k*C.DT:.3f}s; resample this task")
                    if any(not np.isfinite(value).all() for value in record.values()):
                        raise FloatingPointError(f"nonfinite label at step {k}")
                    for name, value in record.items():
                        buffers[i].setdefault(name, []).append(np.array(value, copy=True))
                if viewer is not None:
                    viewer.telemetry.push(records)
                if probe is not None:
                    probe(m, d, indices, records, tasks)
            if viewer is not None and k % 30 == 0:
                if not viewer.draw():
                    stopped = True
                    break
                target_time = k*C.DT/render_speed
                ahead = target_time-(time.monotonic()-sim_started)
                if ahead > 0:
                    time.sleep(min(ahead, .05))
        else:
            raise RuntimeError("task exceeded maximum simulation duration")
    finally:
        if viewer is not None:
            viewer.close()
    arrays, metadata = [], []
    for i, (buffer, task, ep) in enumerate(zip(buffers, tasks, episodes)):
        data = {name: np.asarray(rows) for name, rows in buffer.items()}
        for name, a in list(data.items()):
            if a.dtype.kind == "f":
                data[name] = a.astype(np.float32)
            elif a.dtype.kind in "iu":
                data[name] = a.astype(np.int16)
        data["tau_max"] = np.asarray(C.TAU_MAX, np.float32)
        data["qd_max"] = np.asarray(C.QD_MAX, np.float32)
        frames = np.flatnonzero(data["task_phase"] > 0)
        data["task_start_frame"] = np.asarray(frames[0] if len(frames) else len(data["time_s"]), np.int32)
        if context_only:
            data["task_start_frame"] = np.asarray(len(data["time_s"]), np.int32)
        if hasattr(task, "context"):
            ctx_frames = np.flatnonzero(data["task_phase"] == 0)
            if len(ctx_frames) != round(context_s*C.SAMPLE_HZ):
                if not stopped:
                    raise ValueError("incomplete three-speed context")
            data["context_round"] = np.full(len(data["time_s"]), -1, np.int16)
            for ri, rnd in enumerate(task.context["rounds"]):
                t = data["time_s"]-C.CONTEXT_SETTLE_S
                data["context_round"][(data["task_phase"] == 0) & (t >= rnd["start_s"]-1e-6)
                                       & (t < rnd["end_s"]-1e-6)] = ri
            data["context_anchor_frames"] = np.clip(np.rint([
                (C.CONTEXT_SETTLE_S+a["time_s"])*C.SAMPLE_HZ for a in task.context["anchors"]]),
                0, len(data["time_s"])-1).astype(np.int32)
        arrays.append(data)
        pos = data["box_pos_world"][-1]-indices[i].offset
        target_height = ep.layout["target_height"] if ep.layout else C.SUPPORT_Z
        box_half_height = ep.size[2]/2
        if ep.layout and ep.layout.get("place_orientation") == "flange_down":
            Rbox = np.empty(9)
            mujoco.mju_quat2Mat(Rbox, data["box_quat_world"][-1].astype(float))
            box_half_height = np.abs(Rbox.reshape(3, 3)[2])@(np.asarray(ep.size)/2)
        placed = (unloaded_replay is None and np.linalg.norm(pos[:2]-task.target) < .1 and
                  abs(pos[2]-(target_height+box_half_height)) < .03 and not task.dropped and task.lifted)
        metadata.append({"episode": ep.to_dict(), "robot_config": robots[i].to_dict(), "events": task.events,
                         "q_start": task.q_start.tolist(), "complete": task.finished and not stopped,
                         "context": getattr(task, "context", None),
                         "lifted": task.lifted, "dropped": task.dropped, "slipped": slipped[i], "placed": bool(placed),
                         "result": ("unloaded" if unloaded_replay is not None else "context" if context_only
                                    else "grasp_failed" if not task.lifted
                                    else "dropped" if task.dropped else "placed" if placed else "placement_failed"),
                         "stats": {"frames": len(data["time_s"]),
                                   "max_closure_err_Nm": float(np.max(np.abs(data["closure_err"]))),
                                   "max_wrench_projection_err_Nm": float(np.max(np.abs(data["wrench_projection_err"]))),
                                   "max_force_N": float(np.max(np.linalg.norm(data["wrench_tool_flange"][:, :3], axis=1))),
                                   "max_moment_Nm": float(np.max(np.linalg.norm(data["wrench_tool_flange"][:, 3:], axis=1))),
                                   "invalid_fraction": float(np.mean(~data["valid"])),
                                   "saturated_fraction": float(np.mean(data["torque_saturated"]))}})
    return arrays, {"robots": metadata, "stopped_by_user": stopped,
                    "simulation_s": steps_done*C.DT, "wall_s": time.monotonic()-started}

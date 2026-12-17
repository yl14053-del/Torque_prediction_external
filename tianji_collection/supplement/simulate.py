"""Execute and qualify supplemental trajectories before they can be committed."""

from collections import defaultdict
from dataclasses import asdict

import mujoco
import numpy as np

from .. import config as C
from ..labels import Contacts, Labels
from ..model import build
from ..runner import LiftMonitor, apply_servo
from . import LOADED
from .paths import HISTORY, plan


def motion_stats(position, continuous):
    speed = np.linalg.norm(np.gradient(position.astype(float), axis=0), axis=1) * C.SAMPLE_HZ
    moving = speed >= .01
    boundaries = np.flatnonzero(np.diff(np.r_[False, ~moving, False].astype(int)))
    longest = int(np.max(boundaries[1::2] - boundaries[::2], initial=0))
    if continuous and (longest >= .2 * C.SAMPLE_HZ or moving.mean() < .9):
        raise ValueError("loaded trajectory stopped or moved too slowly")
    return dict(moving_fraction=float(moving.mean()), longest_pause_s=longest / C.SAMPLE_HZ,
                tcp_speed_p95_m_s=float(np.percentile(speed, 95)))


def simulate(params, slot, attempt):
    path = plan(slot, attempt)
    task, ref = path.task, path.ref
    model, robot = build(task, params)
    data = mujoco.MjData(model)
    data.qpos[robot.qpos] = ref.q[0]
    mujoco.mj_forward(model, data)
    labels = Labels(model, robot)
    gravity = model.opt.gravity / np.linalg.norm(model.opt.gravity)
    base = data.site_xmat[robot.base].reshape(3, 3).copy()
    chassis = data.xmat[robot.chassis].reshape(3, 3).copy()
    integral = np.zeros(len(robot.dof))
    stride = round(1. / (params.command_hz * C.DT))
    start = path.first - HISTORY
    continuous = slot.kind in LOADED
    records = defaultdict(list)
    touch_steps = 0
    displacement = 0.
    lift = LiftMonitor()
    if robot.obstacle >= 0:
        initial = data.xpos[robot.obstacle].copy()
    for step in range(len(ref.q)):
        mujoco.mj_step1(model, data)
        issued = step // stride * stride
        servo = max(0, (step - params.delay_steps) // stride * stride)
        save = step >= start and step % C.STRIDE == 0
        if save:
            position, velocity = data.qpos.copy(), data.qvel.copy()
        apply_servo(model, data, robot, ref, servo, integral, params)
        mujoco.mj_step2(model, data)
        contacts = Contacts(model, data, robot)
        if contacts.internal.any() or contacts.link.any() or contacts.arm_obstacle.any():
            raise ValueError("unexpected arm or self contact")
        if contacts.tool_support:
            if slot.kind != "press" or ref.phase[servo] not in (C.Phase.PUSH, C.Phase.RETRACT):
                raise ValueError("unexpected tool contact with support")
            bodies = model.geom_bodyid[data.contact.geom[contacts.tool]]
            if not (np.isin(bodies, robot.finger_bodies).any(axis=1)
                    & (bodies == model.body("push_shelf").id).any(axis=1)).all():
                raise ValueError("press outside finger pads or target surface")
            touch_steps += 1
        if robot.obstacle >= 0:
            touch_steps += int(contacts.tool_obstacle.any())
            displacement = max(displacement, float(data.xpos[robot.obstacle, 0] - initial[0]))
        if task.cube_present:
            if ref.phase[servo] in (C.Phase.LIFT, C.Phase.LATERAL_TRANSFER):
                bottom = data.xpos[robot.cube, 2] - C.CUBE_HALF * np.abs(data.xmat[robot.cube, 6:9]).sum()
                reason = lift.update(ref.phase[servo], contacts.held, contacts.cube_supported,
                                     bottom > task.support_z)
                if reason:
                    raise ValueError(reason)
            if continuous and step >= start and (not lift.lifted or not contacts.held or contacts.cube_supported):
                raise ValueError("continuous grasp interrupted")
        if not save:
            continue
        frame = labels.compute(data, position, velocity, contacts)
        if frame["limit_active"] or frame["torque_saturated"]:
            raise ValueError("joint limit or motor saturation")
        if step < path.first and not continuous and frame["ext_tool_active"]:
            raise ValueError("contact in unloaded history")
        frame.update(time_s=(step - path.first) * C.DT, valid=True, tool_support_contact=contacts.tool_support,
                     task_phase=int(ref.phase[issued]), servo_phase=int(ref.phase[servo]),
                     q_cmd=ref.q[issued], q_cmd_servo=ref.q[servo],
                     qd_cmd=ref.qd[issued], qd_cmd_servo=ref.qd[servo], gripper_cmd=ref.grip[issued])
        for key, value in frame.items():
            records[key].append(value)
    if slot.kind in ("press", "push") and touch_steps * C.DT < .05:
        raise ValueError("insufficient physical contact")
    if slot.kind == "push" and displacement <= .005:
        raise ValueError("obstacle not pushed")
    if task.cube_present and not lift.lifted:
        raise ValueError("no lift")

    arrays = {}
    for key, values in records.items():
        array = np.asarray(values)
        dtype = bool if array.dtype == bool else np.int16 if key.endswith("phase") else np.float32
        arrays[key] = array.astype(dtype)
    first = HISTORY // C.STRIDE
    arrays.update(task_start_frame=np.asarray(first, np.int32), loaded_history=np.asarray(continuous),
                  cube_present=np.asarray(task.cube_present), obstacle_present=np.asarray(robot.obstacle >= 0),
                  tau_max=C.TAU_MAX.astype(np.float32), qd_max=C.QD_MAX.astype(np.float32),
                  gravity_dir_world=gravity.astype(np.float32), gravity_dir_base=(gravity @ base).astype(np.float32),
                  gravity_dir_chassis=(gravity @ chassis).astype(np.float32), base_rotation_world=base.astype(np.float32))
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("non-finite recording")
    closure = float(np.abs(arrays["closure_err"]).max())
    projection = float(np.abs(arrays["wrench_projection_err"]).max())
    if max(closure, projection) > .001:
        raise ValueError("force balance failed")
    motion = arrays["tcp_pos_world"][0 if continuous else first:]
    stats = motion_stats(motion, continuous)
    if slot.kind == "fast" and not .2 <= stats["tcp_speed_p95_m_s"] <= .45:
        raise ValueError("fast trajectory outside the speed band")
    stats.update(frames=len(arrays["q"]), contact_s=touch_steps * C.DT,
                 max_obstacle_forward_m=displacement, max_closure_err_Nm=closure,
                 max_wrench_projection_err_Nm=projection, saturated_frames=0,
                 outcome=dict(lifted=lift.lifted, placed=False, pushed=displacement > .005,
                              dropped=False, intentional_drop=False, transferred=lift.lifted))
    return arrays, dict(configuration=asdict(params), context=None, stats=stats,
                        task=dict(**asdict(task), cube_mass_kg=task.cube_mass),
                        slot=asdict(slot), attempt=attempt)

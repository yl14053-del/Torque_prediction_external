"""Execute one complete simulation and return synchronized training arrays."""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
import time

import mujoco
import numpy as np

from . import config as C
from .config import Phase
from .labels import Contacts, Labels
from .model import build
from .trajectory import Planner

LIFT_CONFIRM_STEPS = round(.050 / C.DT)
GRIP_LOSS_STEPS = round(.020 / C.DT)


@dataclass
class LiftMonitor:
    """Confirm a sustained, unsupported grasp at the physics rate."""

    stable_steps: int = 0
    lost_steps: int = 0
    lifted: bool = False
    dropped: bool = False

    def update(self, phase: Phase, held: bool, supported: bool, clear: bool) -> str | None:
        if phase in (Phase.LIFT, Phase.HOLD_PAYLOAD):
            self.stable_steps = self.stable_steps + 1 if held and not supported and clear else 0
            if self.stable_steps >= LIFT_CONFIRM_STEPS:
                self.lifted = True
        elif not self.lifted:
            # Allow the existing hold to finish before deciding the lift failed.
            return "cube was not lifted"
        if self.lifted:
            self.lost_steps = 0 if held else self.lost_steps + 1
            if self.lost_steps >= GRIP_LOSS_STEPS or (supported and not held):
                self.dropped = True
                return "cube dropped before placement"
            if supported:
                return "cube contacted support during transport"
        return None


@lru_cache(maxsize=1)
def planning_model():
    return build()


@lru_cache(maxsize=32)
def reference(task, context):
    model, index = build(task, planning=True) if task and task.stand_height else planning_model()
    planner = Planner(model, index)
    return planner.context(context) if context else planner.episode(task)


def planned_task(task):
    # Match the reference across obstacle masses and with or without the cube.
    return replace(task, cube_density=C.CUBE_DENSITIES[0], cube_present=True,
                   obstacle_mass=1. if task.stand_height else 0.)


def select_horizontal_task(index, obstacle_yaws, seed, drop_probability=C.POSITIVE_Y_DROP_PROBABILITY):
    for trial in range(16):
        task = C.horizontal_task_for(index, obstacle_yaws, seed, trial)
        try:
            reference(planned_task(task), None)
        except ValueError as exc:
            last_error = exc
        else:
            break
    else:
        raise ValueError(f"no collision-free reference for episode {index} after 16 layouts: {last_error}")

    sampled_drop = C.sample_transfer_drop(index, seed, drop_probability)
    lateral_trials = 2 * C.LATERAL_TRIALS_PER_SIDE
    for trial in range(lateral_trials):
        target = C.sample_transfer_y(task.pick_y, index, seed, trial)
        pitch = C.sample_transfer_pitch(index, seed, trial) if target < task.pick_y else 0.
        drop_fraction = None
        if target > task.pick_y and sampled_drop is not None:
            # Move the cube's centre past the pickup stand before opening.
            drop_fraction = min(1., max(sampled_drop, C.POSITIVE_Y_DROP_MIN_TRAVEL_M / (target - task.pick_y)))
        offsets = C.PITCH_RETRACT_OFFSETS_M if pitch else (0.,)
        for offset in offsets:
            lateral = replace(task, transfer_y=target, transfer_pitch_deg=pitch, transfer_x_offset_m=offset,
                              drop_fraction=drop_fraction)
            try:
                reference(planned_task(lateral), None)
            except ValueError as exc:
                last_error = exc
            else:
                return lateral
    raise ValueError(f"no collision-free lateral target for episode {index} after {lateral_trials} samples: {last_error}")


def apply_servo(model, d, r, ref, actual_index, integral, params):
    position_error = ref.q[actual_index] - d.qpos[r.qpos]
    velocity_error = ref.qd[actual_index] - d.qvel[r.dof]
    kp, kd = C.KP * params.gain_scale, C.KD * params.damping_scale
    ki = kp * .35
    bound = .07 * C.TAU_MAX / ki
    integral[:] = np.clip(integral + position_error * C.DT, -bound, bound)
    ctrl = kp * position_error + kd * velocity_error + ki * integral + d.qfrc_bias[r.dof]
    d.ctrl[r.motor] = np.clip(ctrl, -C.TAU_MAX, C.TAU_MAX)
    d.ctrl[r.grip] = ref.grip[actual_index]


def run(params, task=None, context=None, *, render=False):
    geometry = planned_task(task) if task else None
    ref = reference(geometry, context)
    m, r = build(task, params)
    d = mujoco.MjData(m)
    d.qpos[r.qpos] = ref.q[0]
    mujoco.mj_forward(m, d)
    labels = Labels(m, r)
    records = defaultdict(list)
    gravity = m.opt.gravity / np.linalg.norm(m.opt.gravity)
    base_rotation = d.site_xmat[r.base].reshape(3, 3).copy()
    chassis_rotation = d.xmat[r.chassis].reshape(3, 3).copy()
    obs_initial = d.xpos[r.obstacle].copy() if r.obstacle >= 0 else np.zeros(3)
    settle = round(C.SETTLE_S / C.DT)
    stride = round(1. / (params.command_hz * C.DT))
    integral = np.zeros(7)
    events = {}
    outcome = {
        "lifted": False, "dropped": False, "intentional_drop": False, "placed": False, "pushed": False,
        "forward_reached": False, "transferred": False,
    }
    obstacle_motion = 0.
    obstacle_forward = 0.
    tcp_forward = 0.
    lateral_pitch = None
    release_z = None
    lift = LiftMonitor()
    if render:
        from mujoco.viewer import launch_passive
        view = launch_passive(m, d)
    else:
        view = nullcontext(None)

    with view as window:
        if window:
            with window.lock():
                window.cam.lookat[:] = [.43, -.28, .95]
                window.cam.distance = 2.3
                window.cam.azimuth = 135.
                window.cam.elevation = -18.
                window.opt.geomgroup[3] = 0
        start = time.monotonic()
        for k in range(len(ref.phase)):
            if window and not window.is_running():
                raise KeyboardInterrupt
            mujoco.mj_step1(m, d)
            issued = k // stride * stride
            servo = max(0, (k - params.delay_steps) // stride * stride)
            q, qd = d.qpos.copy(), d.qvel.copy()
            apply_servo(m, d, r, ref, servo, integral, params)
            mujoco.mj_step2(m, d)
            phase = Phase(ref.phase[issued])
            servo_phase = Phase(ref.phase[servo])
            t = (k - settle) * C.DT
            contacts = Contacts(m, d, r)
            if (k < settle or context) and (contacts.internal.any() or contacts.tool.any() or contacts.link.any()):
                raise ValueError(f"unexpected contact in settle or context at {t:.3f} s")
            if contacts.internal.any():
                first = int(np.flatnonzero(contacts.internal)[0])
                pair = [m.body(int(b)).name for b in m.geom_bodyid[d.contact[first].geom]]
                events.setdefault("self_collision_s", t)
                outcome["abort_reason"] = f"self collision: {' / '.join(pair)}"
            if contacts.cube_obstacle.any():
                events.setdefault("cube_obstacle_contact_s", t)
            if contacts.tool_obstacle.any():
                events.setdefault("tool_obstacle_contact_s", t)
            if contacts.arm_obstacle.any():
                events.setdefault("robot_obstacle_contact_s", t)
                outcome.setdefault("abort_reason", "arm or wrist contact with obstacle")
            if task is not None and task.stand_height and contacts.link.any():
                outcome.setdefault("abort_reason", "unexpected arm or wrist contact")
            if r.obstacle >= 0:
                delta = d.xpos[r.obstacle, :2] - obs_initial[:2]
                obstacle_motion = max(obstacle_motion, np.linalg.norm(delta))
                obstacle_forward = max(obstacle_forward, delta[0])
            if task is not None and task.stand_height and servo_phase in (Phase.PUSH, Phase.HOLD_PUSH):
                tcp_x = d.site_xpos[r.tcp, 0]
                tcp_forward = max(tcp_forward, tcp_x - task.pick_x)
                if servo_phase == Phase.HOLD_PUSH and abs(tcp_x - task.forward_x) <= .005:
                    outcome["forward_reached"] = True
                    events.setdefault("forward_target_reached_s", t)
            if r.cube >= 0:
                cube_z = d.xpos[r.cube, 2]
                if release_z is None and servo_phase in (Phase.DROP_LATERAL, Phase.HOLD_DROP):
                    if contacts.held:
                        release_z = cube_z
                        events["intentional_release_s"] = t
                    else:
                        outcome["dropped"] = True
                        events.setdefault("drop_s", t)
                        outcome.setdefault("abort_reason", "cube lost before the planned release")
                elif release_z is None and (
                    Phase.LIFT <= servo_phase <= Phase.RETRACT or servo_phase in C.LATERAL_PHASES
                ):
                    # Project the oriented box onto world Z to check its lowest corner.
                    bottom = cube_z - C.CUBE_HALF * np.abs(d.xmat[r.cube, 6:9]).sum()
                    reason = lift.update(servo_phase, contacts.held, contacts.cube_supported,
                                         bottom > task.support_z)
                    if lift.lifted and not outcome["lifted"]:
                        outcome["lifted"] = True
                        events["lift_s"] = t
                    if contacts.tool_support:
                        outcome.setdefault("abort_reason", "gripper contacted support during transport")
                    if reason:
                        outcome.setdefault("abort_reason", reason)
                        if lift.dropped:
                            outcome["dropped"] = True
                            events.setdefault("drop_s", t)
                if (release_z is not None and not outcome["dropped"] and not contacts.held
                        and cube_z <= release_z - .02):
                    outcome["dropped"] = True
                    outcome["intentional_drop"] = True
                    events["drop_s"] = t
                if (release_z is not None and servo_phase == Phase.LATERAL_RETURN
                        and not outcome["intentional_drop"]):
                    outcome.setdefault("abort_reason", "cube did not fall after the planned release")
                if task.transfer_y is not None and servo_phase == Phase.HOLD_LATERAL and contacts.held:
                    approach = -d.site_xmat[r.tcp].reshape(3, 3)[:, 1]
                    lateral_pitch = float(np.rad2deg(np.arctan2(-approach[2], approach[0])))
                    if (abs(d.xpos[r.cube, 1] - task.transfer_y) <= .012
                            and abs(lateral_pitch - task.transfer_pitch_deg) <= 4.):
                        outcome["transferred"] = True
                        events.setdefault("lateral_target_reached_s", t)
            if k % C.STRIDE == 0 and (not context or k >= settle):
                frame = labels.compute(d, q, qd, contacts)
                if context and frame["limit_active"]:
                    raise ValueError(f"joint or wrist limit during context at {t:.3f} s")
                frame.update({
                    "time_s": t, "task_phase": int(phase), "servo_phase": int(servo_phase),
                    "q_cmd": ref.q[issued], "q_cmd_servo": ref.q[servo],
                    "qd_cmd": ref.qd[issued], "qd_cmd_servo": ref.qd[servo],
                    "gripper_cmd": float(ref.grip[issued]),
                    "valid": not (frame["limit_active"] or frame["self_collision"]
                                  or frame["ext_link_active"] or frame["arm_obstacle_contact"]),
                })
                for key, value in frame.items():
                    records[key].append(value)
            if window and k % 17 == 0:
                window.sync()
                pause = start + k * C.DT - time.monotonic()
                if pause > 0:
                    time.sleep(pause)
            if "abort_reason" in outcome:
                if k < settle:
                    raise ValueError(outcome["abort_reason"])
                events["abort_s"] = t
                break

    arrays = {}
    for name, values in records.items():
        a = np.asarray(values)
        dtype = bool if a.dtype == bool else np.int16 if name.endswith("phase") else np.float32
        arrays[name] = a.astype(dtype)
    if not records or any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("empty or non-finite simulation record")
    arrays.update({
        "tau_max": C.TAU_MAX.astype(np.float32), "qd_max": C.QD_MAX.astype(np.float32),
        "gravity_dir_world": gravity.astype(np.float32),
        "gravity_dir_base": (gravity @ base_rotation).astype(np.float32),
        "gravity_dir_chassis": (gravity @ chassis_rotation).astype(np.float32),
        "base_rotation_world": base_rotation.astype(np.float32),
    })
    if context:
        if ref.anchors is not None:
            arrays["context_anchor_frames"] = ref.anchors
    else:
        indices = np.flatnonzero(arrays["task_phase"] > 0)
        if not len(indices):
            raise ValueError("episode stopped before the first task sample")
        arrays["task_start_frame"] = np.asarray(indices[0], np.int32)
        arrays["cube_present"] = np.asarray(r.cube >= 0)
        arrays["obstacle_present"] = np.asarray(task.obstacle_mass > 0)
        outcome["pushed"] = bool("cube_obstacle_contact_s" in events and obstacle_forward > .005)
        if r.cube >= 0 and "abort_reason" not in outcome:
            pos = d.xpos[r.cube]
            outcome["placed"] = bool(outcome["lifted"] and not outcome["dropped"]
                                     and abs(pos[2] - (task.support_z + C.CUBE_HALF)) < .015
                                     and np.linalg.norm(pos[:2] - task.pick_xy) < (.023 if task.stand_height else .035))
    closure = float(np.abs(arrays["closure_err"]).max())
    projection = float(np.abs(arrays["wrench_projection_err"]).max())
    if closure > .001 or projection > .001:
        raise ValueError(f"force balance failed: closure={closure:.4g}, projection={projection:.4g} Nm")
    return arrays, {
        "events": events, "outcome": outcome,
        "frames": int(len(arrays["q"])), "max_closure_err_Nm": closure,
        "max_wrench_projection_err_Nm": projection, "max_obstacle_displacement_m": float(obstacle_motion),
        "max_obstacle_forward_m": float(obstacle_forward),
        "max_tcp_forward_m": float(tcp_forward), "lateral_pitch_actual_deg": lateral_pitch,
        "max_cube_push_force_N": float(np.linalg.norm(arrays["force_cube_on_obstacle_world"], axis=1).max()),
        "saturated_frames": int(arrays["torque_saturated"].sum()),
    }

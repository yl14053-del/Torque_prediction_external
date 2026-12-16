"""Plot a saved torque prediction against its source trajectory."""

import argparse
import json
import sys
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def aligned_frames(pred, source_time):
    frame, time = pred["frame_index"], pred["time_s"]
    if (frame.ndim != 1 or frame.size == 0 or frame.dtype.kind not in "iu"
            or np.any(frame < 0) or np.any(frame >= len(source_time))
            or not np.array_equal(time, source_time[frame]) or not np.all(np.diff(time) > 0)):
        raise ValueError("Prediction frame indices and timestamps must match the source trajectory in time order")
    return frame, time


@lru_cache(maxsize=1)
def tianji_flange():
    from tianji_collection.model import build

    model, index = build()
    return model, index.flange


def flange_jacobians(robot, poses):
    """Flange-origin geometric Jacobians, with both row blocks expressed in flange axes."""
    import mujoco
    from torque_estimation.normalization import robot_type

    if robot_type(robot) == "tianji":
        model, site = tianji_flange()
    else:
        model = mujoco.MjModel.from_xml_path(str(ROOT / robot["xml"]))
        site = model.site(robot["ft_site"]).id
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in robot["joints"]]
    qadr, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    jp, jr = np.empty((3, model.nv)), np.empty((3, model.nv))
    jac = np.empty((len(poses), 6, len(joints)))
    for i, q in enumerate(poses):
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jp, jr, site)
        world_to_flange = data.site_xmat[site].reshape(3, 3).T
        jac[i, :3] = world_to_flange @ jp[:, dofs]
        jac[i, 3:] = world_to_flange @ jr[:, dofs]
    return jac


def rotation_matrices(quaternions):
    """Convert recorded wxyz quaternions to local-to-world rotations."""
    q = np.asarray(quaternions, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if not (np.isfinite(norms) & (norms > 0)).all():
        raise ValueError("flange and base quaternions must be finite and nonzero")
    w, x, y, z = (q / norms).T
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), axis=-1).reshape(-1, 3, 3)


def recorded_flange_jacobians(source, frame):
    """Reconstruct EVT's arm Jacobian at the flange from recorded geometry."""
    base_rotation = rotation_matrices(source["base_quat_world"][frame])
    flange_rotation = rotation_matrices(source["flange_quat_world"][frame])
    base_to_flange = base_rotation.swapaxes(-1, -2) @ flange_rotation
    flange_offset_world = source["flange_pos_world"][frame].astype(np.float64) - source["base_pos_world"][frame]
    flange_position_base = flange_offset_world[:, None, :] @ base_rotation
    axes = source["joint_axis_base"][frame]
    levers = flange_position_base - source["joint_pos_base"][frame]
    linear = np.cross(axes, levers) @ base_to_flange
    angular = axes @ base_to_flange
    return np.concatenate((linear, angular), axis=-1).swapaxes(-1, -2)


def predict_flange_wrench(source, frame, tool_nm, robot=None):
    """Invert predicted tool torque using the same damping for EVT and UR10e."""
    import torch
    from torque_estimation.data import EVT_POSITION_SCALE_M, arm_reach
    from torque_estimation.model import flange_wrench

    if robot is None:
        jacobian = recorded_flange_jacobians(source, frame)
        reach = EVT_POSITION_SCALE_M
    else:
        jacobian = flange_jacobians(robot, source["q"][frame])
        reach = arm_reach(robot, None)
    wrench, singular = flange_wrench(torch.from_numpy(tool_nm).double(), torch.from_numpy(jacobian), reach)
    return wrench.numpy(), singular[:, -1].numpy()


def plot_prediction(trajectory: Path, prediction: Path, external_force: bool | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with np.load(prediction, allow_pickle=False) as pred, np.load(trajectory, allow_pickle=False) as src:
        frame, time = aligned_frames(pred, src["time_s"])
        keys = tuple(k for k in ("tau_motor", "tau_ext", "tau_ext_tool") if k in pred)
        values = {k: pred[k] for k in keys}
        truth = {k: src[k][frame] for k in keys if k in src}
        metric_mask = pred["valid_mask"].astype(bool) if "valid_mask" in pred else np.ones(len(frame), bool)
        if metric_mask.shape != (len(frame),) or not metric_mask.any():
            raise ValueError("valid_mask must select at least one prediction frame")
        masked_metrics = "valid_mask" in pred
        if "tau_ext" in values and "tau_ext" not in truth and "tau_ext_tool" in truth and "tau_ext_link" in src:
            truth["tau_ext"] = truth["tau_ext_tool"] + src["tau_ext_link"][frame]
        parameters = next((p / "parameters.json" for p in trajectory.resolve().parents
                           if (p / "parameters.json").is_file()), trajectory.parent.parent / "parameters.json")
        evt = "contact_tool_box" in src
        if external_force is None:
            external_force = (evt or "wrench_tool_flange" in pred
                              or ("q" in src and parameters.is_file() and find_spec("mujoco") is not None))
        if external_force:
            if "wrench_tool_flange" in pred:
                values["force"] = pred["wrench_tool_flange"][:, :3]
            else:
                robot = None if evt else json.loads(parameters.read_text())["config"]["robot"]
                wrench, _ = predict_flange_wrench(src, frame, values["tau_ext_tool"], robot)
                values["force"] = wrench[:, :3]
            if "wrench_tool_flange" in src:
                truth["force"] = src["wrench_tool_flange"][frame, :3]
        contact = None
        if "contact_mask" in pred:
            contact = pred["contact_mask"].astype(bool)
        elif "ext_tool_active" in src and "ext_link_active" in src:
            contact = (src["ext_tool_active"] | src["ext_link_active"])[frame]
        states = None
        if "task_state_probability" in pred:
            from torque_estimation.task_states import TASK_STATES, TASK_STATE_FIELDS

            probability, decision = pred["task_state_probability"], pred["task_state"]
            if (tuple(pred["task_state_names"]) != TASK_STATES or probability.shape != (len(frame), len(TASK_STATES))
                    or decision.shape != probability.shape):
                raise ValueError("task state predictions must match the trajectory frames and label order")
            states = [(name, probability[:, i], decision[:, i], src[field][frame] if field in src else None)
                      for i, (name, field) in enumerate(zip(TASK_STATES, TASK_STATE_FIELDS))]
        config = trajectory.parent.parent.name if trajectory.parent.name == "episodes" else trajectory.parent.name

    panels = [("tau_motor", "Motor torque")]
    if "tau_ext" in values:
        panels.append(("tau_ext", "Total external torque"))
    elif external_force:
        panels.append(("tau_ext_tool", "Tool external torque"))
    panels.append(("force", "External force at flange") if external_force
                  else ("tau_ext_tool", "Tool external torque"))
    n_joints = values["tau_motor"].shape[1]
    height = 2.6 + 1.55 * n_joints + (4.0 if states else 0)
    fig = plt.figure(figsize=(14 if len(panels) == 3 else 10, height))
    columns = fig.add_gridspec(1, len(panels), left=0.075, right=0.985,
                              top=1 - 1.7 / height, bottom=0.30 if states else 0.075, wspace=0.27)
    heading = "Joint torques and external force" if external_force else "Joint torque predictions"
    fig.suptitle(heading, x=0.075, y=0.985, ha="left", fontsize=19)
    fig.text(0.075, 1 - 0.62 / height, f"{config} / {trajectory.stem}", color="#495569")
    blue, orange, shade = "#155477", "#c64e20", "#e0efe8"
    handles = [Line2D([], [], color=orange, ls="--", label="Prediction")]
    if truth:
        handles.insert(0, Line2D([], [], color=blue, label="Simulation"))
    if contact is not None:
        handles.append(Patch(facecolor=shade, label="External contact"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 1 - 0.75 / height),
               frameon=False, ncol=len(handles))

    shared_time = None
    for col, (key, title) in enumerate(panels):
        estimate, target = values[key], truth.get(key)
        unit = "N" if key == "force" else "N·m"
        if target is not None:
            mae = np.abs(estimate[metric_mask] - target[metric_mask]).mean()
            title += f"\nMAE {mae:.3f} {unit}"
        rows = columns[col].subgridspec(estimate.shape[1], 1, hspace=0.20)
        for j in range(estimate.shape[1]):
            ax = fig.add_subplot(rows[j], sharex=shared_time)
            if shared_time is None:
                shared_time = ax
            if j == 0:
                ax.set_title(title, fontsize=11)
            ax.tick_params(labelbottom=j == estimate.shape[1] - 1)
            if contact is not None:
                ax.fill_between(time, 0, contact.astype(float), step="post",
                                transform=ax.get_xaxis_transform(), color=shade, linewidth=0)
            if target is not None:
                ax.plot(time, target[:, j], color=blue, lw=1.2)
            ax.plot(time, estimate[:, j], color=orange, ls="--", lw=1.0)
            ax.grid(axis="y", color="#ced5da", lw=0.5, alpha=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(x=0.01)
            if col == 0:
                ax.set_ylabel(f"J{j + 1}\n(N·m)")
            if key == "force":
                ax.set_ylabel(f"F{'xyz'[j]} (N)")
    if states:
        from torque_estimation.task_states import STATE_THRESHOLD
        from torque_estimation.task_validation import first_positive

        rows = fig.add_gridspec(len(states), 1, left=0.075, right=0.985, bottom=0.075, top=0.25, hspace=0.2)
        for i, (name, probability, decision, target) in enumerate(states):
            ax = fig.add_subplot(rows[i], sharex=shared_time)
            if target is not None:
                ax.step(time, target, where="post", color=blue, lw=1.2, label="Recorded state")
                recorded_event = first_positive(target.astype(bool) & metric_mask)
                if recorded_event is not None:
                    ax.axvline(time[recorded_event], lw=0.8, color=blue, ls=":", label="Recorded onset")
            ax.plot(time, probability, color=orange, lw=1.1, label="Predicted probability")
            predicted_event = first_positive(decision & metric_mask)
            if predicted_event is not None:
                ax.axvline(time[predicted_event], lw=0.8, color=orange, ls=":", label="Predicted onset")
            ax.axhline(STATE_THRESHOLD, color="#94a0aa", lw=0.7, ls="--")
            ax.set(ylabel=name, ylim=(-0.08, 1.08), yticks=[0, 0.5, 1])
            ax.tick_params(labelbottom=i == len(states) - 1)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title("Task state probabilities and first events", loc="left", fontsize=11)
                ax.legend(loc="upper right", frameon=False, ncol=4, fontsize=8)
    fig.supxlabel("Trajectory time (s)", y=0.026, fontsize=11)
    if masked_metrics:
        fig.text(0.075, 0.008, "MAE: valid task frames; excludes idle padding, joint limits and self collision.",
                 fontsize=8, color="#495569")
    output = prediction.with_suffix(".png")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--external-force", action=argparse.BooleanOptionalAction, default=None,
                        help="show flange-frame Fx, Fy, Fz (default for EVT and MuJoCo collector runs); "
                             "use --no-external-force to show tool joint torques")
    args = parser.parse_args()
    print(plot_prediction(args.trajectory, args.prediction, args.external_force))

#!/usr/bin/env python3
"""Audit saved swaps, decompose their errors, and test fixed swaps on unused scenes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from torque_estimation.data import model_features
from torque_estimation.model_loading import model_from_checkpoint

OUTPUTS = ("motor", "tool")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load_source(path):
    with np.load(path) as data:
        return {name: data[name] for name in (
            "time_s", "task_phase", "limit_active", "self_collision", "ext_tool_active", "ext_link_active",
            "tau_motor", "tau_ext_tool", "joint_axis_base", "joint_pos_base", "q_cmd", "q", "qd",
            "tau_rigid_nominal", "tau_max", "qd_max", "gravity_dir_base", "cube_in_hand")}


def masks(data, index):
    phase = data["task_phase"][index]
    valid = ((phase > 0) & (phase != 99) & ~data["limit_active"][index].astype(bool)
             & ~data["self_collision"][index].astype(bool))
    contact = data["ext_tool_active"][index].astype(bool) | data["ext_link_active"][index].astype(bool)
    return dict(all=valid, contact=valid & contact, free=valid & ~contact)


def stats(error):
    loss = np.where(np.abs(error) < 1, 0.5 * error ** 2, np.abs(error) - 0.5)
    return dict(frames=len(error), mae_nm=dict(zip(OUTPUTS, np.abs(error).mean((0, 1)).tolist())),
                bias_per_joint_nm=error.mean(0).T.tolist(),
                mae_per_joint_nm=np.abs(error).mean(0).T.tolist(),
                rmse_nm=dict(zip(OUTPUTS, np.sqrt((error ** 2).mean((0, 1))).tolist())),
                loss_nm=float(loss.mean()))


def paired(e0, e1):
    delta = e1 - e0
    mean_delta = delta.mean(0)
    cross = 2 * (e0 * delta).mean((0, 1))
    size = (delta ** 2).mean((0, 1))
    correlation = []
    for j in range(delta.shape[1]):
        a, b = delta[:, j, 0], delta[:, j, 1]
        correlation.append(float(np.corrcoef(a, b)[0, 1]) if min(a.std(), b.std()) > 1e-10 else None)
    return dict(matched=stats(e0), swapped=stats(e1),
                gain_nm=(np.abs(e0).mean((0, 1)) - np.abs(e1).mean((0, 1))).tolist(),
                gain_per_joint_nm=(np.abs(e0).mean(0) - np.abs(e1).mean(0)).T.tolist(),
                prediction_mean_shift_nm=mean_delta.T.tolist(),
                mean_shift_only_mae_nm=np.abs(e0 + mean_delta).mean((0, 1)).tolist(),
                mean_shift_only_mae_per_joint_nm=np.abs(e0 + mean_delta).mean(0).T.tolist(),
                fraction_joint_frames_improved=(np.abs(e1) < np.abs(e0)).mean((0, 1)).tolist(),
                motor_tool_prediction_delta_correlation_per_joint=correlation,
                motor_plus_tool_error_mae_nm=[float(np.abs(e.sum(-1)).mean()) for e in (e0, e1)],
                delta_sum_rms_over_individual_rms=float(
                    np.sqrt((delta.sum(-1) ** 2).mean()) /
                    max(np.sqrt((delta[:, :, 0] ** 2).mean()) + np.sqrt((delta[:, :, 1] ** 2).mean()), 1e-12)),
                mse_identity=dict(cross_term=cross.tolist(), shift_squared=size.tolist(),
                                  total_change=(cross + size).tolist()))


@torch.inference_mode()
def encode(model, ckpt, data):
    end = int(np.flatnonzero(data["task_phase"] != 0)[0])
    for key in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
        assert not data[key][:end].any()
    features = model_features(data, 1.3, model.config, ckpt["input_torque_stats"]["ur10e"])
    return model.encode_context([torch.from_numpy(features[:end])])


@torch.inference_mode()
def predict(model, ckpt, data, codes):
    features = torch.from_numpy(model_features(data, 1.3, model.config, ckpt["input_torque_stats"]["ur10e"]))
    first = int(np.flatnonzero(data["task_phase"] != 0)[0])
    indices = np.arange(first, len(features))
    gravity = torch.from_numpy(data["gravity_dir_base"].astype(np.float32))[None]
    nominal = torch.from_numpy(data["tau_rigid_nominal"].astype(np.float32))
    rated = torch.from_numpy(data["tau_max"].astype(np.float32))
    outputs = []
    for code in codes:
        blocks = []
        for start in range(first, len(features), 128):
            stop = min(start + 128, len(features))
            z = model.predict(features[None, start - model.config.history_frames + 1:stop], code, gravity)
            decoded = model.torques_nm(z, nominal[None, start:stop], rated)
            blocks.append(torch.stack(decoded, -1)[0].numpy())
        outputs.append(np.concatenate(blocks).astype(float))
    return indices, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/torque/shared_context_20261201_213430_377475/inference/torque_5configs/context_mismatch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    original = json.loads((args.source / "results.json").read_text())
    names = original["configuration_order"]
    # Select once using ONLY the original two-scene matrix, before new-scene evaluation.
    matrix = np.asarray(original["matrices"]["all"]["motor_mae_nm"])
    swaps = {name: names[int(np.argmin(matrix[i]))] for i, name in enumerate(names)
             if int(np.argmin(matrix[i])) != i}
    protocol = dict(source=str(args.source), checkpoint=original["checkpoint"],
                    checkpoint_sha256=original["checkpoint_sha256"], chosen_motor_swaps=swaps,
                    selection_scenes=["scene_0000", "scene_0005"],
                    followup_scenes=[f"scene_{i:04d}" for i in range(10) if i not in (0, 5)],
                    followup_robot="robot_00", no_refitting=True,
                    notes=["Donor choice fixed from original motor MAE; not reselected for new scenes or tool MAE.",
                           "New trajectories share the same physical configs and calibration; this tests trajectory robustness, not new-config generalization.",
                           "Mean-shift decomposition uses errors only as a retrospective diagnostic, not a deployable calibration.",
                           "No claim of uniquely identifying a physical cause from swaps alone."],
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(args.output / "protocol.json", protocol)
    cache, cases, checks = {}, {}, []
    for case in original["cases"]:
        source = case["target_path"]
        data = cache.setdefault(source, None)
        if data is None:
            data = cache[source] = load_source(source)
        with np.load(case["prediction_path"]) as p:
            index = p["frame_index"]
            assert np.array_equal(p["time_s"], data["time_s"][index])
            value = np.stack((p["tau_motor"], p["tau_ext_tool"]), -1).astype(float)
        truth = np.stack((data["tau_motor"][index], data["tau_ext_tool"][index]), -1).astype(float)
        valid = masks(data, index)
        errors = {part: value[mask] - truth[mask] for part, mask in valid.items()}
        differences = []
        for part in valid:
            actual = stats(errors[part])
            assert actual["frames"] == case["metrics"][part]["frames"]
            for field in ("mae_nm", "rmse_nm"):
                differences.extend(abs(actual[field][o] - case["metrics"][part][field][o]) for o in OUTPUTS)
        checks.append(float(max(differences)))
        cases[case["target_config"], case["scene"], case["context_config"]] = dict(
            errors=errors, index=index, value=value,
            phase=data["task_phase"][index], valid=valid["all"], truth=truth)
    assert max(checks) < 1e-5
    report = dict(saved_metric_max_abs_difference_nm=max(checks), pairs={},
                  global_original=json.loads((args.source / "comparison_summary.json").read_text())["global"])
    for target, donor in swaps.items():
        row = dict(by_scene={}, by_subset={}, by_phase={})
        for scene in protocol["selection_scenes"]:
            own, other = cases[target, scene, target], cases[target, scene, donor]
            assert np.array_equal(own["index"], other["index"])
            row["by_scene"][scene] = {part: paired(own["errors"][part], other["errors"][part])
                                     for part in ("all", "contact", "free")}
        for part in ("all", "contact", "free"):
            errors = [np.concatenate([cases[target, scene, d]["errors"][part]
                                      for scene in protocol["selection_scenes"]]) for d in (target, donor)]
            row["by_subset"][part] = paired(*errors)
        for phase in range(1, 20):
            errors = [[], []]
            for scene in protocol["selection_scenes"]:
                for i, d in enumerate((target, donor)):
                    c = cases[target, scene, d]
                    mask = c["valid"] & (c["phase"] == phase)
                    errors[i].append((c["value"] - c["truth"])[mask])
            if sum(map(len, errors[0])):
                row["by_phase"][str(phase)] = paired(*[np.concatenate(e) for e in errors])
        report["pairs"][target + "<-" + donor] = row
    write_json(args.output / "saved_prediction_analysis.json", report)
    print(f"Verified all 50 saved predictions: max metric difference {max(checks):.3g} Nm", flush=True)

    torch.set_num_threads(4)
    ckpt = torch.load(original["checkpoint"], map_location="cpu", weights_only=True)
    assert hashlib.sha256(Path(original["checkpoint"]).read_bytes()).hexdigest() == original["checkpoint_sha256"]
    model = model_from_checkpoint(ckpt, require_shared=True).eval()
    codes = {name: encode(model, ckpt, load_source(donor["trajectory"]))
             for name, donor in original["context_donors"].items()}
    reproduction = []
    for target in ("config_2", "config_4"):
        path = original["context_donors"][target]["trajectory"]
        index, values = predict(model, ckpt, cache[path], [codes[target], codes[swaps[target]]])
        for donor, value in zip((target, swaps[target]), values):
            saved = cases[target, "scene_0000", donor]
            assert np.array_equal(index, saved["index"])
            difference = float(np.abs(value - saved["value"]).max())
            assert difference < 1e-3
            reproduction.append(dict(target=target, donor=donor, max_abs_nm=difference))
    followup = dict(reproduction_checks=reproduction, pairs={})
    for target, donor in swaps.items():
        run = Path(original["context_donors"][target]["trajectory"]).parent.parent
        row, aggregate = {}, {part: [[], []] for part in ("all", "contact", "free")}
        for scene in protocol["followup_scenes"]:
            path = run / scene / protocol["followup_robot"]
            path = path.with_suffix(".npz")
            data = load_source(path)
            index, values = predict(model, ckpt, data, [codes[target], codes[donor]])
            truth = np.stack((data["tau_motor"][index], data["tau_ext_tool"][index]), -1).astype(float)
            part_metrics = {}
            for part, mask in masks(data, index).items():
                errors = [v[mask] - truth[mask] for v in values]
                part_metrics[part] = paired(*errors)
                for i, e in enumerate(errors):
                    aggregate[part][i].append(e)
            row[scene] = part_metrics
            print(f"Additional scene {target} <- {donor}: {scene} "
                  f"motor gain {part_metrics['all']['gain_nm'][0]:+.4f} Nm", flush=True)
        followup["pairs"][target + "<-" + donor] = dict(
            scenes=row, aggregate={part: paired(*[np.concatenate(e) for e in errors])
                                   for part, errors in aggregate.items()})
    write_json(args.output / "additional_scenes.json", followup)
    print(f"Finished: {args.output}", flush=True)


if __name__ == "__main__":
    main()

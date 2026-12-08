#!/usr/bin/env python3
"""Evaluate a frozen model with crossed physical-config and equal-duration path controls."""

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

PATHS = ("recorded_original", "replayed_original", "path_plus", "path_minus")
OUTPUTS = ("motor", "tool")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_features(path, model, ckpt):
    with np.load(path) as data:
        if np.any(data["task_phase"] != 0):
            raise ValueError("context is not a clean calibration")
        for flag in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
            if data[flag].any():
                raise ValueError(f"unclean calibration: {flag}")
        return model_features(data, 1.3, model.config, ckpt["input_torque_stats"]["ur10e"])


def new_accumulator():
    return dict(frames=0, abs=np.zeros((6, 2)), square=np.zeros((6, 2)),
                bias=np.zeros((6, 2)), loss=0.0, delta_abs=np.zeros((6, 2)))


def update(acc, error, delta):
    acc["frames"] += len(error)
    acc["abs"] += np.abs(error).sum(0)
    acc["square"] += (error ** 2).sum(0)
    acc["bias"] += error.sum(0)
    acc["delta_abs"] += np.abs(delta).sum(0)
    acc["loss"] += float(np.where(np.abs(error) < 1, 0.5 * error ** 2, np.abs(error) - 0.5).sum())


def finish(acc):
    n = acc["frames"]
    if not n:
        raise ValueError("no valid task frames")
    return dict(frames=n, joint_samples=6 * n,
                mae_nm=dict(zip(OUTPUTS, (acc["abs"].sum(0) / (6 * n)).tolist())),
                rmse_nm=dict(zip(OUTPUTS, np.sqrt(acc["square"].sum(0) / (6 * n)).tolist())),
                mae_per_joint_nm=(acc["abs"] / n).T.tolist(),
                bias_per_joint_nm=(acc["bias"] / n).T.tolist(),
                prediction_change_mae_nm=dict(zip(OUTPUTS, (acc["delta_abs"].sum(0) / (6 * n)).tolist())),
                loss_nm=acc["loss"] / (12 * n))


@torch.inference_mode()
def run(args):
    protocol = json.loads((args.result / "protocol.json").read_text())
    if (args.result / "metrics.json").exists():
        raise ValueError("evaluation already exists; use a new result directory or retain the original artifacts")
    source = json.loads(Path(protocol["source"]).read_text())
    ckpt = torch.load(protocol["checkpoint"], map_location="cpu", weights_only=True)
    assert sha(protocol["checkpoint"]) == protocol["checkpoint_sha256"]
    model = model_from_checkpoint(ckpt, require_shared=True).eval()
    cfg = model.config
    torch.set_num_threads(args.threads)
    names = protocol["configs"]
    labels, bank = [], []
    input_checks = {}
    for path_name in PATHS:
        for config in names:
            path = args.result / "calibrations" / config / (path_name + ".npz")
            x = clean_features(path, model, ckpt)
            bank.append(model.encode_context([torch.from_numpy(x)])[0])
            labels.append(dict(path=path_name, donor=config))
            input_checks[path_name + "/" + config] = dict(frames=len(x), npz_sha256=sha(path),
                                                           feature_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    codes = torch.stack(bank)
    np.savez_compressed(args.result / "embeddings.npz", codes=codes.numpy())
    write_json(args.result / "embedding_labels.json", labels)
    write_json(args.result / "input_checks.json", input_checks)
    write_json(args.result / "evaluation_protocol.json", dict(
        script_sha256=sha(__file__), checkpoint_sha256=sha(protocol["checkpoint"]),
        paths=PATHS, configs=names, scenes=[f"scene_{i:04d}" for i in range(10)],
        robot="robot_00", inference_chunk=128, calibration_frames="exact original length per config",
        metrics="Valid task frames; excludes joint limits, self collision and phase 99. Contact uses tool/link activity.",
        primary_aggregation="Equal physical-config weights; each config pools its valid task frames across ten scenes.",
        extra="Also report joint-frame-weighted aggregates and all cross-config/path cells.",
        no_fit=True, threads=args.threads))
    accumulated, cases = {}, []
    reproduction = []
    original_cases = {(c["target_config"], c["scene"], c["context_config"]): c for c in source["cases"]}
    for target_index, target in enumerate(names):
        donor_path = Path(source["context_donors"][target]["trajectory"])
        run_path = donor_path.parent.parent
        config_cases = []
        for scene_index in range(10):
            scene = f"scene_{scene_index:04d}"
            trajectory = run_path / scene / "robot_00.npz"
            with np.load(trajectory) as data:
                first = int(np.flatnonzero(data["task_phase"] != 0)[0])
                features = torch.from_numpy(model_features(data, 1.3, cfg, ckpt["input_torque_stats"]["ur10e"]))
                gravity = torch.from_numpy(data["gravity_dir_base"].astype(np.float32))[None].expand(len(bank), -1)
                nominal = torch.from_numpy(data["tau_rigid_nominal"].astype(np.float32))
                truth = np.stack((data["tau_motor"][first:], data["tau_ext_tool"][first:]), -1).astype(float)
                times = data["time_s"][first:].copy()
                phases = data["task_phase"][first:]
                valid = ((phases > 0) & (phases != 99) & ~data["limit_active"][first:].astype(bool)
                         & ~data["self_collision"][first:].astype(bool))
                contact = data["ext_tool_active"][first:].astype(bool) | data["ext_link_active"][first:].astype(bool)
                masks = dict(all=valid, contact=valid & contact, free=valid & ~contact)
                rated = torch.from_numpy(data["tau_max"].astype(np.float32))
            outputs = []
            for start in range(first, len(features), 128):
                stop = min(start + 128, len(features))
                history = features[None, start - cfg.history_frames + 1:stop].expand(len(bank), -1, -1, -1)
                normalized = model.predict(history, codes, gravity)
                torques = model.torques_nm(normalized, nominal[None, start:stop], rated)
                outputs.append(torch.stack(torques, -1).numpy())
            prediction = np.concatenate(outputs, axis=1).astype(float)
            own_original = prediction[target_index]
            scene_row = dict(target=target, scene=scene, source=str(trajectory), source_sha256=sha(trajectory), contexts=[])
            for i, label in enumerate(labels):
                error, delta = prediction[i] - truth, prediction[i] - own_original
                metrics = {}
                for subset, mask in masks.items():
                    key = (target, label["donor"], label["path"], subset)
                    acc = accumulated.setdefault(key, new_accumulator())
                    update(acc, error[mask], delta[mask])
                    local = new_accumulator()
                    update(local, error[mask], delta[mask])
                    metrics[subset] = finish(local)
                scene_row["contexts"].append(dict(**label, metrics=metrics))
                # Stored original comparisons use exactly the same histories/frames.
                old = original_cases.get((target, scene, label["donor"]))
                if label["path"] == "recorded_original" and old is not None:
                    differences = []
                    for subset in masks:
                        assert metrics[subset]["frames"] == old["metrics"][subset]["frames"]
                        for output in OUTPUTS:
                            differences.append(abs(metrics[subset]["mae_nm"][output] - old["metrics"][subset]["mae_nm"][output]))
                    difference = max(differences)
                    if difference > 2e-5:
                        raise ValueError(f"saved original metrics do not reproduce: {difference}")
                    reproduction.append(dict(target=target, scene=scene, donor=label["donor"],
                                             max_mae_difference_nm=difference))
            # Keep the four same-config predictions for independent inspection.
            own_indices = [labels.index(dict(path=p, donor=target)) for p in PATHS]
            folder = args.result / "predictions" / target
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / (scene + ".npz"), frame_index=np.arange(first, len(features)),
                                time_s=times, prediction_nm=prediction[own_indices].astype(np.float32))
            cases.append(scene_row)
            config_cases.append(scene_row)
        write_json(args.result / (target + "_cases.json"), config_cases)
        print(f"Evaluated {target}: ten fixed task scenes x twenty contexts", flush=True)
    cells = []
    for (target, donor, path, subset), acc in accumulated.items():
        cells.append(dict(target=target, donor=donor, path=path, subset=subset, **finish(acc)))
    write_json(args.result / "crossed_metrics.json", cells)
    primary = {}
    for path in PATHS:
        primary[path] = {}
        for subset in ("all", "contact", "free"):
            rows = [c for c in cells if c["path"] == path and c["subset"] == subset and c["target"] == c["donor"]]
            primary[path][subset] = dict(
                mae_nm={o: float(np.mean([r["mae_nm"][o] for r in rows])) for o in OUTPUTS},
                loss_nm=float(np.mean([r["loss_nm"] for r in rows])),
                prediction_change_mae_nm={o: float(np.mean([r["prediction_change_mae_nm"][o] for r in rows])) for o in OUTPUTS},
                by_config={r["target"]: r for r in rows})
    report = dict(primary_config_balanced=primary,
                  original_saved_cases_reproduced=len(reproduction), reproduction=reproduction,
                  note="Frame-weighted per-config metrics in crossed_metrics; primary averages five physical configs equally.")
    write_json(args.result / "metrics.json", report)
    # Separate same-config path sensitivity from different-config sensitivity.
    embedding_stats = {}
    array = codes.numpy().astype(float)
    for path_index, path in enumerate(PATHS):
        within, between = [], []
        for i in range(len(names)):
            a, b = array[i], array[path_index * len(names) + i]
            within.append(np.linalg.norm(a - b, axis=-1))
            between.extend(np.linalg.norm(array[path_index * len(names) + i] - array[path_index * len(names) + j], axis=-1)
                           for j in range(i + 1, len(names)))
        embedding_stats[path] = dict(mean_same_config_path_distance_per_joint=np.mean(within, axis=0).tolist(),
                                     mean_between_config_distance_per_joint=np.mean(between, axis=0).tolist(),
                                     same_config_path_distance_per_config=np.asarray(within).tolist())
    write_json(args.result / "embedding_distances.json", embedding_stats)
    changed = [p for p, h in protocol["source_code_sha256"].items() if sha(ROOT / p) != h]
    if changed or sha(protocol["checkpoint"]) != protocol["checkpoint_sha256"]:
        raise ValueError("main code or checkpoint changed")
    write_json(args.result / "verification.json", dict(main_files_checked=len(protocol["source_code_sha256"]),
               main_files_changed=changed, checkpoint_unchanged=True, original_saved_cases_reproduced=len(reproduction),
               max_original_metric_difference_nm=max(r["max_mae_difference_nm"] for r in reproduction),
               evaluation_cases=len(cases) * len(labels), physical_configs=len(names), task_trajectories=len(cases)))
    for path in PATHS:
        print(path, primary[path]["all"]["mae_nm"], "free", primary[path]["free"]["mae_nm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())

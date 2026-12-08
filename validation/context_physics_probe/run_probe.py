#!/usr/bin/env python3
"""Freeze the current encoder and probe physical parameters with whole-config splits."""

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
from torque_estimation.data import FEATURE_NAMES, arm_reach, model_features
from torque_estimation.model_loading import model_from_checkpoint
from probe import ALPHAS, GroupedProbe, metrics

FAMILIES = ("coulomb_Nm", "viscous_Nms_per_rad", "effective_delay_ms")


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def discover(main_run, extra_root, checkpoint):
    """Ground truth comes from per-robot metadata, never nominal randomization ranges."""
    configs, records = [], []
    manifest = read_json(main_run / "parameters.json")
    train_paths = {str(Path(p).resolve()) for p in checkpoint["train_scenes"]}
    val_paths = {str(Path(p).resolve()) for p in checkpoint["val_scenes"]}

    def add_config(key, split, manifest, robot, source):
        params = robot["params"]
        dt = manifest["config"]["sim"]["dt"]
        effective = robot["servo"]["delay_steps"] * dt
        if not np.isclose(effective, round(params["delay_s"] / dt) * dt):
            raise ValueError(f"{key}: delay metadata disagree")
        config = dict(key=key, split=split, params=params, parameter_sha256=signature(params),
                      effective_delay_ms=effective * 1000, nominal_delay_ms=params["delay_s"] * 1000,
                      source=str(source.resolve()), metadata_sha256=digest(source),
                      sample_hz=manifest["config"]["sim"]["sample_hz"],
                      reach_m=arm_reach(manifest["config"]["robot"], None),
                      joints=manifest["config"]["robot"]["joints"],
                      robot_xml=manifest["config"]["robot"]["xml"])
        if config["sample_hz"] != checkpoint["sample_hz"]:
            raise ValueError(f"{key}: sampling rate mismatch")
        if configs and (config["joints"] != configs[0]["joints"] or
                        config["robot_xml"] != configs[0]["robot_xml"]):
            raise ValueError(f"{key}: robot or joint order mismatch")
        if any(signature(params) == c["parameter_sha256"] for c in configs):
            raise ValueError(f"{key}: repeated physical configuration across groups")
        configs.append(config)
        return config

    for name in manifest["config_ids"]:
        folder = main_run / name
        split = "train" if str(folder.resolve()) in train_paths else "validation"
        if split == "validation" and str(folder.resolve()) not in val_paths:
            raise ValueError(f"{folder}: absent from checkpoint split")
        robot = read_json(folder / "robot_config.json")
        config = add_config("main/" + name, split, manifest, robot, folder / "robot_config.json")
        for kind in manifest["contexts"]:
            path = folder / "contexts" / (kind + ".npz")
            meta = read_json(path.with_suffix(".json"))
            if not meta["complete"] or signature(meta["robot"]["params"]) != config["parameter_sha256"]:
                raise ValueError(f"{path}: incomplete or wrong robot config")
            records.append(dict(config=config["key"], split=split, kind=kind, standalone=True,
                                source=str(path.resolve()), metadata_sha256=digest(path.with_suffix(".json"))))
    if len(train_paths) != sum(c["split"] == "train" for c in configs):
        raise ValueError("not all encoder training configurations are available")

    for run in sorted(extra_root.glob("config_*/run_*")):
        manifest = read_json(run / "parameters.json")
        scene_paths = sorted(run.glob("scene_*/scene.json"))
        first = read_json(scene_paths[0])
        key = "external/" + run.parent.name
        config = add_config(key, "external", manifest, first["robots"][0], scene_paths[0])
        for scene_path in scene_paths:
            meta = read_json(scene_path)
            if meta.get("stopped_by_user"):
                raise ValueError(f"{scene_path}: interrupted collection")
            for filename in meta["files"]:
                slot = int(Path(filename).stem.split("_")[-1])
                robot = next(r for r in meta["robots"] if r["robot"] == slot)
                if signature(robot["params"]) != config["parameter_sha256"]:
                    raise ValueError(f"{scene_path}: mixed configs in {key}")
                if robot["servo"]["delay_steps"] != round(config["effective_delay_ms"] /
                                                         (manifest["config"]["sim"]["dt"] * 1000)):
                    raise ValueError("inconsistent effective delay")
                if meta["context"]["kind"] != "air_pick":
                    raise ValueError("external matched-motion protocol expects air_pick")
                records.append(dict(config=key, split="external", kind="air_pick_28.058s",
                                    standalone=False, source=str((scene_path.parent / filename).resolve()),
                                    metadata_sha256=digest(scene_path)))
    if not any(c["split"] == "external" for c in configs):
        raise ValueError("no external configurations found")
    return configs, records


@torch.inference_mode()
def extract(model, checkpoint, configs, records):
    by_key = {c["key"]: c for c in configs}
    codes, summaries, cache, checks = [], [], {}, []
    torque_stats = checkpoint["input_torque_stats"]["ur10e"]
    for i, record in enumerate(records):
        cfg = by_key[record["config"]]
        with np.load(record["source"], allow_pickle=False) as data:
            phase = data["task_phase"]
            end = len(phase) if record["standalone"] else int(np.flatnonzero(phase != 0)[0])
            if end < 1 or np.any(phase[:end] != 0):
                raise ValueError(f"{record['source']}: no clean calibration prefix")
            for flag in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
                if data[flag][:end].any():
                    raise ValueError(f"{record['source']}: contaminated calibration: {flag}")
            times = data["time_s"][:end]
            if not np.allclose(np.diff(times), 1 / cfg["sample_hz"], rtol=0.002, atol=1e-6):
                raise ValueError("calibration rate is not continuous")
            x = model_features(data, cfg["reach_m"], model.config, torque_stats)[:end]
            if not np.isfinite(x).all():
                raise ValueError("non-finite features")
            # A direct check of viscous ground truth; never included in probe inputs.
            if not any(c["config"] == cfg["key"] for c in checks):
                qd = data["qd"][:end].astype(float)
                b = np.asarray(cfg["params"]["viscous_Nms"])
                residual = data["tau_viscous"][:end] + qd * b
                checks.append(dict(config=cfg["key"], viscous_law_max_abs_error_Nm=float(np.abs(residual).max())))
        record.update(frames=end, input_sha256=hashlib.sha256(x.tobytes()).hexdigest())
        fingerprint = record["input_sha256"]
        if fingerprint not in cache:
            tensor = torch.from_numpy(x)
            code = model.encode_context([tensor])[0].cpu().numpy()
            prepared = model._prepare_input(tensor).numpy().astype(float)
            summary = np.concatenate((prepared.mean(0), prepared.std(0)), axis=-1)
            cache[fingerprint] = code, summary, cfg["key"]
        code, summary, owner = cache[fingerprint]
        if owner != cfg["key"]:
            raise ValueError("identical calibration inputs occur in different physical groups")
        codes.append(code)
        summaries.append(summary)
        if (i + 1) % 50 == 0 or i + 1 == len(records):
            print(f"Encoded {i + 1}/{len(records)} calibrations; {len(cache)} unique inputs", flush=True)
    return np.asarray(codes, float), np.asarray(summaries, float), checks


def labels_for(configs, records):
    lookup = {c["key"]: c for c in configs}
    return {
        "coulomb_Nm": np.array([lookup[r["config"]]["params"]["coulomb_Nm"] for r in records]),
        "viscous_Nms_per_rad": np.array([lookup[r["config"]]["params"]["viscous_Nms"] for r in records]),
        "effective_delay_ms": np.array([[lookup[r["config"]]["effective_delay_ms"]] for r in records]),
    }


def evaluate_protocol(name, train, codes, summaries, labels, records, permutations, seed):
    groups = np.asarray([r["config"] for r in records])
    splits = np.asarray([r["split"] for r in records])
    selected_records = np.asarray([r["kind"] for r in records])
    result, predictions = {}, {}
    rng = np.random.default_rng(seed)
    train_groups = np.unique(groups[train])
    permutation_indices = [rng.permutation(len(train_groups)) for _ in range(permutations)]
    print(f"Protocol {name}: {len(train)} records / {len(train_groups)} training configs", flush=True)
    for family in FAMILIES:
        y = labels[family]
        row = {}
        for method, feature in (("embedding", codes), ("input_mean_std", summaries)):
            x = feature if family != "effective_delay_ms" else feature.reshape(len(feature), 1, -1)
            probe = GroupedProbe(x[train], groups[train], x)
            prediction, tuning = probe.fit_predict(y[train])
            predictions[name + "/" + family + "/" + method] = prediction
            row[method] = dict(tuning=tuning, scores={
                split: metrics(y[splits == split], prediction[splits == split], groups[splits == split])
                for split in ("validation", "external")
            })
            # Also expose train fit error to distinguish fitting from generalization.
            row[method]["train_fit"] = metrics(y[train], prediction[train], groups[train])
            row[method]["by_context_type"] = {
                kind: metrics(y[(selected_records == kind) & (splits != "train")],
                              prediction[(selected_records == kind) & (splits != "train")],
                              groups[(selected_records == kind) & (splits != "train")])
                for kind in np.unique(selected_records[splits != "train"])
            }
            if method == "embedding" and permutations:
                group_truth = np.stack([y[train][groups[train] == g][0] for g in train_groups])
                group_id = np.searchsorted(train_groups, groups[train])
                null = {split: [] for split in ("validation", "external")}
                for perm in permutation_indices:
                    shuffled = group_truth[perm][group_id]
                    perm_prediction, _ = probe.fit_predict(shuffled)
                    for split in null:
                        mask = splits == split
                        null[split].append(metrics(y[mask], perm_prediction[mask], groups[mask])["mae"])
                for split, values in null.items():
                    observed = row[method]["scores"][split]["mae"]
                    p = (1 + np.sum(np.asarray(values) <= observed)) / (permutations + 1)
                    row[method]["scores"][split]["permutation"] = dict(
                        count=permutations, null_mae=values, median_null_mae=float(np.median(values)),
                        lower_tail_fraction=float(p), bonferroni_three_families=float(min(1, 3 * p)),
                        note="Config label vectors shuffled together; alpha retuned each time. Small-sample diagnostic.")
        baseline = np.broadcast_to(y[train].mean(0), y.shape).copy()
        predictions[name + "/" + family + "/train_mean"] = baseline
        row["train_mean"] = dict(scores={
            split: metrics(y[splits == split], baseline[splits == split], groups[splits == split])
            for split in ("validation", "external")
        })
        result[family] = row
        print(f"  {family}: external MAE embedding={row['embedding']['scores']['external']['mae']:.5g}, "
              f"input stats={row['input_mean_std']['scores']['external']['mae']:.5g}, "
              f"mean={row['train_mean']['scores']['external']['mae']:.5g}", flush=True)
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/torque/shared_context_20261201_213430_377475/best.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "sim_data/torque_dataset/run_20261129_193307_853685")
    parser.add_argument("--external", type=Path, default=Path("/home/kjaebye/workspace/Mujoco_data_collecting/sim_data/torque_5configs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.permutations < 0:
        parser.error("permutations must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_from_checkpoint(ckpt, require_shared=True).eval()
    cfg = model.config
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    configs, records = discover(args.data.resolve(), args.external.resolve(), ckpt)
    # Written before features/results, making the chosen evaluation protocol reviewable.
    protocol = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest(args.checkpoint),
                    checkpoint_epoch=ckpt["epoch"], model_config=ckpt["model_config"],
                    seed=args.seed, permutations=args.permutations, alphas=ALPHAS.tolist(),
                    train_configs=[c["key"] for c in configs if c["split"] == "train"],
                    validation_configs=[c["key"] for c in configs if c["split"] == "validation"],
                    external_configs=[c["key"] for c in configs if c["split"] == "external"],
                    input_feature_names=FEATURE_NAMES, probe_features="frozen context code only",
                    probe_baseline="per-joint temporal mean and std of the same nine normalized inputs",
                    tuning="leave-one-training-config-out; train-fold-only input standardization; "
                           "per-output train-fold std scales CV MAE; one alpha per parameter family",
                    delay="one scalar per config: servo.delay_steps * simulation dt * 1000; concatenated joint codes",
                    primary="all three full calibration types per training config; no crops",
                    secondary="same model, three_speed_28s training calibrations only; no external tuning",
                    metric="mean absolute error per record/output, averaged equally over physical configs",
                    limitations=["Only nine independent training configurations.",
                                 "config_0009 was excluded from encoder optimization but used for checkpoint selection.",
                                 "Five external configs were not used for encoder/probe training, statistics, or alpha selection.",
                                 "Repeated calibration recordings are not independent physical configurations.",
                                 "Frozen-encoder CV is not end-to-end leave-one-config-out retraining.",
                                 "External gravity feedforward, command rates and delays may shift distribution.",
                                 "Linear decodability does not establish causal use by the torque predictor."],
                    source_sha256={str(p.relative_to(ROOT)): digest(p)
                                   for p in [HERE / "run_probe.py", HERE / "probe.py",
                                             ROOT / "src/torque_estimation/model.py",
                                             ROOT / "src/torque_estimation/model_concat.py",
                                             ROOT / "src/torque_estimation/model_transformer.py",
                                             ROOT / "src/torque_estimation/model_loading.py",
                                             ROOT / "src/torque_estimation/shared_context.py",
                                             ROOT / "src/torque_estimation/data.py"]},
                    versions=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__))
    write_json(args.output / "protocol.json", protocol)
    codes, summaries, checks = extract(model, ckpt, configs, records)
    labels = labels_for(configs, records)
    write_json(args.output / "configs.json", configs)
    write_json(args.output / "records.json", records)
    write_json(args.output / "data_checks.json", checks)
    np.savez_compressed(args.output / "features.npz", embedding=codes, input_mean_std=summaries, **labels)
    groups = np.asarray([r["config"] for r in records])
    for c in configs:
        own = [r for r in records if r["config"] == c["key"]]
        c["record_count"] = len(own)
        c["unique_input_count"] = len({r["input_sha256"] for r in own})
    write_json(args.output / "configs.json", configs)
    scores, predictions = {}, {}
    train = np.flatnonzero(np.asarray([r["split"] for r in records]) == "train")
    for name, selection, permutations in (
        ("all_contexts", train, args.permutations),
        ("matched_three_speed", np.array([i for i in train if records[i]["kind"] == "three_speed_28s"]), 0),
    ):
        scores[name], pred = evaluate_protocol(name, selection, codes, summaries, labels, records, permutations, args.seed)
        predictions.update(pred)
    write_json(args.output / "metrics.json", scores)
    np.savez_compressed(args.output / "predictions.npz", **predictions)
    # Coefficients in original feature/label units allow new calibrations to be evaluated.
    parameters = {}
    for name, selection in (("all_contexts", train), ("matched_three_speed", np.array(
            [i for i in train if records[i]["kind"] == "three_speed_28s"]))):
        for family in FAMILIES:
            for method, feature in (("embedding", codes), ("input_mean_std", summaries)):
                x = feature if family != "effective_delay_ms" else feature.reshape(len(feature), 1, -1)
                alpha = scores[name][family][method]["tuning"]["alpha"]
                coef, intercept = [], []
                for h in range(x.shape[1]):
                    fit = x[selection, h]
                    mean, scale = fit.mean(0), fit.std(0)
                    scale = np.where(scale < 1e-8, 1.0, scale)
                    u, s, vt = np.linalg.svd((fit - mean) / scale, full_matrices=False)
                    y = labels[family][selection, h]
                    w = (vt.T @ ((s / (s * s + alpha)) * (u.T @ (y - y.mean())))) / scale
                    coef.append(w)
                    intercept.append(y.mean() - mean @ w)
                key = name + "/" + family + "/" + method
                parameters[key + "/coef"] = np.asarray(coef)
                parameters[key + "/intercept"] = np.asarray(intercept)
                restored = np.einsum("nhd,hd->nh", x, coef) + intercept
                np.testing.assert_allclose(restored, predictions[key], rtol=1e-7, atol=1e-7)
    np.savez_compressed(args.output / "probe_weights.npz", **parameters)
    assert digest(args.checkpoint) == protocol["checkpoint_sha256"]
    print(f"Finished: {args.output}", flush=True)


if __name__ == "__main__":
    main()

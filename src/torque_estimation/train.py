"""Train a joint torque estimator and evaluate on held-out scene seeds."""

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import TorqueWindows, collate_windows, feature_names, read_scenes, split_scenes
from .model import ModelConfig, TorqueTransformer
from .model_concat import ARCHITECTURE as CONCAT_ARCHITECTURE, ConcatModelConfig, TorqueTransformerConcat
from .model_transformer import (
    ARCHITECTURE as HISTORY_TRANSFORMER_ARCHITECTURE, HistoryTransformerConfig, TorqueTransformerHistory,
)
from .normalization import load_torque_stats, reference_torque_stats


OUTPUTS = ("motor", "tool")
LOSS_SCALE = 1.0  # Smooth L1 beta / log1p scale in Nm; configurable with --loss-beta-nm.
TOOL_HIGH_TORQUE_NM = 15.0

# Weights for motor residual and tool external torque, in that order.
OUTPUT_WEIGHTS = torch.tensor([1.0, 3.0])


def per_output_loss(pred, target, name, beta_nm=LOSS_SCALE, *, tool_high_torque_weight=1.0,
                    output_weights=OUTPUT_WEIGHTS):
    """Return weighted residual/tool losses for predictions and targets in physical Nm."""
    if pred.shape != target.shape or pred.shape[-1] != len(OUTPUTS):
        raise ValueError("expected matching residual/tool predictions and targets with two channels")
    if not math.isfinite(beta_nm) or beta_nm <= 0:
        raise ValueError("loss beta must be positive and finite (Nm)")
    if name == "log1p":
        raw = beta_nm * torch.log1p((pred - target).abs() / beta_nm)
    elif name == "smooth_l1":
        raw = F.smooth_l1_loss(pred, target, reduction="none", beta=beta_nm)
    else:
        raise ValueError(f"unknown torque loss: {name}")
    weights = output_weights.to(raw.device)
    if tool_high_torque_weight == 1.0:
        return raw * weights
    high_torque = target[..., 1].abs() >= TOOL_HIGH_TORQUE_NM
    tool_weight = weights[1] * (1 + (tool_high_torque_weight - 1) * high_torque)
    return torch.stack((raw[..., 0] * weights[0], raw[..., 1] * tool_weight), dim=-1)


def add_input_feature_arguments(parser):
    parser.add_argument("--include-q", action=argparse.BooleanOptionalAction,
                        help="include measured joint angle q (default for new runs: enabled)")
    parser.add_argument("--include-joint-geometry", action=argparse.BooleanOptionalAction,
                        help="include joint axes and positions (default: enabled). Gravity stays separate")
    parser.add_argument("--q-command-field", choices=("q_cmd", "q_cmd_servo"),
                        help="recorded command used for the position error (default for new runs: q_cmd)")


def input_feature_settings(args, initial=None):
    """New runs include angles and geometry. Initial weights fix the input layout."""
    defaults = initial if initial is not None else ModelConfig(include_q=True)
    settings = {}
    for name in ("include_q", "include_joint_geometry", "q_command_field"):
        value = getattr(args, name)
        expected = getattr(defaults, name)
        if initial is not None and value is not None and value != expected:
            flag = "--" + name.replace("_", "-")
            raise ValueError(f"{flag} must match the initial checkpoint; omit --init-checkpoint to change it")
        settings[name] = expected if value is None else value
    vars(args).update(settings)
    return settings


def add_history_encoder_arguments(parser, *, dual_rate=False):
    parser.add_argument("--history-frames", type=int, default=ModelConfig.history_frames,
                        help="causal history frames including the current frame (default: %(default)s)")
    choices = ("cnn", "transformer", "dual-rate-transformer") if dual_rate else ("cnn", "transformer")
    parser.add_argument("--history-encoder", choices=choices, default="cnn",
                        help="history encoder; temporal Transformers require --fusion concat")
    parser.add_argument("--history-heads", type=int, default=4,
                        help="attention heads in the temporal history encoder")
    parser.add_argument("--history-layers", type=int,
                        help="layers per temporal history encoder (default: 1, or 2 with dual-rate-transformer)")
    parser.add_argument("--history-window-batch-size", type=int, default=512,
                        help="maximum history windows per temporal attention call")


def history_encoder_settings(args, parser):
    if args.history_encoder == "cnn":
        return dict(history_frames=args.history_frames)
    if args.fusion != "concat":
        parser.error(f"--history-encoder {args.history_encoder} requires --fusion concat")
    layers = args.history_layers
    if layers is None:
        layers = 2 if args.history_encoder == "dual-rate-transformer" else 1
    return dict(history_frames=args.history_frames, history_heads=args.history_heads, history_layers=layers,
                history_window_batch_size=args.history_window_batch_size)


def add_normalization_arguments(parser):
    parser.add_argument("--input-stats", type=Path, nargs="+",
                        help="optional fixed per-model reference statistics JSON(s); otherwise fit training calibrations")
    parser.add_argument("--reference-context-type", default="three_speed_28s",
                        help="standalone training calibration used to fit each robot type's torque statistics")
    parser.add_argument("--input-std-floor-nm", type=float, default=1.0,
                        help="minimum reference nominal-torque std in Nm (default: 1)")
    parser.add_argument("--output-std-floor-nm", type=float, default=1.0,
                        help="minimum training output standard deviation in Nm (default: 1)")
    parser.add_argument("--loss-beta-nm", type=float, default=LOSS_SCALE,
                        help="Smooth L1 beta / log1p scale in physical Nm (default: 1)")
    parser.add_argument("--tool-high-torque-weight", type=float, default=1.0,
                        help=f"training-only multiplier for tool loss when |target| >= {TOOL_HIGH_TORQUE_NM:g} Nm "
                             "(default: 1)")
    parser.add_argument("--val-robot-types", nargs="+", help="hold out entire robot model types for validation")
    parser.add_argument("--val-configs", nargs="+",
                        help="hold out config/scene directory names, e.g. config_0009; also excludes matching seeds")


def training_torque_stats(args, parser):
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.input_std_floor_nm, args.output_std_floor_nm, args.loss_beta_nm)):
        parser.error("normalization std floors and loss beta must be positive and finite")
    if not math.isfinite(args.tool_high_torque_weight) or args.tool_high_torque_weight < 1:
        parser.error("--tool-high-torque-weight must be finite and at least 1")
    if sum((bool(args.val_robot_types), args.val_fraction is not None, bool(args.val_configs))) > 1:
        parser.error("choose only one of --val-robot-types, --val-fraction and --val-configs")
    try:
        return load_torque_stats(args.input_stats)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


def resolve_training_torque_stats(args, train_scenes, all_scenes, supplied):
    """One frozen set per robot type, shared by every configuration and both branches."""
    if not args.normalize_inputs:
        return {}
    result = dict(supplied)
    for name in sorted({s.robot_type for s in all_scenes}):
        if name in result:
            continue
        sources = [s for s in train_scenes if s.robot_type == name]
        if not sources:
            raise ValueError(f"held-out robot type {name!r} needs independent reference statistics via --input-stats")
        if any(s.contexts is None or args.reference_context_type not in s.contexts for s in sources):
            raise ValueError(f"{name}: missing standalone {args.reference_context_type} reference calibrations; "
                             "choose --reference-context-type or provide --input-stats")
        paths = sorted({s.contexts[args.reference_context_type].resolve() for s in sources})
        result[name] = reference_torque_stats(paths, args.input_std_floor_nm)
        result[name]["statistics_source"] = f"training standalone calibrations: {args.reference_context_type}"
    return result


def fit_training_normalization(model, dataset, output_std_floor_nm):
    if model.config.normalize_inputs:
        mean, scale = dataset.feature_stats()
        model.feature_mean.copy_(mean)
        model.feature_scale.copy_(scale)
    mean, scale = dataset.output_stats(output_std_floor_nm)
    model.output_mean.copy_(mean)
    model.output_scale.copy_(scale)
    return dict(output_mean_nm=mean.tolist(), output_scale_nm=scale.tolist(),
                output_std_floor_nm=output_std_floor_nm,
                output_statistics_source="valid training task frames only; all robot types and real joints",
                feature_mean=model.feature_mean.tolist() if model.config.normalize_inputs else None,
                feature_scale=model.feature_scale.tolist() if model.config.normalize_inputs else None)


def forward_batch(model, batch, device):
    b = {key: value.to(device) for key, value in batch.items()}
    pred = model(b["history"], b["context"], b["gravity"], b["joints"])
    mask = b["valid"][:, :, None] & b["joints"][:, None, :]
    return b, pred, mask


@torch.no_grad()
def evaluate(model, loader, device, loss_name="smooth_l1", beta_nm=LOSS_SCALE):
    model.eval()
    # Rows: all valid, contact, free. Columns: count, per-output MAEs and baselines.
    # Targets are in Nm; decode predictions before both the loss and MAE.
    outputs = len(OUTPUTS)
    totals = torch.zeros(3, 1 + 2 * outputs, dtype=torch.float64, device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    high_torque_totals = torch.zeros(2, dtype=torch.float64, device=device)
    for batch in loader:
        b, pred, mask = forward_batch(model, batch, device)
        pred_nm = model.denormalize_output(pred, b["rated"])
        err = (pred_nm - b["target"]).abs()      # [B,T,J,2] in N·m
        baseline = b["target"].abs()             # [B,T,J,2] in N·m
        per_joint = per_output_loss(pred_nm[mask], b["target"][mask], loss_name, beta_nm).sum(-1)
        loss_sum += per_joint.sum()
        high_torque = mask & (baseline[..., 1] >= TOOL_HIGH_TORQUE_NM)
        high_torque_totals[0] += high_torque.sum()
        high_torque_totals[1] += err[..., 1].masked_fill(~high_torque, 0).sum()
        contact = b["contact"][:, :, None]
        for row, selected in enumerate((mask, mask & contact, mask & ~contact)):
            totals[row, 0] += selected.sum()
            totals[row, 1:1 + outputs] += err[selected].sum(0)
            totals[row, 1 + outputs:] += baseline[selected].sum(0)
    if not totals[0, 0].item():
        raise ValueError("validation has no valid targets")
    metrics = {"loss_nm": (loss_sum / totals[0, 0]).item()}
    high_count, high_error = high_torque_totals.tolist()
    metrics["tool_high_torque"] = dict(threshold_nm=TOOL_HIGH_TORQUE_NM, joint_samples=int(high_count),
                                       mae_nm=high_error / high_count if high_count else None)
    for group, (count, *sums) in zip(("all", "contact", "free"), totals.tolist()):
        metrics[group] = {"joint_samples": int(count)}
        if count:
            for key, offset in (("mae_nm", 0), ("baseline_mae_nm", outputs)):
                metrics[group][key] = {name: sums[offset + i] / count for i, name in enumerate(OUTPUTS)}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, nargs="+", help="task collector run directories")
    parser.add_argument("--fusion", choices=("add", "concat"), default="add",
                        help="original additive model, or 48+24+8+48 concat model")
    add_history_encoder_arguments(parser)
    add_input_feature_arguments(parser)
    parser.add_argument("--context-type", default="three_speed_28s",
                        choices=("multisine_3s", "multisine_28s", "three_speed_28s"),
                        help="standalone calibration to pair with format-version-2 tasks")
    parser.add_argument("--context-encoder", choices=("cnn", "dilated_cnn"), default="dilated_cnn")
    parser.add_argument("--context-window", type=int, default=128, help="frames per sampled calibration window")
    parser.add_argument("--normalize-inputs", action=argparse.BooleanOptionalAction, default=True,
                        help="reference per-joint nominal-torque Z-score and shared training stats for other inputs")
    add_normalization_arguments(parser)
    parser.add_argument("--reach-m", type=float, nargs="+", help="arm reach for normalized inputs, one per run")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8, help="number of trajectory chunks")
    parser.add_argument("--chunk", type=int, default=64, help="number of successive targets per chunk")
    parser.add_argument("--steps-per-epoch", type=int, help="optionally cap shuffled training batches per epoch")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--loss", choices=("smooth_l1", "log1p"), default="smooth_l1",
                        help="per-output objective on denormalized Nm errors (default: smooth_l1)")
    parser.add_argument("--val-fraction", type=float,
                        help="use a random fraction of scene seeds (default: hold out scene_0000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--output", type=Path, help="new directory for the checkpoint and metrics")
    args = parser.parse_args()
    history_settings = history_encoder_settings(args, parser)
    input_torque_stats = training_torque_stats(args, parser)
    if min(args.epochs, args.batch_size, args.chunk, args.threads) < 1 or args.lr <= 0:
        parser.error("epochs, batch size, chunk length, threads and learning rate must be positive")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be positive")
    if args.reach_m is not None and len(args.reach_m) != len(args.data):
        parser.error("--reach-m needs one value per --data directory")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config_type = ConcatModelConfig if args.fusion == "concat" else ModelConfig
    model_type = TorqueTransformerConcat if args.fusion == "concat" else TorqueTransformer
    architecture = CONCAT_ARCHITECTURE if args.fusion == "concat" else None
    if args.history_encoder == "transformer":
        config_type, model_type = HistoryTransformerConfig, TorqueTransformerHistory
        architecture = HISTORY_TRANSFORMER_ARCHITECTURE
    try:
        config = config_type(normalize_inputs=args.normalize_inputs, context_encoder=args.context_encoder,
                             context_samples=args.context_window, context_stride=0,
                             **input_feature_settings(args), **history_settings)
    except ValueError as exc:
        parser.error(str(exc))
    scenes = []
    for path, reach in zip(args.data, args.reach_m or [None] * len(args.data)):
        scenes.extend(read_scenes(path, reach, normalize_inputs=config.normalize_inputs))
    train, val = split_scenes(scenes, args.val_fraction, args.seed, args.val_robot_types,
                            val_configs=args.val_configs)
    input_torque_stats = resolve_training_torque_stats(args, train, scenes, input_torque_stats)
    print(f"Reading {len(train)} training and {len(val)} validation scenes; device={device}", flush=True)
    train_set = TorqueWindows(train, config, args.chunk, context_type=args.context_type,
                              input_torque_stats=input_torque_stats)
    val_set = TorqueWindows(val, config, args.chunk, context_type=args.context_type,
                            input_torque_stats=input_torque_stats)
    loader_args = dict(batch_size=args.batch_size, collate_fn=collate_windows)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    model = model_type(config)
    normalization = fit_training_normalization(model, train_set, args.output_std_floor_nm)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out = args.output or Path("runs/torque") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(architecture=architecture, model_config=asdict(config), sample_hz=scenes[0].sample_hz,
                    input_feature_names=feature_names(config),
                    input_torque_stats=input_torque_stats, normalization=normalization,
                    loss_space="nm", loss_beta_nm=args.loss_beta_nm,
                    output_names=list(OUTPUTS), loss_weights=OUTPUT_WEIGHTS.tolist(),
                    tool_high_torque_weight=args.tool_high_torque_weight, tool_high_torque_nm=TOOL_HIGH_TORQUE_NM,
                    reach_m={str(s.directory.parent.resolve()): s.reach_m for s in scenes},
                    train_scenes=[str(s.directory.resolve()) for s in train],
                    val_scenes=[str(s.directory.resolve()) for s in val],
                    args=vars(args))
    (out / "config.json").write_text(json.dumps(settings, indent=2, default=str))
    print(f"{len(train_set)} train chunks, {len(val_set)} validation chunks -> {out}", flush=True)
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum, seen = 0.0, 0
        for batch in islice(train_loader, args.steps_per_epoch):
            b, pred, mask = forward_batch(model, batch, device)
            count = int(mask.sum())
            if not count:
                continue
            pred_nm = model.denormalize_output(pred, b["rated"])
            losses = per_output_loss(pred_nm[mask], b["target"][mask], args.loss, args.loss_beta_nm,
                                     tool_high_torque_weight=args.tool_high_torque_weight)
            loss = losses.sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_sum += loss.item() * count
            seen += count
        if not seen:
            raise ValueError("no valid training targets")
        val_metrics = evaluate(model, val_loader, device, args.loss, args.loss_beta_nm)
        if not math.isfinite(val_metrics["loss_nm"]):
            raise ValueError("non-finite validation loss")
        record = dict(epoch=epoch, loss_name=args.loss, loss_space="nm", loss_beta_nm=args.loss_beta_nm,
                      train_loss=train_sum / seen, val=val_metrics)
        with (out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        if val_metrics["loss_nm"] < best:
            best = val_metrics["loss_nm"]
            tmp = out / "best.pt.tmp"
            torch.save(dict(architecture=architecture, model_config=asdict(config), state_dict=model.state_dict(),
                            input_feature_names=feature_names(config),
                            input_torque_stats=input_torque_stats, normalization=normalization,
                            train_scenes=settings["train_scenes"], val_scenes=settings["val_scenes"],
                            output_names=list(OUTPUTS), loss_weights=OUTPUT_WEIGHTS.tolist(),
                            tool_high_torque_weight=args.tool_high_torque_weight,
                            tool_high_torque_nm=TOOL_HIGH_TORQUE_NM,
                            sample_hz=settings["sample_hz"], reach_m=settings["reach_m"],
                            epoch=epoch, loss_name=args.loss, loss_space="nm",
                            loss_beta_nm=args.loss_beta_nm, val=val_metrics), tmp)
            tmp.replace(out / "best.pt")
        print(f"epoch {epoch}: train={train_sum / seen:.5f} val={val_metrics['loss_nm']:.5f} "
              f"MAE (N m)={val_metrics['all']['mae_nm']}", flush=True)

#!/usr/bin/env python3
"""Train a shared-context torque estimator with normalized inputs and cosine learning rates."""

import argparse
import fcntl
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.checkpoint import (
    atomic_output, has_context_report, restore_logs, restore_training_state, training_state, write_checkpoint,
)
from torque_estimation.data import feature_names, read_scenes, split_scenes
from torque_estimation.debug import context_diagnostics, context_sources, step_diagnostics
from torque_estimation.model import ModelConfig
from torque_estimation.model_concat import (
    SHARED_ARCHITECTURE as CONCAT_ARCHITECTURE, ConcatModelConfig, SharedContextTransformerConcat,
)
from torque_estimation.model_dual_rate import (
    ARCHITECTURE as DUAL_RATE_ARCHITECTURE, DualRateConfig, SharedContextDualRateTransformer,
)
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.model_transformer import (
    SHARED_ARCHITECTURE as HISTORY_TRANSFORMER_ARCHITECTURE,
    HistoryTransformerConfig, SharedContextTransformerHistory,
)
from torque_estimation.shared_context import (
    ARCHITECTURE, SharedContextTransformer, SharedContextWindows, add_calibrations, collate_shared,
)
from torque_estimation.task_states import TASK_STATES, predict_window, task_state_counts, task_state_loss
from torque_estimation.train import (
    LOSS_SCALE, OUTPUTS, OUTPUT_WEIGHTS, TOOL_HIGH_TORQUE_NM, add_normalization_arguments, evaluate,
    fit_training_normalization, per_output_loss, resolve_training_torque_stats, training_torque_stats,
    add_history_encoder_arguments, add_input_feature_arguments, history_encoder_settings, input_feature_settings,
)


TOOL_DELTA_LAGS = (2, 20)


def tool_delta_loss(tool_error_nm, valid, joints, lag, beta_nm):
    """Average Smooth L1 of the change error over uninterrupted joint-frame pairs."""
    valid_span = valid.unfold(1, lag + 1, 1).all(dim=-1)
    pairs = valid_span[:, :, None] & joints[:, None, :]
    delta_error_nm = tool_error_nm[:, lag:] - tool_error_nm[:, :-lag]
    delta_error_nm = delta_error_nm.masked_fill(~pairs, 0)
    loss = F.smooth_l1_loss(delta_error_nm, torch.zeros_like(delta_error_nm), reduction="sum", beta=beta_nm)
    return loss / pairs.sum().clamp_min(1)


class CachedPredictor(nn.Module):
    """Use fixed donor codes with the baseline metric implementation during evaluation."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, history, codes, gravity, joints):
        return self.model.predict(history, codes, gravity, joints)

    def denormalize_output(self, output, rated):
        return self.model.denormalize_output(output, rated)


@torch.inference_mode()
def encode_bank(model, records, device):
    return [model.encode_context([x.to(device)])[0] if x is not None else None for x in records]


def score(predictor, loader, codes, device, loss_name, substitute=None, *, beta_nm=LOSS_SCALE):
    def batches():
        for batch in loader:
            ids = [c[0] for c in batch["context"]]
            if substitute is not None:
                ids = [substitute[i] for i in ids]
            joints = batch["joints"].shape[1]
            bank = [codes[i] for i in ids]
            batch["context"] = torch.stack([F.pad(x, (0, 0, 0, joints - len(x))) for x in bank])
            yield batch
    return evaluate(predictor, batches(), device, loss_name, beta_nm)


@torch.inference_mode()
def compare_contexts(model, val, device, batch_args, loss_name, beta_nm=LOSS_SCALE):
    """Paired comparisons on identical task frames of each held-out scene."""
    model.eval()
    predictor = CachedPredictor(model)
    full = encode_bank(model, val.contexts, device)
    natural = encode_bank(model, val.approaches, device)
    matched = encode_bank(model, [x[:len(a)] if a is not None else None
                                  for x, a in zip(val.contexts, val.approaches)], device)
    report = {}
    for scene, indices in val.scene_ranges.items():
        loader = DataLoader(Subset(val, indices), **batch_args)
        donors = val.scene_donors[scene]
        row = {"correct": score(predictor, loader, full, device, loss_name, beta_nm=beta_nm), "other_config": {}}
        if scene in val.context_types:
            row["context_types"] = {
                name: score(predictor, loader, full, device, loss_name, {i: donor for i in donors}, beta_nm=beta_nm)
                for name, donor in val.context_types[scene].items()
            }
        for other, other_ids in val.scene_donors.items():
            if val.config_keys[scene] == val.config_keys[other]:
                continue
            if val.scene_robot_types[scene] != val.scene_robot_types[other]:
                continue
            if len(full[donors[0]]) != len(full[other_ids[0]]):
                continue
            row["other_config"][str(other)] = score(predictor, loader, full, device, loss_name,
                                                     {donor: other_ids[i % len(other_ids)]
                                                      for i, donor in enumerate(donors)}, beta_nm=beta_nm)
        if all(natural[i] is not None for i in donors):
            row["approach_frames"] = [len(val.approaches[i]) for i in donors]
            row["unloaded_approach"] = score(predictor, loader, natural, device, loss_name, beta_nm=beta_nm)
            row["same_length_calibration"] = score(predictor, loader, matched, device, loss_name, beta_nm=beta_nm)
        report[str(scene)] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, nargs="+", help="collector run directories")
    source.add_argument("--resume", type=Path,
                        help="resume in place from RUN_DIR or RUN_DIR/latest.pt, optionally overriding --threads and --load-workers")
    parser.add_argument("--fusion", choices=("add", "concat"), default="add",
                        help="original additive model, or 48+24+8+48 concat model")
    parser.add_argument("--joint-layers", type=int,
                        help=f"joint-attention layers (default for new runs: {ModelConfig.layers})")
    add_history_encoder_arguments(parser, dual_rate=True)
    add_input_feature_arguments(parser)
    parser.add_argument("--context-type", default="all",
                        help="standalone calibration name, or all for random selection per training chunk")
    parser.add_argument("--extra-context-dir", type=Path,
                        help="additional standalone calibrations for matching v2 configurations")
    parser.add_argument("--context-encoder", choices=("cnn", "dilated_cnn"), default="dilated_cnn")
    parser.add_argument("--context-window", type=int, default=128, help="native-rate frames per calibration window")
    parser.add_argument("--context-stride", type=int, default=64,
                        help="calibration window stride; zero restores non-overlapping windows and short tails")
    parser.add_argument("--normalize-inputs", action=argparse.BooleanOptionalAction, default=True,
                        help="per-model reference torque Z-score and shared training stats for other inputs")
    add_normalization_arguments(parser)
    parser.add_argument("--output", type=Path, help="new result directory")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="start a new run with the checkpoint's model, weights and normalization")
    parser.add_argument("--task-labels", type=Path, help="enable four EVT task states using this sidecar root")
    parser.add_argument("--task-state-weight", type=float, default=1.0, help="weight on masked task-state loss")
    parser.add_argument("--task-head-lr", type=float, default=0.001, help="learning rate for the task-state head")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="save checkpoints every N epochs and at the final epoch (default: %(default)s)")
    parser.add_argument("--checkpoint-steps", type=int, default=2000,
                        help="refresh latest.pt every N updates, also after the first step and each epoch")
    parser.add_argument("--steps-per-epoch", type=int, default=1188,
                        help="maximum shuffled batches between validation passes; 0 traverses the full training set")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--min-lr", type=float, default=0.00001)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--debug-every", type=int, default=200,
                        help="log first and every N optimizer updates plus per-epoch context probes; zero disables")
    parser.add_argument("--loss", choices=["smooth_l1", "log1p"], default="smooth_l1",
                        help="per-output objective after denormalization to physical Nm")
    parser.add_argument("--tool-delta-loss-weight", type=float,
                        help="training weight on 10 ms and 100 ms tool Smooth L1 change loss "
                             "(default: 2 for dual-rate-transformer, 0 otherwise)")
    parser.add_argument("--val-fraction", type=float)
    parser.add_argument("--full-probability", type=float, default=0.5)
    parser.add_argument("--crop-seconds", type=float, nargs=2, default=(2.0, 8.0), metavar=("MIN", "MAX"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--load-workers", type=int, default=0,
                        help="parallel processes for startup episode loading only (0 loads serially)")
    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    with ExitStack() as stack:
        checkpoint = None
        if args.resume is not None:
            resume_parser = argparse.ArgumentParser(prog=parser.prog, add_help=False)
            resume_parser.add_argument("--resume", type=Path, required=True)
            resume_parser.add_argument("--threads", type=int)
            resume_parser.add_argument("--load-workers", type=int)
            options = resume_parser.parse_args(argv)
            path = options.resume / "latest.pt" if options.resume.is_dir() else options.resume
            if path.name != "latest.pt" or not path.is_file():
                parser.error("resume requires latest.pt. For weights only, use --init-checkpoint with a new --output")
            lock_run(parser, stack, path.parent)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if "training_state" not in checkpoint:
                parser.error("checkpoint has no optimizer state. Use --init-checkpoint with a new --output")
            argv = checkpoint["training_state"]["argv"]
            if options.load_workers is not None:
                argv = [*argv, "--load-workers", str(options.load_workers)]
            if options.threads is not None:
                argv = [*argv, "--threads", str(options.threads)]
            args = parser.parse_args(argv)
            args.output = path.parent
        train_run(parser, args, argv, stack, checkpoint)


def lock_run(parser, stack, out):
    lock = stack.enter_context((out / ".training.lock").open("a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("a trainer is already running in this output directory")


def train_run(parser, args, argv, stack, resume):
    state = resume["training_state"] if resume is not None else None
    history_settings = history_encoder_settings(args, parser)
    input_torque_stats = training_torque_stats(args, parser) if resume is None else resume["input_torque_stats"]
    if min(args.epochs, args.batch_size, args.chunk, args.threads) < 1 or args.steps_per_epoch < 0:
        parser.error("epochs, batch size, chunk and threads must be positive; steps must be nonnegative")
    if args.load_workers < 0:
        parser.error("--load-workers must be nonnegative")
    if min(args.checkpoint_every, args.checkpoint_steps) < 1:
        parser.error("--checkpoint-every and --checkpoint-steps must be positive")
    if args.joint_layers is not None and args.joint_layers < 1:
        parser.error("--joint-layers must be positive")
    if not (0 <= args.full_probability <= 1 and 0 < args.crop_seconds[0] <= args.crop_seconds[1] < math.inf
            and 0 < args.lr < math.inf):
        parser.error("invalid calibration sampling parameters or learning rate")
    if (args.debug_every < 0 or not 0 <= args.min_lr < math.inf or
            (args.lr_schedule == "cosine" and args.min_lr > args.lr)):
        parser.error("debug interval must be nonnegative and cosine learning rates require 0 <= min-lr <= lr")
    if args.task_labels and (not 0 < args.task_state_weight < math.inf or not 0 < args.task_head_lr < math.inf
                             or (args.lr_schedule == "cosine" and args.min_lr > args.task_head_lr)):
        parser.error("task-state weight and head learning rate must be positive and finite, with min-lr <= task-head-lr")
    if args.init_checkpoint and args.input_stats:
        parser.error("--init-checkpoint uses its own input statistics")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    out = args.output or Path("runs/torque") / datetime.now().strftime("shared_context_%Y%m%d_%H%M%S_%f")
    report_path = out / "context_comparison.json"
    if (state is not None and state["complete"] and resume["epoch"] == args.epochs
            and has_context_report(report_path)):
        print(f"Training already finished at epoch {args.epochs} in {out}", flush=True)
        return
    if state is None and out.exists():
        parser.error(f"output directory already exists: {out}")
    config_type = ConcatModelConfig if args.fusion == "concat" else ModelConfig
    model_type = SharedContextTransformerConcat if args.fusion == "concat" else SharedContextTransformer
    architecture = CONCAT_ARCHITECTURE if args.fusion == "concat" else ARCHITECTURE
    if args.history_encoder == "transformer":
        config_type, model_type = HistoryTransformerConfig, SharedContextTransformerHistory
        architecture = HISTORY_TRANSFORMER_ARCHITECTURE
    if args.history_encoder == "dual-rate-transformer":
        config_type, model_type = DualRateConfig, SharedContextDualRateTransformer
        architecture = DUAL_RATE_ARCHITECTURE
    initial = resume
    model = None
    try:
        if initial is None and args.init_checkpoint:
            initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if initial is not None:
            model = model_from_checkpoint(initial, require_shared=True)
            cfg, architecture = model.config, initial["architecture"]
            if args.history_encoder == "dual-rate-transformer" and architecture != DUAL_RATE_ARCHITECTURE:
                raise ValueError("dual-rate training requires a dual-rate initial checkpoint")
            input_feature_settings(args, cfg)
            if args.joint_layers is not None and args.joint_layers != cfg.layers:
                raise ValueError("--joint-layers must match the initial checkpoint; omit --init-checkpoint to change it")
            if "task_state_names" in initial and not args.task_labels:
                raise ValueError("provide --task-labels to continue a task-state checkpoint")
        else:
            cfg = config_type(layers=args.joint_layers or ModelConfig.layers,
                              context_windows=0, normalize_inputs=args.normalize_inputs,
                              context_encoder=args.context_encoder, context_samples=args.context_window,
                              context_stride=args.context_stride, **input_feature_settings(args), **history_settings)
    except ValueError as exc:
        parser.error(str(exc))
    if cfg.output_channels != len(OUTPUTS):
        parser.error("shared-context training requires the two-output torque layout")
    if args.task_labels and architecture not in (CONCAT_ARCHITECTURE, DUAL_RATE_ARCHITECTURE):
        parser.error("--task-labels requires CNN concat or dual-rate-transformer")
    dual_rate = cfg.prediction_hz is not None
    delta_lags = (1, 10) if dual_rate else TOOL_DELTA_LAGS
    if args.tool_delta_loss_weight is None:
        args.tool_delta_loss_weight = 2.0 if dual_rate else 0.0
    if not 0 <= args.tool_delta_loss_weight < math.inf:
        parser.error("--tool-delta-loss-weight must be finite and nonnegative")
    if args.tool_delta_loss_weight and args.chunk <= max(delta_lags):
        parser.error(f"--tool-delta-loss-weight requires --chunk greater than {max(delta_lags)}")
    scenes = [s for run in args.data for s in read_scenes(run, None, normalize_inputs=cfg.normalize_inputs)]
    if args.extra_context_dir:
        try:
            scenes = add_calibrations(scenes, args.extra_context_dir)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
    if args.context_type != "all":
        for scene in scenes:
            if scene.contexts is not None and args.context_type not in scene.contexts:
                parser.error(f"{scene.directory}: unknown context type {args.context_type!r}")
    if dual_rate and any(s.sample_hz not in (cfg.prediction_hz, 2 * cfg.prediction_hz) for s in scenes):
        parser.error("dual-rate training expects 100 Hz or 200 Hz source recordings")
    train_scenes, val_scenes = split_scenes(scenes, args.val_fraction, args.seed, args.val_robot_types,
                                          val_configs=args.val_configs)
    if initial is None:
        input_torque_stats = resolve_training_torque_stats(args, train_scenes, scenes, input_torque_stats)
    else:
        if any(s.sample_hz != initial.get("context_sample_hz", initial["sample_hz"]) for s in scenes):
            parser.error("calibration sample rate does not match the initial checkpoint")
        input_torque_stats = initial.get("input_torque_stats")
    print(f"Reading {len(train_scenes)} train and {len(val_scenes)} validation scenes; device={device}", flush=True)
    print(f"Validation configurations: {', '.join(str(s.directory) for s in val_scenes)}", flush=True)
    started = perf_counter()
    # Spawn avoids inheriting CUDA state. Release workers before moving the model to the GPU.
    workers = min(args.load_workers, max(len(s.files) for s in scenes))
    pool = (ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=torch.set_num_threads, initargs=(1,)) if workers else nullcontext())
    with pool as load_pool:
        options = dict(context_type=args.context_type, input_torque_stats=input_torque_stats,
                       task_labels=args.task_labels, load_pool=load_pool)
        train = SharedContextWindows(train_scenes, cfg, args.chunk, args.seed, training=True,
                                     full_probability=args.full_probability, crop_seconds=args.crop_seconds, **options)
        val = SharedContextWindows(val_scenes, cfg, args.chunk, args.seed, **options)
    print(f"Loaded {len(train.episodes) + len(val.episodes)} episodes in {perf_counter() - started:.2f}s "
          f"(load workers: {workers})", flush=True)
    batch_args = dict(batch_size=args.batch_size, collate_fn=collate_shared)
    sampler_rng = torch.Generator().manual_seed(args.seed)
    sampler = BatchSampler(RandomSampler(train, generator=sampler_rng), args.batch_size, drop_last=False)
    val_loader = DataLoader(val, **batch_args)
    train_bank = [x.to(device) for x in train.contexts]
    if initial is None:
        model = model_type(cfg)
        normalization = fit_training_normalization(model, train, args.output_std_floor_nm)
    else:
        normalization = initial.get("normalization")
    task_settings = {}
    if args.task_labels:
        model.enable_task_state_head()
        positive_weights, class_counts = task_state_counts(train)
        positive_weights = positive_weights.to(device)
        task_settings = dict(task_state_names=list(TASK_STATES), task_state_class_counts=class_counts,
                             task_state_positive_weights=positive_weights.tolist(), task_state_weight=args.task_state_weight)
    model.to(device)
    parameters = model.parameters()
    if args.task_labels:
        parameters = [dict(params=[p for name, p in model.named_parameters() if not name.startswith("task_state_head.")]),
                      dict(params=model.task_state_head.parameters(), lr=args.task_head_lr)]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    batches_per_epoch = min(args.steps_per_epoch or len(sampler), len(sampler))
    planned_updates = args.epochs * batches_per_epoch
    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, planned_updates, eta_min=args.min_lr)
    delta_settings = dict(tool_delta_loss_weight=args.tool_delta_loss_weight, tool_delta_lag_frames=list(delta_lags))
    rates = dict(sample_hz=train.sample_hz)
    if dual_rate:
        rates["context_sample_hz"] = train.context_sample_hz
    settings = dict(architecture=architecture, model_config=asdict(cfg), **rates,
                    input_torque_stats=input_torque_stats, normalization=normalization,
                    loss_space="nm", loss_beta_nm=args.loss_beta_nm,
                    output_names=list(OUTPUTS), loss_weights=OUTPUT_WEIGHTS.tolist(),
                    tool_high_torque_weight=args.tool_high_torque_weight, tool_high_torque_nm=TOOL_HIGH_TORQUE_NM,
                    reach_m={str(s.directory.parent.resolve()): s.reach_m for s in scenes},
                    input_normalization=normalization, input_feature_names=feature_names(cfg),
                    planned_updates=planned_updates,
                    train_batches_per_epoch=batches_per_epoch,
                    train_scenes=[str(s.directory.resolve()) for s in train_scenes],
                    val_scenes=[str(s.directory.resolve()) for s in val_scenes],
                    context_donors={**train.donors, **val.donors}, args=vars(args),
                    train_chunks=len(train), val_chunks=len(val), **delta_settings, **task_settings)
    if state is None:
        out.mkdir(parents=True, exist_ok=False)
        lock_run(parser, stack, out)
        with (out / "config.json").open("w") as stream:
            json.dump(settings, stream, indent=2, default=str)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        previous = json.loads((out / "config.json").read_text())
        for key in ("train_scenes", "val_scenes", "train_chunks", "val_chunks", "train_batches_per_epoch",
                    "planned_updates", "context_donors", "loss_weights"):
            if settings[key] != previous[key]:
                parser.error(f"cannot resume: {key} has changed")
    checkpoint_keys = (
        "architecture", "model_config", "input_feature_names", "input_torque_stats", "normalization",
        "train_scenes", "val_scenes", "reach_m", "output_names", "loss_weights", "loss_space", "loss_beta_nm",
        "tool_high_torque_weight", "tool_high_torque_nm",
    )
    checkpoint_settings = dict({key: settings[key] for key in checkpoint_keys}, loss_name=args.loss,
                               **rates, **delta_settings, **task_settings)
    train_sources, val_sources = context_sources(train), context_sources(val)

    def log_debug(record):
        with (out / "debug.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    if args.debug_every and state is None:
        log_debug(dict(event="initialization", input_normalization=normalization, feature_names=feature_names(cfg),
                       lr_schedule=args.lr_schedule, lr=args.lr, min_lr=args.min_lr,
                       planned_updates=planned_updates))
    print(f"{len(train)} train chunks, {len(val)} validation chunks -> {out}", flush=True)
    print(f"{batches_per_epoch}/{len(sampler)} training batches per epoch; "
          f"lr={args.lr:g} -> {args.min_lr:g} ({args.lr_schedule})", flush=True)
    best, updates, start_epoch = math.inf, 0, 1
    if state is not None:
        restore_training_state(state, optimizer, scheduler, train, sampler_rng, device)
        restore_logs(out, state["log_offsets"])
        best, updates = state["best"], resume["updates"]
        start_epoch = resume["epoch"] + int(state["complete"])
        print(f"Restored latest.pt at update {updates}, next epoch {start_epoch}, CPU threads {args.threads}",
              flush=True)

    def save_latest(batch_index, metrics=None):
        complete = metrics is not None
        progress = training_state(
            out, argv, optimizer, scheduler, train, sampler_rng.get_state() if complete else epoch_rng,
            device, best=best, complete=complete, batch_index=batch_index, train_sum=train_sum,
            state_sum=state_sum, seen=seen, lr_start=lr_start, lr_used=lr_used,
        )
        checkpoint = dict(checkpoint_settings, state_dict=model.state_dict(), epoch=epoch,
                          updates=updates, val=metrics, training_state=progress)
        write_checkpoint(out / "latest.pt", checkpoint)
        print(f"Saved latest.pt at epoch {epoch}, batch {batch_index}, update {updates}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        offset = 0
        train_sum, state_sum, seen = 0.0, 0.0, 0
        lr_start = optimizer.param_groups[0]["lr"]
        lr_used = lr_start
        if state is not None and epoch == start_epoch and not state["complete"]:
            offset = state["batch_index"]
            train_sum, state_sum, seen = state["train_sum"], state["state_sum"], state["seen"]
            lr_start, lr_used = state["lr_start"], state["lr_used"]
        # Replay only shuffled indices. Fetching skipped samples would advance train.rng twice.
        epoch_rng = sampler_rng.get_state()
        train_loader = DataLoader(train, batch_sampler=islice(sampler, offset, batches_per_epoch),
                                  generator=sampler_rng, collate_fn=collate_shared)
        for batch_index, batch in enumerate(train_loader, offset + 1):
            slices = batch.pop("context")
            records = [train_bank[i][start:start + n] for i, start, n in slices]
            b = {k: v.to(device) for k, v in batch.items()}
            mask = b["valid"][:, :, None] & b["joints"][:, None, :]
            count = int(mask.sum())
            if not count:
                continue
            debug_step = bool(args.debug_every and (updates == 0 or (updates + 1) % args.debug_every == 0))
            if debug_step:
                records = [record.detach().requires_grad_() for record in records]
            codes = model.encode_context(records)
            pred, state_logits = predict_window(model, b["history"], codes, b["gravity"], b["joints"])
            pred_nm = model.denormalize_output(pred, b["rated"])
            losses = per_output_loss(pred_nm[mask], b["target"][mask], args.loss, args.loss_beta_nm,
                                     tool_high_torque_weight=args.tool_high_torque_weight)
            point_loss = losses.sum(-1).mean()
            loss = point_loss
            delta_losses = None
            if args.tool_delta_loss_weight:
                tool_error_nm = pred_nm[..., 1] - b["target"][..., 1]
                delta_losses = torch.stack([
                    tool_delta_loss(tool_error_nm, b["valid"], b["joints"], lag, args.loss_beta_nm)
                    for lag in delta_lags
                ])
                loss = point_loss + args.tool_delta_loss_weight * delta_losses.mean()
            if state_logits is not None:
                state_loss = task_state_loss(state_logits, b["state_target"], b["state_mask"], positive_weights)
                loss = loss + args.task_state_weight * state_loss
                state_sum += state_loss.detach().item() * count
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite training loss at epoch {epoch}, update {updates + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            debug = None
            if debug_step:
                labels = [{**train_sources[i], "start_frame": start} for i, start, _ in slices]
                debug = step_diagnostics(model, b, records, codes, labels)
                if delta_losses is not None:
                    debug["point_loss"] = point_loss.item()
                    debug["tool_delta_loss_nm"] = dict(zip(delta_lags, delta_losses.detach().tolist()))
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            lr_used = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            train_sum += loss.item() * count
            seen += count
            updates += 1
            if debug is not None:
                log_debug(dict(event="train_step", epoch=epoch, update=updates, lr=lr_used,
                               loss=loss.item(), grad_norm_before_clip=float(grad_norm), **debug))
            if updates == 1 or updates % args.checkpoint_steps == 0:
                save_latest(batch_index)
        if not seen:
            raise ValueError("no valid training targets")
        model.eval()
        metrics = score(CachedPredictor(model), val_loader, encode_bank(model, val.contexts, device),
                        device, args.loss, beta_nm=args.loss_beta_nm)
        value = metrics["loss_nm"]
        if not math.isfinite(value):
            raise ValueError("non-finite validation loss")
        record = dict(epoch=epoch, updates=updates, lr_start=lr_start, lr=lr_used,
                      lr_next=optimizer.param_groups[0]["lr"], loss_name=args.loss,
                      loss_space="nm", loss_beta_nm=args.loss_beta_nm,
                      train_loss=train_sum / seen, val=metrics)
        if args.task_labels:
            record["train_task_state_loss"] = state_sum / seen
        improved = value < best
        save_epoch = epoch % args.checkpoint_every == 0 or epoch == args.epochs
        if improved or save_epoch:
            checkpoint = dict(checkpoint_settings, state_dict=model.state_dict(), epoch=epoch, updates=updates, val=metrics)
            if improved:
                best = value
                write_checkpoint(out / "best.pt", checkpoint)
            if save_epoch:
                write_checkpoint(out / f"epoch_{epoch:04d}.pt", checkpoint)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"epoch {epoch}: updates={updates} lr={lr_used:.3g} "
              f"train={train_sum/seen:.6f} val={value:.6f}", flush=True)
        if args.debug_every:
            train_probe = context_diagnostics(model, train.contexts, train_sources, device)
            val_probe = context_diagnostics(model, val.contexts, val_sources, device)
            zero_max = max(value for sample in train_probe["records"] for layer in sample["layers"].values()
                           for value in layer["near_zero_fraction_per_joint"])
            variation = [value for group in train_probe["variation"] if group["configs"] > 1
                         for value in group["code_std_across_configs_per_joint"]]
            code_std_min = min(variation, default=None)
            log_debug(dict(event="context_probe", epoch=epoch, updates=updates,
                           max_activation_zero_fraction=zero_max, min_config_code_std=code_std_min,
                           train=train_probe, val=val_probe))
            std_text = "n/a" if code_std_min is None else f"{code_std_min:.3g}"
            print(f"  debug: max GELU near-zero={zero_max:.1%}, min config-code std={std_text}", flush=True)
        save_latest(batches_per_epoch, metrics)
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    report = dict(epoch=checkpoint["epoch"], updates=checkpoint["updates"],
                  scenes=compare_contexts(model, val, device, batch_args, args.loss, args.loss_beta_nm))
    with atomic_output(report_path, "w") as stream:
        json.dump(report, stream, indent=2)
    print(f"Best validation loss {best:.6f} at epoch {checkpoint['epoch']}. Context comparisons saved.", flush=True)


if __name__ == "__main__":
    main()

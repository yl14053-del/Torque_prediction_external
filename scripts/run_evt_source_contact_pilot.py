#!/usr/bin/env python3
"""Compare EVT fine-tuning with source contact supervision or multi-scale q-error changes."""

import argparse
from dataclasses import asdict, replace
from itertools import islice
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import read_scenes
from torque_estimation.model_concat import SHARED_ARCHITECTURE
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.shared_context import SharedContextWindows, collate_shared
from torque_estimation.task_states import check_alignment, sidecar_path
from torque_estimation.task_validation import sustained_events, timing
from torque_estimation.train import per_output_loss
from train_torque_shared_context import TOOL_DELTA_LAGS, tool_delta_loss


Q_ERROR_DELTA_SECONDS = (0.010, 0.050, 0.100)


def read_labels(path, label_root, contact_label):
    sidecar = sidecar_path(path, label_root)
    with np.load(path, allow_pickle=False) as original, np.load(sidecar, allow_pickle=False) as data:
        time = original["time_s"]
        check_alignment(data, sidecar, path, time)
        source = data[contact_label]
        if source.shape != time.shape or source.dtype != np.dtype(bool):
            raise ValueError(f"{sidecar}: expected a boolean contact label for every frame")
        return source, int(data["target_touch_frame"]), int(original["task_start_frame"])


def torque_event_masks(phase, suction, platform, takeoff, hz):
    """Masks in task-frame order, based on measured contact and suction."""
    frames = np.arange(len(phase))
    active = np.flatnonzero(suction)
    attach = np.zeros_like(suction)
    pre_takeoff = np.zeros_like(suction)
    after_takeoff = np.zeros_like(suction)
    if len(active):
        attach = (frames < active[0] + round(0.25 * hz)) & (phase == 4) & suction & platform
    if takeoff is not None:
        pre_takeoff = (frames >= takeoff - round(0.5 * hz)) & (frames < takeoff) & suction & platform
        after_takeoff = (frames >= takeoff) & (frames < takeoff + round(0.2 * hz)) & suction & ~platform
    return attach, pre_takeoff, after_takeoff


class PilotWindows(SharedContextWindows):
    def __init__(self, scenes, config, args, checkpoint, *, training):
        super().__init__(scenes, config, args.chunk, args.seed, training=training,
                         full_probability=0.5, crop_seconds=(4.0, 8.0), context_type="three_speed_28s",
                         input_torque_stats=checkpoint["input_torque_stats"])
        self.paths = [scene.directory / path for scene in scenes for path in scene.files]
        self.labels = [read_labels(path, args.labels, args.contact_label) for path in self.paths]
        if args.q_error_response:
            self.torque_events = []
            for path, (platform, _, first) in zip(self.paths, self.labels):
                with np.load(path, allow_pickle=False) as data:
                    phase = data["task_phase"][first:]
                    suction = data["suction_active"][first:].astype(bool)
                    lifted = data["lifted"][first:].astype(bool)
                platform = platform[first:]
                takeoff, _ = sustained_events(phase, lifted, suction, platform, self.sample_hz)
                self.torque_events.append(torque_event_masks(phase, suction, platform, takeoff, self.sample_hz))
        else:
            self.torque_events = None

    def __getitem__(self, index):
        item = super().__getitem__(index)
        episode, start = self.windows[index]
        labels, _, first = self.labels[episode]
        original_start = start + first - self.episodes[episode].first
        values = torch.from_numpy(labels[original_start:original_start + self.chunk]).float()
        item["source_contact"] = F.pad(values, (0, self.chunk - len(values)))
        if self.torque_events is not None:
            attach, pre_takeoff, after_takeoff = self.torque_events[episode]
            offset = start - self.episodes[episode].first
            window = slice(offset, offset + self.chunk)
            supported = attach[window] | pre_takeoff[window]
            takeoff = after_takeoff[window]
            for name, frames in (("supported", supported), ("takeoff", takeoff)):
                item[name] = F.pad(torch.from_numpy(frames), (0, self.chunk - len(frames)))
        return item


def predict(model, head, history, code, gravity, joints):
    if head is None:
        return model.predict(history, code, gravity, joints), None
    hidden = model._joint_features(history, code, gravity, joints)
    pooled = hidden.masked_fill(~joints[:, None, :, None], 0).sum(dim=2) / joints.sum(1)[:, None, None]
    return model.output(hidden), head(pooled).squeeze(-1)


def train_arm(checkpoint, dataset, args, arm):
    torch.manual_seed(args.seed)
    dataset.rng.seed(args.seed)
    device = args.device
    model = model_from_checkpoint(checkpoint, require_shared=True).to(device).train()
    auxiliary = arm == "auxiliary"
    focus_events = arm in ("event_weighted", "q_error_response")
    if arm == "q_error_response":
        model.enable_q_error_deltas(args.q_error_delta_lags)
    head = (nn.Sequential(nn.LayerNorm(model.config.d_model), nn.Linear(model.config.d_model, 1)).to(device)
            if auxiliary else None)
    groups = [dict(params=list(model.parameters()), lr=args.lr)]
    if head is not None:
        groups.append(dict(params=list(head.parameters()), lr=args.head_lr))
    if arm == "q_error_response":
        groups[0]["params"] = [p for name, p in model.named_parameters() if not name.startswith("q_error_projection.")]
        groups.append(dict(params=list(model.q_error_projection.parameters()), lr=args.head_lr))
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.1 + 0.9 * (1 + math.cos(math.pi * step / args.steps)) / 2)
    parameters = [parameter for group in groups for parameter in group["params"]]
    positive_weight = None
    if auxiliary and args.balance_source_contact:
        labels = np.concatenate([label[first:][episode.valid[episode.first:].numpy()]
                                 for episode, (label, _, first) in zip(dataset.episodes, dataset.labels)])
        positives = np.count_nonzero(labels)
        if not 0 < positives < len(labels):
            raise ValueError("balanced source-contact training requires both classes")
        positive_weight = torch.tensor((len(labels) - positives) / positives, device=device)
        print(f"source-contact positive weight={positive_weight.item():.3f}", flush=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_shared,
                        generator=torch.Generator().manual_seed(args.seed))
    bank = [record.to(device) for record in dataset.contexts]
    output_weights = torch.tensor(checkpoint.get("loss_weights", (1.0, 2.0)), device=device)
    if args.steps > len(loader):
        raise ValueError(f"requested {args.steps} steps from {len(loader)} available batches")
    for step, batch in enumerate(islice(loader, args.steps), start=1):
        contexts = [bank[i][start:start + count] for i, start, count in batch.pop("context")]
        batch = {name: value.to(device) for name, value in batch.items()}
        valid, joints = batch["valid"], batch["joints"]
        mask = valid[:, :, None] & joints[:, None, :]
        if not mask.any():
            raise ValueError("sampled training batch has no valid torque labels")
        pred, logits = predict(model, head, batch["history"], model.encode_context(contexts), batch["gravity"], joints)
        torque = model.denormalize_output(pred, batch["rated"])
        target = batch["target"]
        beta = checkpoint["loss_beta_nm"]
        loss = per_output_loss(torque[mask], target[mask], checkpoint["loss_name"], beta,
                               tool_high_torque_weight=checkpoint["tool_high_torque_weight"],
                               output_weights=output_weights).sum(-1).mean()
        delta_weight = checkpoint.get("tool_delta_loss_weight", 0.0)
        if delta_weight:
            error = torque[..., 1] - target[..., 1]
            loss = loss + delta_weight * torch.stack([tool_delta_loss(error, valid, joints, lag, beta)
                                                      for lag in TOOL_DELTA_LAGS]).mean()
        if logits is not None:
            classification = F.binary_cross_entropy_with_logits(logits[valid], batch["source_contact"][valid],
                                                                  pos_weight=positive_weight)
            loss = loss + args.aux_weight * classification
        if focus_events:
            supported = mask & batch["supported"][:, :, None]
            takeoff = mask & batch["takeoff"][:, :, None]
            # Fit the measured torque even while the platform still bears part of the load.
            supported_loss = F.smooth_l1_loss(torque[..., 1][supported], target[..., 1][supported],
                                               reduction="sum", beta=beta) / supported.sum().clamp_min(1)
            takeoff_loss = F.smooth_l1_loss(torque[..., 1][takeoff], target[..., 1][takeoff],
                                             reduction="sum", beta=beta) / takeoff.sum().clamp_min(1)
            loss = loss + args.event_weight * (supported_loss + takeoff_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 32 == 0 or step == args.steps:
            print(f"{arm} {step}/{args.steps} loss={loss.item():.4f}", flush=True)
    result = {**checkpoint, "state_dict": model.state_dict(), "pilot_steps": args.steps}
    if focus_events:
        result["pilot_event_weight"] = args.event_weight
    if arm == "q_error_response":
        result["model_config"] = asdict(model.config)
    if head is not None:
        result["source_contact_head"] = head.state_dict()
        result["contact_label"] = args.contact_label
    torch.save(result, args.output / f"{arm}.pt")
    return model.eval(), head


@torch.inference_mode()
def evaluate_arm(model, head, dataset, args):
    result = {}
    hz = dataset.sample_hz
    for path, episode, choices, labels in zip(dataset.paths, dataset.episodes, dataset.choices, dataset.labels):
        source, touch, first = labels
        config = model.config
        context = model.encode_context([dataset.contexts[choices[0]].to(args.device)])
        joints = torch.ones((1, episode.x.size(1)), dtype=torch.bool, device=args.device)
        x = episode.x[None].to(args.device)
        gravity = episode.gravity[None].to(args.device)
        predictions, classes = [], []
        for start in range(episode.first, len(episode.x), 256):
            history = x[:, start - config.history_frames + 1:start + 256]
            pred, logits = predict(model, head, history, context, gravity, joints)
            predictions.append(model.denormalize_output(pred, episode.rated.to(args.device))[0].cpu())
            if logits is not None:
                classes.append(logits[0].cpu() >= 0)
        pred = torch.cat(predictions).numpy()
        truth = episode.target[episode.first:].numpy()
        valid = episode.valid[episode.first:].numpy()
        with np.load(path, allow_pickle=False) as raw:
            suction = raw["suction_active"][first:]
            phase = raw["task_phase"][first:]
            lifted = raw["lifted"][first:]
        source = source[first:]
        touch = touch - first if touch >= first else None
        takeoff, release = sustained_events(phase, lifted, suction, source, hz)
        score = dict(motor_mae_nm=float(np.abs(pred[valid, :, 0] - truth[valid, :, 0]).mean()),
                     tool_mae_nm=float(np.abs(pred[valid, :, 1] - truth[valid, :, 1]).mean()))
        tool, true_tool = pred[..., 1], truth[..., 1]
        if takeoff is not None:
            pre = slice(max(0, takeoff - round(0.5 * hz)), takeoff)
            overshoot = np.maximum(np.abs(tool[pre]) - np.abs(true_tool[pre]), 0).max(axis=1)
            overshoot = overshoot[(valid & source)[pre]]
            if len(overshoot):
                score.update(prelift_peak_nm=float(overshoot.max()), prelift_p95_nm=float(np.quantile(overshoot, .95)))
        if args.q_error_response:
            attach, _, after = torque_event_masks(phase, suction, source, takeoff, hz)
            if (attach & valid).any():
                excess = np.abs(tool[attach & valid]) - np.abs(true_tool[attach & valid])
                score["attach_peak_nm"] = float(max(0.0, excess.max()))
            if (after & valid).any():
                score["post_takeoff_tool_mae_nm"] = float(np.abs(tool[after & valid] - true_tool[after & valid]).mean())
                lag = round(0.1 * hz)
                delta_mask = after[lag:] & np.lib.stride_tricks.sliding_window_view(valid, lag + 1).all(axis=1)
                if delta_mask.any():
                    delta_error = (tool[lag:] - tool[:-lag]) - (true_tool[lag:] - true_tool[:-lag])
                    score["post_takeoff_delta_100ms_mae_nm"] = float(np.abs(delta_error[delta_mask]).mean())
        for event, frame in (("takeoff", takeoff), ("release", release)):
            score[f"{event}_frame"] = frame + first if frame is not None else None
            score[f"{event}_lag_ms"] = timing(true_tool, tool, frame, hz)
        score["target_touch_frame"] = touch + first if touch is not None else None
        if touch is not None and release is not None:
            score["release_to_target_ms"] = 1000 * (touch - release) / hz
        if classes:
            predicted_contact = torch.cat(classes).numpy()[valid]
            actual_contact = source[valid]
            score["source_contact_accuracy"] = float(np.mean(predicted_contact == actual_contact))
            score["source_contact_counts"] = dict(
                true_positive=int(np.count_nonzero(predicted_contact & actual_contact)),
                false_positive=int(np.count_nonzero(predicted_contact & ~actual_contact)),
                false_negative=int(np.count_nonzero(~predicted_contact & actual_contact)),
                true_negative=int(np.count_nonzero(~predicted_contact & ~actual_contact)))
        result[str(path.relative_to(path.parents[2]))] = score
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--aux-weight", type=float, default=1.0)
    parser.add_argument("--balance-source-contact", action="store_true",
                        help="weight positive labels by the negative/positive ratio on valid training frames")
    parser.add_argument("--contact-label", choices=("source_contact", "source_platform_contact"),
                        default="source_contact", help="choose station-wide or platform-only contact truth")
    parser.add_argument("--q-error-response", action="store_true",
                        help="compare baseline, event-weighted torque and event-weighted torque with causal q-error deltas")
    parser.add_argument("--event-weight", type=float, default=1.0,
                        help="weight on measured tool torque near suction onset and takeoff in the q-error pilot")
    args = parser.parse_args()
    if (min(args.steps, args.batch_size, args.threads) <= 0 or args.chunk <= max(TOOL_DELTA_LAGS)
            or any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.head_lr, args.aux_weight))):
        parser.error("positive steps, batch size, threads, learning rate and weight required, with chunk over 20")
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != SHARED_ARCHITECTURE:
        parser.error("pilot requires the EVT shared-context CNN-concat checkpoint")
    config = model_from_checkpoint(checkpoint).config
    if args.q_error_response:
        args.contact_label = "source_platform_contact"
        args.q_error_delta_lags = tuple(round(seconds * checkpoint["sample_hz"]) for seconds in Q_ERROR_DELTA_SECONDS)
        if not math.isfinite(args.event_weight) or args.event_weight <= 0:
            parser.error("--event-weight must be positive and finite")
        short, medium, long = args.q_error_delta_lags
        if config.q_error_delta_lags or not 0 < short < medium < long < config.history_frames:
            parser.error("the q-error pilot requires a base checkpoint without delta features and sufficient history")
    manifest = json.loads(args.split.read_text())
    scenes = read_scenes(Path(manifest["dataset"]), None, normalize_inputs=config.normalize_inputs)
    by_config = {scene.directory.name: scene for scene in scenes}

    def select(rows):
        files = {}
        for row in rows:
            config_id, relative = row["path"].split("/", 1)
            if relative not in by_config[config_id].files:
                raise ValueError(f"unknown trajectory {row['path']}")
            files.setdefault(config_id, []).append(relative)
        return [replace(by_config[k], files=paths) for k, paths in files.items()]

    training, validation = (select(manifest[name]) for name in ("train", "validation"))
    if {s.seed for s in training} & {s.seed for s in validation}:
        parser.error("the pilot requires disjoint training and validation configurations")
    if args.q_error_response and any(s.sample_hz != checkpoint["sample_hz"] for s in training + validation):
        parser.error("the q-error pilot requires the checkpoint and trajectories to share a sample rate")
    train = PilotWindows(training, config, args, checkpoint, training=True)
    val = PilotWindows(validation, config, args, checkpoint, training=False)
    args.output.mkdir(parents=True)
    summary = dict(arguments=vars(args), dataset=manifest, initial_epoch=checkpoint["epoch"])
    arms = ("baseline", "event_weighted", "q_error_response") if args.q_error_response else ("baseline", "auxiliary")
    for arm in arms:
        model, head = train_arm(checkpoint, train, args, arm)
        summary[arm] = evaluate_arm(model, head, val, args)
        (args.output / "metrics.json").write_text(json.dumps(summary, default=str, indent=2) + "\n")
    print(args.output / "metrics.json", flush=True)


if __name__ == "__main__":
    main()

"""Training diagnostics for shared calibration encoders."""

from collections import defaultdict

import torch
from torch import nn

from .history import DualRateHistory


def context_sources(dataset):
    labels = [None] * len(dataset.contexts)
    for folder, bank_ids in dataset.scene_donors.items():
        files = dataset.donors[str(folder.resolve())]
        types = {index: name for name, index in dataset.context_types.get(folder, {}).items()}
        for index, source in zip(bank_ids, files):
            labels[index] = dict(config=str(folder.resolve()), source=str(source),
                                 kind=types.get(index, "legacy"))
    return labels


def gradient_norm(parameters):
    squared = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(squared).sum().sqrt()) if squared else 0.0


@torch.no_grad()
def step_diagnostics(model, batch, records, codes, labels):
    inputs, joints = batch["history"], batch["joints"]
    long_stats = {}
    if isinstance(inputs, DualRateHistory):
        x, (history, long) = model._history_features(inputs)
        real = x[inputs.short_valid[:, :, None] & joints[:, None, :]]
        long_stats = dict(long_history_grad_norm=gradient_norm(model.long_history.parameters()),
                          long_history_norm=float(long.norm(dim=-1).permute(0, 2, 1)[joints].mean()))
    else:
        x = model._prepare_input(inputs)
        real = x.permute(0, 2, 1, 3)[joints].reshape(-1, model.config.input_dim)
        encoded = model.history(model._channels_first(x))
        history = encoded.reshape(len(x), x.shape[2], model.config.width, -1).permute(0, 3, 1, 2)
    current = model.current(x[:, -history.shape[1]:])
    sources = []
    for record, label in zip(records, labels):
        sources.append({**label, "frames": len(record),
                        "input_grad_max_per_joint": record.grad.abs().amax((0, 2)).cpu().tolist()})
    return dict(
        prepared_feature_mean=real.mean(0).cpu().tolist(),
        prepared_feature_std=real.std(0, unbiased=False).cpu().tolist(),
        context_grad_norm=gradient_norm(model.context_encoder.parameters()),
        history_grad_norm=gradient_norm(model.history.parameters()),
        window_score_grad_norm=gradient_norm(model.window_score.parameters()),
        history_norm=float(history.norm(dim=-1).permute(0, 2, 1)[joints].mean()),
        current_norm=float(current.norm(dim=-1).permute(0, 2, 1)[joints].mean()),
        context_norm=float(codes.norm(dim=-1)[joints].mean()),
        context_sources=sources,
        **long_stats,
    )


@torch.no_grad()
def context_diagnostics(model, records, labels, device):
    """Probe real calibration records individually so padding never counts as a dead joint."""
    joints = 0
    activations = {}
    window_stats = {}
    handles = []
    was_training = model.training
    model.eval()

    def capture_activation(name):
        def hook(module, inputs, output):
            values = output.reshape(-1, joints, output.shape[1], output.shape[2])
            count = values.shape[0] * values.shape[2] * values.shape[3]
            moments = torch.stack((values.sum((0, 2, 3)), values.square().sum((0, 2, 3)),
                                   (values.abs() < 1e-8).sum((0, 2, 3)).float()))
            if name in activations:
                previous, previous_count = activations[name]
                moments, count = moments + previous, count + previous_count
            activations[name] = (moments, count)
        return hook

    def capture_windows(module, inputs, output):
        embeddings = inputs[0]
        weights = output.softmax(0)
        window_stats.update(
            windows=len(embeddings),
            embedding_std_per_joint=embeddings.std(0, unbiased=False).norm(dim=-1).cpu().tolist(),
            max_weight_per_joint=weights.amax(0).flatten().cpu().tolist(),
            effective_windows_per_joint=weights.square().sum(0).reciprocal().flatten().cpu().tolist(),
        )

    results, groups = [], defaultdict(lambda: defaultdict(list))
    try:
        for index, layer in enumerate(m for m in model.context_encoder.modules() if isinstance(m, nn.GELU)):
            handles.append(layer.register_forward_hook(capture_activation(f"gelu_{index + 1}")))
        handles.append(model.window_score.register_forward_hook(capture_windows))
        for record, label in zip(records, labels):
            activations.clear()
            window_stats.clear()
            joints = record.shape[1]
            code = model.encode_context([record.to(device)])[0]
            layers = {}
            for name, (moments, count) in activations.items():
                mean, square_mean, near_zero = (moments / count).cpu()
                layers[name] = dict(mean_per_joint=mean.tolist(),
                                    std_per_joint=(square_mean - mean.square()).clamp_min(0).sqrt().tolist(),
                                    near_zero_fraction_per_joint=near_zero.tolist())
            results.append({**label, "code_norm_per_joint": code.norm(dim=-1).cpu().tolist(),
                            "layers": layers, **window_stats})
            groups[label["kind"], joints][label["config"]].append(code.cpu())
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    variation = []
    for (kind, count), configs in groups.items():
        codes = torch.stack([torch.stack(values).mean(0) for values in configs.values()])
        variation.append(dict(kind=kind, joints=count, configs=len(configs),
                              code_std_across_configs_per_joint=codes.std(0, unbiased=False).norm(dim=-1).tolist()))
    return dict(records=results, variation=variation)

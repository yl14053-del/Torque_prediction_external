"""Windowed temporal self-attention for history, with four-branch concat fusion."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .model_concat import ConcatModelConfig, SharedContextTransformerConcat, TorqueTransformerConcat


ARCHITECTURE = "torque_concat_history_transformer_v1"
SHARED_ARCHITECTURE = "scene_shared_context_concat_history_transformer_v1"


@dataclass(frozen=True)
class HistoryTransformerConfig(ConcatModelConfig):
    history_heads: int = 4
    history_layers: int = 1
    history_window_batch_size: int = 512

    def __post_init__(self):
        super().__post_init__()
        for name in ("history_heads", "history_layers", "history_window_batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.history_heads:
            raise ValueError("history width must be divisible by history_heads")


class HistoryTransformerEncoder(nn.Module):
    """Map [B*J,input_dim,L] to [B*J,width,L-H+1], matching the history CNN interface.

    Each output is encoded from its own H-frame window ending at that output's
    timestamp. Position embeddings represent age within the window, not position
    in the training chunk. Attention inside a window is bidirectional: all of
    its frames are already observed when predicting the last token. This remains
    causal with a fixed H-frame receptive field even with multiple layers.
    """

    def __init__(self, config: HistoryTransformerConfig):
        super().__init__()
        self.history_frames = config.history_frames
        self.width = config.width
        self.input_dim = config.input_dim
        self.window_batch_size = config.history_window_batch_size
        self.input_projection = nn.Linear(config.input_dim, config.width)
        self.position = nn.Parameter(torch.empty(config.history_frames, config.width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(config.width, config.history_heads, 2 * config.width,
                                       dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(config.history_layers)
        ])
        self.output_norm = nn.LayerNorm(config.width)

    def forward(self, x: Tensor, valid: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or x.shape[1] != self.input_dim or x.shape[0] < 1:
            raise ValueError(f"history encoder expects [batch*joints,{self.input_dim},time]")
        if x.shape[2] < self.history_frames:
            raise ValueError(f"history needs at least {self.history_frames} frames")
        n = x.shape[0]
        t = x.shape[2] - self.history_frames + 1
        # A view: avoid copying all overlapping windows of a long episode.
        windows = x.unfold(2, self.history_frames, 1).permute(0, 2, 3, 1)
        if valid is not None:
            if (valid.ndim != 2 or valid.shape[1] != x.shape[2] or not len(valid)
                    or valid.dtype != torch.bool or n % len(valid)):
                raise ValueError("expected a boolean history mask [batch,time]")
            joints = n // len(valid)
            masks = valid.unfold(1, self.history_frames, 1)
        encoded = []
        for start in range(0, n * t, self.window_batch_size):
            indices = torch.arange(start, min(start + self.window_batch_size, n * t), device=x.device)
            batch = windows[indices // t, indices % t]
            padding = None
            if valid is not None:
                observed = masks[indices // (joints * t), indices % t]
                batch = batch.masked_fill(~observed[..., None], 0)
                padding = ~observed
                # An entirely missing window can occur in a padded batch tail.
                # Leave one finite key for attention and discard its output below.
                padding[:, -1] &= observed.any(dim=1)
            tokens = self.input_projection(batch)
            tokens = tokens + self.position.to(dtype=tokens.dtype)
            for block in self.blocks:
                tokens = block(tokens, src_key_padding_mask=padding)
            code = self.output_norm(tokens[:, -1])
            if valid is not None:
                code = code.masked_fill(~observed[:, -1, None], 0)
            encoded.append(code)
        # Sub-batching bounds attention temporaries, especially for full-episode
        # inference. Training still retains each sub-batch's backward graph.
        return torch.cat(encoded).reshape(n, t, self.width).transpose(1, 2).contiguous()


class _TransformerHistory:
    def __init__(self, config: HistoryTransformerConfig = HistoryTransformerConfig()):
        if not isinstance(config, HistoryTransformerConfig):
            raise TypeError("history Transformer models require HistoryTransformerConfig")
        super().__init__(config)
        self.history = HistoryTransformerEncoder(config)


class TorqueTransformerHistory(_TransformerHistory, TorqueTransformerConcat):
    """Temporal history encoder with the original fixed-window context encoder."""


class SharedContextTransformerHistory(_TransformerHistory, SharedContextTransformerConcat):
    """Temporal history encoder with the original variable-duration context pooling."""

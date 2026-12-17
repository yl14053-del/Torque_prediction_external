"""Causal joint torque estimator. Joint axes and anchors use base coordinates."""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    prediction_hz: ClassVar[int | None] = None  # None uses the native recording rate.
    history_frames: int = 81
    context_samples: int = 128
    width: int = 48
    heads: int = 4
    layers: int = 2
    normalize_inputs: bool = False
    context_windows: int = 12  # zero selects the original uniformly subsampled sequence
    context_stride: int = 64  # zero restores non-overlapping windows with a short tail
    context_encoder: str = "dilated_cnn"
    output_channels: int = 2  # residual, tool; old checkpoints have three channels
    input_torque_normalization: str = "reference_zscore"
    output_normalization: str = "zscore"
    include_q: bool = False  # Keep direct API calls compatible; training defaults to True.
    q_command_field: str = "q_cmd"
    include_joint_geometry: bool = True  # Base-frame axes and anchors, independent of gravity.

    def __post_init__(self):
        if not isinstance(self.history_frames, int) or self.history_frames < 1:
            raise ValueError("history_frames must be a positive integer")
        if not isinstance(self.include_q, bool):
            raise ValueError("include_q must be a boolean")
        if not isinstance(self.include_joint_geometry, bool):
            raise ValueError("include_joint_geometry must be a boolean")
        if self.q_command_field not in ("q_cmd", "q_cmd_servo"):
            raise ValueError("q_command_field must be q_cmd or q_cmd_servo")
        if self.input_torque_normalization not in ("reference_zscore", "legacy"):
            raise ValueError("input_torque_normalization must be reference_zscore or legacy")
        if self.output_normalization not in ("zscore", "tau_max"):
            raise ValueError("output_normalization must be zscore or tau_max")
        if self.output_channels not in (2, 3):
            raise ValueError("output_channels must be 2 or 3")
        if self.context_encoder not in ("cnn", "dilated_cnn"):
            raise ValueError("context_encoder must be cnn or dilated_cnn")
        if self.context_samples < 1 or not 0 <= self.context_stride <= self.context_samples:
            raise ValueError("context window must be positive and stride must be between zero and window size")

    @property
    def input_dim(self) -> int:
        return 3 + int(self.include_q) + (6 if self.include_joint_geometry else 0)

    @property
    def history_warmup(self) -> int:
        return self.history_frames - 1

    @property
    def q_error_feature_name(self) -> str:
        return f"{self.q_command_field}_minus_q"

    @classmethod
    def from_checkpoint(cls, settings: dict):
        defaults = {"history_frames": 41, "normalize_inputs": True, "context_windows": 0, "output_channels": 3,
                    "input_torque_normalization": "legacy", "output_normalization": "tau_max",
                    "include_q": False}
        if "context_encoder" not in settings:
            defaults.update(context_encoder="cnn", context_samples=64, context_stride=0)
        return cls(**{**defaults, **settings})


class TorqueTransformer(nn.Module):
    """Input [batch, time, joints, input_dim]. Each output uses past/present inputs.

    The calibration prefix must be complete before the first predicted frame.
    Output [batch, time-history_frames+1, joints, 2] contains the normalized
    motor residual and tool external torque. Legacy checkpoints additionally
    predict total external torque between these two channels.
    """

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        w = config.width
        inputs = config.input_dim
        if config.normalize_inputs:
            self.register_buffer("feature_mean", torch.zeros(inputs))
            self.register_buffer("feature_scale", torch.ones(inputs))
        if config.output_normalization == "zscore":
            self.register_buffer("output_mean", torch.zeros(config.output_channels))
            self.register_buffer("output_scale", torch.ones(config.output_channels))
        self.history = nn.Conv1d(inputs, w, config.history_frames)
        self.current = nn.Linear(inputs, w)
        self.gravity = nn.Linear(3, w)
        if config.context_encoder == "cnn":
            self.context_encoder = nn.Sequential(
                nn.Conv1d(inputs, w, 5, padding=2), nn.GELU(),
                nn.Conv1d(w, w, 5, stride=2, padding=2), nn.GELU(),
                nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(4 * w, w),
            )
        else:
            self.context_encoder = nn.Sequential(
                nn.Conv1d(inputs, w, 5, dilation=1, padding=2), nn.GELU(),
                nn.Conv1d(w, w, 5, dilation=2, padding=4), nn.GELU(),
                nn.Conv1d(w, w, 5, dilation=4, padding=8), nn.GELU(),
                nn.Conv1d(w, w, 5, dilation=8, padding=16), nn.GELU(),
                nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(4 * w, w),
            )
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(w, config.heads, 2 * w, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(config.layers)
        ])
        self.output = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, config.output_channels))
        nn.init.normal_(self.output[-1].weight, std=0.001)
        nn.init.zeros_(self.output[-1].bias)

    def _channels_first(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[-1] != self.config.input_dim:
            raise ValueError(f"expected [batch,time,joints,{self.config.input_dim}] inputs")
        return x.permute(0, 2, 3, 1).reshape(-1, self.config.input_dim, x.size(1))

    def denormalize_output(self, output: Tensor, tau_max: Tensor | None = None) -> Tensor:
        """Decode residual/external outputs to Nm, preserving gradients for training."""
        if self.config.output_normalization == "zscore":
            return self.output_mean + self.output_scale * output
        if tau_max is None:
            raise ValueError("legacy outputs require tau_max")
        if tau_max.ndim == 2:
            tau_max = tau_max[:, None, :]
        return output * tau_max[..., None]

    def normalize_output(self, target: Tensor, tau_max: Tensor | None = None) -> Tensor:
        if self.config.output_normalization == "zscore":
            return (target - self.output_mean) / self.output_scale
        if tau_max is None:
            raise ValueError("legacy outputs require tau_max")
        if tau_max.ndim == 2:
            tau_max = tau_max[:, None, :]
        return target / tau_max[..., None]

    def torques_nm(self, output: Tensor, nominal: Tensor, tau_max: Tensor | None = None) -> tuple[Tensor, ...]:
        decoded = list(self.denormalize_output(output, tau_max).unbind(-1))
        decoded[0] = nominal + decoded[0]
        return tuple(decoded)

    def _prepare_input(self, x: Tensor) -> Tensor:
        if x.ndim < 1 or x.shape[-1] != self.config.input_dim:
            raise ValueError(f"expected {self.config.input_dim} input features")
        if self.config.normalize_inputs:
            return (x - self.feature_mean) / self.feature_scale
        return x

    def encode_context(self, context: Tensor) -> Tensor:
        """Encode each [time,joint,feature] window separately, then pool into [B,J,width]."""
        if self.config.context_windows == 0:
            context = context.unsqueeze(1)
        windows = self.config.context_windows or 1
        if context.ndim != 5 or context.shape[1:3] != (windows, self.config.context_samples):
            raise ValueError(f"expected {windows} context window(s) of {self.config.context_samples} frames")
        b, _, _, joints, _ = context.shape
        x = self._prepare_input(context.flatten(0, 1))
        codes = self.context_encoder(self._channels_first(x))
        return codes.reshape(b, windows, joints, self.config.width).mean(dim=1)

    def predict(self, history: Tensor, context_code: Tensor, gravity: Tensor,
                joint_mask: Tensor | None = None) -> Tensor:
        """Predict with a cached context_code. joint_mask [B,J] is True for real joints."""
        x = self._prepare_input(history)
        b, _, j, _ = x.shape
        recent = self.history(self._channels_first(x))
        t = recent.size(-1)
        hidden = recent.reshape(b, j, -1, t).permute(0, 3, 1, 2)
        hidden = hidden + self.current(x[:, -t:]) + context_code[:, None] + self.gravity(gravity)[:, None, None]
        hidden = hidden.reshape(b * t, j, self.config.width)
        padding = None
        if joint_mask is not None:
            padding = (~joint_mask[:, None, :]).expand(b, t, j).reshape(b * t, j)
        for block in self.blocks:
            hidden = block(hidden, src_key_padding_mask=padding)
        output = self.output(hidden).reshape(b, t, j, self.config.output_channels)
        if joint_mask is not None:
            output = output.masked_fill(~joint_mask[:, None, :, None], 0)
        return output

    def forward(self, history: Tensor, context: Tensor, gravity: Tensor,
                joint_mask: Tensor | None = None) -> Tensor:
        return self.predict(history, self.encode_context(context), gravity, joint_mask)


def torques_nm(output: Tensor, nominal: Tensor, tau_max: Tensor) -> tuple[Tensor, ...]:
    """Legacy tau_max decoder. New code should use model.torques_nm to honor its statistics."""
    if output.size(-1) not in (2, 3):
        raise ValueError("expected two or three output channels")
    if tau_max.ndim == 2:
        tau_max = tau_max[:, None, :]
    decoded = list((output * tau_max[..., None]).unbind(-1))
    decoded[0] = nominal + decoded[0]
    return tuple(decoded)


def flange_wrench(tool_nm: Tensor, jacobian: Tensor, reach_m: float, damping: float = 0.02
                  ) -> tuple[Tensor, Tensor]:
    """Damped inverse of J.T. J [...,6,J] is at the flange origin, expressed in flange axes.

    Returns [Fx,Fy,Fz,Mx,My,Mz] and six singular values in descending order.
    Small values indicate weakly observable directions. Scale angular rows by L so the dual
    wrench has units [N, N m / L]. Damping uses the scaled Jacobian's units.
    """
    if reach_m <= 0 or damping <= 0 or jacobian.size(-2) != 6:
        raise ValueError("expected positive reach and damping and a 6-row Jacobian")
    scale = jacobian.new_tensor([1, 1, 1, reach_m, reach_m, reach_m])
    jt = (jacobian * scale[:, None]).transpose(-2, -1)
    u, s, vh = torch.linalg.svd(jt, full_matrices=False)
    projected = (u.transpose(-2, -1) @ tool_nm.unsqueeze(-1)).squeeze(-1)
    dual = (vh.transpose(-2, -1) @ (projected * s / (s.square() + damping**2)).unsqueeze(-1)).squeeze(-1)
    return dual * scale, nn.functional.pad(s, (0, 6 - s.size(-1)))

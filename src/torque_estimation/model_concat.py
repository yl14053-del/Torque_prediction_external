"""Four-branch concatenation with the existing history and calibration encoders."""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor, nn

from .data import feature_names
from .model import ModelConfig, TorqueTransformer
from .shared_context import SharedContextTransformer
from .task_states import TASK_STATES


ARCHITECTURE = "torque_concat_v1"
SHARED_ARCHITECTURE = "scene_shared_context_concat_v1"


@dataclass(frozen=True)
class ConcatModelConfig(ModelConfig):
    """width applies only to history/context; d_model is the four-branch sum."""

    current_width: int = 24
    gravity_width: int = 8
    q_error_delta_lags: tuple[int, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        for name in ("width", "current_width", "gravity_width", "heads", "layers"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.heads:
            raise ValueError("concatenated d_model must be divisible by heads")
        lags = tuple(self.q_error_delta_lags)
        if (any(type(lag) is not int or not 0 < lag < self.history_frames for lag in lags)
                or len(set(lags)) != len(lags)):
            raise ValueError("q-error delta lags must be distinct positive integers shorter than the history")
        object.__setattr__(self, "q_error_delta_lags", lags)

    @property
    def d_model(self) -> int:
        return 2 * self.width + self.current_width + self.gravity_width

    @classmethod
    def from_checkpoint(cls, settings: dict):
        # Concat checkpoints have their own architecture tag, not legacy defaults.
        return cls(**{"history_frames": 41, "include_q": False, **settings})


class _ConcatFusion:
    """Shared fusion implementation for fixed-window and shared-context models."""

    def __init__(self, config: ConcatModelConfig = ConcatModelConfig()):
        if not isinstance(config, ConcatModelConfig):
            raise TypeError("concat models require ConcatModelConfig")
        # Reuse the original encoders, pooling and normalization without building
        # an unused attention stack or requiring encoder width to divide heads.
        encoder_settings = {field.name: getattr(config, field.name) for field in fields(ModelConfig)}
        encoder_settings.update(heads=1, layers=0)
        super().__init__(ModelConfig(**encoder_settings))
        self.config = config
        self.current = nn.Linear(config.input_dim, config.current_width)
        self.q_error_projection = None
        if config.q_error_delta_lags:
            self.enable_q_error_deltas(config.q_error_delta_lags)
        self.gravity = nn.Linear(3, config.gravity_width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(config.d_model, config.heads, 2 * config.d_model,
                                       dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(config.layers)
        ])
        self.output = nn.Sequential(nn.LayerNorm(config.d_model),
                                    nn.Linear(config.d_model, config.output_channels))
        nn.init.normal_(self.output[-1].weight, std=0.001)
        nn.init.zeros_(self.output[-1].bias)

    def enable_q_error_deltas(self, lags):
        config = replace(self.config, q_error_delta_lags=tuple(lags))
        if not config.q_error_delta_lags:
            raise ValueError("at least one q-error delta lag is required")
        if self.q_error_projection is not None:
            if config.q_error_delta_lags != self.config.q_error_delta_lags:
                raise ValueError("cannot change q-error delta lags on an enabled model")
            return
        self.config = config
        self.q_error_index = feature_names(config).index(config.q_error_feature_name)
        self.q_error_projection = nn.Linear(len(config.q_error_delta_lags), config.current_width, bias=False,
                                            device=self.current.weight.device, dtype=self.current.weight.dtype)
        nn.init.zeros_(self.q_error_projection.weight)

    def predict(self, history: Tensor, context_code: Tensor, gravity: Tensor,
                joint_mask: Tensor | None = None) -> Tensor:
        """Concatenate history/current/gravity/context, then attend over joints."""
        hidden = self._joint_features(history, context_code, gravity, joint_mask)
        return self._torque_output(hidden, joint_mask)

    def _torque_output(self, hidden, joint_mask):
        output = self.output(hidden)
        if joint_mask is not None:
            output = output.masked_fill(~joint_mask[:, None, :, None], 0)
        return output

    def _history_features(self, history):
        x = self._prepare_input(history)
        recent = self.history(self._channels_first(x))
        return x, (self._time_codes(recent, x),)

    def _time_codes(self, encoded, x):
        b, _, j, _ = x.shape
        return encoded.reshape(b, j, self.config.width, -1).permute(0, 3, 1, 2)

    def _joint_features(self, history, context_code: Tensor, gravity: Tensor,
                        joint_mask: Tensor | None = None) -> Tensor:
        x, history_codes = self._history_features(history)
        return self._fuse(x, history_codes, context_code, gravity, joint_mask)

    def _fuse(self, x, history_codes, context_code, gravity, joint_mask=None):
        b, _, j, _ = x.shape
        if context_code.shape != (b, j, self.config.width):
            raise ValueError("context_code must have shape [batch,joints,width]")
        if gravity.shape != (b, 3):
            raise ValueError("gravity must have shape [batch,3]")
        t = history_codes[0].size(1)
        current_code = self.current(x[:, -t:])
        if self.q_error_projection is not None:
            error = x[..., self.q_error_index]
            deltas = torch.stack([error[:, -t:] - error[:, -t - lag:-lag]
                                  for lag in self.config.q_error_delta_lags], dim=-1)
            current_code = current_code + self.q_error_projection(deltas)
        gravity_code = self.gravity(gravity)[:, None, None].expand(b, t, j, -1)
        context_code = context_code[:, None].expand(b, t, j, -1)
        hidden = torch.cat((*history_codes, current_code, gravity_code, context_code), dim=-1)
        hidden = hidden.reshape(b * t, j, self.config.d_model)
        padding = None
        if joint_mask is not None:
            padding = (~joint_mask[:, None, :]).expand(b, t, j).reshape(b * t, j)
        for block in self.blocks:
            hidden = block(hidden, src_key_padding_mask=padding)
        return hidden.reshape(b, t, j, self.config.d_model)


class TorqueTransformerConcat(_ConcatFusion, TorqueTransformer):
    """Fixed-window context encoder with 48+24+8+48 feature concatenation."""


class SharedContextTransformerConcat(_ConcatFusion, SharedContextTransformer):
    """Variable-duration, learned context pooling with four-branch concatenation."""

    def __init__(self, config=ConcatModelConfig()):
        super().__init__(config)
        self.task_state_head = None

    def enable_task_state_head(self):
        if self.task_state_head is None:
            width = self.config.d_model
            self.task_state_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(TASK_STATES)))

    def predict_with_task_states(self, history, context_code, gravity, joint_mask=None):
        hidden = self._joint_features(history, context_code, gravity, joint_mask)
        torque = self._torque_output(hidden, joint_mask)
        if joint_mask is None:
            pooled = hidden.mean(dim=2)
        else:
            pooled = hidden.masked_fill(~joint_mask[:, None, :, None], 0).sum(dim=2)
            pooled = pooled / joint_mask.sum(dim=1)[:, None, None].clamp_min(1)
        return torque, self.task_state_head(pooled)

"""Independent short and long temporal encoders for 100 Hz torque prediction."""

from collections import deque
from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from .history import DualRateHistory, padded_history
from .model_transformer import (
    HistoryTransformerConfig, HistoryTransformerEncoder, SharedContextTransformerHistory,
)


ARCHITECTURE = "scene_shared_context_dual_rate_history_transformer_v1"


@dataclass(frozen=True)
class DualRateConfig(HistoryTransformerConfig):
    prediction_hz: ClassVar[int] = 100
    history_layers: int = 2
    include_q: bool = True
    long_history_hz: int = 20
    long_history_frames: int = 81

    def __post_init__(self):
        super().__post_init__()
        if type(self.long_history_frames) is not int or self.long_history_frames < 1:
            raise ValueError("long_history_frames must be a positive integer")
        if (type(self.long_history_hz) is not int or not 0 < self.long_history_hz < self.prediction_hz
                or self.prediction_hz % self.long_history_hz):
            raise ValueError("long_history_hz must be a proper divisor of prediction_hz")

    @property
    def d_model(self) -> int:
        return super().d_model + self.width

    @property
    def history_warmup(self) -> int:
        return 0

    @property
    def long_history_stride(self) -> int:
        return self.prediction_hz // self.long_history_hz

    @classmethod
    def from_checkpoint(cls, settings: dict):
        return cls(**settings)


class SharedContextDualRateTransformer(SharedContextTransformerHistory):
    def __init__(self, config: DualRateConfig = DualRateConfig()):
        if not isinstance(config, DualRateConfig):
            raise TypeError("dual-rate models require DualRateConfig")
        super().__init__(config)
        self.long_history = HistoryTransformerEncoder(replace(config, history_frames=config.long_history_frames,
                                                              q_error_delta_lags=()))

    def _encode_branch(self, encoder, history, valid):
        x = self._prepare_input(history)
        encoded = encoder(self._channels_first(x), valid)
        return x.masked_fill(~valid[..., None, None], 0), self._time_codes(encoded, x)

    def _history_features(self, history):
        if not isinstance(history, DualRateHistory):
            raise TypeError("dual-rate predictions require both histories and their masks")
        x, short = self._encode_branch(self.history, history.short, history.short_valid)
        _, long = self._encode_branch(self.long_history, history.long, history.long_valid)
        indices = history.long_index[..., None, None].expand_as(short)
        return x, (short, long.gather(1, indices))

    def stream(self, context_code, gravity, tau_max=None):
        """Create a new stream starting at phase zero with cached calibration."""
        return DualRateTorqueStream(self, context_code, gravity, tau_max)


class DualRateTorqueStream:
    """Consume a single arm's prepared 100 Hz feature frames in chronological order."""

    def __init__(self, model, context_code, gravity, tau_max=None):
        if context_code.ndim != 3 or context_code.size(0) != 1 or context_code.size(2) != model.config.width:
            raise ValueError("stream context_code must have shape [1,joints,width]")
        if gravity.shape != (1, 3):
            raise ValueError("stream gravity must have shape [1,3]")
        if model.config.output_normalization == "tau_max" and tau_max is None:
            raise ValueError("tau_max output normalization requires joint torque ratings")
        self.model = model
        self.context_code = context_code
        self.gravity = gravity.to(context_code)
        self.tau_max = tau_max.to(context_code) if tau_max is not None else None
        self.short = deque(maxlen=model.config.history_frames)
        self.long = deque(maxlen=model.config.long_history_frames)
        self.reset()

    def reset(self):
        """Start another episode using the same calibration."""
        self.short.clear()
        self.long.clear()
        self.long_code = None
        self.frame = 0

    def _encode(self, encoder, buffer):
        history, valid = padded_history(torch.stack(tuple(buffer)), len(buffer) - buffer.maxlen, len(buffer))
        return self.model._encode_branch(encoder, history[None], valid[None])

    @torch.inference_mode()
    def step(self, features):
        """Return tool torque in Nm for one [joints,input_dim] feature frame."""
        config = self.model.config
        if features.shape != (self.context_code.size(1), config.input_dim):
            raise ValueError("expected one [joints,input_dim] frame for the calibrated arm")
        features = features.to(self.context_code).clone()
        self.short.append(features)
        if self.frame % config.long_history_stride == 0:
            self.long.append(features)
            _, self.long_code = self._encode(self.model.long_history, self.long)
        x, short = self._encode(self.model.history, self.short)
        hidden = self.model._fuse(x, (short, self.long_code), self.context_code, self.gravity)
        prediction = self.model._torque_output(hidden, None)
        self.frame += 1
        return self.model.denormalize_output(prediction, self.tau_max)[0, 0, :, -1]

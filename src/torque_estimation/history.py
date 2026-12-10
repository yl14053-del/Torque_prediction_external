"""Aligned prediction frames and causal history windows."""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def prediction_frame_indices(times, sample_hz, *, recording_hz=None):
    """Select original timestamps, with the rate grid anchored at the first sample."""
    rates = (sample_hz, 2 * sample_hz) if recording_hz is None else (recording_hz,)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("time_s must be a nonempty vector of finite recording timestamps")
    intervals = np.diff(times)
    for rate in rates:
        if rate >= sample_hz and rate % sample_hz == 0 and np.allclose(
                intervals, 1 / rate, rtol=0.002, atol=1e-6):
            return np.arange(0, len(times), rate // sample_hz)
    raise ValueError(f"expected continuous {rates} Hz recording timestamps for {sample_hz} Hz predictions")


class DualRateHistory(NamedTuple):
    short: Tensor
    short_valid: Tensor
    long: Tensor
    long_valid: Tensor
    long_index: Tensor

    def to(self, device):
        return DualRateHistory(*(part.to(device) for part in self))


def padded_history(x, start, end):
    """Slice time-first features and mark the positions backed by observations."""
    observed = x[max(0, start):end]
    left = max(0, -start)
    right = end - start - left - len(observed)
    valid = torch.ones(len(observed), dtype=torch.bool, device=x.device)
    return F.pad(observed, (0, 0, 0, 0, left, right)), F.pad(valid, (left, right))


def history_window(x, start, end, config):
    """Build model input for targets [start, end) on the episode's prediction grid."""
    left = start - config.history_frames + 1
    if config.prediction_hz is None:
        return x[left:end]
    short, short_valid = padded_history(x, left, end)
    stride = config.long_history_stride
    first_long = start // stride
    # Fix the time dimension across batch items with different sampling phases.
    max_updates = 1 + (end - start + stride - 2) // stride
    long, long_valid = padded_history(x[:end:stride], first_long - config.long_history_frames + 1,
                                      first_long + max_updates)
    long_index = torch.arange(start, end, device=x.device) // stride - first_long
    return DualRateHistory(short, short_valid, long, long_valid, long_index)


def batched_history_window(x, start, end, config):
    history = history_window(x, start, end, config)
    if isinstance(history, DualRateHistory):
        return DualRateHistory(*(part.unsqueeze(0) for part in history))
    return history.unsqueeze(0)

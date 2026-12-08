"""Regression checks for native-rate calibration windows and existing checkpoints."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import sample_context
from torque_estimation.model import ModelConfig, TorqueTransformer


class CalibrationWindowsTest(unittest.TestCase):
    def test_native_rate_and_prefix_bounds(self):
        prefix = np.arange(1000)
        anchors = np.array([0, 400, 999])
        windows = sample_context(prefix, 64, 3, anchors)
        np.testing.assert_array_equal(windows[:, 0], [0, 384, 936])
        np.testing.assert_array_equal(np.diff(windows, axis=1), np.ones((3, 63)))
        with self.assertRaises(ValueError):
            sample_context(prefix, 64, 3, np.array([0, 400, 1000]))
        fallback = sample_context(prefix, 64, 3)
        np.testing.assert_array_equal(fallback[:, 0], [0, 468, 936])

    def test_old_checkpoint_and_independent_window_encoding(self):
        cfg = ModelConfig(history_frames=41, context_samples=64, context_windows=3,
                          context_encoder="cnn", context_stride=0,
                          output_channels=3, input_torque_normalization="legacy", output_normalization="tau_max")
        model = TorqueTransformer(cfg).eval()
        old_cfg = ModelConfig.from_checkpoint({"normalize_inputs": False})
        self.assertEqual(old_cfg.history_frames, 41)
        old = TorqueTransformer(old_cfg).eval()
        old.load_state_dict(model.state_dict())
        prefix = np.arange(600)
        np.testing.assert_array_equal(sample_context(prefix, 64, old_cfg.context_windows),
                                      prefix[np.linspace(0, 599, 64).round().astype(int)])
        windows = torch.randn(2, 3, 64, 6, 9)
        with torch.no_grad():
            separate = [old.encode_context(windows[:, i]) for i in range(3)]
            torch.testing.assert_close(model.encode_context(windows), torch.stack(separate).mean(0))

    def test_dilated_encoder_has_a_61_frame_local_receptive_field(self):
        model = TorqueTransformer(ModelConfig(width=4))
        for layer in model.context_encoder:
            if isinstance(layer, torch.nn.Conv1d):
                torch.nn.init.constant_(layer.weight, 0.1)
                torch.nn.init.zeros_(layer.bias)
        x = torch.ones(1, 9, 129, requires_grad=True)
        hidden = x
        for layer in model.context_encoder:
            if isinstance(layer, torch.nn.AdaptiveAvgPool1d):
                break
            hidden = layer(hidden)
        self.assertEqual(hidden.shape, (1, 4, 129))
        gradient, = torch.autograd.grad(hidden[0, 0, 64], x)
        support = torch.nonzero(gradient.abs().sum((0, 1)) > 0).flatten()
        torch.testing.assert_close(support, torch.arange(34, 95))

    def test_new_checkpoint_restores_encoder_and_window_settings(self):
        from dataclasses import asdict

        config = ModelConfig(width=8)
        restored = ModelConfig.from_checkpoint(asdict(config))
        self.assertEqual(config, restored)
        model, loaded = TorqueTransformer(config).eval(), TorqueTransformer(restored).eval()
        loaded.load_state_dict(model.state_dict())
        windows = torch.randn(2, 12, 128, 3, 9)
        with torch.no_grad():
            torch.testing.assert_close(model.encode_context(windows), loaded.encode_context(windows))


if __name__ == "__main__":
    unittest.main()

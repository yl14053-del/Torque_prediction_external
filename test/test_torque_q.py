"""Measured-angle inputs, branch gradients and nine-feature checkpoint compatibility."""

import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import TorqueWindows, feature_names, model_features
from torque_estimation.model import ModelConfig, TorqueTransformer
from torque_estimation.model_concat import (
    ARCHITECTURE as CONCAT, SHARED_ARCHITECTURE as SHARED_CONCAT,
    ConcatModelConfig, TorqueTransformerConcat, SharedContextTransformerConcat,
)
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.model_transformer import (
    ARCHITECTURE as TEMPORAL, SHARED_ARCHITECTURE as SHARED_TEMPORAL,
    HistoryTransformerConfig, TorqueTransformerHistory, SharedContextTransformerHistory,
)
from torque_estimation.shared_context import ARCHITECTURE as SHARED, SharedContextTransformer


CASES = (
    (None, ModelConfig, TorqueTransformer, False),
    (SHARED, ModelConfig, SharedContextTransformer, True),
    (CONCAT, ConcatModelConfig, TorqueTransformerConcat, False),
    (SHARED_CONCAT, ConcatModelConfig, SharedContextTransformerConcat, True),
    (TEMPORAL, HistoryTransformerConfig, TorqueTransformerHistory, False),
    (SHARED_TEMPORAL, HistoryTransformerConfig, SharedContextTransformerHistory, True),
)


class JointAngleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(37)

    def test_feature_order_units_and_train_only_angle_statistics(self):
        q = np.array([[1., 2.], [3., 6.], [999., 999.]], dtype=np.float32)
        data = dict(q=q, q_cmd=q + 0.25, qd=np.full_like(q, 4), qd_max=np.array([2., 4.]),
                    joint_axis_base=np.ones((*q.shape, 3)), joint_pos_base=np.full((*q.shape, 3), 2.),
                    tau_rigid_nominal=np.full_like(q, 10), tau_max=np.array([100., 200.]))
        stats = dict(mean_nm=[2., 4.], scale_nm=[2., 3.])
        for normalized, mode in ((False, "reference_zscore"), (True, "reference_zscore"), (True, "legacy")):
            with self.subTest(normalized=normalized, mode=mode):
                config = ModelConfig(include_q=True, normalize_inputs=normalized, input_torque_normalization=mode)
                actual = model_features(data, 2., config, stats)
                old = model_features(data, 2., replace(config, include_q=False), stats)
                self.assertEqual(actual.shape, (3, 2, 10))
                self.assertEqual(feature_names(config)[6], "q")
                self.assertEqual(feature_names(config)[-1], "tau_rigid_nominal")
                np.testing.assert_array_equal(actual[..., 6], q)
                np.testing.assert_array_equal(np.delete(actual, 6, axis=-1), old)
                np.testing.assert_array_equal(actual[..., 7], 0.25)
                dataset = TorqueWindows.__new__(TorqueWindows)
                dataset.config = config
                dataset.episodes = [SimpleNamespace(x=torch.from_numpy(actual),
                                                     valid=torch.tensor([True, True, False]))]
                mean, scale = dataset.feature_stats()
                self.assertAlmostEqual(mean[6].item(), 3.)
                self.assertAlmostEqual(scale[6].item(), np.sqrt(3.5), places=6)
                model = TorqueTransformer(config)
                if normalized:
                    model.feature_mean.copy_(mean)
                    model.feature_scale.copy_(scale)
                    prepared = model._prepare_input(torch.from_numpy(actual[:2]))
                    self.assertAlmostEqual(prepared[..., 6].mean().item(), 0., places=6)
                    self.assertAlmostEqual(prepared[..., 6].std(unbiased=False).item(), 1., places=6)
                if mode == "reference_zscore":
                    self.assertEqual((mean[-1].item(), scale[-1].item()), (0., 1.))

    def test_ten_inputs_reach_history_current_and_both_context_encoders(self):
        for _, config_type, model_type, shared in CASES:
            for context_encoder in ("cnn", "dilated_cnn"):
                with self.subTest(model=model_type.__name__, context_encoder=context_encoder):
                    config = config_type(include_q=True, normalize_inputs=True, width=8, history_frames=3,
                                         context_samples=4, context_stride=2, context_windows=2,
                                         context_encoder=context_encoder)
                    model = model_type(config)
                    history = torch.randn(2, 6, 2, 10, requires_grad=True)
                    context = ([torch.randn(n, 2, 10, requires_grad=True) for n in (4, 7)] if shared
                               else torch.randn(2, 2, 4, 2, 10, requires_grad=True))
                    pred = model(history, context, torch.randn(2, 3))
                    self.assertEqual(pred.shape, (2, 4, 2, 2))
                    pred.square().sum().backward()
                    for branch in (model.current, model.context_encoder[0],
                                   model.history.input_projection if hasattr(model.history, "input_projection")
                                   else model.history):
                        gradient = branch.weight.grad[:, 6]
                        self.assertTrue(torch.isfinite(gradient).all())
                        self.assertGreater(gradient.abs().sum().item(), 0)
                    self.assertGreater(history.grad[..., 6].abs().sum().item(), 0)
                    for record in context if shared else [context]:
                        self.assertGreater(record.grad[..., 6].abs().sum().item(), 0)
                    with self.assertRaises(ValueError):
                        model.predict(history[..., :9], torch.randn(2, 2, 8), torch.randn(2, 3))
                    wrong_context = [torch.randn(4, 2, 9)] if shared else torch.randn(2, 2, 4, 2, 9)
                    with self.assertRaises(ValueError):
                        model.encode_context(wrong_context)

    def test_servo_features_without_joint_geometry(self):
        q = np.array([[1., 2.], [3., 4.]])
        data = dict(q=q, q_cmd_servo=q - 0.25, qd=q * 2, qd_max=np.array([2., 4.]),
                    tau_rigid_nominal=q * 10)
        stats = dict(mean_nm=[2., 4.], scale_nm=[2., 3.])
        cfg = ModelConfig(include_joint_geometry=False, include_q=False, q_command_field="q_cmd_servo",
                          normalize_inputs=True)
        self.assertEqual(feature_names(cfg), ("q_cmd_servo_minus_q", "qd", "tau_rigid_nominal"))
        x = model_features(data, 1.3, cfg, stats)
        self.assertEqual(x.shape, (2, 2, 3))
        np.testing.assert_array_equal(x[..., 0], -0.25)
        np.testing.assert_array_equal(x[..., 1], data["qd"] / data["qd_max"])
        np.testing.assert_allclose(x[..., 2], (data["tau_rigid_nominal"] - stats["mean_nm"]) / stats["scale_nm"])
        shifted = dict(data, q=q + 1, q_cmd_servo=data["q_cmd_servo"] + 1)
        np.testing.assert_array_equal(model_features(shifted, 1.3, cfg, stats), x)
        with_q = replace(cfg, include_q=True)
        self.assertEqual(with_q.input_dim, 4)
        np.testing.assert_array_equal(model_features(data, 1.3, with_q, stats)[..., 1:], x)

    def test_servo_tracking_error_replaces_the_command_channel(self):
        q = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        data = dict(q=q, q_cmd=q + 0.25, q_cmd_servo=q - 0.5, qd=np.zeros_like(q),
                    joint_axis_base=np.ones((*q.shape, 3)), joint_pos_base=np.zeros((*q.shape, 3)),
                    tau_rigid_nominal=np.zeros_like(q))
        for include_q in (False, True):
            config = ModelConfig(include_q=include_q, q_command_field="q_cmd_servo")
            baseline = model_features(data, None, replace(config, q_command_field="q_cmd"))
            servo = model_features(data, None, config)
            index = feature_names(config).index("q_cmd_servo_minus_q")
            np.testing.assert_array_equal(servo[..., index], -0.5)
            np.testing.assert_array_equal(baseline[..., index], 0.25)
            np.testing.assert_array_equal(np.delete(servo, index, axis=-1), np.delete(baseline, index, axis=-1))
        with self.assertRaisesRegex(ValueError, "q_cmd_servo"):
            model_features({key: value for key, value in data.items() if key != "q_cmd_servo"}, None, config)

    def test_new_and_unversioned_nine_input_checkpoints_restore_identical_predictions(self):
        for architecture, config_type, model_type, shared in CASES:
            for include_q in (False, True):
                with self.subTest(model=model_type.__name__, include_q=include_q):
                    config = config_type(include_q=include_q, normalize_inputs=True, width=8, history_frames=3,
                                         context_samples=4, context_stride=2, context_windows=2)
                    original = model_type(config).eval()
                    original.feature_mean.copy_(torch.arange(config.input_dim) / 10)
                    original.feature_scale.copy_(torch.arange(config.input_dim) + 1)
                    settings = asdict(config)
                    del settings["include_joint_geometry"]
                    del settings["q_command_field"]
                    if not include_q:
                        del settings["include_q"]  # Exact schema of existing nine-feature checkpoints.
                    restored = model_from_checkpoint(dict(architecture=architecture, model_config=settings,
                                                          state_dict=original.state_dict()), require_shared=shared).eval()
                    self.assertEqual(restored.config.input_dim, 10 if include_q else 9)
                    self.assertEqual(restored.config.q_command_field, "q_cmd")
                    history = torch.randn(2, 6, 2, config.input_dim)
                    context = ([torch.randn(n, 2, config.input_dim) for n in (4, 7)] if shared
                               else torch.randn(2, 2, 4, 2, config.input_dim))
                    gravity = torch.randn(2, 3)
                    with torch.no_grad():
                        expected = original(history, context, gravity)
                        actual = restored(history, context, gravity)
                        changed = history.clone()
                        changed[:, 4:] += 100
                        future = restored(changed, context, gravity)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(actual[:, :2], future[:, :2], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

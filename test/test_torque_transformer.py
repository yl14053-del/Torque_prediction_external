"""Temporal history windows, gradients, checkpoint routing and joint masking."""

import io
import sys
import unittest
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.model_concat import ConcatModelConfig, SharedContextTransformerConcat, TorqueTransformerConcat
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.model_transformer import (
    ARCHITECTURE, SHARED_ARCHITECTURE, HistoryTransformerConfig, HistoryTransformerEncoder,
    SharedContextTransformerHistory, TorqueTransformerHistory,
)


class HistoryTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(31)
        self.config = HistoryTransformerConfig(width=8, history_frames=5, history_heads=2,
                                               history_layers=2, history_window_batch_size=3,
                                               context_samples=8, context_stride=4, context_windows=2)

    def test_default_dimensions_and_invalid_configurations(self):
        model = TorqueTransformerHistory().eval()
        self.assertIsInstance(model.history, HistoryTransformerEncoder)
        self.assertEqual(model.history.input_projection.weight.shape, (48, 9))
        self.assertEqual(model.history.position.shape, (81, 48))
        self.assertEqual(len(model.history.blocks), 1)
        self.assertEqual(model.history.blocks[0].self_attn.num_heads, 4)
        self.assertEqual(model.history.blocks[0].linear1.out_features, 96)
        self.assertEqual(model.config.d_model, 128)
        self.assertEqual(model.output[-1].weight.shape, (2, 128))
        with torch.no_grad():
            self.assertEqual(model.history(torch.randn(2, 9, 84)).shape, (2, 48, 4))
        for key in ("history_heads", "history_layers", "history_window_batch_size"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                HistoryTransformerConfig(**{key: 0})
        with self.assertRaisesRegex(ValueError, "history width"):
            HistoryTransformerConfig(width=10)
        with self.assertRaisesRegex(ValueError, "at least 81"):
            model.history(torch.randn(2, 9, 80))
        with self.assertRaises(ValueError):
            model.history(torch.randn(2, 81, 9))

    def test_context_and_fusion_branches_keep_their_original_implementation(self):
        base_config = ConcatModelConfig(**{field.name: getattr(self.config, field.name)
                                          for field in fields(ConcatModelConfig)})
        for base_type, new_type in ((TorqueTransformerConcat, TorqueTransformerHistory),
                                    (SharedContextTransformerConcat, SharedContextTransformerHistory)):
            with self.subTest(model=new_type.__name__):
                torch.manual_seed(19)
                original = base_type(base_config).eval()
                torch.manual_seed(19)
                updated = new_type(self.config).eval()
                for name, value in original.state_dict().items():
                    if not name.startswith("history."):
                        torch.testing.assert_close(value, updated.state_dict()[name], rtol=0, atol=0)
                context = ([torch.randn(n, 3, 9) for n in (8, 17)]
                           if base_type is SharedContextTransformerConcat else torch.randn(2, 2, 8, 3, 9))
                with torch.no_grad():
                    torch.testing.assert_close(original.encode_context(context), updated.encode_context(context),
                                               rtol=0, atol=0)

    def test_window_sub_batches_preserve_outputs_and_gradients(self):
        small = HistoryTransformerEncoder(replace(self.config, history_window_batch_size=2)).double()
        large = HistoryTransformerEncoder(replace(self.config, history_window_batch_size=100)).double()
        large.load_state_dict(small.state_dict())
        x = torch.randn(2, 9, 9, dtype=torch.float64, requires_grad=True)
        other_x = x.detach().clone().requires_grad_()
        actual, expected = small(x), large(other_x)
        torch.testing.assert_close(actual, expected)
        weights = torch.randn_like(actual)
        (actual * weights).sum().backward()
        (expected * weights).sum().backward()
        torch.testing.assert_close(x.grad, other_x.grad)
        for actual_parameter, expected_parameter in zip(small.parameters(), large.parameters()):
            torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad)
        self.assertGreater(small.position.grad.abs().sum().item(), 0)

    def test_multi_layer_predictions_use_only_their_own_history_window(self):
        model = TorqueTransformerHistory(self.config).eval()
        history = torch.randn(2, 11, 3, 9)
        context, gravity = torch.randn(2, 3, 8), torch.randn(2, 3)
        with torch.no_grad():
            expected = model.predict(history, context, gravity)
            single_windows = torch.cat([model.predict(history[:, i:i + 5], context, gravity)
                                        for i in range(7)], dim=1)
            shifted_chunk = model.predict(history[:, 3:], context, gravity)
            future = history.clone()
            future[:, 7:] += 10 * torch.randn_like(future[:, 7:])
            changed_future = model.predict(future, context, gravity)
            old_past = history.clone()
            old_past[:, 0] += 10 * torch.randn_like(old_past[:, 0])
            changed_past = model.predict(old_past, context, gravity)
        torch.testing.assert_close(expected, single_windows)
        torch.testing.assert_close(expected[:, 3:], shifted_chunk)
        torch.testing.assert_close(expected[:, :3], changed_future[:, :3], rtol=0, atol=0)
        torch.testing.assert_close(expected[:, 1:], changed_past[:, 1:], rtol=0, atol=0)
        self.assertGreater((expected[:, 3:] - changed_future[:, 3:]).abs().sum().item(), 0)
        self.assertGreater((expected[:, :1] - changed_past[:, :1]).abs().sum().item(), 0)

    def test_history_encoder_keeps_joints_independent_and_uses_time_positions(self):
        encoder = HistoryTransformerEncoder(self.config).eval()
        x = torch.randn(3, 9, 5)
        with torch.no_grad():
            expected = encoder(x)
            changed = x.clone()
            changed[1] += 5
            actual = encoder(changed)
            shuffled = encoder(x[..., [2, 0, 3, 1, 4]])
        torch.testing.assert_close(expected[[0, 2]], actual[[0, 2]], rtol=0, atol=0)
        self.assertGreater((expected - shuffled).abs().sum().item(), 1e-7)

    def test_forward_backward_for_both_context_modes(self):
        for model_type in (TorqueTransformerHistory, SharedContextTransformerHistory):
            with self.subTest(model=model_type.__name__):
                model = model_type(self.config)
                history = torch.randn(2, 9, 3, 9, requires_grad=True)
                gravity = torch.randn(2, 3, requires_grad=True)
                context = ([torch.randn(n, 3, 9, requires_grad=True) for n in (8, 17)]
                           if model_type is SharedContextTransformerHistory
                           else torch.randn(2, 2, 8, 3, 9, requires_grad=True))
                mask = torch.tensor([[True, True, False], [True, True, True]])
                prediction = model(history, context, gravity, mask)
                self.assertEqual(prediction.shape, (2, 5, 3, 2))
                self.assertTrue(torch.isfinite(prediction).all())
                self.assertEqual(prediction[0, :, 2].count_nonzero().item(), 0)
                prediction.square().mean().backward()
                for branch in (model.history, model.current, model.gravity, model.context_encoder):
                    gradients = [p.grad for p in branch.parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
                self.assertGreater(model.history.position.grad.abs().sum().item(), 0)
                self.assertGreater(history.grad.abs().sum().item(), 0)
                self.assertGreater(gravity.grad.abs().sum().item(), 0)
                for record in context if isinstance(context, list) else [context]:
                    self.assertGreater(record.grad.abs().sum().item(), 0)

    def test_padded_joints_do_not_affect_predictions(self):
        model = SharedContextTransformerHistory(self.config).eval()
        history = torch.randn(2, 9, 3, 9)
        context, gravity = torch.randn(2, 3, 8), torch.randn(2, 3)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        with torch.no_grad():
            expected = model.predict(history, context, gravity, mask)
            history[0, :, 2] += 1000
            context[0, 2] -= 1000
            actual = model.predict(history, context, gravity, mask)
            unpadded = model.predict(history[:1, :, :2], context[:1, :2], gravity[:1])
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(actual[:1, :, :2], unpadded)

    def test_checkpoint_roundtrip_restores_positions_and_temporal_settings(self):
        for model_type, architecture, shared in ((TorqueTransformerHistory, ARCHITECTURE, False),
                                                (SharedContextTransformerHistory, SHARED_ARCHITECTURE, True)):
            with self.subTest(model=model_type.__name__):
                model = model_type(self.config).eval()
                checkpoint = dict(architecture=architecture, model_config=asdict(self.config),
                                  state_dict=model.state_dict())
                buffer = io.BytesIO()
                torch.save(checkpoint, buffer)
                buffer.seek(0)
                loaded = model_from_checkpoint(torch.load(buffer, weights_only=True), require_shared=shared).eval()
                self.assertIs(type(loaded), model_type)
                self.assertEqual(loaded.config, self.config)
                torch.testing.assert_close(model.history.position, loaded.history.position, rtol=0, atol=0)
                args = (torch.randn(1, 8, 3, 9), torch.randn(1, 3, 8), torch.randn(1, 3))
                with torch.no_grad():
                    torch.testing.assert_close(model.predict(*args), loaded.predict(*args), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""Concat feature alignment, causal predictions and checkpoint compatibility."""

import io
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.model import ModelConfig, TorqueTransformer
from torque_estimation.model_concat import (
    ARCHITECTURE, SHARED_ARCHITECTURE, ConcatModelConfig,
    SharedContextTransformerConcat, TorqueTransformerConcat,
)
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.shared_context import ARCHITECTURE as ADD_SHARED_ARCHITECTURE, SharedContextTransformer


class ConcatModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(23)

    def test_default_dimensions_and_attention_validation(self):
        model = TorqueTransformerConcat()
        self.assertEqual(model.history.weight.shape, (48, 9, 81))
        self.assertEqual(ConcatModelConfig.from_checkpoint({}).history_frames, 41)
        self.assertEqual(model.current.weight.shape, (24, 9))
        self.assertEqual(model.gravity.weight.shape, (8, 3))
        self.assertEqual(model.config.d_model, 128)
        self.assertEqual(len(model.blocks), 2)
        self.assertEqual(model.blocks[0].self_attn.num_heads, 4)
        self.assertEqual(model.blocks[0].linear1.out_features, 256)
        self.assertEqual(model.output[0].normalized_shape, (128,))
        self.assertEqual(model.output[1].weight.shape, (2, 128))
        with self.assertRaisesRegex(ValueError, "divisible"):
            ConcatModelConfig(current_width=23)
        for field in ("history_frames", "width", "current_width", "gravity_width", "heads", "layers"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ConcatModelConfig(**{field: 0})
        # Only the fused width must divide heads, not the encoder width.
        narrow = TorqueTransformerConcat(ConcatModelConfig(width=10))
        self.assertEqual(narrow.blocks[0].self_attn.embed_dim, 52)

    def test_four_branch_order_time_alignment_and_broadcasting(self):
        model = TorqueTransformerConcat(ConcatModelConfig(history_frames=3)).eval()
        with torch.no_grad():
            for branch in (model.history, model.current, model.gravity):
                branch.weight.zero_()
                branch.bias.zero_()
            model.history.weight[:, 0, -1] = torch.arange(1, 49)
            model.current.weight[:, 1] = torch.arange(1, 25)
            model.gravity.weight[:, 2] = torch.arange(1, 9)
        history = torch.randn(2, 6, 3, 9)
        context = torch.randn(2, 3, 48)
        gravity = torch.tensor([[0., 0., -1.], [0., 0., 2.]])
        captured = []
        hook = model.blocks[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
        try:
            with torch.no_grad():
                model.predict(history, context, gravity)
        finally:
            hook.remove()
        features = captured[0].reshape(2, 4, 3, 128)
        torch.testing.assert_close(features[..., :48], history[:, 2:, :, 0:1] * torch.arange(1, 49))
        torch.testing.assert_close(features[..., 48:72], history[:, 2:, :, 1:2] * torch.arange(1, 25))
        for batch in range(2):
            for time in range(4):
                torch.testing.assert_close(features[batch, time, :, 72:80],
                                           (gravity[batch, 2] * torch.arange(1, 9)).expand(3, 8))
                torch.testing.assert_close(features[batch, time, :, 80:], context[batch])

    def test_both_context_modes_backpropagate_through_all_branches(self):
        config = ConcatModelConfig(history_frames=5, context_samples=8, context_stride=4, context_windows=2)
        for model_type in (TorqueTransformerConcat, SharedContextTransformerConcat):
            with self.subTest(model=model_type.__name__):
                model = model_type(config)
                history = torch.randn(2, 9, 3, 9, requires_grad=True)
                gravity = torch.randn(2, 3, requires_grad=True)
                if model_type is SharedContextTransformerConcat:
                    context = [torch.randn(n, 3, 9, requires_grad=True) for n in (8, 17)]
                else:
                    context = torch.randn(2, 2, 8, 3, 9, requires_grad=True)
                mask = torch.tensor([[True, True, False], [True, True, True]])
                output = model(history, context, gravity, mask)
                self.assertEqual(output.shape, (2, 5, 3, 2))
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(output[0, :, 2].count_nonzero().item(), 0)
                output.square().mean().backward()
                for branch in (model.history, model.current, model.gravity, model.context_encoder):
                    gradients = [p.grad for p in branch.parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
                self.assertGreater(history.grad.abs().sum().item(), 0)
                self.assertGreater(gravity.grad.abs().sum().item(), 0)
                records = context if isinstance(context, list) else [context]
                for record in records:
                    self.assertGreater(record.grad.abs().sum().item(), 0)
                if model_type is SharedContextTransformerConcat:
                    self.assertGreater(model.window_score.weight.grad.abs().sum().item(), 0)

    def test_predictions_are_causal_and_match_individual_windows(self):
        model = TorqueTransformerConcat(ConcatModelConfig(history_frames=5)).eval()
        history = torch.randn(2, 11, 3, 9)
        context, gravity = torch.randn(2, 3, 48), torch.randn(2, 3)
        with torch.no_grad():
            together = model.predict(history, context, gravity)
            individually = torch.cat([model.predict(history[:, i:i + 5], context, gravity)
                                      for i in range(7)], dim=1)
            changed = history.clone()
            changed[:, 8:] += torch.randn_like(changed[:, 8:]) * 10
            other = model.predict(changed, context, gravity)
        torch.testing.assert_close(together, individually)
        torch.testing.assert_close(together[:, :4], other[:, :4], rtol=0, atol=0)
        self.assertGreater((together[:, 4:] - other[:, 4:]).abs().sum().item(), 0)

    def test_q_error_deltas_align_to_current_frame_and_survive_checkpoint(self):
        config = ConcatModelConfig(history_frames=5, normalize_inputs=True, include_q=True)
        model = SharedContextTransformerConcat(config).eval()
        history = torch.zeros(1, 7, 2, config.input_dim)
        history[0, :, 0, 7] = torch.tensor([0., 2., 4., 1., 6., 6., 0.])
        context = torch.randn(1, 2, config.width)
        gravity = torch.randn(1, 3)
        with torch.no_grad():
            model.feature_scale[7] = 2.
            original = model.predict(history, context, gravity)
            model.enable_q_error_deltas((1, 3))
            captured = []
            with model.q_error_projection.register_forward_pre_hook(
                lambda module, args: captured.append(args[0].detach())
            ):
                enabled = model.predict(history, context, gravity)
            torch.testing.assert_close(enabled, original, rtol=0, atol=0)
            torch.testing.assert_close(captured[0][0, :, 0], torch.tensor([[2.5, 2.], [0., 1.], [-3., -.5]]))
            self.assertEqual(captured[0][0, :, 1].count_nonzero().item(), 0)
            model.q_error_projection.weight.normal_()
            expected = model.predict(history, context, gravity)
            checkpoint = dict(model_config=asdict(model.config), state_dict=model.state_dict(),
                              architecture=SHARED_ARCHITECTURE)
            restored = model_from_checkpoint(checkpoint).eval()
            torch.testing.assert_close(restored.predict(history, context, gravity), expected, rtol=0, atol=0)
            changed = history.clone()
            changed[:, 6, :, 7] += 100
            actual = restored.predict(changed, context, gravity)
            torch.testing.assert_close(actual[:, :2], expected[:, :2], rtol=0, atol=0)

    def test_padded_joints_cannot_affect_real_joints(self):
        model = SharedContextTransformerConcat(ConcatModelConfig(history_frames=5)).eval()
        history = torch.randn(2, 9, 3, 9)
        context, gravity = torch.randn(2, 3, 48), torch.randn(2, 3)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        with torch.no_grad():
            expected = model.predict(history, context, gravity, mask)
            history[0, :, 2] += 1000
            context[0, 2] -= 1000
            actual = model.predict(history, context, gravity, mask)
            unpadded = model.predict(history[:1, :, :2], context[:1, :2], gravity[:1])
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(actual[:1, :, :2], unpadded)
        self.assertEqual(actual[0, :, 2].count_nonzero().item(), 0)

    def test_checkpoint_roundtrip_preserves_old_and_new_predictions(self):
        cases = (
            (None, TorqueTransformer, ModelConfig(width=8, history_frames=5)),
            (ADD_SHARED_ARCHITECTURE, SharedContextTransformer, ModelConfig(width=8, history_frames=5)),
            (ARCHITECTURE, TorqueTransformerConcat, ConcatModelConfig(history_frames=5)),
            (SHARED_ARCHITECTURE, SharedContextTransformerConcat, ConcatModelConfig(history_frames=5)),
        )
        for architecture, model_type, config in cases:
            with self.subTest(architecture=architecture):
                model = model_type(config).eval()
                checkpoint = dict(model_config=asdict(config), state_dict=model.state_dict())
                if architecture is not None:
                    checkpoint["architecture"] = architecture
                buffer = io.BytesIO()
                torch.save(checkpoint, buffer)
                buffer.seek(0)
                loaded = model_from_checkpoint(torch.load(buffer, weights_only=True)).eval()
                self.assertIs(type(loaded), model_type)
                self.assertEqual(loaded.config, config)
                args = (torch.randn(2, 8, 3, 9), torch.randn(2, 3, config.width), torch.randn(2, 3))
                with torch.no_grad():
                    torch.testing.assert_close(model.predict(*args), loaded.predict(*args), rtol=0, atol=0)

    def test_legacy_defaults_and_invalid_architecture(self):
        settings = {"width": 8, "history_frames": 5}
        old = TorqueTransformer(ModelConfig.from_checkpoint(settings)).eval()
        checkpoint = dict(model_config=settings, state_dict=old.state_dict())
        loaded = model_from_checkpoint(checkpoint).eval()
        self.assertEqual(loaded.config.output_channels, 3)
        self.assertEqual(loaded.config.output_normalization, "tau_max")
        args = (torch.randn(1, 8, 2, 9), torch.randn(1, 2, 8), torch.randn(1, 3))
        with torch.no_grad():
            torch.testing.assert_close(old.predict(*args), loaded.predict(*args), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "shared-context"):
            model_from_checkpoint(checkpoint, require_shared=True)
        with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
            model_from_checkpoint({**checkpoint, "architecture": "unknown_model"})


if __name__ == "__main__":
    unittest.main()

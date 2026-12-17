"""Sampling, startup masks and streaming parity for the dual-rate estimator."""

import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import Episode, collate_windows
from torque_estimation.history import batched_history_window, history_window, prediction_frame_indices
from torque_estimation.model_dual_rate import ARCHITECTURE, DualRateConfig, SharedContextDualRateTransformer
from torque_estimation.model_loading import model_from_checkpoint


class DualRateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(21)
        self.config = DualRateConfig(width=8, history_heads=2, history_frames=5, long_history_frames=4,
                                     history_window_batch_size=7, normalize_inputs=True)
        self.model = SharedContextDualRateTransformer(self.config)

    def test_default_architecture_and_checkpoint(self):
        model = SharedContextDualRateTransformer()
        self.assertEqual(model.config.d_model, 176)
        self.assertEqual(model.config.prediction_hz, 100)
        self.assertEqual(model.config.long_history_stride, 5)
        for encoder in (model.history, model.long_history):
            self.assertEqual(encoder.position.shape, (81, 48))
            self.assertEqual(encoder.input_projection.in_features, 10)
            self.assertEqual(len(encoder.blocks), 2)
            self.assertEqual(encoder.blocks[0].self_attn.num_heads, 4)
            self.assertEqual(encoder.blocks[0].linear1.out_features, 96)
        self.assertIsNot(model.history.position, model.long_history.position)
        self.assertEqual(len(model.blocks), 2)
        self.assertEqual(model.blocks[0].linear1.out_features, 352)
        checkpoint = dict(architecture=ARCHITECTURE, model_config=asdict(model.config),
                          state_dict=model.state_dict(), sample_hz=100)
        restored = model_from_checkpoint(checkpoint, require_shared=True)
        self.assertEqual(model.config, restored.config)
        torch.testing.assert_close(restored.long_history.position, model.long_history.position)

    def test_three_features_keep_the_separate_gravity_branch(self):
        cfg = replace(self.config, include_q=False, include_joint_geometry=False, q_command_field="q_cmd_servo")
        model = SharedContextDualRateTransformer(cfg)
        self.assertEqual(cfg.d_model, self.config.d_model)
        for layer in (model.current, model.history.input_projection, model.long_history.input_projection):
            self.assertEqual(layer.in_features, 3)
        self.assertEqual(model.context_encoder[0].in_channels, 3)
        history = batched_history_window(torch.randn(12, 2, 3), 0, 12, cfg)
        context, gravity = torch.randn(1, 10, 2, 3), torch.randn(1, 3)
        prediction = model(history, context, gravity)
        prediction.square().sum().backward()
        self.assertGreater(model.gravity.weight.grad.abs().sum().item(), 0)
        restored = model_from_checkpoint(dict(architecture=ARCHITECTURE, model_config=asdict(cfg),
                                              state_dict=model.state_dict()))
        torch.testing.assert_close(restored(history, context, gravity), prediction)

    def test_alignment_keeps_inputs_labels_and_task_start_on_the_same_grid(self):
        time = 1.0 + np.arange(12) / 200
        frames = prediction_frame_indices(time, 100)
        np.testing.assert_array_equal(frames, np.arange(0, 12, 2))
        np.testing.assert_array_equal(prediction_frame_indices(time[frames], 100), np.arange(6))
        observation = torch.arange(12)
        episode = Episode(observation, None, torch.zeros(3), observation * 10, torch.ones(1),
                          observation % 4 == 0, observation == 4, first=3,
                          state_targets=observation == 4, time_s=time)
        episode.align_for_prediction(self.config, 200)
        self.assertEqual(episode.first, 2)
        torch.testing.assert_close(episode.x, observation[frames])
        torch.testing.assert_close(episode.target, observation[frames] * 10)
        torch.testing.assert_close(episode.valid, observation[frames] % 4 == 0)
        torch.testing.assert_close(episode.contact, observation[frames] == 4)
        torch.testing.assert_close(episode.state_targets, episode.contact)
        with self.assertRaises(ValueError):
            prediction_frame_indices(np.delete(time, 5), 100)

    def test_masked_padding_and_gradients_in_mixed_joint_batch(self):
        items = []
        for joints, frames, start in ((2, 4, 0), (3, 13, 4)):
            x = torch.randn(frames, joints, self.config.input_dim)
            history = history_window(x, start, start + 25, self.config)
            items.append(dict(history=history, rated=torch.ones(joints)))
        batch = collate_windows(items)
        history = batch["history"]
        changed = history._replace(short=history.short.masked_fill(~history.short_valid[..., None, None], float("nan")),
                                   long=history.long.masked_fill(~history.long_valid[..., None, None], float("nan")))
        context = torch.randn(2, 3, self.config.width)
        gravity = torch.randn(2, 3)
        prediction = self.model.predict(history, context, gravity, batch["joints"])
        actual = self.model.predict(changed, context, gravity, batch["joints"])
        torch.testing.assert_close(actual, prediction)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(actual[0, :, 2].abs().sum().item(), 0)
        actual[:, :4, :, 1].square().sum().backward()
        for encoder in (self.model.history, self.model.long_history):
            self.assertGreater(encoder.position.grad.abs().sum().item(), 0)

    @torch.inference_mode()
    def test_stream_matches_chunks_and_encodes_long_history_on_slow_ticks(self):
        model = self.model.eval()
        x = torch.randn(39, 3, self.config.input_dim)
        context, gravity = torch.randn(1, 3, self.config.width), torch.randn(1, 3)

        def outputs(record, start, end):
            history = batched_history_window(record, start, end, self.config)
            return model.denormalize_output(model.predict(history, context, gravity))[0, :, :, 1]

        expected = outputs(x, 0, len(x))
        chunked = torch.cat([outputs(x, start, min(start + 7, len(x))) for start in range(0, len(x), 7)])
        torch.testing.assert_close(expected, chunked)
        changed = x.clone()
        changed[18:] += 100
        torch.testing.assert_close(expected[:18], outputs(changed, 0, len(x))[:18])
        history = batched_history_window(x, 0, 9, self.config)
        torch.testing.assert_close(history.long[history.long_valid], x[[0, 5]])
        self.assertEqual(history.long_index.tolist(), [[0, 0, 0, 0, 0, 1, 1, 1, 1]])

        calls = []
        stream = model.stream(context, gravity)
        hook = model.long_history.register_forward_pre_hook(lambda module, args: calls.append(stream.frame))
        try:
            online = torch.stack([stream.step(frame) for frame in x])
            self.assertEqual(calls, list(range(0, len(x), 5)))
            torch.testing.assert_close(expected, online)
            stream.reset()
            torch.testing.assert_close(expected[0], stream.step(x[0]))
            self.assertEqual(calls[-1], 0)
        finally:
            hook.remove()


if __name__ == "__main__":
    unittest.main()

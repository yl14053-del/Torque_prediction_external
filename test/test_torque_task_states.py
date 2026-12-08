"""Check task label alignment, masks and causal inference for the auxiliary head."""

from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.model_concat import ConcatModelConfig, SharedContextTransformerConcat, SHARED_ARCHITECTURE
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.task_states import TASK_STATES, predict_window, read_task_states, task_state_loss, task_state_outputs
from torque_estimation.task_validation import evaluate_states, state_metrics


class TaskStateTests(unittest.TestCase):
    def test_sidecar_alignment_and_unknown_lift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = Path("run_0/config_0000/episodes/episode_00000.npz")
            path, sidecar = root / relative, root / "labels" / relative
            sidecar.parent.mkdir(parents=True)
            time = np.arange(4, dtype=np.float32) / 200
            labels = dict(track_id=str(relative.with_suffix("")), frame_index=np.arange(4), time_s=time,
                          contact=np.array([False, True, True, False]), suction=np.array([False, False, True, False]),
                          lifted=np.zeros(4, bool), dropped=np.zeros(4, bool), lifted_available=np.bool_(False))
            np.savez(sidecar, **labels)
            target, available = read_task_states(path, root / "labels", time)
            self.assertEqual(available.tolist(), [True, True, False, True])
            self.assertFalse(target[:, 2].any())
            labels["lifted_available"] = np.bool_(True)
            np.savez(sidecar, **labels)
            self.assertTrue(read_task_states(path, root / "labels", time)[1].all())
            with self.assertRaisesRegex(ValueError, "timestamps"):
                read_task_states(path, root / "labels", time + np.float32(0.005))

    def test_unavailable_label_has_zero_gradient(self):
        logits = torch.zeros(1, 2, len(TASK_STATES), requires_grad=True)
        target = torch.zeros_like(logits)
        mask = torch.tensor([[[True, True, False, True], [False, False, False, False]]])
        loss = task_state_loss(logits, target, mask, torch.ones(len(TASK_STATES)))
        loss.backward()
        self.assertAlmostEqual(loss.item(), np.log(2), places=6)
        self.assertTrue((logits.grad[mask] > 0).all())
        self.assertTrue((logits.grad[~mask] == 0).all())

    def test_checkpoint_restores_auxiliary_head_and_causal_predictions(self):
        config = ConcatModelConfig(history_frames=5, width=4, current_width=4, gravity_width=4)
        model = SharedContextTransformerConcat(config).eval()
        history = torch.randn(1, 10, 2, config.input_dim)
        context = torch.randn(1, 2, config.width)
        gravity = torch.randn(1, 3)
        with torch.no_grad():
            original, absent = predict_window(model, history, context, gravity)
            self.assertIsNone(absent)
            model.enable_task_state_head()
            checkpoint = dict(architecture=SHARED_ARCHITECTURE, model_config=asdict(config),
                              state_dict=model.state_dict(), task_state_names=list(TASK_STATES))
            restored = model_from_checkpoint(checkpoint, require_shared=True).eval()
            torque, states = predict_window(restored, history, context, gravity)
            self.assertEqual(tuple(states.shape), (1, 6, 4))
            torch.testing.assert_close(torque, original, rtol=0, atol=0)
            changed = history.clone()
            changed[:, 7:] += 100
            _, changed_states = predict_window(restored, changed, context, gravity)
            torch.testing.assert_close(changed_states[:, :3], states[:, :3], rtol=0, atol=0)

    def test_decoding_preserves_lift_latch_and_checks_no_lift_false_alarm(self):
        p = np.array([[.1, .1, .1, .1], [.8, .8, .8, .1], [.8, .8, .1, .1], [.1, .1, .1, .9]])
        output = task_state_outputs(p)
        np.testing.assert_array_equal(output["task_state"][:, 2], [False, True, True, True])
        np.testing.assert_array_equal(output["loaded"], [False, True, True, False])
        metrics = evaluate_states({"lifted": np.zeros(4, bool)}, np.arange(4), np.ones(4, bool),
                                  output["task_state"], 200)
        self.assertEqual(metrics["lifted"]["predicted_first_frame"], 1)
        self.assertIsNone(metrics["lifted"]["first_event_error_ms"])
        self.assertEqual(state_metrics([{"task_state_metrics": metrics}])["lifted"]["false_alarm_trajectories"], 1)

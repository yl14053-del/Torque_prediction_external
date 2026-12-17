"""Integration checks for normalization, cosine updates and shared-context diagnostics."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from plot_torque_prediction import recorded_flange_jacobians
import train_torque_shared_context as trainer
from train_torque_shared_context import tool_delta_loss
from torque_estimation.data import feature_names, model_features, read_episode
from torque_estimation.debug import context_diagnostics
from torque_estimation.model import ModelConfig, TorqueTransformer
from torque_estimation.model_concat import ARCHITECTURE as CONCAT_ARCHITECTURE, SHARED_ARCHITECTURE
from torque_estimation.model_loading import model_from_checkpoint
from torque_estimation.model_transformer import (
    ARCHITECTURE as HISTORY_TRANSFORMER_ARCHITECTURE,
    SHARED_ARCHITECTURE as SHARED_HISTORY_TRANSFORMER_ARCHITECTURE,
    HistoryTransformerEncoder,
)
from torque_estimation.shared_context import SharedContextTransformer
from torque_estimation.train import per_output_loss


class SharedTrainingTests(unittest.TestCase):
    def test_evt_flange_jacobian_uses_recorded_base_and_flange_frames(self):
        half = np.sqrt(0.5)
        source = {
            "base_pos_world": np.array([[10., 20., 30.]]),
            "base_quat_world": np.array([[half, 0., 0., half]]),
            "flange_pos_world": np.array([[10., 22., 30.]]),
            "flange_quat_world": np.array([[0., 0., 0., -1.]]),
            "joint_pos_base": np.zeros((1, 2, 3)),
            "joint_axis_base": np.array([[[0., 0., 1.], [0., 1., 0.]]]),
        }
        jacobian = recorded_flange_jacobians(source, np.array([0]))
        expected = np.array([[[2., 0.], [0., 0.], [0., -2.], [0., 1.], [0., 0.], [1., 0.]]])
        np.testing.assert_allclose(jacobian, expected, atol=1e-12)

    def test_loss_uses_nm_and_backpropagates_through_output_zscore(self):
        model = TorqueTransformer(ModelConfig(width=8))
        model.output_mean.copy_(torch.tensor([3.0, -2.0]))
        model.output_scale.copy_(torch.tensor([2.0, 10.0]))
        pred = torch.tensor([[[[0.25, 0.05], [0.25, 0.05]]]], requires_grad=True)
        target = torch.tensor([3.0, -2.0]).expand_as(pred)
        rated = torch.tensor([10.0, 100.0])
        nm = model.denormalize_output(pred, rated)
        torch.testing.assert_close(nm, model.denormalize_output(pred, rated * 100))
        torch.testing.assert_close(model.normalize_output(nm), pred)
        losses = per_output_loss(nm, target, "smooth_l1")
        torch.testing.assert_close(losses, torch.tensor([0.125, 0.375]).expand_as(pred))
        losses.sum(-1).mean().backward()
        torch.testing.assert_close(pred.grad, torch.tensor([0.5, 7.5]).expand_as(pred))
        motor, tool = model.torques_nm(pred, torch.full((1, 1, 2), 2.0), rated)
        torch.testing.assert_close(motor, torch.full((1, 1, 2), 5.5))
        torch.testing.assert_close(tool, torch.full((1, 1, 2), -1.5))
        expected = torch.tensor([0.5, 1.5]).expand_as(pred) * np.log1p(1.0)
        torch.testing.assert_close(per_output_loss(nm, target, "log1p", beta_nm=0.5), expected)

    def test_high_torque_weight_only_increases_tool_loss_at_or_above_threshold(self):
        target = torch.tensor([[3.0, 14.0], [3.0, -15.0], [3.0, 16.0]])
        pred = target + 0.5
        baseline = per_output_loss(pred, target, "smooth_l1")
        weighted = per_output_loss(pred, target, "smooth_l1", tool_high_torque_weight=2.0)
        torch.testing.assert_close(weighted[:, 0], baseline[:, 0])
        torch.testing.assert_close(weighted[:, 1], torch.tensor([0.375, 0.75, 0.75]))
        previous = per_output_loss(pred, target, "smooth_l1", tool_high_torque_weight=2.0,
                                   output_weights=torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(previous[:, 0], weighted[:, 0])
        torch.testing.assert_close(previous[:, 1], torch.tensor([0.25, 0.5, 0.5]))

    def test_tool_delta_loss_excludes_invalid_spans_and_padded_joints(self):
        error = torch.tensor([[[2., 100.], [6., 200.], [6., 300.], [100., 400.],
                               [4., 500.], [5., 600.], [7., 700.], [999., 800.]]], requires_grad=True)
        valid = torch.tensor([[True, True, True, False, True, True, True, False]])
        joints = torch.tensor([[True, False]])
        loss = tool_delta_loss(error, valid, joints, lag=2, beta_nm=1.0)
        torch.testing.assert_close(loss, torch.tensor(3.0))  # Mean of Smooth L1 at 4 and 3 Nm.
        loss.backward()
        expected_grad = torch.zeros_like(error)
        expected_grad[0, [0, 2, 4, 6], 0] = torch.tensor([-0.5, 0.5, -0.5, 0.5])
        torch.testing.assert_close(error.grad, expected_grad)

        ramp = torch.arange(21, dtype=torch.float32).reshape(1, 21, 1).requires_grad_()
        valid = torch.ones((1, 21), dtype=torch.bool)
        joints = torch.ones((1, 1), dtype=torch.bool)
        torch.testing.assert_close(tool_delta_loss(ramp, valid, joints, lag=20, beta_nm=1.0), torch.tensor(19.5))
        valid[0, 9] = False
        empty_loss = tool_delta_loss(ramp, valid, joints, lag=20, beta_nm=1.0)
        torch.testing.assert_close(empty_loss, torch.tensor(0.0))
        empty_loss.backward()
        torch.testing.assert_close(ramp.grad, torch.zeros_like(ramp))

    def test_probes_remove_hooks_and_detect_dead_context_features(self):
        model = SharedContextTransformer(ModelConfig(width=8)).train()
        for layer in model.context_encoder:
            if isinstance(layer, torch.nn.Conv1d):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
        sources = [dict(config="a", source="a.npz", kind="multisine_3s"),
                   dict(config="b", source="b.npz", kind="multisine_3s")]
        result = context_diagnostics(model, [torch.randn(150, 2, 9), torch.randn(200, 2, 9)], sources, "cpu")
        self.assertTrue(model.training)
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))
        for record in result["records"]:
            self.assertEqual(record["layers"]["gelu_3"]["near_zero_fraction_per_joint"], [1, 1])
            self.assertEqual(record["embedding_std_per_joint"], [0, 0])
        self.assertEqual(result["variation"][0]["configs"], 2)
        np.testing.assert_allclose(result["variation"][0]["code_std_across_configs_per_joint"], [0, 0], atol=1e-7)

    @contextmanager
    def sample_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "data"
            run.mkdir()
            (run / "parameters.json").write_text(json.dumps({
                "format_version": 2, "config": {"robot": {"xml": "robot/ur10e/ur10e.xml"},
                                                "sim": {"sample_hz": 200}},
                "config_ids": ["config_0000", "config_0001"], "contexts": {"multisine_3s": 3.0},
            }))
            for index in range(2):
                folder = run / f"config_{index:04d}"
                (folder / "contexts").mkdir(parents=True)
                (folder / "episodes").mkdir()
                (folder / "robot_config.json").write_text(json.dumps({"seed": index, "params": {"id": index}}))
                rng = np.random.default_rng(index)
                for calibration in (True, False):
                    count, joints = 160 if calibration else 180, 2
                    pos = rng.normal(size=(count, joints, 3)).astype(np.float32)
                    if index == 0:
                        pos += 100  # Held-out config must not enter fitted statistics.
                    flags = np.zeros(count, bool)
                    rated = np.array([10, 20], np.float32)
                    rigid = rng.normal(size=(count, joints)).astype(np.float32) * rated
                    if index == 0:
                        rigid += 1000  # Held-out torque must not affect reference statistics.
                    arrays = dict(joint_pos_base=pos, joint_axis_base=rng.normal(size=pos.shape).astype(np.float32),
                                  q=rng.normal(size=(count, joints)).astype(np.float32) + (100 if index == 0 else 0),
                                  q_cmd=rng.normal(size=(count, joints)).astype(np.float32) * 0.01,
                                  qd=rng.normal(size=(count, joints)).astype(np.float32),
                                  tau_rigid_nominal=rigid, tau_motor=rigid + 0.1,
                                  tau_ext_tool=np.zeros_like(rigid), tau_ext_link=np.zeros_like(rigid),
                                  tau_max=rated, qd_max=np.array([2, 3], np.float32),
                                  gravity_dir_base=np.array([0, 0, -1], np.float32),
                                  limit_active=flags, self_collision=flags, ext_tool_active=flags,
                                  ext_link_active=flags, cube_in_hand=flags)
                    arrays["q_cmd_servo"] = arrays["q"] + np.float32(0.25)
                    if calibration:
                        arrays.update(task_phase=np.zeros(count, np.int16),
                                      time_s=np.arange(1, count + 1, dtype=np.float32) / 200)
                        stem = folder / "contexts/multisine_3s"
                    else:
                        arrays["tau_ext_tool"][140:] = 0.2
                        arrays["tau_ext_link"][140:] = 0.7
                        arrays["ext_tool_active"] = np.arange(count) >= 140
                        arrays.update(task_phase=np.where(np.arange(count) < 100, -1, 2).astype(np.int16),
                                      task_start_frame=np.array(100),
                                      time_s=(np.arange(count, dtype=np.float32) - 99) / 200)
                        stem = folder / "episodes/episode_00000"
                    np.savez(stem.with_suffix(".npz"), **arrays)
                    stem.with_suffix(".json").write_text(json.dumps({"complete": True}))
            yield root, run

    def test_failed_checkpoint_keeps_previous_file(self):
        def fail_save(checkpoint, stream):
            stream.write(b"partial")
            raise OSError("write failed")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            trainer.write_checkpoint(path, {"updates": 10})
            with patch.object(torch, "save", fail_save), self.assertRaises(OSError):
                trainer.write_checkpoint(path, {"updates": 20})
            self.assertEqual(torch.load(path, weights_only=True), {"updates": 10})
            trainer.write_checkpoint(path, {"updates": 30})
            self.assertEqual(torch.load(path, weights_only=True), {"updates": 30})

    def test_resume_replays_batches_and_crops_after_interruption(self):
        with self.sample_data() as (root, run):
            control, restarted = root / "control", root / "restarted"
            args = ["--data", str(run), "--epochs", "2", "--batch-size", "1", "--chunk", "12",
                    "--fusion", "concat", "--history-encoder", "dual-rate-transformer", "--joint-layers", "2",
                    "--reference-context-type", "multisine_3s", "--device", "cpu", "--threads", "1",
                    "--debug-every", "1", "--checkpoint-steps", "2", "--checkpoint-every", "10",
                    "--full-probability", "0", "--crop-seconds", "0.1", "0.6"]
            write = trainer.write_checkpoint

            def interrupt(path, checkpoint):
                write(path, checkpoint)
                if path.name == "latest.pt" and checkpoint["updates"] == stop:
                    if checkpoint["training_state"]["complete"] == at_boundary:
                        raise InterruptedError

            def run_cli(*options):
                with patch.object(sys, "argv", ["train", *options]):
                    trainer.main()

            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            run_cli(*args, "--output", str(control))
            with patch.object(trainer, "write_checkpoint", interrupt):
                stop, at_boundary = 2, False
                with self.assertRaises(InterruptedError):
                    run_cli(*args, "--output", str(restarted))
                with (restarted / "debug.jsonl").open("ab") as stream:
                    stream.write(b'{"partial":')
                stop, at_boundary = 4, True
                with self.assertRaises(InterruptedError):
                    run_cli("--resume", str(restarted), "--load-workers", "2")
                self.assertTrue((restarted / "best.pt").exists())
                self.assertFalse((restarted / "epoch_0001.pt").exists())
            run_cli("--resume", str(restarted / "latest.pt"))
            for name in ("metrics.jsonl", "debug.jsonl", "context_comparison.json"):
                self.assertEqual((control / name).read_bytes(), (restarted / name).read_bytes())
            for name in ("latest.pt", "best.pt"):
                a, b = [torch.load(p / name, map_location="cpu", weights_only=True) for p in (control, restarted)]
                torch.testing.assert_close(a["state_dict"], b["state_dict"], rtol=0, atol=0)
                self.assertEqual(a["updates"], b["updates"])
                if name == "latest.pt":
                    self.assertIn("--load-workers", b["training_state"]["argv"])
                    for key in ("scheduler", "optimizer", "sampler_rng", "crop_rng", "torch_rng"):
                        torch.testing.assert_close(a["training_state"][key], b["training_state"][key], rtol=0, atol=0)

            report_path = restarted / "context_comparison.json"
            report = report_path.read_bytes()
            latest = (restarted / "latest.pt").read_bytes()
            report_path.write_bytes(report[:30])
            run_cli("--resume", str(restarted))
            self.assertEqual(report_path.read_bytes(), report)
            self.assertEqual((restarted / "latest.pt").read_bytes(), latest)

    def test_resume_can_override_threads_and_persists_the_value(self):
        with self.sample_data() as (root, run):
            out = root / "thread_override"
            args = ["--data", str(run), "--output", str(out), "--epochs", "1", "--steps-per-epoch", "2",
                    "--batch-size", "1", "--threads", "1", "--device", "cpu", "--debug-every", "0",
                    "--reference-context-type", "multisine_3s"]
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            write = trainer.write_checkpoint

            def interrupt(path, checkpoint):
                write(path, checkpoint)
                raise InterruptedError

            with patch.object(sys, "argv", ["train", *args]), patch.object(trainer, "write_checkpoint", interrupt):
                with self.assertRaises(InterruptedError):
                    trainer.main()
            self.assertEqual(torch.get_num_threads(), 1)
            with patch.object(sys, "argv", ["train", "--resume", str(out), "--threads", "2"]):
                trainer.main()
            self.assertEqual(torch.get_num_threads(), 2)
            latest = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(latest["updates"], 2)
            self.assertEqual(latest["training_state"]["argv"][-2:], ["--threads", "2"])

    def test_training_and_prediction_restore_train_only_normalization(self):
        with self.sample_data() as (root, run):
            output = root / "model"
            command = [sys.executable, str(ROOT / "scripts/train_torque_shared_context.py"),
                       "--data", str(run), "--epochs", "2", "--steps-per-epoch", "2", "--batch-size", "1",
                       "--threads", "1", "--device", "cpu", "--full-probability", "1", "--debug-every", "1",
                       "--reference-context-type", "multisine_3s", "--loss-beta-nm", "0.5",
                       "--output", str(output)]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertTrue(checkpoint["model_config"]["normalize_inputs"])
            self.assertEqual(checkpoint["model_config"]["history_frames"], 81)
            self.assertEqual(checkpoint["loss_weights"], [1.0, 3.0])
            self.assertEqual(checkpoint["model_config"]["output_channels"], 2)
            self.assertEqual(checkpoint["state_dict"]["output.1.weight"].shape[0], 2)
            cfg = ModelConfig.from_checkpoint(checkpoint["model_config"])
            self.assertTrue(cfg.include_q)
            self.assertEqual(cfg.input_dim, 10)
            self.assertEqual(tuple(checkpoint["input_feature_names"]), feature_names(cfg))
            self.assertEqual(cfg.output_normalization, "zscore")
            self.assertEqual(set(checkpoint["input_torque_stats"]), {"ur10e"})
            stats = checkpoint["input_torque_stats"]["ur10e"]
            episode = read_episode(run / "config_0001/episodes/episode_00000.npz", 1.3, cfg,
                                   sample_own_context=False, torque_stats=stats)
            self.assertEqual(episode.target.shape, (180, 2, 2))
            with np.load(run / "config_0001/episodes/episode_00000.npz") as data:
                history_start = int(data["task_start_frame"]) - cfg.history_frames + 1
                features = model_features(data, 1.3, cfg, stats)[history_start:]
                features = features.reshape(-1, cfg.input_dim).astype(np.float64)
                np.testing.assert_array_equal(episode.target[..., 0], data["tau_motor"] - data["tau_rigid_nominal"])
                np.testing.assert_array_equal(episode.target[..., 1], data["tau_ext_tool"])
            np.testing.assert_allclose(checkpoint["state_dict"]["feature_mean"][:-1], features.mean(0)[:-1], atol=1e-6)
            np.testing.assert_allclose(checkpoint["state_dict"]["feature_scale"][:-1], features.std(0)[:-1], atol=1e-6)
            self.assertEqual(checkpoint["state_dict"]["feature_mean"][-1], 0)
            self.assertEqual(checkpoint["state_dict"]["feature_scale"][-1], 1)
            with np.load(run / "config_0001/contexts/multisine_3s.npz") as reference:
                rigid = reference["tau_rigid_nominal"].astype(np.float64)
                np.testing.assert_allclose(stats["mean_nm"], rigid.mean(0), atol=1e-6)
                np.testing.assert_allclose(stats["scale_nm"], rigid.std(0), atol=1e-6)
            targets = episode.target[100:].reshape(-1, 2)
            torch.testing.assert_close(checkpoint["state_dict"]["output_mean"], targets.mean(0))
            torch.testing.assert_close(checkpoint["state_dict"]["output_scale"], targets.std(0, unbiased=False).clamp_min(1))
            metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(set(metrics[-1]["val"]["all"]["mae_nm"]), {"motor", "tool"})
            self.assertIn("loss_nm", metrics[-1]["val"])
            self.assertNotIn("normalized_loss", metrics[-1]["val"])
            self.assertEqual(metrics[-1]["loss_beta_nm"], 0.5)
            self.assertGreater(metrics[-1]["val"]["contact"]["joint_samples"], 0)
            self.assertGreater(metrics[-1]["val"]["free"]["joint_samples"], 0)
            self.assertLess(metrics[-1]["lr"], metrics[0]["lr"])
            self.assertAlmostEqual(metrics[-1]["lr_next"], 1e-5)
            debug = [json.loads(line) for line in (output / "debug.jsonl").read_text().splitlines()]
            self.assertEqual(sum(item["event"] == "train_step" for item in debug), 4)
            self.assertEqual(sum(item["event"] == "context_probe" for item in debug), 2)
            self.assertTrue(all(np.isfinite(item["grad_norm_before_clip"])
                                for item in debug if item["event"] == "train_step"))
            self.assertTrue(all(len(item["prepared_feature_mean"]) == 10
                                for item in debug if item["event"] == "train_step"))
            prediction = root / "prediction.npz"
            subprocess.run([sys.executable, str(ROOT / "scripts/predict_torque.py"), str(output / "best.pt"),
                            str(run / "config_0000/episodes/episode_00000.npz"), str(prediction),
                            "--context-file", str(run / "config_0000/contexts/multisine_3s.npz")],
                           cwd=ROOT, check=True, capture_output=True, text=True)
            with np.load(prediction) as data:
                self.assertEqual(data["tau_motor"].shape, (80, 2))
                self.assertEqual(data["tau_ext_tool"].shape, (80, 2))
                self.assertNotIn("tau_ext", data.files)
                self.assertTrue(np.isfinite(data["tau_motor"]).all())
                predicted = {name: data[name].copy() for name in ("tau_motor", "tau_ext_tool")}

            # A new model uses its own input reference stats but the checkpoint's output stats.
            # Changing tau_max must not change either the inputs or decoded predictions.
            new_stats = root / "new_arm_stats.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/fit_torque_reference_stats.py"),
                            "--robot-type", "new_arm", "--reference",
                            str(run / "config_0001/contexts/multisine_3s.npz"), "--output", str(new_stats)],
                           cwd=ROOT, check=True, capture_output=True, text=True)
            new_trajectory = root / "new_arm.npz"
            with np.load(run / "config_0000/episodes/episode_00000.npz") as data:
                arrays = dict(data)
            arrays["tau_max"] *= 100
            np.savez(new_trajectory, **arrays)
            new_prediction = root / "new_arm_prediction.npz"
            subprocess.run([sys.executable, str(ROOT / "scripts/predict_torque.py"), str(output / "best.pt"),
                            str(new_trajectory), str(new_prediction), "--robot-type", "new_arm", "--reach-m", "1.3",
                            "--input-stats", str(new_stats), "--context-file",
                            str(run / "config_0000/contexts/multisine_3s.npz")],
                           cwd=ROOT, check=True, capture_output=True, text=True)
            with np.load(new_prediction) as data:
                for name, values in predicted.items():
                    np.testing.assert_array_equal(data[name], values)

            # Old checkpoints have no new normalization fields/buffers and decode via tau_max.
            legacy = dict(checkpoint)
            legacy["model_config"] = {k: v for k, v in checkpoint["model_config"].items()
                                      if k not in ("output_channels", "input_torque_normalization", "output_normalization")}
            legacy["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items()
                                    if k not in ("output_mean", "output_scale")}
            for key in ("output.1.weight", "output.1.bias"):
                current = checkpoint["state_dict"][key]
                expanded = current.new_zeros((3, *current.shape[1:]))
                legacy["state_dict"][key] = expanded
            legacy["state_dict"]["output.1.bias"] = torch.tensor([0.25, 0.5, -0.2])
            legacy_path = root / "legacy.pt"
            torch.save(legacy, legacy_path)
            legacy_prediction = root / "legacy_prediction.npz"
            subprocess.run([sys.executable, str(ROOT / "scripts/predict_torque.py"), str(legacy_path),
                            str(run / "config_0000/episodes/episode_00000.npz"), str(legacy_prediction),
                            "--context-file", str(run / "config_0000/contexts/multisine_3s.npz")],
                           cwd=ROOT, check=True, capture_output=True, text=True)
            with np.load(legacy_prediction) as data:
                self.assertIn("tau_ext", data.files)
                with np.load(run / "config_0000/episodes/episode_00000.npz") as raw:
                    rated = raw["tau_max"]
                    np.testing.assert_allclose(data["tau_motor"], raw["tau_rigid_nominal"][100:] + 0.25 * rated)
                np.testing.assert_allclose(data["tau_ext"], np.broadcast_to(0.5 * rated, (80, 2)))
                np.testing.assert_allclose(data["tau_ext_tool"], np.broadcast_to(-0.2 * rated, (80, 2)))

            # The ordinary training entry point must use the same fitting/decoding contract.
            baseline = root / "baseline"
            subprocess.run([sys.executable, str(ROOT / "scripts/train_torque_estimator.py"),
                            "--data", str(run), "--context-type", "multisine_3s",
                            "--reference-context-type", "multisine_3s", "--epochs", "1",
                            "--no-include-q",
                            "--steps-per-epoch", "1", "--threads", "1", "--device", "cpu",
                            "--output", str(baseline)], cwd=ROOT, check=True, capture_output=True, text=True)
            baseline_ckpt = torch.load(baseline / "best.pt", map_location="cpu", weights_only=True)
            self.assertFalse(baseline_ckpt["model_config"]["include_q"])
            self.assertEqual(baseline_ckpt["model_config"]["history_frames"], 81)
            self.assertEqual(baseline_ckpt["loss_weights"], [1.0, 3.0])
            self.assertEqual(len(baseline_ckpt["input_feature_names"]), 9)
            torch.testing.assert_close(baseline_ckpt["state_dict"]["output_mean"], targets.mean(0))
            self.assertIn("loss_nm", baseline_ckpt["val"])

            # Reassign validation and refit from scratch; zero step cap means a full epoch.
            swapped = root / "swapped_validation"
            subprocess.run([sys.executable, str(ROOT / "scripts/train_torque_shared_context.py"),
                            "--data", str(run), "--val-configs", "config_0001",
                            "--reference-context-type", "multisine_3s", "--epochs", "1",
                            "--no-include-q", "--history-frames", "41", "--tool-high-torque-weight", "2",
                            "--tool-delta-loss-weight", "0.5",
                            "--steps-per-epoch", "0", "--chunk", "32", "--batch-size", "1",
                            "--lr", "0.0001", "--threads", "1", "--device", "cpu", "--debug-every", "1",
                            "--output", str(swapped)], cwd=ROOT, check=True, capture_output=True, text=True)
            swapped_cfg = json.loads((swapped / "config.json").read_text())
            swapped_ckpt = torch.load(swapped / "best.pt", map_location="cpu", weights_only=True)
            self.assertFalse(swapped_ckpt["model_config"]["include_q"])
            self.assertEqual(swapped_ckpt["model_config"]["history_frames"], 41)
            self.assertEqual(swapped_ckpt["tool_high_torque_weight"], 2.0)
            self.assertEqual(swapped_cfg["tool_high_torque_nm"], 15.0)
            for metadata in (swapped_cfg, swapped_ckpt):
                self.assertEqual(metadata["tool_delta_loss_weight"], 0.5)
                self.assertEqual(metadata["tool_delta_lag_frames"], [2, 20])
            steps = [json.loads(line) for line in (swapped / "debug.jsonl").read_text().splitlines()]
            steps = [step for step in steps if step["event"] == "train_step"]
            self.assertEqual(len(steps), 3)
            self.assertTrue(any(step["tool_delta_loss_nm"]["20"] > 0 for step in steps))
            for step in steps:
                deltas = step["tool_delta_loss_nm"]
                self.assertAlmostEqual(step["loss"], step["point_loss"] + 0.25 * (deltas["2"] + deltas["20"]), places=6)
            self.assertEqual(swapped_cfg["train_chunks"], 3)
            self.assertEqual(swapped_cfg["train_batches_per_epoch"], 3)
            self.assertEqual(swapped_cfg["planned_updates"], 3)
            self.assertEqual(swapped_ckpt["updates"], 3)
            self.assertEqual(swapped_ckpt["train_scenes"], [str(run / "config_0000")])
            self.assertEqual(swapped_ckpt["val_scenes"], [str(run / "config_0001")])
            reference_files = swapped_ckpt["input_torque_stats"]["ur10e"]["reference_files"]
            self.assertEqual(reference_files, [str(run / "config_0000/contexts/multisine_3s.npz")])
            self.assertGreater(swapped_ckpt["state_dict"]["feature_mean"][3], 70)

            # Both concat entry points must train, serialize their architecture,
            # and run through the same prediction CLI used for older checkpoints.
            for shared, history_encoder in ((False, "cnn"), (True, "cnn"),
                                             (False, "transformer"), (True, "transformer")):
                with self.subTest(concat_shared=shared, history_encoder=history_encoder):
                    concat_dir = root / (("concat_shared" if shared else "concat") + "_" + history_encoder)
                    entry = "train_torque_shared_context.py" if shared else "train_torque_estimator.py"
                    concat_command = [sys.executable, str(ROOT / "scripts" / entry),
                                      "--data", str(run), "--fusion", "concat",
                                      "--history-encoder", history_encoder,
                                      "--q-command-field", "q_cmd_servo",
                                      "--context-type", "multisine_3s",
                                      "--reference-context-type", "multisine_3s", "--epochs", "1",
                                      "--steps-per-epoch", "1", "--batch-size", "1", "--threads", "1",
                                      "--device", "cpu", "--output", str(concat_dir)]
                    if shared:
                        concat_command.extend(["--full-probability", "1", "--debug-every", "1"])
                    subprocess.run(concat_command, cwd=ROOT, check=True, capture_output=True, text=True)
                    concat_ckpt = torch.load(concat_dir / "best.pt", map_location="cpu", weights_only=True)
                    expected_architecture = SHARED_ARCHITECTURE if shared else CONCAT_ARCHITECTURE
                    if history_encoder == "transformer":
                        expected_architecture = (SHARED_HISTORY_TRANSFORMER_ARCHITECTURE if shared
                                                 else HISTORY_TRANSFORMER_ARCHITECTURE)
                    self.assertEqual(concat_ckpt["architecture"], expected_architecture)
                    concat_settings = json.loads((concat_dir / "config.json").read_text())
                    self.assertEqual(concat_settings["architecture"], expected_architecture)
                    self.assertEqual(concat_settings["args"]["fusion"], "concat")
                    self.assertEqual(concat_settings["args"]["history_encoder"], history_encoder)
                    self.assertEqual(concat_settings["loss_weights"], [1.0, 3.0])
                    restored = model_from_checkpoint(concat_ckpt, require_shared=shared)
                    self.assertTrue(restored.config.include_q)
                    self.assertEqual(restored.config.q_command_field, "q_cmd_servo")
                    error_index = concat_ckpt["input_feature_names"].index("q_cmd_servo_minus_q")
                    self.assertAlmostEqual(restored.feature_mean[error_index].item(), 0.25)
                    self.assertEqual(restored.config.history_frames, 81)
                    self.assertEqual(restored.current.in_features, 10)
                    self.assertEqual(restored.context_encoder[0].in_channels, 10)
                    self.assertEqual(tuple(concat_ckpt["input_feature_names"]), feature_names(restored.config))
                    self.assertEqual(concat_settings["input_feature_names"], list(concat_ckpt["input_feature_names"]))
                    self.assertEqual(restored.config.d_model, 128)
                    if history_encoder == "transformer":
                        self.assertIsInstance(restored.history, HistoryTransformerEncoder)
                        self.assertEqual(restored.config.history_layers, 1)
                        self.assertEqual(restored.history.position.shape, (81, 48))
                    self.assertEqual(concat_ckpt["state_dict"]["output.1.weight"].shape, (2, 128))
                    torch.testing.assert_close(restored.output_mean, targets.mean(0))
                    self.assertTrue(np.isfinite(concat_ckpt["val"]["loss_nm"]))
                    concat_prediction = root / (concat_dir.name + ".npz")
                    subprocess.run([sys.executable, str(ROOT / "scripts/predict_torque.py"),
                                    str(concat_dir / "best.pt"),
                                    str(run / "config_0000/episodes/episode_00000.npz"), str(concat_prediction),
                                    "--context-file", str(run / "config_0000/contexts/multisine_3s.npz")],
                                   cwd=ROOT, check=True, capture_output=True, text=True)
                    with np.load(concat_prediction) as prediction:
                        for name in ("tau_motor", "tau_ext_tool"):
                            self.assertEqual(prediction[name].shape, (80, 2))
                            self.assertTrue(np.isfinite(prediction[name]).all())


if __name__ == "__main__":
    unittest.main()

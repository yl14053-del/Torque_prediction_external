"""Reference/type isolation, task-only output moments and physical-loss masking."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import (
    Scene, TorqueWindows, collate_windows, model_features, read_calibration, read_episode, read_scenes, split_scenes,
)
from torque_estimation.model import ModelConfig, TorqueTransformer
from torque_estimation.normalization import reference_torque_stats
from torque_estimation.train import evaluate, resolve_training_torque_stats


class NormalizationTests(unittest.TestCase):
    def test_only_explicit_continuous_grasps_allow_loaded_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.npz"
            flags = np.zeros(5, dtype=bool)
            joint = np.ones((5, 1), dtype=np.float32)
            fields = dict(q=joint, q_cmd=joint, qd=joint, joint_pos_base=np.zeros((5, 1, 3)),
                          joint_axis_base=np.zeros((5, 1, 3)), tau_rigid_nominal=joint,
                          tau_motor=joint, tau_ext_tool=joint, tau_max=[20], gravity_dir_base=[0, -1, 0],
                          task_phase=[18] * 5, task_start_frame=2, limit_active=flags, self_collision=flags,
                          ext_link_active=flags, ext_tool_active=~flags, cube_present=True,
                          cube_in_hand=~flags, valid=~flags)
            cfg = ModelConfig(history_frames=2)
            np.savez(path, **fields)
            with self.assertRaisesRegex(ValueError, "calibration contains contacts"):
                read_episode(path, None, cfg, sample_own_context=False)
            np.savez(path, **fields, loaded_history=True)
            episode = read_episode(path, None, cfg, sample_own_context=False)
            self.assertEqual(episode.valid.tolist(), [False, False, True, True, True])
            self.assertTrue(episode.contact.all())
            with self.assertRaisesRegex(ValueError, "standalone context"):
                read_episode(path, None, cfg)
            fields["cube_in_hand"][-1] = False
            np.savez(path, **fields, loaded_history=True)
            with self.assertRaisesRegex(ValueError, "continuous cube grasp"):
                read_episode(path, None, cfg, sample_own_context=False)

    def test_sculptor_v4_uses_only_phase_zero_for_calibration_and_ignores_settle_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            manifest = {
                "format_version": 4,
                "config_ids": ["config_0000"], "settings": {"SAMPLE_HZ": 200},
                "contexts": {"three_speed_28s": 28.0},
            }
            folder = run / "config_0000"
            folder.mkdir()
            (folder / "robot_config.json").write_text(json.dumps({"seed": 123}))
            context = folder / "contexts/three_speed_28s"
            episode = folder / "episodes/episode_00000"
            for stem in (context, episode):
                stem.parent.mkdir()
                stem.with_suffix(".json").write_text(json.dumps({"complete": True}))
            flags = np.zeros(5, dtype=bool)
            nominal = np.array([[100], [1], [2], [3], [100]], dtype=np.float32)
            fields = dict(limit_active=flags, self_collision=flags, contact_link=flags, contact_tool_box=flags,
                          valid=~flags, joint_pos_base=np.zeros((5, 1, 3)), joint_axis_base=np.zeros((5, 1, 3)),
                          q=nominal, q_cmd=nominal, qd=np.zeros_like(nominal), tau_rigid_nominal=nominal)
            np.savez(context.with_suffix(".npz"), **fields, task_phase=[-1, 0, 0, 0, 10],
                     context_round=[-1, 0, 1, 2, -1], context_anchor_frames=[1, 2, 4])
            np.savez(episode.with_suffix(".npz"), **fields, task_phase=[-1, -1, 1, 2, 10],
                     task_start_frame=2, task_finished=[False, False, False, False, True], tau_max=[100],
                     tau_motor=nominal + 1, tau_ext_tool=np.array([[0], [0], [0], [4], [0]], dtype=np.float32),
                     gravity_dir_base=np.tile([0, 0, -1], (5, 1)))

            for robot in ("sculptor_EVT", "sculptor_DVT"):
                with self.subTest(robot=robot):
                    manifest["robot"] = f"{robot}; planar guided chassis"
                    (run / "parameters.json").write_text(json.dumps(manifest))
                    scene, = read_scenes(run, None, normalize_inputs=True)
                    self.assertEqual((scene.robot_type, scene.sample_hz, scene.seed), (robot, 200, 123))
            cfg = ModelConfig(history_frames=2)
            reference = scene.contexts["three_speed_28s"]
            features, anchors = read_calibration(reference, scene.reach_m, cfg)
            np.testing.assert_array_equal(features[:, 0, -1], [1, 2, 3])
            np.testing.assert_array_equal(anchors, [0, 1, 2])
            stats = reference_torque_stats([reference])
            self.assertEqual(stats["mean_nm"], [2.0])
            self.assertEqual(stats["valid_frames"], 3)
            task = read_episode(folder / scene.files[0], scene.reach_m, cfg, sample_own_context=False)
            self.assertEqual(task.first, 2)
            self.assertEqual(task.gravity.tolist(), [0.0, 0.0, -1.0])
            self.assertEqual(task.valid.tolist(), [False, False, True, True, False])
            self.assertEqual(task.contact.tolist(), [False, False, False, True, False])
            self.assertEqual(task.target[3, 0].tolist(), [1.0, 4.0])

    def test_explicit_validation_configs_exclude_copied_seeds_and_validate_selection(self):
        scenes = [Scene(Path("run_a/config_0000"), 100, [], 1, 200),
                  Scene(Path("run_a/config_0009"), 109, [], 1, 200),
                  Scene(Path("run_b/copy_of_0009"), 109, [], 1, 200)]
        train, val = split_scenes(scenes, None, 42, val_configs=["config_0009"])
        self.assertEqual(train, scenes[:1])
        self.assertEqual(val, scenes[1:])
        self.assertTrue({s.seed for s in train}.isdisjoint(s.seed for s in val))
        with self.assertRaisesRegex(ValueError, "unknown validation"):
            split_scenes(scenes, None, 42, val_configs=["config_9999"])
        with self.assertRaisesRegex(ValueError, "at least one training"):
            split_scenes(scenes, None, 42, val_configs=["config_0000", "config_0009"])
        with self.assertRaisesRegex(ValueError, "choose only one"):
            split_scenes(scenes, 0.5, 42, val_configs=["config_0009"])
        with self.assertRaisesRegex(ValueError, "choose only one"):
            split_scenes(scenes, None, 42, ["ur10e"], val_configs=["config_0009"])

    def test_reference_is_per_joint_and_ignores_invalid_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, values in enumerate(([[2, 10], [4, 10]], [[6, 10], [8, 10]])):
                path = Path(tmp) / f"ref{index}.npz"
                np.savez(path, tau_rigid_nominal=np.array(values + [[999, 999]] * 3),
                         limit_active=[False, False, True, False, False],
                         self_collision=[False, False, False, True, False], task_phase=[0, 0, 0, 0, 99])
                paths.append(path)
            stats = reference_torque_stats(paths, 0.5)
            np.testing.assert_allclose(stats["mean_nm"], [5, 10])
            np.testing.assert_allclose(stats["scale_nm"], [np.sqrt(5), 0.5])
            self.assertEqual(stats["valid_frames"], 4)
            zero = np.zeros((1, 2))
            data = dict(joint_pos_base=np.ones((1, 2, 3)) * 2,
                        joint_axis_base=np.ones((1, 2, 3)), q_cmd=zero, q=zero,
                        qd=np.ones((1, 2)) * 4, qd_max=np.array([2, 4]),
                        tau_rigid_nominal=np.array([[5 + np.sqrt(5), 10.5]]),
                        tau_max=np.array([100, 999]))
            cfg = ModelConfig(normalize_inputs=True)
            features = model_features(data, 2, cfg, stats)
            np.testing.assert_allclose(features[..., -1], [[1, 1]])
            np.testing.assert_allclose(features[..., 3:6], 1)
            np.testing.assert_allclose(features[..., 7], [[2, 1]])
            data["tau_max"] *= 10
            np.testing.assert_array_equal(model_features(data, 2, cfg, stats), features)
            with self.assertRaisesRegex(ValueError, "reference Z-score"):
                model_features(data, 2, cfg)
            with self.assertRaises(ValueError):
                model_features(data, 2, cfg, dict(mean_nm=[0], scale_nm=[1]))

    def test_robot_types_share_stats_across_configs_and_holdout_does_not_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenes = []
            for index, (name, offset) in enumerate((("ur10e", 0), ("ur10e", 2), ("other", 100))):
                path = Path(tmp) / f"{index}.npz"
                np.savez(path, tau_rigid_nominal=np.array([[1, 4], [3, 8]]) + offset,
                         limit_active=[False, False], self_collision=[False, False])
                scenes.append(Scene(Path(tmp) / str(index), index, [], 1, 200,
                                    {"reference": path}, name))
            args = SimpleNamespace(normalize_inputs=True, reference_context_type="reference", input_std_floor_nm=1)
            registry = resolve_training_torque_stats(args, scenes, scenes, {})
            self.assertEqual(set(registry), {"ur10e", "other"})
            np.testing.assert_allclose(registry["ur10e"]["mean_nm"], [3, 7])
            np.testing.assert_allclose(registry["other"]["mean_nm"], [102, 106])
            train, val = split_scenes(scenes, None, 42, ["other"])
            self.assertEqual(len(train), 2)
            self.assertEqual(len(val), 1)
            with self.assertRaisesRegex(ValueError, "independent reference"):
                resolve_training_torque_stats(args, train, scenes, {})
            frozen = resolve_training_torque_stats(args, train, scenes, {"other": registry["other"]})
            self.assertEqual(frozen, registry)

    def test_output_moments_pool_real_joints_and_exclude_prefix_and_invalid_targets(self):
        dataset = TorqueWindows.__new__(TorqueWindows)
        dataset.config = ModelConfig()
        dataset.episodes = [
            SimpleNamespace(first=1, target=torch.tensor([[[999., 999.]], [[1., 10.]], [[999., 999.]], [[3., 10.]]]),
                            valid=torch.tensor([True, True, False, True])),
            SimpleNamespace(first=0, target=torch.tensor([[[5., 10.], [7., 10.]]]), valid=torch.tensor([True])),
        ]
        mean, scale = dataset.output_stats(0.25)
        torch.testing.assert_close(mean, torch.tensor([4., 10.]))
        torch.testing.assert_close(scale, torch.tensor([np.sqrt(5), 0.25], dtype=torch.float32))

    def test_evaluation_decodes_before_loss_and_masks_padded_joints(self):
        model = TorqueTransformer(ModelConfig(history_frames=1, width=8, context_samples=2,
                                              context_stride=0, context_windows=0))
        with torch.no_grad():
            model.output[-1].weight.zero_()
            model.output[-1].bias.copy_(torch.tensor([0.25, 0.05]))
            model.output_mean.copy_(torch.tensor([3., -20.]))
            model.output_scale.copy_(torch.tensor([2., 10.]))
        items = []
        for joints in (1, 2):
            items.append(dict(history=torch.zeros(2, joints, 9), context=torch.zeros(2, joints, 9),
                              gravity=torch.zeros(3), target=torch.tensor([3., -20.]).expand(2, joints, 2),
                              rated=torch.ones(joints) * 999, valid=torch.tensor([True, False]),
                              contact=torch.tensor([False, False])))
        metrics = evaluate(model, [collate_windows(items)], "cpu")
        self.assertEqual(metrics["all"]["joint_samples"], 3)
        self.assertAlmostEqual(metrics["loss_nm"], 0.125 + 3 * 0.125)
        self.assertEqual(metrics["all"]["mae_nm"], dict(motor=0.5, tool=0.5))
        self.assertEqual(metrics["tool_high_torque"], dict(threshold_nm=15.0, joint_samples=3, mae_nm=0.5))


if __name__ == "__main__":
    unittest.main()

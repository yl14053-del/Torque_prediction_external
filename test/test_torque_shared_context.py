"""Shared calibration pairing, learned pooling and exact tail-window coverage."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.data import Scene
from torque_estimation.model import ModelConfig
from torque_estimation.shared_context import (
    SharedContextTransformer, SharedContextWindows, add_calibrations, calibration_blocks,
)


class SharedContextTests(unittest.TestCase):
    def test_extra_contexts_require_matching_parameters_and_preserve_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "config_0009"
            folder = root / "run" / key
            bank = root / "bank"
            folder.mkdir(parents=True)
            (bank / key / "contexts").mkdir(parents=True)
            params = {"gain_scale": [0.5] * 7}
            (folder / "robot_config.json").write_text(json.dumps(dict(params=params)))
            scene = Scene(folder, 9, [], .75, 200, {"original": folder / "old.npz"}, "tianji")
            manifest = dict(format_version=1, robot_type="tianji", sample_hz=200,
                            contexts=["guided"], config_ids=[key])
            (bank / "parameters.json").write_text(json.dumps(manifest))
            path = bank / key / "contexts" / "guided.npz"
            path.touch()
            meta = dict(complete=True, config_id=key, seed=9, configuration=params, context="guided")
            path.with_suffix(".json").write_text(json.dumps(meta))
            augmented, = add_calibrations([scene], bank)
            self.assertEqual(augmented.contexts, {**scene.contexts, "guided": path})
            self.assertEqual(list(scene.contexts), ["original"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                add_calibrations([augmented], bank)
            for change in (dict(seed=10), dict(complete=False), dict(configuration={"gain_scale": 1.})):
                path.with_suffix(".json").write_text(json.dumps({**meta, **change}))
                with self.assertRaisesRegex(ValueError, "mismatched"):
                    add_calibrations([scene], bank)

    def test_variable_length_matches_independent_windows_and_trains_last_frame(self):
        torch.manual_seed(5)
        model = SharedContextTransformer(ModelConfig(width=8, context_samples=64,
                                                     context_encoder="cnn", context_stride=0))
        model.window_score.weight.data.fill_(0.05)
        records = [torch.randn(n, 3, 9, requires_grad=True) for n in (1, 64, 129, 193)]
        batch = model.encode_context(records)
        expected = []
        for x in records:
            windows = torch.stack([model.context_encoder(model._channels_first(part[None]))
                                   for part in x.split(64)])
            expected.append((windows * model.window_score(windows).softmax(0)).sum(0))
        torch.testing.assert_close(batch, torch.stack(expected))
        batch.sum().backward()
        for x in records:
            self.assertGreater(x.grad[-1].abs().sum().item(), 0)
        self.assertGreater(model.window_score.weight.grad.abs().sum().item(), 0)

    def test_overlapping_windows_cover_each_frame_and_align_the_tail(self):
        for length in (1, 64, 128, 129, 193, 600, 5600):
            record = torch.arange(length)[:, None, None].float().expand(-1, 2, 9)
            blocks, = calibration_blocks(record, 128, 64)
            expected_length = min(128, length)
            self.assertEqual(blocks.shape[1], expected_length)
            values = blocks[:, :, 0, 0].long()
            torch.testing.assert_close(torch.unique(values), torch.arange(length))
            torch.testing.assert_close(values[:, 1:] - values[:, :-1], torch.ones_like(values[:, 1:]))
            self.assertEqual(values[-1, -1].item(), length - 1)
            if length > 128:
                starts = values[:, 0]
                self.assertTrue(((starts[1:] - starts[:-1]) <= 64).all())
                self.assertEqual(starts[-1].item(), length - 128)

    def test_dilated_shared_encoding_preserves_joint_isolation_and_tail_gradients(self):
        torch.manual_seed(5)
        model = SharedContextTransformer(ModelConfig(width=8))
        records = [torch.randn(n, 3, 9, requires_grad=True) for n in (1, 129, 600)]
        code = model.encode_context(records)
        self.assertEqual(code.shape, (3, 3, 8))
        code.square().sum().backward()
        for record in records:
            self.assertGreater(record.grad[-1].abs().sum().item(), 0)
        changed = [record.detach().clone() for record in records]
        changed[-1][:, 1] += 1.0
        with torch.no_grad():
            other_code = model.encode_context(changed)
        torch.testing.assert_close(code[-1, (0, 2)], other_code[-1, (0, 2)])
        self.assertGreater((code[-1, 1] - other_code[-1, 1]).abs().sum().item(), 0)

    def test_cross_episode_sources_and_task_only_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = [f"robot_{i}.npz" for i in range(4)]
            (folder / "scene.json").write_text(json.dumps({"robots": [{"params": {"delay": 0.05}}] * 4}))
            n, first = 97, 85
            for i, filename in enumerate(files):
                q = np.arange(n, dtype=np.float32)[:, None] + 1000 * i
                zero = np.zeros((n, 1), dtype=np.float32)
                xyz = np.zeros((n, 1, 3), dtype=np.float32)
                flags = np.zeros(n, dtype=bool)
                np.savez(folder / filename, joint_pos_base=xyz, joint_axis_base=xyz, qd=q,
                         tau_rigid_nominal=zero, q_cmd=q, q=zero, tau_max=np.ones(1), tau_motor=q,
                         tau_ext_tool=zero, tau_ext_link=zero, gravity_dir_base=np.zeros(3),
                         task_phase=np.where(np.arange(n) < first, 0, 2), limit_active=flags,
                         self_collision=flags, ext_tool_active=flags, ext_link_active=flags, cube_in_hand=flags)
            scene = Scene(folder, 123, files, None, 200)
            kwargs = dict(scenes=[scene], config=ModelConfig(), chunk=5, seed=7)
            val = SharedContextWindows(**kwargs)
            train = SharedContextWindows(**kwargs, training=True, full_probability=0, crop_seconds=(0.05, 0.05))
            self.assertEqual(val.donors, train.donors)
            names = val.donors[str(folder)]
            self.assertEqual(len(set(names)), 2)
            for ds in (val, train):
                valid_count = 0
                for i, (episode, _) in enumerate(ds.windows):
                    item = ds[i]
                    donor, offset, length = item["context"]
                    self.assertNotEqual(names[donor], files[episode])
                    self.assertEqual(length, 10 if ds.training else first)
                    self.assertLessEqual(offset + length, first)
                    self.assertEqual(len(item["history"]), 85)
                    self.assertEqual(item["history"][0, 0, 7], item["target"][0, 0, 0] - 80)
                    self.assertEqual(item["history"][80, 0, 7], item["target"][0, 0, 0])
                    valid_count += int(item["valid"].sum())
                    if not ds.training:
                        self.assertEqual(item["context"], ds[i]["context"])
                self.assertEqual(valid_count, 4 * 12)


if __name__ == "__main__":
    unittest.main()

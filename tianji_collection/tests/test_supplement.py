import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tianji_collection import cli as original
from tianji_collection import config as C
from tianji_collection.supplement import LOADED, RICH, schedule
from tianji_collection.supplement import cli
from tianji_collection.supplement.simulate import motion_stats


class SupplementTests(unittest.TestCase):
    def test_unreachable_press_retries_instead_of_killing_worker(self):
        from tianji_collection.supplement.paths import plan

        slots = schedule(dict(gain_band="low", seed=2314479536))
        slot = next(item for item in slots if item.number == 135)
        with self.assertRaisesRegex(ValueError, "unreachable TCP waypoint"):
            plan(slot, 0)
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "episode_00135"
            _, failure = cli.record((stem, C.RobotParams(), slot))
            self.assertIsNone(failure)
            self.assertGreater(original.read_json(stem.with_suffix(".json"))["attempt"], 0)

    def test_fingerprint_compatibility_is_directional_and_exact(self):
        previous = "5fce7321929259790b5bb55229aa84fb6887e92bd360868f23ed8408bdaa230b"
        fixed = "637bbc0d9fad4e479be973e59a400b5958a844df8623679d20c8104e7c097e45"
        self.assertTrue(cli.compatible_fingerprint(previous, fixed))
        self.assertFalse(cli.compatible_fingerprint(previous, "unrelated change"))
        self.assertFalse(cli.compatible_fingerprint(fixed, previous))

    def test_per_config_schedule_is_stable_and_band_specific(self):
        total = Counter()
        for band, count in (("low", 80), ("medium_low", 60), ("medium_high", 40), ("high", 20)):
            for seed in range(count):
                config = dict(gain_band=band, seed=seed)
                slots = list(schedule(config))
                self.assertEqual(slots, list(schedule(config)))
                kinds = Counter(slot.kind for slot in slots)
                self.assertEqual(kinds, LOADED | RICH if band in ("low", "medium_low") else LOADED)
                self.assertEqual(len({slot.number for slot in slots}), len(slots))
                self.assertEqual(sum(slot.guided for slot in slots), len(slots) * 7 // 10)
                total.update(kinds)
        self.assertEqual(sum(total[kind] for kind in RICH), 7000)
        self.assertEqual(sum(total[kind] for kind in LOADED), 2000)
        first, second = [next(schedule(dict(gain_band="low", seed=seed))) for seed in (1, 2)]
        self.assertNotEqual(first.rng(0).random(), second.rng(0).random())
        self.assertNotEqual(first.rng(0).random(), first.rng(1).random())

    def test_motion_filter_rejects_stops_even_in_an_otherwise_moving_episode(self):
        points = np.zeros((2000, 3))
        points[:, 0] = np.arange(len(points)) / 2000
        self.assertEqual(motion_stats(points, True)["moving_fraction"], 1.)
        points[500:550] = points[500]
        with self.assertRaisesRegex(ValueError, "stopped"):
            motion_stats(points, True)
        with self.assertRaisesRegex(ValueError, "too slowly"):
            motion_stats(points * .001, True)

    def test_real_contacts_and_failed_slots_do_not_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            slots = list(schedule(dict(gain_band="medium_low", seed=3918529139)))
            for kind in ("press", "push"):
                slot = next(item for item in slots if item.kind == kind)
                stem = Path(tmp) / kind
                job = (stem, C.RobotParams(), slot)
                _, error = cli.record(job)
                self.assertIsNone(error)
                with np.load(stem.with_suffix(".npz")) as arrays:
                    contact = "tool_support_contact" if kind == "press" else "tool_obstacle_contact"
                    self.assertTrue(arrays[contact].any())
                    self.assertFalse(arrays["ext_link_active"].any())
                    self.assertTrue(np.abs(arrays["tau_ext_tool"]).max() > .01)
            job = (Path(tmp) / "failed", C.RobotParams(), slots[0])
            with patch.object(cli, "simulate", side_effect=ValueError("dropped")):
                _, errors = cli.record(job)
            self.assertIn("dropped", errors)
            self.assertFalse(cli.committed(job))

    def test_isolated_run_loaded_grasp_resume_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            source, manifest = original.create(parent, 42, 1, [0.], "horizontal",
                                               context=cli.CONTEXT, gain_profile="low-heavy")
            context, = original.jobs(source, manifest, "contexts", 1, False)
            self.assertIsNone(original.record(context)[2])
            output = parent / "additional"
            args = ["--source", str(source), "--output", str(output), "--kinds", "loaded_reverse"]
            self.assertEqual(cli.main([*args, "--dry-run"]), 0)
            self.assertFalse(output.exists())
            self.assertEqual(cli.main(args), 0)
            root, = output.iterdir()
            folder = root / "config_0000"
            self.assertEqual(cli.input_hash(folder), cli.input_hash(source / folder.name))
            self.assertFalse(list((source / folder.name / "episodes").iterdir()))
            self.assertEqual(original.load(source)["fingerprint"], manifest["fingerprint"])
            path, = (folder / "episodes").glob("*.npz")
            with np.load(path) as arrays:
                self.assertTrue(arrays["loaded_history"])
                self.assertTrue(arrays["cube_in_hand"].all())
                self.assertTrue(arrays["ext_tool_active"].all())
                self.assertFalse(arrays["tool_support_contact"].any())
                self.assertTrue(arrays["valid"].all())
                first = int(arrays["task_start_frame"])
                self.assertEqual(first, 120)
                self.assertEqual(arrays["time_s"][first], 0.)
                self.assertTrue(8 <= (len(arrays["time_s"]) - first) / C.SAMPLE_HZ <= 16)
            self.assertEqual(cli.main(["--replay", str(path)]), 0)
            with patch.object(cli, "record", side_effect=AssertionError("recollected")):
                self.assertEqual(cli.main(["--run", str(root), "--kinds", "loaded_reverse"]), 0)
            self.assertEqual(original.read_json(root / "summary.json")["episodes"], 1)
            with self.assertRaisesRegex(ValueError, "outside"):
                cli.create(source, manifest, {}, source)

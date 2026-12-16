import json
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tianji_collection import config as C
from tianji_collection.cli import create, jobs, load
from scripts.scan_tianji_gains import compare


class GainSamplingTest(unittest.TestCase):
    def test_low_heavy_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = create(Path(tmp), 42, 200, list(C.DEFAULT_OBSTACLE_YAWS), "horizontal",
                             gain_profile="low-heavy", context="three_speed_28s",
                             episodes_per_config=100, empty_episodes_per_config=10)
            manifest = load(path)
            self.assertEqual(manifest["gain_profile"], "low-heavy")
            bands = Counter()
            for name in manifest["config_ids"]:
                config = json.loads((path/name/"robot_config.json").read_text())
                band = config["gain_band"]
                bands[band] += 1
                kp = np.array(config["params"]["gain_scale"])
                kd = np.array(config["params"]["damping_scale"])
                lo, hi, _ = C.GAIN_BANDS[band]
                self.assertTrue(np.all((kp >= lo) & (kp <= hi)))
                self.assertTrue(np.all((kd / np.sqrt(kp) >= .7) & (kd / np.sqrt(kp) <= 1.3)))
            self.assertEqual(bands, {"low": 80, "medium_low": 60, "medium_high": 40, "high": 20})
            self.assertEqual(len(list(jobs(path, manifest, "contexts", 100, False))), 200)

    def test_strata_and_seed_prefix(self):
        schedule = C.gain_schedule(42, 40)
        self.assertEqual(schedule[:23], C.gain_schedule(42, 23))
        for block in (schedule[:20], schedule[20:]):
            self.assertEqual(Counter(b for b, _, _ in block),
                             {"low": 4, "medium_low": 7, "medium_high": 6, "high": 3})
            for band, (_, _, slots) in C.GAIN_BANDS.items():
                for k in (1, 2):
                    self.assertEqual(sorted(row[k] for row in block if row[0] == band), list(range(slots)))

    def test_gain_limits_and_round_trip(self):
        for i, sample in enumerate(C.gain_schedule(42, 60)):
            old = C.robot_params(42+i, i)
            p = C.vary_gains(old, 42+i, *sample)
            self.assertEqual(p, C.RobotParams(**json.loads(json.dumps(asdict(p)))))
            self.assertEqual((old.delay_steps, old.command_hz, old.friction_scale),
                             (p.delay_steps, p.command_hz, p.friction_scale))
            lo, hi, _ = C.GAIN_BANDS[sample[0]]
            self.assertTrue(lo <= min(p.gain_scale) < max(p.gain_scale) <= hi)
            relative = p.damping_scale / np.sqrt(p.gain_scale)
            self.assertTrue(.7 <= min(relative) < max(relative) <= 1.3)
        for bad in (0., -1., [1.]*6, [float("nan")]*7):
            with self.assertRaises(ValueError):
                C.RobotParams(gain_scale=bad)

    def test_persisted_gains_and_legacy_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("legacy", "wide"):
                args = {} if mode == "legacy" else {"gain_profile": mode}
                path, _ = create(Path(tmp), 42, 1, [0.], "horizontal", **args)
                manifest = load(path)
                self.assertEqual(manifest["gain_profile"], mode)
                queued = list(jobs(path, manifest, "contexts", 1, False))
                params = queued[0][1]
                self.assertTrue(all(job[1] == params for job in queued))
                self.assertEqual(params == C.RobotParams(), mode == "legacy")
                self.assertEqual(params, next(jobs(path, load(path), "contexts", 1, False))[1])

    def test_coverage_is_fraction_of_real_samples(self):
        row = compare(np.arange(101), np.array([-1, 1, 99, 100]))
        self.assertEqual(row["coverage_pct"], 50.)
        self.assertNotIn("coverage_pct", compare(np.array([]), np.arange(4)))

"""Check the speed ratios against the full 1 kHz command path of the original normal round."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_collect import config as C
from torque_collect.ik import DenseIK
from torque_collect.motions.air_pick import plan_air_pick
from torque_collect.scene import build_nominal


class AirPickTimingTest(unittest.TestCase):
    def test_same_reference_path_at_three_speeds(self):
        dt = C.SIM["dt"]
        start = np.asarray(C.ROBOT["start_q"])
        ik = DenseIK(build_nominal())
        old, old_meta = plan_air_pick(ik, None, start, 30.0, dt)
        path, meta = plan_air_pick(ik, None, start, C.AIR_PICK_DURATION_S, dt, fixed_speeds=True)
        normal = old_meta["rounds"][1]
        reference = old[round(normal["start_s"] / dt):round(normal["end_s"] / dt)]
        self.assertEqual(len(meta["anchors"]), 12)
        self.assertEqual(len(meta["rounds"]), 3)
        self.assertEqual(meta["repeats_per_round"], 1)
        for segment, speed in zip(meta["rounds"], (0.8, 1.0, 1.3)):
            current = path[round(segment["start_s"] / dt):round(segment["end_s"] / dt)]
            self.assertEqual(segment["speed_multiplier"], speed)
            self.assertLessEqual(abs(len(current) - len(reference) / speed), 2)
            # Compare every commanded joint position after undoing the time scaling.
            indices = np.rint(np.linspace(0, len(reference) - 1, len(current))).astype(int)
            np.testing.assert_allclose(current, reference[indices], atol=0.002, rtol=0)


if __name__ == "__main__":
    unittest.main()

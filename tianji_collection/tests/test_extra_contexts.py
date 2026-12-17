"""Exercise both new calibration families without requiring the real logs."""

import unittest

import numpy as np

from scripts.generate_tianji_contexts import KINDS, make_reference, simulate
from tianji_collection import config as C


class AdditionalContextsTest(unittest.TestCase):
    def test_unloaded_reference_and_servo_timing(self):
        t = np.arange(881) * .01
        center = np.deg2rad([-97, -61, 69, -110, 25, 3, -27])
        commands = (t, center + .04 * np.sin(np.pi * t[:, None]) ** 2)
        params = C.RobotParams(command_hz=100, delay_steps=41)
        for kind in KINDS:
            with self.subTest(kind=kind):
                for attempt in range(32):
                    try:
                        ref = make_reference(commands, kind, 35, attempt)
                        arrays, stats = simulate(params, ref)
                        break
                    except ValueError:
                        continue
                else:
                    self.fail(f"no valid {kind} sample")
                repeated = make_reference(commands, kind, 35, attempt)
                np.testing.assert_array_equal(ref.q, repeated.q)
                start = round(C.SETTLE_S / C.DT)
                indices = np.arange(start, len(ref.q), C.STRIDE)
                np.testing.assert_allclose(arrays["q_cmd_servo"], ref.q[(indices - 41) // 10 * 10], atol=1e-6)
                self.assertEqual(arrays["q"].shape, (stats["frames"], 7))
                self.assertGreaterEqual(stats["frames"], 8 * C.SAMPLE_HZ)
                self.assertTrue(arrays["valid"].all())
                self.assertLess(stats["max_closure_err_Nm"], .001)
                for name in ("task_phase", "ext_tool_active", "ext_link_active", "cube_in_hand",
                             "self_collision", "limit_active", "torque_saturated", "tau_ext_tool"):
                    self.assertFalse(arrays[name].any(), name)
                if kind == "multiaxis":
                    self.assertEqual(np.linalg.matrix_rank(np.cov(arrays["q_cmd"].T)), 7)


if __name__ == "__main__":
    unittest.main()

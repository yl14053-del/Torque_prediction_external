"""Regression tests for lift confirmation and early termination."""

from dataclasses import replace
import unittest

import numpy as np

from tianji_collection import config as C
from tianji_collection.config import Phase
from tianji_collection.runner import (
    GRIP_LOSS_STEPS, LIFT_CONFIRM_STEPS, LiftMonitor, run, select_horizontal_task,
)


class LiftTest(unittest.TestCase):
    def test_no_lift_at_end_of_hold(self):
        for held, supported, clear in [(False, False, True), (True, True, True), (True, False, False)]:
            with self.subTest(held=held, supported=supported, clear=clear):
                monitor = LiftMonitor()
                for _ in range(LIFT_CONFIRM_STEPS + 1):
                    self.assertIsNone(monitor.update(Phase.HOLD_PAYLOAD, held, supported, clear))
                self.assertFalse(monitor.lifted)
                self.assertEqual(monitor.update(Phase.APPROACH_OBSTACLE, held, supported, clear),
                                 "cube was not lifted")

    def test_late_lift_and_contact_loss(self):
        monitor = LiftMonitor()
        for _ in range(LIFT_CONFIRM_STEPS - 1):
            monitor.update(Phase.LIFT, True, False, True)
        monitor.update(Phase.LIFT, True, True, False)
        for _ in range(LIFT_CONFIRM_STEPS - 1):
            monitor.update(Phase.HOLD_PAYLOAD, True, False, True)
        self.assertFalse(monitor.lifted)
        monitor.update(Phase.HOLD_PAYLOAD, True, False, True)
        self.assertTrue(monitor.lifted)
        for _ in range(GRIP_LOSS_STEPS - 1):
            self.assertIsNone(monitor.update(Phase.PUSH, False, False, True))
        self.assertIsNone(monitor.update(Phase.PUSH, True, False, True))
        for _ in range(GRIP_LOSS_STEPS - 1):
            self.assertIsNone(monitor.update(Phase.RETRACT, False, False, True))
        self.assertEqual(monitor.update(Phase.RETRACT, False, False, True), "cube dropped before placement")
        self.assertTrue(monitor.dropped)

    def test_recontact_distinguishes_collision_from_drop(self):
        for held in (True, False):
            monitor = LiftMonitor(lifted=True)
            self.assertIsNotNone(monitor.update(Phase.LATERAL_TRANSFER, held, True, False))
            self.assertEqual(monitor.dropped, not held)

    def test_low_stiffness_500g_completes_transport(self):
        # Reproduce the lowest-gain configuration of the seed-42 scan.
        seed = int(np.random.SeedSequence([42, 10]).generate_state(1)[0])
        params = C.vary_gains(C.robot_params(seed, 10), seed, *C.gain_schedule(42, 20)[10])
        task = select_horizontal_task(0, list(C.DEFAULT_OBSTACLE_YAWS), 42, drop_probability=0.)
        task = replace(task, cube_density=.5 / C.CUBE_VOLUME_M3)
        data, stats = run(params, task)
        lift = data["servo_phase"] == Phase.LIFT
        peak = data["cube_pos_world"][lift, 2].max() - task.support_z - C.CUBE_HALF
        self.assertTrue(0 < peak < .022, peak)
        self.assertTrue(data["cube_in_hand"][lift].all())
        self.assertNotIn("abort_reason", stats["outcome"])
        for key in ("lifted", "forward_reached", "transferred", "placed"):
            self.assertTrue(stats["outcome"][key], stats)
        self.assertFalse(stats["outcome"]["dropped"])

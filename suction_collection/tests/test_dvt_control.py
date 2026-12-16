import unittest
from types import SimpleNamespace

import numpy as np

from suction_collection import config as C, model
from suction_collection.dvt_control import KPOS, RELATIVE_SPREAD, sample_dvt_robot
from suction_collection.params import Episode, SuctionTiming, load_robot_config, sample_episode
from suction_collection.task import Task


class DvtControlTests(unittest.TestCase):
    def setUp(self):
        self.params = sample_dvt_robot(0, 0)
        self.arm = np.arange(6)
        self.base = np.arange(6, 9)
        self.r = SimpleNamespace(qa=self.arm, va=self.arm, arm_act=self.arm,
                                 qb=self.base, vb=self.base, base_act=self.base)
        self.m = SimpleNamespace(opt=SimpleNamespace(timestep=C.DT),
                                 actuator_forcerange=np.column_stack((-np.asarray(C.TAU_MAX), C.TAU_MAX)))
        self.d = SimpleNamespace(qpos=np.zeros(9), qvel=np.zeros(9), ctrl=np.zeros(9),
                                 qfrc_bias=np.zeros(9), actuator_force=np.zeros(9))
        self.initial = (np.zeros(6), np.zeros(6), np.zeros(3), np.zeros(3))

    def test_nominal_and_seeded_configs_roundtrip(self):
        np.testing.assert_array_equal(self.params.kpos, KPOS)
        sampled = sample_dvt_robot(31, 1)
        self.assertEqual(sampled, sample_dvt_robot(31, 1))
        self.assertEqual(sampled, load_robot_config(sampled.to_dict()))
        for name, spread in RELATIVE_SPREAD.items():
            ratio = np.asarray(getattr(sampled, name))/getattr(self.params, name)
            self.assertTrue(np.all(np.abs(ratio-1.) <= spread))
            self.assertTrue(np.any(ratio != 1.))
        self.assertEqual(sampled.delay_s, self.params.delay_s)

    def test_target_and_native_velocity_motor(self):
        setup = model.robot_spec(self.params)
        m = setup.compile()
        indices = model.index_robot(m)
        np.testing.assert_allclose(m.actuator_gainprm[indices.arm_act, 0], self.params.kv)
        np.testing.assert_allclose(m.actuator_biasprm[indices.arm_act, 2], -np.asarray(self.params.kv))
        np.testing.assert_array_equal(m.actuator_forcerange[indices.arm_act], self.m.actuator_forcerange)
        servo = self.params.create_servo(self.initial)
        self.d.qpos[:6], self.d.qvel[:6], self.d.qfrc_bias[:6] = .1, .3, 4.
        q_cmd, qd_cmd = np.full(6, .102), np.full(6, .5)
        target = .5+np.asarray(self.params.kpos)*.002
        servo.command(self.m, self.d, self.r, q_cmd, qd_cmd)
        np.testing.assert_allclose(self.d.ctrl[:6], target+4./np.asarray(self.params.kv))
        self.d.actuator_force[:2] = (C.TAU_MAX[0], -C.TAU_MAX[1])
        servo.integrate(self.m, self.d, self.r)
        self.assertEqual(servo.integral[0], 0.)
        np.testing.assert_allclose(servo.integral[1:], C.DT*10.*(target[1:]-.3))

    def test_packet_delay_and_causal_extrapolation(self):
        servo = self.params.create_servo(self.initial)
        for step in range(20):
            cmd = (np.full(6, .1+step*.001), np.full(6, .5), *self.initial[2:])
            issued, delayed = servo.step(self.m, self.d, self.r, cmd)
            issued_step = step//10*10
            np.testing.assert_allclose(issued[0], .1+issued_step*.001)
            packet_time = np.floor((step*C.DT-np.asarray(self.params.delay_s))/.01)*.01
            age = step*C.DT-np.asarray(self.params.delay_s)-packet_time
            arrived = packet_time >= 0.
            accel = np.where(packet_time == 0., 50., 0.)
            expected_q = np.where(arrived, .1+packet_time+.5*age+.5*accel*age**2, 0.)
            expected_qd = np.where(arrived, .5+accel*age, 0.)
            np.testing.assert_allclose(delayed[0], expected_q)
            np.testing.assert_allclose(delayed[1], expected_qd)


class DvtSuctionTimingTests(unittest.TestCase):
    def make_pressing_task(self):
        episode = sample_episode(7, "normal", "arm")
        episode.suction_timing = SuctionTiming(.50, .30, .05, .95, .035, .80)
        episode = Episode(**episode.to_dict())

        def segment(q, position, rotation, seconds):
            n = round(seconds/C.DT)+1
            return np.repeat(q[None], n, axis=0), np.zeros((n, 6))

        ik = SimpleNamespace(solve=lambda *_: np.zeros(6),
                             fk=lambda _: (np.zeros(3), np.eye(3)), segment=segment)
        task = Task(episode, ik)
        task.actual_suction_force = 0.
        task._transition(3)
        return task

    def test_press_enables_suction_and_lift_waits_for_a_stable_seal(self):
        task = self.make_pressing_task()
        self.assertTrue(task.update(True, C.SUPPORT_Z, False)[4])
        while task.phase == 3:
            task.update(True, C.SUPPORT_Z, True)
        task.actual_suction_force = task.ep.suction_force
        for _ in range(25):
            task.update(True, C.SUPPORT_Z, True)
        self.assertEqual(task.phase, 4)
        task.update(False, C.SUPPORT_Z, False)
        for _ in range(35):
            task.update(True, C.SUPPORT_Z, True)
        self.assertEqual(task.phase, 4)
        task.update(True, C.SUPPORT_Z, True)
        self.assertEqual(task.phase, 5)
        self.assertAlmostEqual(task.events[-2]["press_to_event_s"], .412)
        self.assertEqual(task.events[-2]["event"], "suction_confirmed")

    def test_press_times_out_with_contact_and_low_vacuum(self):
        task = self.make_pressing_task()
        task.actual_suction_force = .9*task.ep.suction_force
        for _ in range(801):
            command = task.update(True, C.SUPPORT_Z, True)
        self.assertEqual(task.phase, 10)
        self.assertFalse(command[4])
        self.assertEqual(task.events[-2]["event"], "suction_timeout")
        self.assertAlmostEqual(task.events[-2]["press_to_event_s"], .8)


if __name__ == "__main__":
    unittest.main()

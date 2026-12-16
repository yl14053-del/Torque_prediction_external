import unittest
from dataclasses import replace

import mujoco
import numpy as np

from tianji_collection import config as C
from tianji_collection.labels import Contacts
from tianji_collection.model import build
from tianji_collection.runner import planned_task, reference, run, select_horizontal_task


class TianjiPipelineTest(unittest.TestCase):
    def test_shoulder_frame_and_locked_left_arm(self):
        model, robot = build()
        data = mujoco.MjData(model)
        data.qpos[robot.qpos] = C.CANDY_RIGHT
        mujoco.mj_forward(model, data)
        self.assertEqual(model.njnt, 9)
        self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Joint1_L"), -1)
        gravity = model.opt.gravity / np.linalg.norm(model.opt.gravity)
        np.testing.assert_allclose(gravity @ data.site_xmat[robot.base].reshape(3, 3), [0, -1, 0], atol=1e-10)
        np.testing.assert_allclose(gravity @ data.xmat[robot.chassis].reshape(3, 3), [0, 0, -1])
        self.assertFalse(Contacts(model, data, robot).internal.any())

        # Known right-hand collision with the parked left wrist.
        data.qpos[robot.qpos] = [-1.89626, -2.02213, .35015, -1.48122, 2.11920, -.70207, -.43530]
        mujoco.mj_forward(model, data)
        contacts = Contacts(model, data, robot)
        pairs = model.geom_bodyid[data.contact.geom[contacts.internal]]
        names = [{model.body(int(body)).name for body in pair} for pair in pairs]
        self.assertIn({"Joint5_L", "camera_R"}, names)
        self.assertFalse(contacts.tool.any())

    def test_context_and_references(self):
        arrays, _ = run(C.RobotParams(), context="multisine_3s")
        self.assertEqual(arrays["q"].shape, (600, 7))
        self.assertTrue((arrays["task_phase"] == 0).all())
        self.assertFalse(arrays["ext_tool_active"].any())
        start = len(C.CUBE_DENSITIES) * len(C.OBSTACLE_FACE_X) * len(C.CUBE_YAWS) * len(C.OBSTACLE_MASSES)
        tasks = [C.task_for(start + i, [0.]) for i in range(4)]
        self.assertEqual([task.obstacle_mass for task in tasks], list(C.OBSTACLE_MASSES))
        self.assertTrue(all(task.touch_x == tasks[0].touch_x and task.cube_density == tasks[0].cube_density
                            for task in tasks))

    def test_oblique_push_has_external_wrench_and_no_robot_contact(self):
        task = C.Task(5000., 15., 3., .51, 15.)
        arrays, report = run(C.RobotParams(), task=task)
        self.assertTrue(report["outcome"]["placed"], report)
        self.assertTrue(report["outcome"]["pushed"], report)
        self.assertFalse(arrays["robot_obstacle_contact"].any())
        self.assertFalse(arrays["self_collision"].any())
        self.assertGreater(report["max_obstacle_displacement_m"], .005)
        self.assertLess(report["max_closure_err_Nm"], 1e-3)
        self.assertLess(report["max_wrench_projection_err_Nm"], 1e-3)
        push = arrays["cube_obstacle_contact"]
        self.assertGreater(np.abs(arrays["wrench_tool_chassis"][push, 1]).max(), .2)
        before_task = int(arrays["task_start_frame"])
        self.assertTrue((arrays["task_phase"][:before_task] == -1).all())
        self.assertTrue((arrays["time_s"][:before_task] < 0.).all())

    def test_stand_height_bands_and_matched_obstacle_masses(self):
        variants = C.HORIZONTAL_VARIANTS
        for group in range(4):
            tasks = [C.horizontal_task_for(variants * group + i, [-30., 0., 30.], 42) for i in range(variants)]
            low, high = np.linspace(*C.STAND_HEIGHT_M, 5)[group:group + 2]
            self.assertTrue(low <= tasks[0].stand_height <= high)
            self.assertEqual(tasks[0].obstacle_mass, 0.)
            self.assertLessEqual(abs(tasks[0].cube_yaw_deg - tasks[0].obstacle_yaw_deg), C.MAX_CUBE_FACE_ANGLE_DEG)
            self.assertTrue(all(task.pick_xy == tasks[0].pick_xy and task.touch_x == tasks[0].touch_x
                                and task.cube_mass == tasks[0].cube_mass for task in tasks))
            self.assertTrue(.30 <= tasks[0].cube_mass <= .70)
            for task, (low, high) in zip(tasks[1:], ((.32, .50), (.65, .80), (1., 1.5)), strict=True):
                self.assertTrue(low <= task.obstacle_mass <= high)

    def test_horizontal_push_at_height_limits(self):
        for height, angle, y in ((.04, 0., -.30), (.20, -30., -.36)):
            with self.subTest(height=height):
                task = C.Task(cube_density=5000., obstacle_mass=.48, face_x=.53,
                              cube_yaw_deg=-15. if height > .04 else 0., obstacle_yaw_deg=angle,
                              pick_y=y, face_y=y, stand_height=height, push_dy=.012)
                arrays, report = run(C.RobotParams(), task)
                self.assertTrue(report["outcome"]["pushed"], report)
                self.assertTrue(report["outcome"]["placed"], report)
                self.assertFalse(arrays["arm_obstacle_contact"].any())
                self.assertGreater(report["max_obstacle_forward_m"], .015)
                self.assertLess(report["max_closure_err_Nm"], 1e-3)
                np.testing.assert_allclose(arrays["cube_pos_world"][0, 2], task.support_z + C.CUBE_HALF, atol=.001)

    def test_lateral_transfer_preserves_the_push_and_keeps_the_cube(self):
        yaws = [-30., 0., 30.]
        directions = []
        for index in (1, 5):
            with self.subTest(index=index):
                task = select_horizontal_task(index, yaws, 42, drop_probability=0.)
                baseline = select_horizontal_task(index - 1, yaws, 42, drop_probability=0.)
                self.assertEqual(task.transfer_y, baseline.transfer_y)
                delta = task.transfer_y - task.pick_y
                self.assertGreaterEqual(abs(delta), C.LATERAL_TRAVEL_M[0])
                self.assertLessEqual(abs(delta), C.LATERAL_TRAVEL_M[1])
                self.assertTrue(C.LATERAL_TARGET_Y[0] <= task.transfer_y <= C.LATERAL_TARGET_Y[1])
                directions.append(np.sign(delta))
                if delta < 0:
                    self.assertTrue(15. <= task.transfer_pitch_deg <= 50.)
                else:
                    self.assertEqual(task.transfer_pitch_deg, 0.)
                prefix = reference(planned_task(replace(task, transfer_y=None)), None)
                extended = reference(planned_task(task), None)
                first = np.flatnonzero(extended.phase == C.Phase.RETRACT)[0]
                np.testing.assert_array_equal(prefix.q[:first], extended.q[:first])
                np.testing.assert_array_equal(prefix.grip[:first], extended.grip[:first])
                np.testing.assert_array_equal(prefix.phase[:first], extended.phase[:first])
                arrays, report = run(C.RobotParams(), task)
                for key in ("pushed", "forward_reached", "transferred", "placed"):
                    self.assertTrue(report["outcome"][key], report)
                start = [task.pick_x - C.HORIZONTAL_PREGRASP_BACK_M, task.pick_y,
                         task.support_z + C.CUBE_HALF]
                np.testing.assert_allclose(arrays["tcp_pos_world"][0], start, atol=.001)
                self.assertGreater(report["max_tcp_forward_m"], C.HORIZONTAL_FORWARD_M - .005)
                self.assertAlmostEqual(report["lateral_pitch_actual_deg"], task.transfer_pitch_deg, delta=4.)
                hold = arrays["servo_phase"] == C.Phase.HOLD_LATERAL
                self.assertTrue(hold.any())
                self.assertTrue(arrays["cube_in_hand"][hold][-1])
                self.assertAlmostEqual(float(arrays["cube_pos_world"][hold][-1, 1]), task.transfer_y, delta=.012)
        self.assertEqual(set(directions), {-1., 1.})

    def test_obstacle_collision_distinguishes_gripper_and_arm(self):
        model, robot = build(C.Task())
        data = mujoco.MjData(model)
        data.qpos[robot.qpos] = C.CANDY_RIGHT
        free = model.joint("obstacle_free").qposadr[0]
        model.geom_size[model.geom("obstacle").id] = [.006] * 3
        mujoco.mj_forward(model, data)
        for body, is_tool in (("right_gripper_finger_pos", True), ("Joint5_R", False)):
            geom = model.geom(f"{body}_collision")
            data.qpos[free:free + 3] = data.geom_xpos[geom.id]
            data.qpos[free + 3:free + 7] = [1., 0., 0., 0.]
            mujoco.mj_forward(model, data)
            contacts = Contacts(model, data, robot)
            self.assertEqual(bool(contacts.tool_obstacle.any()), is_tool, body)
            self.assertEqual(bool(contacts.arm_obstacle.any()), not is_tool, body)

    def test_fifty_degree_negative_y_round_trip(self):
        task = C.Task(cube_density=2000., stand_height=.04, pick_y=-.30, face_y=-.30,
                      face_x=.53, obstacle_mass=.4, transfer_y=-.38,
                      transfer_pitch_deg=50., transfer_x_offset_m=.12)
        arrays, report = run(C.RobotParams(), task)
        for key in ("pushed", "forward_reached", "transferred", "placed"):
            self.assertTrue(report["outcome"][key], report)
        self.assertAlmostEqual(report["lateral_pitch_actual_deg"], 50., delta=2.)
        np.testing.assert_allclose(arrays["q_cmd"][0], arrays["q_cmd"][-1], atol=1e-6)

    def test_positive_y_release_records_a_physical_drop_and_returns(self):
        yaws = [-30., 0., 30.]
        baseline, task = (select_horizontal_task(i, yaws, 42, drop_probability=1.) for i in (0, 1))
        self.assertEqual(task.drop_fraction, baseline.drop_fraction)
        self.assertIsNotNone(task.drop_fraction)
        self.assertGreater(task.transfer_y, task.pick_y)
        negative = select_horizontal_task(5, yaws, 42, drop_probability=1.)
        self.assertLess(negative.transfer_y, negative.pick_y)
        self.assertIsNone(negative.drop_fraction)

        arrays, report = run(C.RobotParams(), task)
        for key in ("pushed", "forward_reached", "dropped", "intentional_drop"):
            self.assertTrue(report["outcome"][key], report)
        self.assertNotIn("abort_reason", report["outcome"])
        self.assertFalse(report["outcome"]["placed"])
        self.assertLess(report["events"]["intentional_release_s"], report["events"]["drop_s"])
        release = (arrays["servo_phase"] == C.Phase.DROP_LATERAL) | (arrays["servo_phase"] == C.Phase.HOLD_DROP)
        self.assertTrue(arrays["cube_in_hand"][release][0])
        self.assertFalse(arrays["cube_in_hand"][release][-1])
        np.testing.assert_allclose(arrays["cube_pos_world"][-1, 2], C.TABLE_TOP + C.CUBE_HALF, atol=.002)
        np.testing.assert_allclose(arrays["q_cmd"][0], arrays["q_cmd"][-1], atol=1e-6)

        empty_arrays, empty_report = run(C.RobotParams(), replace(task, cube_present=False))
        self.assertNotIn("abort_reason", empty_report["outcome"], empty_report)
        self.assertFalse(empty_report["outcome"]["dropped"])
        self.assertFalse(empty_arrays["cube_present"])
        self.assertTrue(empty_arrays["obstacle_present"])
        self.assertFalse(empty_arrays["cube_in_hand"].any())
        self.assertFalse(empty_arrays["cube_obstacle_contact"].any())
        self.assertTrue(empty_arrays["tool_obstacle_contact"].any())
        for name in ("q_cmd", "qd_cmd", "gripper_cmd", "task_phase"):
            np.testing.assert_array_equal(arrays[name], empty_arrays[name])

    def test_horizontal_height_bands_sample_both_directions(self):
        pick_y = -.30
        group_size = C.HORIZONTAL_VARIANTS
        for band in range(4):
            first = C.sample_transfer_y(pick_y, band * group_size, 42)
            second = C.sample_transfer_y(pick_y, (band + 4) * group_size, 42)
            self.assertLess((first - pick_y) * (second - pick_y), 0.)


if __name__ == "__main__":
    unittest.main()

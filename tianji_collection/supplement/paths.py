"""Continuous Cartesian waypoint families and contact tasks for the right arm."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .. import config as C
from ..config import Phase
from ..runner import planning_model
from ..trajectory import Planner, Reference
from . import LOADED


REAL_START = np.deg2rad([-97.43, -63.04, 63., -114.47, 21.38, 7.73, -31.48])
HORIZONTAL = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
HISTORY = round(C.SETTLE_S / C.DT)


@dataclass
class Plan:
    task: C.Task
    ref: Reference
    first: int


def cube(rng, point, yaw):
    mass = rng.uniform(.34, .40) if rng.random() < .5 else rng.uniform(*C.HORIZONTAL_CUBE_MASS_KG)
    return C.Task(cube_density=mass / C.CUBE_VOLUME_M3, cube_yaw_deg=yaw, obstacle_mass=0.,
                  pick_x=point[0], pick_y=point[1], stand_height=rng.uniform(.04, .065))


def grasp(planner, task, rotation, start, initial):
    pick = np.array([*task.pick_xy, task.support_z + C.CUBE_HALF])
    planner.q = planner._solve(pick - [.045, 0., 0.], rotation, initial)
    planner.hold(C.SETTLE_S, Phase.SETTLE, 0.)
    planner.pose_line(pick, rotation, .8, Phase.SIDE_APPROACH)
    planner.hold(.4, Phase.CLOSE, C.CLOSE_SLIDE)
    planner.pose_line(start, rotation, 1.25, Phase.LIFT, C.CLOSE_SLIDE)


def contact_path(planner, rng, kind, guided, initial):
    pressing = kind == "press"
    lateral = rng.uniform(-.31, -.075) if guided else rng.uniform(-.4, -.05)
    if pressing:
        forward = rng.uniform(.48, .57)
        task = C.Task(cube_present=False, obstacle_mass=0., pick_x=forward - .08, pick_y=lateral - .15,
                      stand_height=rng.uniform(.09, .18))
        surface = task.support_z + .015
        depth = rng.uniform(.005, .013)
        side = rng.choice([-1., 1.]) * rng.uniform(.023, .06)
        points = [[forward - .04, lateral, surface + .08],
                  [forward, lateral, surface + .008],
                  [forward + .015, lateral + .2 * side, surface - depth],
                  [forward + .044, lateral + side, surface - depth],
                  [forward + .065, lateral + side, surface + .065]]
        durations = [1.2, .65, rng.uniform(.85, 1.45), 1.1]
    else:
        face = rng.uniform(.50, .56)
        task = C.Task(cube_present=False, obstacle_mass=rng.uniform(.32, 1.15),
                      face_x=face, face_y=lateral, obstacle_yaw_deg=rng.uniform(-18., 18.))
        height = C.TABLE_TOP + rng.uniform(.066, .09)
        side = rng.uniform(-.055, .055)
        points = [[face - .085, lateral, height + .035],
                  [face - .045, lateral, height],
                  [face + rng.uniform(.065, .115), lateral + side, height],
                  [face - .04, lateral + side, height + .04]]
        durations = [.75, rng.uniform(1.6, 2.7), 1.3]
    rotation = Rotation.from_euler("yz", [.35 if pressing else 0., rng.uniform(-.18, .18)]).as_matrix() @ HORIZONTAL
    planner.q = planner._solve(np.asarray(points[0], dtype=float), rotation, initial)
    planner.hold(C.SETTLE_S, Phase.SETTLE, .025)
    for number, (point, duration) in enumerate(zip(points[1:], durations)):
        phase = Phase.APPROACH_OBSTACLE if number == 0 else (
            Phase.RETRACT if number == len(durations) - 1 else Phase.PUSH)
        planner.pose_line(point, rotation, duration, phase, .025)
    return Plan(task, planner.finish(), HISTORY)


def waypoints(slot, rng, seconds):
    kind = slot.kind
    guided = slot.guided
    fast = kind == "fast"
    rotating = kind in ("wrist", "loaded_rotate")
    lateral = kind == "loaded_lateral"
    center = rng.uniform([.48, -.29, .91], [.60, -.095, .96]) if guided else rng.uniform(
        [.395, -.38, .87], [.64, -.065, 1.05])
    if kind in LOADED or kind == "carry":
        center[2] = max(center[2], .95)
    period = rng.uniform(1.9, 2.55) if fast else rng.uniform(3., 6.)
    slow = kind in LOADED and rng.random() < .4
    if kind in LOADED:
        period = rng.uniform(7., 10.) if slow else rng.uniform(4.2, 7.2)
    times = np.linspace(0., seconds, int(np.ceil(seconds / (period / 20))) + 1)
    progress = 2 * np.pi * times / period
    angle = progress + rng.uniform(.18, .52) * np.sin(progress * rng.uniform(.6, 1.25))
    angle *= rng.choice([-1., 1.])
    amplitude = rng.uniform([.03, .055, .028], [.075, .107, .064])
    if slow:
        amplitude *= .75
    if rotating:
        amplitude *= .65
    if lateral:
        amplitude *= [.6, 1.15, .42]
    vertical = np.sin(angle * rng.uniform(.75, 1.6) + rng.uniform(-np.pi, np.pi))
    forward, sideways = np.sin(angle), np.cos(angle)
    if kind == "loaded_diagonal":
        vertical = .85 * forward + .15 * vertical
    elif kind == "loaded_reverse":
        sideways = .35 * np.sin(2. * angle)
        vertical = .6 * np.cos(angle)
    offsets = np.column_stack((forward, sideways, vertical)) * amplitude
    offsets = Rotation.from_euler("z", rng.uniform(-.45, .45)).apply(offsets)
    points = center + offsets
    base_yaw = rng.uniform(-12., 12.) + (12. if center[1] > -.17 else 0.)
    scale = 2. if rotating else 1.
    angles = np.column_stack((scale * rng.uniform(4., 11.) * np.sin(angle * .86),
                              scale * rng.uniform(4., 10.) * np.sin(angle * 1.24),
                              base_yaw + scale * rng.uniform(6., 16.) * np.sin(angle * .67)))
    rotations = Rotation.from_euler("xyz", angles, degrees=True).as_matrix() @ HORIZONTAL
    return times, points, rotations, base_yaw


def plan(slot, attempt):
    rng = slot.rng(attempt)
    planner = Planner(*planning_model())
    initial = REAL_START.copy()
    if not slot.guided or slot.kind == "redundant":
        initial += np.deg2rad(rng.uniform(-25., 25., 7))
        initial = np.clip(initial, C.JOINT_LOWER, C.JOINT_UPPER)
    if slot.kind in ("press", "push"):
        return contact_path(planner, rng, slot.kind, slot.guided, initial)

    continuous = slot.kind in LOADED
    carrying = continuous or slot.kind == "carry"
    duration = int(rng.integers(8, 17) if continuous else rng.integers(5, 10))
    lead = 1.2 if continuous else 0.
    seconds = duration + lead + (.6 if continuous else 0.)
    times, points, rotations, yaw = waypoints(slot, rng, seconds)
    if carrying:
        task = cube(rng, points[0], yaw)
        grasp(planner, task, rotations[0], points[0], initial)
    else:
        task = C.Task(cube_present=False, obstacle_mass=0.)
        planner.q = planner._solve(points[0], rotations[0], initial)
        planner.hold(C.SETTLE_S, Phase.SETTLE, 0.)
    knots = [planner.q]
    for time_s, point, rotation in zip(times[1:], points[1:], rotations[1:]):
        guess = knots[-1].copy()
        if slot.kind == "redundant":
            guess[2] = np.clip(guess[2] + .05 * np.cos(2 * np.pi * time_s / seconds),
                               C.JOINT_LOWER[2], C.JOINT_UPPER[2])
        knots.append(planner._solve(point, rotation, guess))
    spline = CubicSpline(times, knots, axis=0, bc_type="clamped")
    samples = spline(np.arange(1, round(seconds / C.DT) + 1) * C.DT)
    planner._add(samples, Phase.LATERAL_TRANSFER if carrying else Phase.LEAVE_HOME,
                 C.CLOSE_SLIDE if carrying else 0.)
    ref = planner.finish()
    first = HISTORY
    if continuous:
        first = len(ref.q) - len(samples) + round(lead / C.DT)
        first = ((first + 9) // 10) * 10
        stop = first + round(duration / C.DT)
        ref = Reference(ref.q[:stop], ref.qd[:stop], ref.grip[:stop], ref.phase[:stop])
    return Plan(task, ref, first)

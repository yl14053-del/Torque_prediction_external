#!/usr/bin/env python3
"""Automatic checks for the task-scene collector (task_scene_collection_plan.md, section 11).

Step 1 (single robot):
  * grasp success rate > 95 %
  * tau_ext_tool equals the cube's own dynamics mapped through J' whenever the cube touches
    only the gripper; at rest this is J' (m g)
  * label closure < 1e-3 N m
  * q_cmd has no steps: the joint acceleration implied at 1 kHz matches the 10 ms one

Step 2 (N robots per scene, parameters random per robot), additionally:
  * command tables bit-identical across robots until the end of phase 10
  * endings exactly 5/2/3 (for 10 robots)

Run:  conda run -n mujoco python test/test_torque_collect.py --scenes 32 --workers 16              # step 1
      conda run -n mujoco python test/test_torque_collect.py --scenes 8 --robots 10 --workers 8    # step 2
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from torque_collect import config as C  # noqa: E402
from torque_collect.params import ending_counts, sample_scene  # noqa: E402
from torque_collect.runner import run_scene  # noqa: E402
from torque_collect.labels import EXT_TOOL  # noqa: E402
from torque_collect.scene import CUBE, TOOL  # noqa: E402


class ToolCubeProbe:
    """Compare tau_ext_tool with -J_c' F_cube - J_r' M_cube while the cube touches only the tool."""

    def __init__(self) -> None:
        self.err_dyn: list[float] = []
        self.err_static: list[float] = []
        self.scale: list[float] = []
        self.jp, self.jr = None, None

    def __call__(self, m, d, sidx, lab, cs, labeler, k) -> None:
        if self.jp is None:
            self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for i, ri in enumerate(sidx.robots):
            if not cs.in_hand[i]:
                continue
            g = cs.geom
            role = sidx.geom_role[g]
            on_cube = (role == CUBE).any(1) & (sidx.geom_robot[g] == i).all(1)
            others = role[on_cube][role[on_cube] != CUBE]
            if len(others) == 0 or np.any(others != TOOL):
                continue  # cube also touches the table / floor
            tool_ext = (cs.cat == EXT_TOOL) & (cs.robot == i)
            if np.any(tool_ext & ~on_cube):
                continue  # gripper also touches the table: that force is in tau_ext_tool too
            gc = labeler.rne_out[ri.cube_dof: ri.cube_dof + 6]  # generalized force the contacts put on the cube
            dt_ = labeler.d_true
            Rc = dt_.xmat[ri.cube].reshape(3, 3)
            F, M = gc[:3], Rc @ gc[3:]
            mujoco.mj_jac(m, dt_, self.jp, self.jr, dt_.xpos[ri.cube], ri.tool)
            pred = -(self.jp[:, ri.dof].T @ F + self.jr[:, ri.dof].T @ M)
            err = float(np.abs(lab[i]["tau_ext_tool"] - pred).max())
            self.err_dyn.append(err)
            self.scale.append(float(np.abs(pred).max()))
            if (np.abs(dt_.qvel[ri.cube_dof: ri.cube_dof + 6]).max() < 0.01
                    and np.abs(dt_.qacc[ri.cube_dof: ri.cube_dof + 6]).max() < 0.02):
                mass = float(m.body_subtreemass[ri.cube])
                static = -(self.jp[:, ri.dof].T @ np.array([0, 0, 9.81 * mass]))  # J' (m g), g = -z
                # relative: a residual cube acceleration of 0.02 m/s^2 still enters m a
                self.err_static.append(float(np.abs(lab[i]["tau_ext_tool"] - static).max() / np.abs(static).max()))


def cmd_smoothness(q: np.ndarray, dt: float) -> tuple[float, float]:
    """Max |q''| from the 1 kHz table and from the same table sampled every 10 ms."""
    a1 = np.abs(np.diff(q, 2, axis=0)).max() / dt**2
    q10 = q[::10]
    a10 = np.abs(np.diff(q10, 2, axis=0)).max() / (10 * dt) ** 2
    return float(a1), float(a10)


def one(job: tuple[int, int]) -> dict:
    seed, n_robots = job
    scene, robots = sample_scene(seed, n_robots)
    probe = ToolCubeProbe()
    t0 = time.time()
    arrays, meta, tabs = run_scene(scene, robots, C.CONTEXT["duration_s"], probe=probe)
    wall = time.time() - t0
    k_settle, k_common = meta["steps"]["settle"], meta["steps"]["end_common"]
    rows = []
    for i, r in enumerate(meta["robots"]):
        a1, a10 = cmd_smoothness(tabs.q[i, k_settle:], C.SIM["dt"])
        rows.append({
            "seed": seed, "robot": i, "ending": r["ending"], "executed": (r["ending_plan"] or {}).get("executed"),
            "grasp_ok_1": r["grasp_ok_1"], "grasp_ok_2": r["grasp_ok_2"],
            "closure": r["stats"]["max_abs_closure_err_Nm"], "sat": r["stats"]["frac_saturated"],
            "link_table": r["stats"]["frac_link_table"], "f_tool": r["stats"]["max_tool_force_N"],
            "hz": robots[i].command_hz, "delay": robots[i].delay_s, "bw": float(np.mean(robots[i].servo_bandwidth)),
            "acc_1khz": a1, "acc_10ms": a10,
            "end_q_vs_start": (r["ending_plan"] or {}).get("end_q_vs_start_rad"),
        })
    # bit-identical command tables before the first release (phases 0-10, incl. settle)
    same = all(np.array_equal(t[0, :k_common], t[i, :k_common]) for t in (tabs.q, tabs.qd, tabs.grip, tabs.phase)
               for i in range(1, n_robots))
    # recorded q_cmd: robots with the same command rate must log identical values until phase 10 ends
    n_fr = int(np.searchsorted(arrays[0]["time_s"], (k_common - k_settle) * C.SIM["dt"]))
    by_hz: dict[int, list[int]] = {}
    for i, rp in enumerate(robots):
        by_hz.setdefault(rp.command_hz, []).append(i)
    same_rec = all(np.array_equal(arrays[g[0]]["q_cmd"][:n_fr], arrays[j]["q_cmd"][:n_fr])
                   for g in by_hz.values() for j in g[1:])
    counts = {k: scene.endings.count(k) for k in "ABC"}
    return {
        "seed": seed, "rows": rows, "same_tables": same, "same_recorded": same_rec, "hz_groups": len(by_hz),
        "endings": counts, "press_r": scene.press_r, "mass": scene.cube_mass, "speed": scene.speed,
        "tool_dyn_err": max(probe.err_dyn, default=np.nan), "tool_static_err": max(probe.err_static, default=np.nan),
        "n_static": len(probe.err_static), "wall": wall, "timing": meta["timing_s"],
        "sim_s": (meta["steps"]["total"] - k_settle) * C.SIM["dt"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--robots", type=int, default=1, help="robots per scene (1 = step 1, 10 = step 2)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    jobs = [(s, args.robots) for s in range(args.seed, args.seed + args.scenes)]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        scenes = pool.map(one, jobs)
    res = [r for sc in scenes for r in sc["rows"]]

    print(f"{'seed':>5} rob end exe g1    g2    closure   hz   delay  bw   acc1k  acc10ms  Ftool")
    for r in res:
        print(f"{r['seed']:5d} {r['robot']:3d}  {r['ending']}   {r['executed']}  {str(r['grasp_ok_1']):5s} "
              f"{str(r['grasp_ok_2']):5s} {r['closure']:.1e} {r['hz']:4d} {1000 * r['delay']:5.0f}ms {r['bw']:4.0f}  "
              f"{r['acc_1khz']:6.2f}  {r['acc_10ms']:6.2f}  {r['f_tool']:5.0f}")
    print(f"\n{'seed':>5} r(cm) mass speed endings(A/B/C) same_tables same_q_cmd(hz groups) dyn_err  static_err(n)  "
          f"sim  wall (plan common/endings)")
    for sc in scenes:
        e = sc["endings"]
        print(f"{sc['seed']:5d} {100 * sc['press_r']:5.1f} {sc['mass']:.2f} {sc['speed']:.2f}   {e['A']}/{e['B']}/{e['C']}"
              f"         {str(sc['same_tables']):5s}       {str(sc['same_recorded']):5s}({sc['hz_groups']})"
              f"          {sc['tool_dyn_err']:.1e}  {sc['tool_static_err']:.1e}({sc['n_static']:4d})  "
              f"{sc['sim_s']:4.1f}s {sc['wall']:5.1f}s ({sc['timing']['plan_common']:.1f}/{sc['timing']['plan_endings']:.1f})")

    g1 = [r["grasp_ok_1"] for r in res]
    g2 = [r["grasp_ok_2"] for r in res if r["grasp_ok_2"] is not None]
    rate = float(np.mean(g1))
    closure = max(r["closure"] for r in res)
    dyn = np.nanmax([sc["tool_dyn_err"] for sc in scenes])
    static = np.nanmax([sc["tool_static_err"] for sc in scenes])
    ratio = max(r["acc_1khz"] / r["acc_10ms"] for r in res)
    checks = [
        (f"grasp_ok_1 rate {rate:.1%} ({sum(g1)}/{len(g1)}); grasp_ok_2 {sum(g2)}/{len(g2)}", rate > 0.95),
        (f"tau_ext_tool vs cube dynamics (cube only on the gripper): max err {dyn:.1e} N m", dyn < 1e-3),
        (f"tau_ext_tool vs J'(m g) with the cube at rest in the hand: max rel. err {static:.1%} "
         f"({sum(sc['n_static'] for sc in scenes)} frames)", not static > 0.01),
        (f"closure (every robot separately): max {closure:.1e} N m", closure < 1e-3),
        (f"q_cmd smoothness: max |q''| at 1 kHz / at 10 ms = {ratio:.2f} "
         f"(max {max(r['acc_1khz'] for r in res):.1f} rad/s^2)", ratio < 1.5),
    ]
    if args.robots > 1:
        want = ending_counts(args.robots)
        checks += [
            ("command tables (q, qd, gripper, phase) bit-identical across robots up to the end of phase 10",
             all(sc["same_tables"] for sc in scenes)),
            ("recorded q_cmd identical up to the end of phase 10 for robots with the same command rate",
             all(sc["same_recorded"] for sc in scenes)),
            (f"endings exactly {want['A']}/{want['B']}/{want['C']} in every scene",
             all(sc["endings"] == want for sc in scenes)),
        ]
    print()
    print(f"info: max saturated fraction {max(r['sat'] for r in res):.3f}, max link-table contact fraction "
          f"{max(r['link_table'] for r in res):.3f}, max |q_end - q_start| "
          f"{max(r['end_q_vs_start'] or 0 for r in res):.1e} rad, mean wall {np.mean([sc['wall'] for sc in scenes]):.1f} "
          f"s/scene for {np.mean([sc['sim_s'] for sc in scenes]):.1f} s simulated, {args.robots} robot(s)")
    for text, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())

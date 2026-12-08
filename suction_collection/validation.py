"""Physical acceptance checks, including independently computed load magnitudes.

Run: python -m suction_collection.validation --output /tmp/suction_validation
"""
import argparse
from pathlib import Path
import numpy as np
from . import config as C
from .params import sample_episode, sample_robot
from .runner import run_scene
from .storage import save_record, write_json


def fixture(seed, outcome, motion, mass, offset):
    ep = sample_episode(seed, outcome, motion)
    ep.mass, ep.grasp_offset = mass, offset
    ep.suction_force = C.SUCTION_FORCE_DEFAULT
    if mass > C.DENSITY_MAX*np.prod(ep.size):
        ep.size[2] = mass/(C.DENSITY_MAX*ep.size[0]*ep.size[1])
    ep.validate()
    return ep


def run_validation(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"checks": {}, "scenarios": {}}

    def check(name, condition, evidence):
        report["checks"][name] = {"pass": bool(condition), "evidence": evidence}
        print(f"[{'PASS' if condition else 'FAIL'}] {name}: {evidence}", flush=True)

    cases = [
        ("eccentric_combined", fixture(42, "normal", "combined", 2., [.04, .025])),
        ("forced_drop", fixture(43, "forced_drop", "base", 3., [.04, .025])),
        ("heavy_eccentric", fixture(45, "normal", "arm", 12., [.05, -.035])),
    ]
    natural = fixture(43, "normal", "base", 3., [.02, .01])
    natural.suction_force, natural.friction, natural.speed_scale = 70., [.01, .0001, .0001], .7
    cases.append(("natural_drop", natural))
    for name, ep in cases:
        arrays, meta = run_scene([ep], [sample_robot(5)])
        a, result = arrays[0], meta["robots"][0]
        save_record(output/name, a, result)
        report["scenarios"][name] = result
        check(name+"_balance", result["stats"]["max_closure_err_Nm"] < 1e-3 and
              result["stats"]["max_wrench_projection_err_Nm"] < 1e-8, result["stats"])
        check(name+"_collision", result["stats"]["invalid_fraction"] == 0, result["stats"]["invalid_fraction"])
        if name == "eccentric_combined":
            press = a["task_phase"] == 3
            f = np.linalg.norm(a["wrench_tool_world"][press, :3], axis=1)
            change = float(np.median(f[-40:])-np.median(f[:40]))
            correlation = float(np.corrcoef(f, a["pad_compression"][press])[0, 1])
            check("press_force_increases", change > 10 and correlation > .95,
                  {"increase_N": change, "compression_force_correlation": correlation})
            carry = a["task_phase"] == 6
            dynamic = float(np.ptp(a["wrench_tool_world"][carry, 0]))
            base_accel = float(np.max(np.abs(a["base_qdd"][carry])))
            check("moving_base_dynamic_load", dynamic > .2 and base_accel > .1,
                  {"force_x_range_N": dynamic, "max_base_acceleration": base_accel})
            # End of carry: base has returned, arm and box have almost stopped.
            ids = np.flatnonzero(carry)[-30:]
            force = np.median(a["wrench_tool_world"][ids, :3], axis=0)
            gravity_load = np.array([0, 0, -ep.mass*9.81])
            expected_moment = np.cross(a["box_pos_world"][ids]-a["flange_pos_world"][ids], gravity_load)
            moment_error = float(np.max(np.abs(np.median(a["wrench_tool_world"][ids, 3:]-expected_moment, axis=0))))
            force_error = float(np.max(np.abs(force-gravity_load)))
            moment = float(np.linalg.norm(np.median(a["wrench_tool_world"][ids, 3:], axis=0)))
            check("gravity_and_eccentric_moment", force_error < .3 and moment_error < .10 and moment > .5,
                  {"force_error_N": force_error, "moment_error_Nm": moment_error, "moment_Nm": moment})
            check("successful_combined_placement", result["lifted"] and result["placed"],
                  {"lifted": result["lifted"], "placed": result["placed"]})
        if name == "forced_drop":
            off = next(e["time_s"] for e in result["events"] if e["event"] == "suction_forced_off")
            before = (a["time_s"] > off-.15) & (a["time_s"] < off-.03)
            after = (a["time_s"] > off+.05) & (a["time_s"] < off+.2)
            before_force = float(np.median(np.linalg.norm(a["wrench_tool_world"][before, :3], axis=1)))
            after_force = float(np.max(np.linalg.norm(a["wrench_tool_world"][after, :3], axis=1)))
            check("drop_unloads_ee", result["dropped"] and before_force > 20 and after_force < .01,
                  {"before_N": before_force, "after_N": after_force, "dropped": result["dropped"]})
        if name == "heavy_eccentric":
            carry = a["task_phase"] == 6
            moment = float(np.median(np.linalg.norm(a["wrench_tool_world"][carry, 3:], axis=1)))
            check("heavy_eccentric_load", result["lifted"] and moment > 4., {"moment_Nm": moment})
        if name == "natural_drop":
            detached = [e for e in result["events"] if e["event"] == "detached"]
            after = (a["time_s"] > detached[0]["time_s"]+.1) & (a["time_s"] < detached[0]["time_s"]+.3) if detached else np.zeros(len(a["time_s"]), bool)
            force = float(np.max(np.linalg.norm(a["wrench_tool_world"][after, :3], axis=1))) if after.any() else float("inf")
            check("natural_slip_unloads_ee", result["lifted"] and result["dropped"] and force < .01,
                  {"after_force_N": force, "events": detached, "forced_off": ep.outcome=="forced_drop"})

    # Translation invariance and independence of two robot workspaces.
    ep = fixture(42, "normal", "base", 2., [0., 0.])
    robot = sample_robot(5)
    arrays, meta = run_scene([ep, ep], [robot, robot], context_s=.5, context_only=True)
    mismatch = max(float(np.max(np.abs(arrays[0][key]-arrays[1][key])))
                   for key in ("q", "qd", "tau_motor", "joint_pos_base"))
    check("two_instance_independence", mismatch < 2e-5 and np.array_equal(arrays[0]["q_cmd"], arrays[1]["q_cmd"]),
          {"max_difference": mismatch})
    check("context_has_no_external_load", all(np.max(np.abs(a["tau_ext_tool"])) < 1e-8 for a in arrays), "two unloaded instances")
    check("context_duration", all(np.sum(a["task_phase"] == 0) == 100 for a in arrays), "0.5s at 200Hz = 100 context frames")
    report["pass"] = all(x["pass"] for x in report["checks"].values())
    write_json(output/"validation.json", report)
    if not report["pass"]:
        raise AssertionError(f"physical acceptance checks failed; see {output/'validation.json'}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("/tmp/suction_validation"))
    args = p.parse_args()
    run_validation(args.output)


if __name__ == "__main__":
    main()

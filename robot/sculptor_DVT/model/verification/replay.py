"""Run the 1208 FCL audit. Probe executables are built by the verification harness."""

import argparse
import collections
import gzip
import json
import subprocess
import sys
import xml.etree.ElementTree as E
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--probe", type=Path, required=True)
p.add_argument("--pair-probe", type=Path, required=True)
p.add_argument("--mode", choices=["mesh", "spheres", "raw", "report"], required=True)
p.add_argument("--work", type=Path, required=True)
p.add_argument("--seed", type=int, default=26120801)
p.add_argument("--raw-dir", type=Path)
p.add_argument("--raw-pair-probe", type=Path)
args = p.parse_args()
model = Path(__file__).resolve().parents[1]
old = args.repo / "DVT_model_1110/verification"
sys.path.insert(0, str(old))
from verify_axis_sweeps import samples, PRIORITY_PAIRS

PRIORITY_PAIRS = PRIORITY_PAIRS + [
    ("mast_link", name + "_link")
    for name in (
        "lower_arm",
        "wrist",
        "flange",
        "solenoid_valve",
        "suction_cup",
        "cam_suction_bottom",
        "cam_suction_top",
        "cam_chest",
        "base",
    )
]
from generate_spheres import balls, fk, sha

meshpath = model / "urdf/sculptor_collision.urdf"
root = E.parse(meshpath).getroot()
limits, rows = samples(root)
rows = [r for r in rows if r["batch"] != "holdout"]
for i, q in enumerate(
    np.random.default_rng(args.seed).uniform(limits[:, 0], limits[:, 1], (5000, 6))
):
    rows.append(dict(name=f"holdout_{i}", batch="holdout", q=q.tolist()))
for i, q in enumerate(np.linspace(*limits[1], 25)):
    for j, e in enumerate(np.linspace(*limits[2], 31)):
        rows.append(dict(name=f"j23_{i}_{j}", batch="j2_j3_grid", q=[0, q, e, 0, 0, 0]))
cases = json.loads((old / "fcl_samples.json").read_text())
for i, case in enumerate(cases):
    rows.append(
        dict(
            name=f"old_{i}_{case['name']}",
            batch="historical",
            mode=case["mode"],
            q=case["q"],
            expected=case["expected"],
        )
    )
for file, key, deg in [
    ("sphere_axis_regression.json", "reported_poses_rad", False),
    ("sphere_mast_regression.json", "q_deg", True),
    ("wheel_false_positive_regression.json", "q_rad", False),
]:
    value = json.loads((old / file).read_text())[key]
    if deg:
        value = np.deg2rad(value).tolist()
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value[0], (int, float)):
        value = [value]
    for i, q in enumerate(value):
        rows.append(dict(name=file + str(i), batch="regression", q=q))
for row in rows:
    row["within_release_limits"] = bool(
        np.all((row["q"] >= limits[:, 0]) & (row["q"] <= limits[:, 1]))
    )
seeds = json.loads((Path(__file__).with_name("fitting_poses.json")).read_text())
for k, v in seeds.items():
    for i, q in enumerate(v):
        rows.append(
            dict(
                name=k + str(i),
                batch="fitting",
                q=q,
                within_release_limits=bool(
                    np.all((q >= limits[:, 0]) & (q <= limits[:, 1]))
                ),
            )
        )
payload = "".join(
    f"{r.get('mode', 0)} {r['name']} " + " ".join(map(str, r["q"])) + "\n" for r in rows
)
args.work.mkdir(exist_ok=True, parents=True)
if args.mode != "report":
    out = args.work / (args.mode + ".jsonl")
    with out.open("w") as stream:
        subprocess.run(
            [
                str(args.probe.resolve()),
                str(args.raw_dir.resolve() if args.mode == "raw" else model),
            ]
            + (["spheres"] if args.mode == "spheres" else []),
            input=payload,
            text=True,
            stdout=stream,
            check=True,
        )
    sys.exit()


def read(name):
    with (args.work / (name + ".jsonl")).open() as f:
        meta = json.loads(next(f))
        data = [json.loads(line) for line in f]
    assert [r["name"] for r in data] == [r["name"] for r in rows]
    return meta, data


sm, ss = read("spheres")
mm, ms = read("mesh")
rm, raw = read("raw")
mesh_vs_raw = collections.defaultdict(collections.Counter)
mesh_raw_diffs = []
stats = collections.defaultdict(collections.Counter)
sphere_vs_mesh = collections.defaultdict(collections.Counter)
historical = []
differences = []
for row, m, s, raw_case in zip(rows, ms, ss, raw, strict=True):
    mesh_issue = m["issue"]
    a, b = raw_case["issue"], s["issue"]
    mesh_vs_raw[row["batch"]][
        ("raw_block" if a else "raw_clear")
        + "_"
        + ("mesh_block" if mesh_issue else "mesh_clear")
    ] += 1
    if bool(a) != bool(mesh_issue):
        mesh_raw_diffs.append(dict(**row, raw=a, mesh=mesh_issue))
    batch = row["batch"]
    sphere_vs_mesh[batch][
        ("mesh_block" if mesh_issue else "mesh_clear")
        + "_"
        + ("sphere_block" if b else "sphere_clear")
    ] += 1
    cat = (
        "both_clear"
        if not a and not b
        else "both_block"
        if a and b
        else "sphere_only"
        if b
        else "raw_only"
    )
    stats[batch][cat] += 1
    if bool(a) != bool(b):
        differences.append(dict(**row, raw_cad=a, spheres=b))
    if row.get("expected") in ("clear", "blocked") and (
        bool(a) != (row["expected"] != "clear")
        or bool(mesh_issue) != (row["expected"] != "clear")
        or bool(b) != (row["expected"] != "clear")
    ):
        historical.append(dict(**row, raw_cad=a, spheres=b))
queries = []
lookup = {}
sphere = E.parse(model / "urdf/sculptor_spheres.urdf").getroot()


# Use joint origins and axes from this release. Pair queries commute with J1
# for links downstream of shoulder, and J4..6 do not move mast/upper arm/elbow.
def pair_key(q, pair):
    q = list(q)
    if "base_link" not in pair and not any(n.startswith("wheel_") for n in pair):
        q[0] = 0.0
    if "mast_link" in pair and ("elbow_link" in pair or "upper_arm_link" in pair):
        q[3:] = [0.0] * 3
    return tuple(sorted(pair)), tuple(q)


def request(q, pair):
    key = pair_key(q, pair)
    if key not in lookup:
        lookup[key] = len(queries)
        queries.append(
            f"p{len(queries)} " + " ".join(key[0]) + " " + " ".join(map(str, key[1]))
        )
    return lookup[key]


for d in differences:
    pair = d["spheres"]
    if pair and pair["cause"] == "self_collision":
        d["pair_query"] = request(d["q"], [pair["link"], pair["other"]])
# Check priority pairs even when a different body was the first blocking pair.
from scipy.spatial.distance import cdist

vals = {name: balls(sphere, name) for pair in PRIORITY_PAIRS for name in pair}
radii = {(a, b): vals[a][:, 3, None] + vals[b][None, :, 3] for a, b in PRIORITY_PAIRS}
priority = []
cache = {}
for r in rows:
    q = r["q"]
    key = tuple(q)
    if key not in cache:
        frames = fk(sphere, key)
        pos = {
            name: v[:, :3] @ frames[name][:3, :3].T + frames[name][:3, 3]
            for name, v in vals.items()
        }
        cache[key] = [
            (a, b, float((cdist(pos[a], pos[b]) - radii[a, b]).min()))
            for a, b in PRIORITY_PAIRS
        ]
    for a, b, gap in cache[key]:
        if gap <= 0:
            priority.append(
                dict(
                    name=r["name"],
                    batch=r["batch"],
                    q=q,
                    within_release_limits=r["within_release_limits"],
                    pair=[a, b],
                    sphere_gap_m=gap,
                    pair_query=request(q, [a, b]),
                )
            )
cmd = [
    str(args.raw_pair_probe.resolve()),
    str(args.raw_dir.resolve() / "urdf/sculptor_collision.urdf"),
]
run = subprocess.run(
    cmd, input="\n".join(queries) + "\n", text=True, capture_output=True, check=True
)
pair_results = [json.loads(x) for x in run.stdout.splitlines()]
assert len(pair_results) == len(queries)
for d in differences + priority:
    if "pair_query" in d:
        d["raw_cad_pair"] = pair_results[d.pop("pair_query")]
violations = [
    d
    for d in differences
    if d["batch"] in ("axis_sweeps", "j5_j6_grid", "j2_j3_grid")
    and d.get("raw_cad_pair", {}).get("gap_m", 0) > 0.001
]
violations.extend(
    d
    for d in priority
    if d["within_release_limits"] and d["raw_cad_pair"]["gap_m"] > 0.001
)
report = dict(
    mesh_sha256=sha(meshpath),
    sphere_sha256=sha(model / "urdf/sculptor_spheres.urdf"),
    seed=args.seed,
    rows=len(rows),
    raw_bodies=rm,
    sphere_vs_runtime_mesh=sphere_vs_mesh,
    raw_vs_runtime_mesh=mesh_vs_raw,
    raw_runtime_disagreements=mesh_raw_diffs,
    mesh_bodies=mm,
    sphere_bodies=sm,
    counts=stats,
    priority_pairs=PRIORITY_PAIRS,
    violations=violations,
    historical_failures=historical,
    all_disagreements=differences,
    priority_intersections=priority,
)
with gzip.GzipFile(
    filename=str(model / "verification/fcl_cases.jsonl.gz"), mode="wb", mtime=0
) as f:
    for r, m, s, truth in zip(rows, ms, ss, raw):
        f.write(
            (
                json.dumps(
                    dict(
                        **r,
                        raw_cad=truth["issue"],
                        mesh=m["issue"],
                        sphere=s["issue"],
                        mesh_wall_counts=[
                            m["wall_constraints"],
                            m["payload_constraints"],
                        ],
                        sphere_wall_counts=[
                            s["wall_constraints"],
                            s["payload_constraints"],
                        ],
                    )
                )
                + "\n"
            ).encode()
        )
(model / "verification/fcl_report.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(stats), len(violations), len(historical))
if violations or historical:
    sys.exit("See fcl_report.json for failed gates")

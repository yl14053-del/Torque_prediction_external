"""Verify deterministic rebuild, relocatability, negative controls and exact anchor angles."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as E

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--rebuilt", type=Path, required=True)
p.add_argument("--probe", type=Path, required=True)
p.add_argument("--raw-probe", type=Path, required=True)
p.add_argument("--raw-dir", type=Path, required=True)
a = p.parse_args()
model = Path(__file__).resolve().parents[1]
rebuilt = a.rebuilt.resolve()
inputs = [
    *model.glob("*collision_model.json"),
    *(model / "meshes").glob("*.STL"),
    *(model / "urdf").glob("*.urdf"),
    *(model / "source_meshes").glob("*.STL"),
]
inputs += [
    model / "verification" / name
    for name in [
        "joint_comparison.json",
        "mesh_generation.json",
        "sphere_generation.json",
    ]
]
for path in inputs:
    rel = path.relative_to(model)
    assert (rebuilt / rel).read_bytes() == path.read_bytes(), rel
for f in (rebuilt / "urdf").glob("*.urdf"):
    subprocess.run(["check_urdf", str(f)], stdout=subprocess.DEVNULL, check=True)
    for m in E.parse(f).findall(".//mesh"):
        uri = m.get("filename")
        prefix = "package://sculptor_description/model/"
        asset = rebuilt / uri.removeprefix(prefix) if uri.startswith(prefix) else f.parent / uri
        assert asset.is_file(), uri


def run(probe, directory, spheres, payload):
    r = subprocess.run(
        [str(probe.resolve()), str(directory)] + (["spheres"] if spheres else []),
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(x) for x in r.stdout.splitlines()]


urdf = rebuilt / "urdf/sculptor_collision.urdf"
root = E.parse(urdf).getroot()
limits = np.array(
    [
        [
            float(root.find(f"joint[@name='elfin_joint{i}']/limit").get(key))
            for key in ("lower", "upper")
        ]
        for i in range(1, 7)
    ]
)
rows = []
for name, anchor in [
    ("zero", np.zeros(6)),
    ("midpoint", limits.mean(1)),
    ("ready", np.deg2rad([0, -40, 150, 0, 20, 0])),
    ("reach", np.array([0, -0.3714498, 2.4594353, 0, 0.516878, 0])),
]:
    for ax in range(6):
        for k, angle in enumerate([0, limits[ax].mean(), *limits[ax]]):
            q = anchor.copy()
            q[ax] = angle
            rows.append(dict(name=f"{name}_j{ax + 1}_{k}", q=q.tolist()))
payload = "".join(
    "0 " + r["name"] + " " + " ".join(map(str, r["q"])) + "\n" for r in rows
)
for label, probe, directory, spheres in [
    ("raw", a.raw_probe, a.raw_dir.resolve(), False),
    ("mesh", a.probe, rebuilt, False),
    ("sphere", a.probe, rebuilt, True),
]:
    meta, *cases = run(probe, directory, spheres, payload)
    for row, case in zip(rows, cases, strict=True):
        assert row["name"] == case["name"]
        row[label] = case["issue"]


def result(x):
    return {k: v for k, v in x.items() if k != "query_ms"}


for spheres in [False, True]:
    launch = "".join(f"{mode} zero_{mode} 0 0 0 0 0 0\n" for mode in range(4))
    assert [result(x) for x in run(a.probe, model, spheres, launch)] == [
        result(x) for x in run(a.probe, rebuilt, spheres, launch)
    ]
with tempfile.TemporaryDirectory() as td:
    temp = Path(td)
    shutil.copytree(rebuilt / "urdf", temp / "urdf")
    shutil.copytree(rebuilt / "meshes", temp / "meshes")
    for c in [
        *root.find("link[@name='base_link']").findall("collision"),
        *root.findall("joint/parent[@link='base_link']/.."),
    ]:
        o = c.find("origin")
        xyz = np.fromstring(o.get("xyz"), sep=" ")
        xyz[2] -= 0.075
        o.set("xyz", " ".join(map(str, xyz)))
    E.ElementTree(root).write(temp / "urdf" / urdf.name, encoding="utf-8")
    wrong = run(a.probe, temp, False, "3 zero 0 0 0 0 0 0\n")[1]["issue"]
    assert wrong == {
        "cause": "ground_collision",
        "link": "base_link",
        "other": "ground",
    }
    (temp / "meshes/upper_arm_Link.STL").unlink()
    missing = subprocess.run(
        [str(a.probe.resolve()), str(temp)], capture_output=True, text=True
    )
    assert missing.returncode != 0 and "geometry_file_unavailable" in missing.stderr
report = dict(
    rebuilt_identical_files=len(inputs),
    relocated_four_modes_equal=True,
    negative_ground=wrong,
    negative_mesh=missing.stderr.strip(),
    exact_anchor_cases=rows,
    sphere_only_cases=[r["name"] for r in rows if not r["raw"] and r["sphere"]],
    raw_only_cases=[r["name"] for r in rows if r["raw"] and not r["sphere"]],
)
(model / "verification/rebuild_smoke.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(
    len(inputs),
    "files identical;",
    len(rows),
    "exact-anchor checks;",
    report["sphere_only_cases"],
)

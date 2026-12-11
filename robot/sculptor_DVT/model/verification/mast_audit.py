"""Check all mast contacts, including those hidden by an earlier FCL stop."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser()
parser.add_argument("--pair-probe", type=Path, required=True)
parser.add_argument("--raw-pair-probe", type=Path, required=True)
parser.add_argument("--raw-dir", type=Path, required=True)
args = parser.parse_args()
folder = Path(__file__).resolve().parent
model = folder.parent
path = model / "urdf/sculptor_collision.urdf"
robot = ET.parse(path)
report = json.loads((folder / "fcl_report.json").read_text())
assert report["mesh_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
assert (
    report["sphere_sha256"]
    == hashlib.sha256((model / "urdf/sculptor_spheres.urdf").read_bytes()).hexdigest()
)
with gzip.open(folder / "fcl_cases.jsonl.gz") as stream:
    rows = [json.loads(line) for line in stream]
q = np.array([row["q"] for row in rows])
assert len(rows) == report["rows"]
frames = {"base_link": np.broadcast_to(np.eye(4), (len(rows), 4, 4))}


def origin(element):
    o = element.find("origin")
    t = np.eye(4)
    t[:3, 3] = np.fromstring(o.get("xyz", "0 0 0"), sep=" ")
    t[:3, :3] = Rotation.from_euler(
        "xyz", np.fromstring(o.get("rpy", "0 0 0"), sep=" ")
    ).as_matrix()
    return t


for joint in robot.findall("joint"):
    child = joint.find("child").get("link")
    t = frames[joint.find("parent").get("link")] @ origin(joint)
    if joint.get("type") == "revolute":
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        angles = q[:, int(joint.get("name")[-1]) - 1]
        t[:, :3, :3] = (
            t[:, :3, :3]
            @ Rotation.from_rotvec(
                angles[:, None] * axis / np.linalg.norm(axis)
            ).as_matrix()
        )
    frames[child] = t
to_mast = np.linalg.inv(frames["mast_link"])


def bounds(name):
    points = []
    for body in robot.findall(f"link[@name='{name}']/collision"):
        file = body.find("geometry/mesh")
        if file is None:
            # Base slivers lie inside the source base bounds.
            assert name == "base_link" and "_sliver_" in body.get("name")
            continue
        source = path.parent / file.get("filename")
        if name == "base_link":
            source = model / "source_meshes" / source.name
        v = np.fromfile(source, dtype="3f4,(3,3)f4,u2", offset=84)["f1"].reshape(-1, 3)
        t = origin(body)
        points.append(v @ t[:3, :3].T + t[:3, 3])
    v = np.vstack(points)
    return (v.min(0) + v.max(0)) / 2, np.ptp(v, axis=0) / 2 + 1e-6


center, half = bounds("mast_link")
queries = []
indices = {}
candidates = {}
for a, b in report["priority_pairs"]:
    if a != "mast_link":
        continue
    local, size = bounds(b)
    t = to_mast @ frames[b]
    delta = t[:, :3, :3] @ local + t[:, :3, 3] - center
    extent = np.abs(t[:, :3, :3]) @ size + half
    possible = np.flatnonzero((np.abs(delta) <= extent).all(1))
    candidates[b] = len(possible)
    for i in possible:
        key = (b, tuple(q[i]))
        if key not in indices:
            queries.append(f"m{len(queries)} mast_link {b} " + " ".join(map(str, q[i])))
            indices[key] = []
        indices[key].append(i)


def check(probe, urdf):
    result = subprocess.run(
        [str(probe.resolve()), str(urdf.resolve())],
        input="\n".join(queries) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    hits = set()
    for k, ((link, angles), line) in enumerate(
        zip(indices, result.stdout.splitlines(), strict=True)
    ):
        entry = json.loads(line)
        assert entry["name"] == f"m{k}"
        if entry["collision"]:
            hits.update((rows[i]["name"], link) for i in indices[link, angles])
    return hits


mesh = check(args.pair_probe, path)
raw = check(args.raw_pair_probe, args.raw_dir / "urdf/sculptor_collision.urdf")
spheres = {
    (r["name"], r["pair"][1])
    for r in report["priority_intersections"]
    if r["pair"][0] == "mast_link"
}
by_name = {r["name"]: r for r in rows}
assert len(by_name) == len(rows)


def details(keys):
    return [
        dict(
            name=name,
            link=link,
            batch=by_name[name]["batch"],
            q=by_name[name]["q"],
            within_release_limits=by_name[name]["within_release_limits"],
        )
        for name, link in sorted(keys)
    ]


result = dict(
    rows=len(rows),
    mesh_sha256=report["mesh_sha256"],
    sphere_sha256=report["sphere_sha256"],
    aabb_candidates=candidates,
    distinct_pair_queries=len(queries),
    raw_pairs=len(raw),
    mesh_pairs=len(mesh),
    sphere_pairs=len(spheres),
    mesh_extra=details(mesh - raw),
    mesh_missed=details(raw - mesh),
    sphere_extra=details(spheres - raw),
    sphere_missed=details(raw - spheres),
)
(folder / "mast_report.json").write_text(json.dumps(result, indent=2) + "\n")
print({k: len(v) if isinstance(v, list) else v for k, v in result.items()})
assert not (spheres - raw or mesh ^ raw)

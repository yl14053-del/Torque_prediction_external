"""Build the existing DVT FCL probes in a scratch directory for the new asset."""

from pathlib import Path
import argparse, json, sys, shlex, subprocess

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--core", type=Path, required=True)
p.add_argument("--build", type=Path, required=True)
p.add_argument("--raw-audit", action="store_true")
a = p.parse_args()
core = a.core.resolve()
work = a.build.resolve()
work.mkdir(exist_ok=True, parents=True)
model = Path(__file__).resolve().parents[1]
old = a.repo / "DVT_model_1110/verification"
sys.path.insert(0, str(old))
from generate_spheres import sha
from link_names import validate_links
import xml.etree.ElementTree as E
import re

root = E.parse(model / "urdf/sculptor_spheres.urdf").getroot()
bodies = len(root.findall(".//collision"))
head = core / "include/safety/fcl_geometry.h"
hdr = head.read_text()
cap = int(re.search(r"kMaximumCollisionBodies = (\d+);", hdr)[1])
inc = work / "include/safety"
inc.mkdir(parents=True, exist_ok=True)
hdr = hdr.replace(
    f"kMaximumCollisionBodies = {cap};",
    f"kMaximumCollisionBodies = {max(cap, bodies)};",
).replace('"suction_cup_Link"', '"suction_cup_link"')
meshcc = core / "src/safety/fcl_mesh.cc"
if a.raw_audit:
    # Raw CAD oracle only. Load raw source data literally including slivers,
    # set aside exact zero-area triangles, which have no triangle interior.
    hdr = hdr.replace(
        "kMaximumMeshTriangles = 250000;", "kMaximumMeshTriangles = 3000000;"
    )
    support = core / "include/safety/internal/fcl_support.h"
    (inc / "internal").mkdir(exist_ok=True)
    (inc / "internal/fcl_support.h").write_text(
        support.read_text()
        .replace("16 * 1024 * 1024", "64 * 1024 * 1024")
        .replace("64 * 1024 * 1024", "192 * 1024 * 1024")
    )
    rawcc = work / "raw_mesh.cc"
    rawcc.write_text(
        meshcc.read_text()
        .replace("1e-24) {", "0.) {")
        .replace('Fail("mesh_triangle_degenerate");', "return;")
    )
    meshcc = rawcc
(inc / "fcl_geometry.h").write_text(hdr)
code = [
    "inline sculptor::safety::RobotCollisionModel ModelDescriptor(const std::string& directory, bool spheres) {",
    "sculptor::safety::RobotCollisionModel result;",
]
for name, branch in [
    ("sphere_collision_model.json", "if (spheres)"),
    ("collision_model.json", "else"),
]:
    d = json.loads((model / name).read_text())
    r = E.parse(model / d["urdf_path"]).getroot()
    validate_links(r)
    names = {l.get("name") for l in r.findall("link")}
    assert (
        set(d["allowed_ground_contact_links"])
        | {x for pair in d["allowed_self_collision_pairs"] for x in pair}
        <= names
    )
    code.append(branch + " {")
    for key in ("base_link_name", "model_id"):
        code.append(f"result.{key}={json.dumps(d[key])};")
    code.append("result.urdf_path=directory+" + json.dumps("/" + d["urdf_path"]) + ";")
    for key in ("arm_joint_names", "allowed_ground_contact_links"):
        code.append(f"result.{key}={{" + ",".join(map(json.dumps, d[key])) + "};")
    code.append(
        "result.allowed_self_collision_pairs={"
        + ",".join(
            "{" + ",".join(map(json.dumps, p)) + "}"
            for p in d["allowed_self_collision_pairs"]
        )
        + "};}"
    )
code.append("return result;}")
(work / "model_descriptor.h").write_text("\n".join(code))
flags = [
    flag
    for flag in shlex.split(
        subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "fcl", "urdfdom"], text=True
        )
    )
    if not flag.startswith("-std=")
]
cc = [
    "g++",
    "-O2",
    "-std=c++17",
    "-I" + str(work),
    "-I" + str(work / "include"),
    "-I" + str(core / "include"),
    "-I" + str(core.parent / "sculptor_observation/include"),
    "-I" + str(core.parent / "sculptor_common/include"),
]
sources = [
    core / "src/safety/fcl_geometry.cc",
    meshcc,
    core / "src/safety/fcl_query_support.cc",
    core / "src/safety/fcl_query.cc",
]
for tool, units in [
    ("probe", [old / "fcl_probe.cc", *sources]),
    ("pair_probe", [old / "fcl_pair_probe.cc", meshcc]),
]:
    subprocess.run([*cc, *map(str, units), *flags, "-o", str(work / tool)], check=True)
evidence = dict(
    core_git=subprocess.check_output(
        ["git", "-C", str(core), "rev-parse", "HEAD"], text=True
    ).strip(),
    fcl=subprocess.check_output(
        ["pkg-config", "--modversion", "fcl"], text=True
    ).strip(),
    consumer_body_capacity=cap,
    test_body_capacity=max(cap, bodies),
    raw_audit=a.raw_audit,
    source_hashes={
        str(f.relative_to(core)): sha(f)
        for f in [
            head,
            core / "src/safety/fcl_mesh.cc",
            *sources,
            core / "include/safety/internal/fcl_support.h",
        ]
        if f.is_relative_to(core)
    },
    probe_sources={f: sha(old / f) for f in ["fcl_probe.cc", "fcl_pair_probe.cc"]},
    test_header_sha256=sha(inc / "fcl_geometry.h"),
    descriptor_sha256=sha(work / "model_descriptor.h"),
)
(work / "consumer.json").write_text(json.dumps(evidence, indent=2) + "\n")

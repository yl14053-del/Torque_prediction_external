"""Independently compare the published URDF frames and raw/derived surfaces."""

from pathlib import Path
import argparse
import json
import xml.etree.ElementTree as E
import sys

import numpy as np
import vtk
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
args = p.parse_args()
model = Path(__file__).resolve().parents[1]
old = args.repo / "DVT_model_1110"
src_meshes = model / "source_meshes"
source_urdf = model / "verification/source.urdf"
sys.path.insert(0, str(old / "verification"))
from generate_collision import records, origin, sha
from generate_spheres import fk, balls, tool_sweep_gaps, reduce_forearm_solenoid_sweep
from link_names import CAD_LINKS, validate_links

rng = np.random.default_rng(11242026)


def locator(path):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(reader.GetOutput())
    loc.BuildLocator()
    return loc


def deviation(source, target):
    tri = records(source)[1]["vertices"].astype(float)
    # Stratify by triangle index and surface area, including AABB extrema
    # and every raw vertex of every consumer-threshold degenerate face.
    n = min(5000, len(tri))
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    t = tri[rng.choice(len(tri), size=n, p=area / area.sum())]
    a, b = rng.random((2, n))
    a = np.sqrt(a)
    pts = np.concatenate(
        [
            t[:, 0] * (1 - a[:, None])
            + t[:, 1] * ((1 - b) * a)[:, None]
            + t[:, 2] * (a * b)[:, None],
            tri[rng.choice(len(tri), n, replace=False), 0],
            tri[area <= 1e-12].reshape(-1, 3),
            tri.reshape(-1, 3)[
                np.r_[
                    np.argmin(tri.reshape(-1, 3), 0), np.argmax(tri.reshape(-1, 3), 0)
                ]
            ],
        ]
    )
    loc = locator(target)
    xyz = [0.0, 0.0, 0.0]
    i, j, d = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    gaps = []
    for v in pts:
        loc.FindClosestPoint(v, xyz, i, j, d)
        gaps.append(float(d) ** 0.5)
    return dict(
        samples=len(pts),
        p99_m=float(np.percentile(gaps, 99)),
        max_m=max(gaps),
        worst_point_m=pts[np.argmax(gaps)].tolist(),
    )


mesh = E.parse(model / "urdf/sculptor_collision.urdf").getroot()
sphere = E.parse(model / "urdf/sculptor_spheres.urdf").getroot()
full = E.parse(model / "urdf/sculptor.origin.urdf").getroot()
raw = E.parse(source_urdf).getroot()
for root in [full, mesh, sphere]:
    validate_links(root)


def canon(x):
    return E.canonicalize(E.tostring(x, encoding="unicode"), strip_text=True)


assert [canon(x) for x in mesh.findall("joint")] == [
    canon(x) for x in sphere.findall("joint")
]
for c in sphere.findall(".//collision"):
    assert c.find("geometry/sphere") is not None
for link in sphere.findall("link"):
    for c, v in zip(link.findall("collision"), link.findall("visual"), strict=True):
        assert canon(c.find("geometry")) == canon(v.find("geometry")) and canon(
            c.find("origin")
        ) == canon(v.find("origin"))
limits = np.array(
    [
        [
            float(mesh.find(f"joint[@name='elfin_joint{i}']/limit").get(key))
            for key in ["lower", "upper"]
        ]
        for i in range(1, 7)
    ]
)
qs = np.vstack(
    (
        np.zeros(6),
        np.eye(6) * 0.1,
        -np.eye(6) * 0.1,
        np.deg2rad([0, -40, 150, 0, 20, 0]),
        rng.uniform(*limits.T, size=(250, 6)),
    )
)


def cad_fk(q):
    f = {"base_link": np.eye(4)}
    for j in raw.findall("joint"):
        t = origin(j.find("origin"))
        name = j.find("child").get("link")
        axis_names = [
            "shoulder_Link",
            "upper_arm_Link",
            "elbow_Link",
            "lower_arm_Link",
            "wrist_Link",
            "flange_Link",
        ]
        if name in axis_names:
            idx = axis_names.index(name)
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            t[:3, :3] = (
                t[:3, :3]
                @ Rotation.from_rotvec(q[idx] * axis / np.linalg.norm(axis)).as_matrix()
            )
        f[name] = f[j.find("parent").get("link")] @ t
    f["solenoid_valve_Link"] = f["flange_Link"] @ origin(
        full.find("joint[@name='solenoid_valve_joint']/origin")
    )
    return f


offset = np.eye(4)
offset[2, 3] = 0.075
maxerr = 0
for q in qs:
    f = cad_fk(q)
    actual = fk(mesh, q)
    for link in mesh.findall("link"):
        name = link.get("name")
        for col in link.findall("collision"):
            if col.find("geometry/mesh") is None:
                continue
            orig = col.get("name")
            delta = actual[name] @ origin(col.find("origin")) - offset @ f[orig]
            maxerr = max(maxerr, float(np.max(np.abs(delta))))
assert maxerr < 1e-8, maxerr


# Exercise every movable joint of the complete CAD as well, including wheel
# steering/rolling and mast motion; axis signs are compared in the parent frame.
def all_frames(tree, angles):
    frames = {"base_link": np.eye(4)}
    pending = list(tree.findall("joint"))
    while pending:
        old_size = len(pending)
        for j in pending[:]:
            parent = j.find("parent").get("link")
            if parent not in frames:
                continue
            child = j.find("child").get("link")
            transform = origin(j.find("origin"))
            if j.get("type") == "revolute":
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                transform[:3, :3] = (
                    transform[:3, :3]
                    @ Rotation.from_rotvec(
                        axis / np.linalg.norm(axis) * angles[child]
                    ).as_matrix()
                )
            frames[child] = frames[parent] @ transform
            pending.remove(j)
        assert len(pending) < old_size
    return frames


fullj = {j.find("child").get("link"): j for j in full.findall("joint")}
full_links = {l.get("name"): l for l in full.findall("link")}
full_fk_max = 0.0
move_rng = np.random.default_rng(112400)
for q in qs:
    exported = {}
    mapped = {}
    for j in raw.findall("joint"):
        if j.get("type") != "revolute":
            continue
        old_name = j.find("child").get("link")
        name = CAD_LINKS.get(old_name, old_name)
        current = fullj[name]
        lo, hi = (float(current.find("limit").get(k)) for k in ["lower", "upper"])
        angle = (
            q[int(current.get("name")[-1]) - 1]
            if current.get("name").startswith("elfin_joint")
            else move_rng.uniform(lo, hi)
        )

        def direction(node):
            vec = np.fromstring(node.find("axis").get("xyz"), sep=" ")
            return origin(node.find("origin"))[:3, :3] @ (vec / np.linalg.norm(vec))

        dot = direction(j) @ direction(current)
        assert abs(dot) > 1 - 1.0e-8
        exported[old_name] = angle * np.sign(dot)
        mapped[name] = angle
    actual = all_frames(full, mapped)
    ref = all_frames(raw, exported)
    for l in raw.findall("link"):
        name = l.get("name")
        target = CAD_LINKS.get(name, name)
        for tag in ["collision", "visual", "inertial"]:
            a = l.find(tag)
            b = full_links[target].find(tag)
            if a is None:
                continue
            diff = ref[name] @ origin(a.find("origin")) - actual[target] @ origin(
                b.find("origin")
            )
            full_fk_max = max(full_fk_max, float(np.abs(diff).max()))
assert full_fk_max < 1e-8, full_fk_max
files = {}
for path in sorted((model / "meshes").glob("*.STL")):
    rawpath = src_meshes / path.name
    a = records(path)[1]["vertices"].astype(float)
    assert np.all(
        np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) > 1e-12
    )
    if path.stem in ("flange_Link", "solenoid_valve_Link"):
        combined = records(src_meshes / "flange_Link.STL")[1]["vertices"].astype(float)
        indices = json.loads(
            (model / "verification/joint_comparison.json").read_text()
        )["solenoid_valve_link"]["flange_triangle_indices"]
        if path.stem == "solenoid_valve_Link":
            t = origin(full.find("joint[@name='solenoid_valve_joint']/origin"))
            a = a @ t[:3, :3].T + t[:3, 3]
            reference = combined[indices]
        else:
            reference = np.delete(combined, indices, axis=0)
        error = np.linalg.norm(reference - a, axis=2).max()
        assert error < 1e-8
        files[path.name] = {"source_vertex_check": {"max_m": float(error)}}
        continue
    files[path.name] = dict(
        raw_to_mesh=deviation(rawpath, path), mesh_to_raw=deviation(path, rawpath)
    )
oldsrc = old / "meshes"
delta = {}
for file in sorted(src_meshes.glob("*.STL")):
    other = oldsrc / file.name
    if not other.exists():
        continue
    a = records(file)[1]["vertices"]
    b = records(other)[1]["vertices"]
    delta[file.stem] = dict(
        old_to_new=deviation(other, file),
        new_to_old=deviation(file, other),
        bbox_delta_m=(
            np.array([a.min((0, 1)), a.max((0, 1))])
            - np.array([b.min((0, 1)), b.max((0, 1))])
        ).tolist(),
    )
sweep = float(tool_sweep_gaps(sphere, "wrist_link").min())
forearm = reduce_forearm_solenoid_sweep(sphere)
assert not forearm["changed_spheres"] and sweep > 0
partial = {}
for name, group in [
    ("base_link", ["base_link"]),
    ("upper_arm_link", ["upper_arm_Link"]),
    ("elbow_link", ["elbow_Link"]),
    ("lower_arm_link", ["lower_arm_Link"]),
    (
        "mast_link",
        [
            "mast_link",
            "mast_lidar_link",
            "cam_mast_left_link",
            "cam_mast_right_link",
            "cam_mast_side_left_link",
            "cam_mast_side_right_link",
            "cam_mast_rear_link",
        ],
    ),
]:
    covered_area = total_area = worst_gap = 0.0
    bs = balls(sphere, name)
    for cad in group:
        tri = records(src_meshes / (cad + ".STL"))[1]["vertices"].astype(float)
        c = mesh.find(f"link[@name='{name}']/collision[@name='{cad}']")
        trans = origin(c.find("origin"))
        pts = tri.mean(1) @ trans[:3, :3].T + trans[:3, 3]
        area = (
            np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
            )
            * 0.5
        )
        for start in range(0, len(pts), 2500):
            point = pts[start : start + 2500]
            gaps = (
                np.linalg.norm(point[:, None, :] - bs[None, :, :3], axis=2)
                - bs[None, :, 3]
            ).min(1)
            weights = area[start : start + 2500]
            covered_area += weights[gaps <= 0].sum()
            total_area += weights.sum()
            worst_gap = max(worst_gap, gaps.max())
    partial[name] = dict(
        area_weighted_centroid_coverage=covered_area / total_area,
        max_centroid_gap_m=worst_gap,
    )
report = dict(
    full_all_joint_fk_poses=len(qs),
    full_all_joint_fk_max_error=full_fk_max,
    partial_cad_centroid_samples=partial,
    input_sha256=sha(source_urdf),
    mesh_sha256=sha(model / "urdf/sculptor_collision.urdf"),
    spheres_sha256=sha(model / "urdf/sculptor_spheres.urdf"),
    fk_poses=len(qs),
    max_fk_transform_element_error=maxerr,
    wrist_continuous_J6_min_sphere_gap_m=sweep,
    forearm_J5_J6_solenoid=forearm,
    derived_mesh_deviation_samples=files,
    dvt1111_vs_raw_local_surface_samples=delta,
)
(model / "verification/geometry_audit.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(
    "FK",
    maxerr,
    "mesh maximum sampled errors",
    [
        (k, round(max(r["max_m"] for r in v.values()) * 1000, 3))
        for k, v in files.items()
    ],
)

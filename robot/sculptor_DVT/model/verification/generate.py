"""Rebuild from the 1208 CAD export and the pinned DVT releases."""

import argparse
import copy
import json
import shutil
import struct
import sys
import xml.etree.ElementTree as E
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist

P = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--repo", type=Path, default=P.parent)
parser.add_argument("--output", type=Path, default=P)
args = parser.parse_args()
old = args.repo / "DVT_model_1110"
src_meshes = P / "source_meshes"
archive = P / "verification/source.urdf"
dst = args.output
sys.path.insert(0, str(old / "verification"))
from generate_collision import xyz, records, origin, DTYPE, sha
from link_names import CAD_LINKS, validate_links, add_front_frame
from generate_spheres import balls, replace, fk


def write_xml(root, path):
    E.indent(root, space="  ")
    E.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def save(name, data):
    (dst / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def put_origin(element, matrix):
    element.set("xyz", xyz(matrix[:3, 3]))
    element.set("rpy", xyz(Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz")))


def by_name(root, tag):
    return {x.get("name"): x for x in root.findall(tag)}


def make_stl(path, points):
    pts = points.astype(np.float32)
    data = np.zeros(len(pts), DTYPE)
    data["vertices"] = pts
    norms = np.cross(
        pts[:, 1].astype(float) - pts[:, 0], pts[:, 2].astype(float) - pts[:, 0]
    )
    lengths = np.linalg.norm(norms, axis=1)
    # Merge duplicate nodes or edges only in the derived representation. Report
    # every rejected facet and enclose it locally unless already inside a kept face.
    good = lengths > 1e-12
    data["normal"][good] = norms[good] / lengths[good, None]
    path.write_bytes(
        bytes(80) + struct.pack("<I", int(good.sum())) + data[good].tobytes()
    )
    return good


def split_valve(tri):
    # T261208-D combines the valve and flange. Match both disconnected
    # valve components by their bounding boxes in the flange frame (mm).
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    graph = coo_matrix(
        (np.ones(ids.size), (ids.ravel(), np.roll(ids, 1, axis=1).ravel())),
        shape=(len(points), len(points)),
    )
    count, labels = connected_components(graph, directed=False)
    boxes = (
        np.array(
            [
                np.r_[points[labels == i].min(0), points[labels == i].max(0)]
                for i in range(count)
            ]
        )
        * 1000
    )
    mask = np.zeros(len(tri), dtype=bool)
    for box in [[-134, 183, -80, -8, 275, 31], [-26, 209, -42, 19, 239, 23]]:
        (match,) = np.flatnonzero(np.abs(boxes - box).max(1) < 2)
        mask |= labels[ids[:, 0]] == match
    return mask


def mesh_asset(name):
    source = "flange_Link" if name == "solenoid_valve_Link" else name
    tri = source_tri[name]
    out = dst / "meshes" / (name + ".STL")
    good = make_stl(out, tri)
    ordered = np.sort(np.ascontiguousarray(tri).view("V12").reshape(-1, 3), axis=1)
    duplicate_count = len(tri) - len(np.unique(ordered.view("V36")))
    mesh_info[name] = dict(
        reduction_method="split_rigid_assembly"
        if source == "flange_Link"
        else "retain_export",
        input_sha256=sha(src_meshes / (source + ".STL")),
        duplicate_facets_retained_for_review=duplicate_count,
        input_facets=len(tri),
        output_facets=int(good.sum()),
        output_sha256=sha(out),
        discarded_derived_rows=np.flatnonzero(~good).tolist(),
    )
    return tri[~good]


raw_file = archive
if not archive.is_file() or not src_meshes.is_dir():
    raise FileNotFoundError(
        "Package requires verification/source.urdf and source_meshes/"
    )
if dst.resolve() != P.resolve():
    shutil.copytree(src_meshes, dst / "source_meshes", dirs_exist_ok=True)
    (dst / "verification").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, dst / "verification/source.urdf")
locked = json.loads((P / "verification/input_hashes.json").read_text())
for relative, expected in locked["baseline"].items():
    if sha(old / relative) != expected:
        raise ValueError(f"1110 baseline changed: {relative}")
for relative, expected in locked["cad"].items():
    if sha(P / relative) != expected:
        raise ValueError(f"1208 CAD changed: {relative}")
raw = E.parse(raw_file).getroot()
raw_links = by_name(raw, "link")
raw_j = {j.find("child").get("link"): j for j in raw.findall("joint")}
previous = args.repo / "previous.urdf"
assert sha(previous) == locked["previous_urdf"]
old_full = E.parse(previous).getroot()
previous_spheres = args.repo / "previous_spheres.urdf"
assert sha(previous_spheres) == locked["previous_spheres"]
prior_sph = E.parse(previous_spheres).getroot()
baseline = E.parse(old / "urdf/sculptor_dvt_collision.urdf").getroot()
old_sph = E.parse(old / "urdf/sculptor_dvt_spheres.urdf").getroot()
source_tri = {}
mesh_info = {}
for name, link in raw_links.items():
    col = link.find("collision")
    assert np.allclose(origin(col.find("origin")), np.eye(4))
    mesh = col.find("geometry/mesh")
    assert (
        mesh.get("scale", "1 1 1") == "1 1 1"
        and Path(mesh.get("filename")).stem == name
    )
    source_tri[name] = records(src_meshes / (name + ".STL"))[1]["vertices"]
    if not len(source_tri[name]) or not np.isfinite(source_tri[name]).all():
        raise ValueError(f"invalid CAD mesh: {name}")
for folder in ["urdf", "meshes", "verification"]:
    (dst / folder).mkdir(parents=True, exist_ok=True)

mesh = copy.deepcopy(baseline)
mesh.set("name", "sculptor_dvt_1208_collision")
sph = copy.deepcopy(old_sph)
sph.set("name", "sculptor_dvt_1208_spheres")
radars = ["right_front_radar", "left_rear_radar"]
height = 0.075
# The wheel axis is still at CAD z=0 and the rolling STL reaches z=-75 mm.
for n in raw_links:
    if n.startswith("wheel") and "_p_" in n:
        assert abs(source_tri[n][:, :, 2].min() + height) < 0.001
        assert (
            abs(
                float(
                    raw_j[n.replace("_p_", "_y_")].find("origin").get("xyz").split()[2]
                )
            )
            < 1e-12
        )


def shift_z(transform):
    result = transform.copy()
    result[2, 3] += height
    return result


# Apply the existing camera frame convention by a local half-turn. Preserve
# the CAD tilt and compensate the body in the new frame (including inertia).
halfturn = np.diag([-1.0, -1.0, 1.0, 1.0])
full = copy.deepcopy(raw)
full.set("name", "sculptor_dvt_1208")
old_j = {j.find("child").get("link"): j for j in old_full.findall("joint")}
deltas = {}
for joint in full.findall("joint"):
    cad = joint.find("child").get("link")
    name = CAD_LINKS.get(cad, cad)
    prior = old_j.get(name)
    joint.set("name", prior.get("name") if prior is not None else cad + "_joint")
    for tag in ["parent", "child"]:
        ref = joint.find(tag)
        ref.set("link", CAD_LINKS.get(ref.get("link"), ref.get("link")))
    if name == "cam_suction_top_link":
        put_origin(joint.find("origin"), origin(joint.find("origin")) @ halfturn)
    if joint.get("type") == "revolute" and prior is not None:
        if joint.get("name").startswith("elfin_joint"):
            # CAD and runtime agree on positive direction. Keep the tighter
            # bound per side and do not interpret CAD zero speed as a command.
            limit = joint.find("limit")
            ref = prior.find("limit")
            for key, combine in [("lower", max), ("upper", min)]:
                limit.set(key, str(combine(float(limit.get(key)), float(ref.get(key)))))
            for key in ["velocity", "effort"]:
                limit.set(key, ref.get(key))
        else:
            for tag in ["axis", "limit"]:
                joint.find(tag).attrib = dict(prior.find(tag).attrib)
    deltas[name] = {
        key: {
            "joint": j.get("name"),
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            **{
                t: (j.find(t).attrib if j.find(t) is not None else None)
                for t in ["origin", "axis", "limit"]
            },
        }
        for key, j in [
            ("cad", raw_j[cad]),
            ("previous_release", prior),
            ("derived", joint),
        ]
        if j is not None
    }
for link in full.findall("link"):
    cad = link.get("name")
    link.set("name", CAD_LINKS.get(cad, cad))
    for child in link:
        if cad == "cam_suction_top_link" and child.tag in [
            "visual",
            "collision",
            "inertial",
        ]:
            put_origin(child.find("origin"), halfturn @ origin(child.find("origin")))
    for m in link.findall(".//mesh"):
        m.set("filename", "../source_meshes/" + Path(m.get("filename")).name)
add_front_frame(full)
valve = "solenoid_valve_link"
valve_joint = copy.deepcopy(old_j[valve])
valve_pose = origin(valve_joint.find("origin"))
combined = source_tri["flange_Link"]
mask = split_valve(combined)
source_tri["flange_Link"] = combined[~mask]
source_tri["solenoid_valve_Link"] = (
    (combined[mask] - valve_pose[:3, 3]) @ valve_pose[:3, :3]
).astype(np.float32)
# Keep the assembly inertia on the parent. No extra mass is introduced.
valve_link = E.SubElement(full, "link", name=valve)
full.append(valve_joint)
flange = full.find("link[@name='flange_link']")
for tag in ["visual", "collision"]:
    part = flange.find(tag)
    part.find("geometry/mesh").set("filename", "../meshes/flange_Link.STL")
    part = copy.deepcopy(part)
    part.find("geometry/mesh").set("filename", "../meshes/solenoid_valve_Link.STL")
    valve_link.append(part)
deltas[valve] = dict(
    source="two connected components of flange_Link",
    derived_origin=valve_joint.find("origin").attrib,
    flange_triangle_indices=np.flatnonzero(mask).tolist(),
)
write_xml(full, dst / "urdf/sculptor.origin.urdf")
full_j = by_name(full, "joint")
for root in (mesh, sph):
    for j in root.findall("joint"):
        if j.get("name") == "cam_chassis_front_joint":
            continue
        source = full_j[j.get("name")]
        if j.get("type") == "revolute":
            for tag in ["axis", "limit"]:
                j.find(tag).attrib = dict(source.find(tag).attrib)
        new = origin(source.find("origin"))
        if j.find("parent").get("link") == "base_link":
            new = shift_z(new)
        put_origin(j.find("origin"), new)
    for name in raw_links:
        if name.startswith("cam_mast_") or name == "mast_lidar_link":
            E.SubElement(root, "link", name=name)
            root.append(copy.deepcopy(full.find(f"joint/child[@link='{name}']/..")))
    for radar in radars:
        E.SubElement(root, "link", name=radar)
        j = copy.deepcopy(full_j[radar + "_joint"])
        put_origin(j.find("origin"), shift_z(origin(j.find("origin"))))
        root.append(j)
# Keep radar frames available; the two rigid bodies belong to base_link for
# collision just as the five fixed mast cameras belong to mast_link.
for link in mesh.findall("link"):
    for c in list(link.findall("collision")):
        link.remove(c)


def append_mesh(link, name, transform):
    c = E.SubElement(link, "collision", name=name)
    put_origin(E.SubElement(c, "origin"), transform)
    E.SubElement(
        E.SubElement(c, "geometry"), "mesh", filename="../meshes/" + name + ".STL"
    )


m_links = by_name(mesh, "link")
for name in source_tri:
    target = CAD_LINKS.get(name, name)
    transform = np.eye(4)
    if name.startswith("wheel_"):
        continue
    if name in radars:
        target = "base_link"
        transform = shift_z(origin(raw_j[name].find("origin")))
    if name == "base_link":
        transform = shift_z(transform)
    if name.startswith("cam_mast_") or name == "mast_lidar_link":
        target = "mast_link"
        transform = origin(raw_j[name].find("origin"))
    if name == "cam_suction_top_link":
        transform = halfturn
    bad = mesh_asset(name)
    link = m_links[target]
    append_mesh(link, name, transform)
    for i, facet in enumerate(bad):
        # Keep the hull of each sliver without inflating a long collinear
        # CAD edge into a large sphere. The enclosing cylinder is convex.
        facet = facet.astype(float)
        i, j = np.unravel_index(cdist(facet, facet).argmax(), (3, 3))
        d = facet[j] - facet[i]
        length = np.linalg.norm(d)
        c = E.SubElement(link, "collision", name=f"{name}_sliver_{i}_{j}_{len(link)}")
        o = E.SubElement(c, "origin")
        geom = E.SubElement(c, "geometry")
        local = np.eye(4)
        if length < 2e-5:
            local[:3, 3] = facet[i]
            E.SubElement(geom, "sphere", radius=str(length + 1e-8))
        else:
            z = d / length
            h = (facet - facet[i]) @ z
            radius = np.linalg.norm(facet - facet[i] - h[:, None] * z, axis=1).max()
            local[:3, 3] = facet[i] + 0.5 * (h.min() + h.max()) * z
            x = np.eye(3)[np.abs(z).argmin()]
            y = np.cross(z, x)
            y /= np.linalg.norm(y)
            local[:3, :3] = np.column_stack([np.cross(y, z), y, z])
            E.SubElement(
                geom,
                "cylinder",
                radius=str(max(radius + 1e-8, 1e-6)),
                length=str(h.max() - h.min() + 2e-8),
            )
        put_origin(o, transform @ local)
for corner in ("fl", "bl", "br", "fr"):
    target = m_links["wheel_" + corner + "_y_link"]
    for axis in ("y", "p"):
        name = f"wheel_{corner}_{axis}_Link"
        p = source_tri[name].reshape(-1, 3).astype(float)
        c = E.SubElement(target, "collision", name=name + "_all_angles")
        if axis == "y":
            lo = p[:, 2].min() - 1e-9
            hi = p[:, 2].max() + 1e-9
            E.SubElement(c, "origin", xyz=xyz([0, 0, (lo + hi) / 2]))
            E.SubElement(
                E.SubElement(c, "geometry"),
                "cylinder",
                radius=str(np.linalg.norm(p[:, :2], axis=1).max() + 1e-9),
                length=str(hi - lo),
            )
        else:
            assert np.array_equal(origin(raw_j[name].find("origin")), np.eye(4))
            E.SubElement(c, "origin", xyz="0 0 0")
            E.SubElement(
                E.SubElement(c, "geometry"),
                "sphere",
                radius=str(np.linalg.norm(p, axis=1).max() + 1e-9),
            )
validate_links(mesh)
write_xml(mesh, dst / "urdf/sculptor_collision.urdf")
for file, key in [
    ("collision_model.json", "collision"),
    ("sphere_collision_model.json", "spheres"),
]:
    desc = json.loads((old / file).read_text())
    desc["model_id"] = f"sculptor-dvt-1208-{key}-1"
    desc["urdf_path"] = f"urdf/sculptor_{key}.urdf"
    save(file, desc)
assert sum(v["output_facets"] for v in mesh_info.values()) <= 250000
assert len(mesh.findall(".//collision")) <= 96
save("verification/joint_comparison.json", deltas)
save("verification/mesh_generation.json", mesh_info)
from fit import cover_slack, partition, subdivide, enclosing

# Spatial partitions are fitted to raw CAD in metres. Reused complete-cover
# groups are re-proved against the high-resolution input. Historical sparse
# or reduced groups keep their documented partial-cover status.
fit_report = {}


def set_balls(name, values, policy):
    replace(sph, name, values)
    fit_report[name] = dict(
        count=len(values),
        min_radius_m=float(values[:, 3].min()),
        max_radius_m=float(values[:, 3].max()),
        policy=policy,
    )


for cad in ["shoulder_Link", "wrist_Link", "cam_chest_link"]:
    name = CAD_LINKS.get(cad, cad)
    previous = balls(prior_sph if name == "wrist_link" else old_sph, name)
    out = cover_slack(source_tri[cad].astype(float), previous, True)
    set_balls(name, out, "original ball centers; full CAD surface verified")
    fit_report[name]["largest_radius_increase_m"] = float(
        (out[:, 3] - previous[:, 3]).max()
    )
for corner in ["fl", "bl", "br", "fr"]:
    name = f"wheel_{corner}_y_link"
    previous = balls(old_sph, name)
    assert np.all(previous[:, :2] == 0)
    value = np.vstack(
        [
            cover_slack(
                source_tri[f"wheel_{corner}_y_Link"].astype(float), previous[:3], True
            ),
            cover_slack(
                source_tri[f"wheel_{corner}_p_Link"].astype(float), previous[3:], True
            ),
        ]
    )
    set_balls(name, value, "axis-invariant full CAD surface cover")
radar_balls = []
for radar in radars:
    trans = shift_z(origin(raw_j[radar].find("origin")))
    v = partition(
        subdivide(source_tri[radar].astype(float), 0.012), 4, 16, lambda b: b[3] / 0.033
    )
    v[:, :3] = v[:, :3] @ trans[:3, :3].T + trans[:3, 3]
    radar_balls.extend(v)
base = balls(old_sph, "base_link")
set_balls(
    "base_link",
    np.vstack([base, radar_balls]),
    "original 12 partial chassis balls plus full raw radar covers",
)
frames = fk(sph, [0.0] * 6)
wrist = balls(sph, "wrist_link")
wrist_frame = frames["wrist_link"]
j6 = sph.find("joint[@name='elfin_joint6']")
joint_pose = origin(j6.find("origin"))
axis = joint_pose[:3, :3] @ np.fromstring(j6.find("axis").get("xyz"), sep=" ")
axis /= np.linalg.norm(axis)


def polar(points):
    delta = points - joint_pose[:3, 3]
    z = delta @ axis
    return np.stack([np.linalg.norm(delta - z[..., None] * axis, axis=-1), z], axis=-1)


from scipy.spatial import cKDTree


def sampled_surface(cad, step):
    t = subdivide(source_tri[cad].astype(float), step)
    return t.reshape(-1, 3)[::1]


# Distance to these surface samples minus the longest leaf edge is a
# conservative lower bound. Polar projection is nonexpansive.
wrist_surface = cKDTree(polar(sampled_surface("wrist_Link", 0.004)))
cup_trans = np.linalg.inv(wrist_frame) @ frames["suction_cup_link"]
cup_surface = cKDTree(
    sampled_surface("suction_cup_Link", 0.006) @ cup_trans[:3, :3].T + cup_trans[:3, 3]
)
seeds = json.loads((Path(__file__).with_name("fitting_poses.json")).read_text())
arm_obstacles = []
for q in seeds["valve_to_upper_arm_q"]:
    seed_frames = fk(sph, q)
    # Express upper arm balls in the zero-pose wrist frame used by score().
    t = (
        frames["solenoid_valve_link"]
        @ np.linalg.inv(seed_frames["solenoid_valve_link"])
        @ seed_frames["upper_arm_link"]
    )
    t = np.linalg.inv(wrist_frame) @ t
    v = balls(sph, "upper_arm_link")
    arm_obstacles.extend(np.column_stack([v[:, :3] @ t[:3, :3].T + t[:3, 3], v[:, 3]]))
arm_obstacles = np.array(arm_obstacles)
# Restrict excessive tool overhang at the two folded-arm clearances.
# Only the chassis surface near the tool can constrain this fit.
base_tri = source_tri["base_link"].astype(float) + [0, 0, height]
base_tri = base_tri[
    (base_tri[:, :, 0].max(1) > 0.20) & (base_tri[:, :, 2].max(1) > 0.28)
]
base_tree = cKDTree(subdivide(base_tri, 0.006).reshape(-1, 3))
folded = [fk(sph, q) for q in seeds["base_sweep_q"] + seeds["shoulder_sweep_q"]]
other = {}
for cad, target, maximum, cap in [
    ("cam_suction_bottom_link", 8, 64, 0.022),
    ("cam_suction_top_link", 8, 64, 0.022),
    ("solenoid_valve_Link", 12, 96, 0.031),
    ("suction_cup_Link", 24, 220, 0.047),
    ("flange_Link", 107, 192, 0.046),
]:
    name = CAD_LINKS.get(cad, cad)
    trans = np.linalg.inv(wrist_frame) @ frames[name]
    tri = source_tri[cad].astype(float)
    if cad == "cam_suction_top_link":
        tri = tri @ halfturn[:3, :3].T

    def score(b):
        center = trans[:3, :3] @ b[:3] + trans[:3, 3]
        allowed = cap
        if cad in ("flange_Link", "cam_suction_bottom_link", "suction_cup_Link"):
            for frame in folded:
                x = frame[name][:3, :3] @ b[:3] + frame[name][:3, 3]
                allowed = min(
                    allowed,
                    base_tree.query(x)[0]
                    - (0.002 if cad == "cam_suction_bottom_link" else 0.0015),
                )
        if cad != "flange_Link":
            gap = wrist_surface.query(polar(center))[0] - 0.004
            allowed = min(allowed, gap - 1e-5)
            if cad == "solenoid_valve_Link":
                gap = (
                    np.linalg.norm(arm_obstacles[:, :3] - center, axis=1)
                    - arm_obstacles[:, 3]
                ).min()
                allowed = min(allowed, gap - 1e-5)
            if cad.startswith("cam_suction"):
                allowed = min(allowed, cup_surface.query(center)[0] - 0.006 - 0.003)
            for part, v in other.items():
                if {part, cad} == {"solenoid_valve_Link", "suction_cup_Link"}:
                    continue
                gap = (np.linalg.norm(v[:, :3] - center, axis=1) - v[:, 3]).min()
                allowed = min(allowed, gap - 1e-5)
        return b[3] / max(allowed, 1e-6)

    print("Fitting", cad, flush=True)
    if cad == "flange_Link":
        v = balls(prior_sph, name)
        assert len(v) == target and v[:, 3].max() <= cap
        residual = subdivide(tri, 0.006)
        # Leave already covered areas intact. Subdivide ambiguous faces
        # before fitting the new enclosure and other residual patches.
        for depth in range(4):
            for b in v:
                residual = residual[
                    ~(np.linalg.norm(residual - b[:3], axis=2) < b[3]).all(1)
                ]
            if depth == 3:
                break
            centers = residual.mean(1)
            radius = np.linalg.norm(residual - centers[:, None], axis=2).max(1)
            near = (cdist(centers, v[:, :3]) - v[:, 3]).min(1) < radius
            residual = np.vstack(
                [residual[~near], subdivide(residual[near], 0.003 / 2**depth)]
            )
        if len(residual):
            extra = partition(residual, 1, maximum - len(v), score)
            v = np.vstack([v, extra])
    elif cad == "suction_cup_Link":

        def fit_cup(patch):
            # Shift locally towards the backing plate when a symmetric
            # ball would protrude through the folded cup's contact face.
            b = enclosing(patch)
            if b[3] > cap * 1.2 or score(b) <= 1:
                return b
            candidates = [b]
            for shift in (0.004, 0.008, 0.012, 0.016, 0.020, 0.024):
                center = b[:3] - [0, 0, shift]
                radius = np.linalg.norm(patch - center, axis=2).max() + 1e-8
                candidates.append(np.r_[center, radius])
            return min(candidates, key=score)

        v = partition(subdivide(tri, 0.006), target, maximum, score, fit_cup)
    else:
        v = partition(
            subdivide(
                tri,
                0.0015
                if cad in ("cam_suction_bottom_link", "solenoid_valve_Link")
                else 0.006,
            ),
            target,
            maximum,
            score,
        )
    set_balls(name, v, "bounded spatial partition; complete raw CAD triangle surface")
    fit_report[name].update(target=target, maximum=maximum, radius_cap_m=cap)
    other[cad] = np.column_stack((v[:, :3] @ trans[:3, :3].T + trans[:3, 3], v[:, 3]))
# Tighten the inherited wrist only where it intrudes on the new tool sweep.
moving = np.vstack([v for name, v in other.items() if name != "flange_Link"])
rings = polar(moving[:, :3])


def wrist_cap(center):
    sweep = (np.linalg.norm(rings - polar(center), axis=1) - moving[:, 3]).min() - 1e-6
    # The old cable guide extends beyond the new wrist. Limit overhang
    # on the mast-facing side and re-cover the residual CAD patches.
    return min(sweep, center[1] + 0.148)


v = wrist.copy()
v[:, 3] = np.minimum(v[:, 3], np.array([wrist_cap(b[:3]) for b in v]))
v = v[v[:, 3] > 1e-5]
tri = subdivide(source_tri["wrist_Link"].astype(float), 0.004)
left = []
for start in range(0, len(tri), 800):
    t = tri[start : start + 800]
    covered = np.ones((len(t), len(v)), dtype=bool)
    for i in range(3):
        d = t[:, None, i, :] - v[None, :, :3]
        covered &= np.einsum("ijk,ijk->ij", d, d) <= (v[:, 3] - 1e-9) ** 2
    left.append(t[~covered.any(1)])
left = np.concatenate(left)
if len(left):
    print("Wrist residual patches", len(left), flush=True)
    extra = partition(
        left, 1, 128, lambda b: b[3] / max(1e-7, min(0.030, wrist_cap(b[:3])))
    )
    v = np.vstack([v, extra])
set_balls(
    "wrist_link",
    v,
    "inherited centers constrained by new full J6 sweep; residual raw CAD patches re-covered",
)
# Retain a partial shaft model. Follow the lidar axis
# through its housing, without filling the camera cable volume.
lidar = origin(raw_j["mast_lidar_link"].find("origin"))
centers = np.array([[0, 0, z] for z in [-0.042, -0.012, 0.018]])
centers = centers @ lidar[:3, :3].T + lidar[:3, 3]
# Fit the foot above its mounting plane instead of protruding 41 mm
# into the shoulder. Keep a denser chain towards the camera head.
# The cable slot leaves the mid-shaft asymmetric (X about -45..+22
# mm). Fit along the tube core, away from the open side of the slot.
foot = [
    [0, 0, 0.052, 0.035],
    [0, 0, 0.100, 0.060],
    [0, 0, 0.145, 0.056],
    [0, 0, 0.203, 0.045],
    [-0.005, 0, 0.268, 0.026],
]
shaft = [[-0.015, 0, z, 0.029] for z in np.linspace(0.325, 0.6645, 8)]
shaft.extend(
    [
        [-0.023, 0.004, 0.709, 0.021],
        [-0.019, 0, 0.7615, 0.026],
        [-0.015, 0, 0.814, 0.029],
    ]
)
head = [
    [-0.015, 0, 0.865, 0.028],
    [0, 0, 0.922, 0.032],
    [0, 0, 0.980, 0.029],
    [0, 0, 1.037, 0.023],
]
mast = np.vstack([foot, shaft, head, np.c_[centers, [0.022, 0.030, 0.027]]])
assert len(mast) <= 24
set_balls(
    "mast_link", mast, "partial shaft and camera head; three internal lidar balls"
)
for name in by_name(sph, "link"):
    if name not in fit_report:
        v = balls(sph, name)
        if len(v):
            set_balls(name, v, "inherited partial CAD cover")
        else:
            fit_report[name] = dict(
                count=0, policy="frame only or merged into parent collision group"
            )
# On the widened tool, both old front upper chassis balls include empty volume.
# Re-cover all CAD patches possibly covered by them and not already fully
# covered by another inherited ball. This preserves their CAD surface coverage.
front_mask = (base[:, 0] > 0.3) & (base[:, 2] > 0.4)
assert front_mask.sum() == 2
old_front = base[front_mask]
remaining = base[~front_mask]
t = subdivide(source_tri["base_link"].astype(float), 0.012)
t[:, :, 2] += height
mid = t.mean(1)
bound = np.linalg.norm(t - mid[:, None, :], axis=2).max(1)
select = np.zeros(len(t), bool)
for b in old_front:
    select |= np.linalg.norm(mid - b[:3], axis=1) - bound <= b[3]
t = t[select]
for b in remaining:
    t = t[~(np.linalg.norm(t - b[:3], axis=2) <= b[3]).all(1)]
obstacles = []
for q in seeds["base_refinement_q"] + seeds["base_sweep_q"] + seeds["shoulder_sweep_q"]:
    f = fk(sph, q)
    for n in [
        "flange_link",
        "cam_suction_top_link",
        "cam_suction_bottom_link",
        "suction_cup_link",
        "solenoid_valve_link",
        "wrist_link",
        "lower_arm_link",
    ]:
        v = balls(sph, n)
        v[:, :3] = v[:, :3] @ f[n][:3, :3].T + f[n][:3, 3]
        obstacles.extend(v)
obs = np.array(obstacles)
# Greedily choose large interior balls first. Every candidate is capped
# against the measured fitting poses and its original chassis ball.
grid = (
    np.mgrid[-0.195:0.196:0.018, -0.195:0.196:0.018, -0.195:0.196:0.018]
    .reshape(3, -1)
    .T
)
pool = []
for prior in old_front:
    centers = prior[:3] + grid
    r = prior[3] + 0.065 - np.linalg.norm(grid, axis=1)
    r = np.minimum.reduce(
        [
            r,
            0.587 - centers[:, 0],
            0.433 - np.abs(centers[:, 1]),
            0.641 - centers[:, 2],
            centers[:, 2] - 0.064,
        ]
    )
    keep = r > 0.015
    centers, r = centers[keep], r[keep]
    for start in range(0, len(r), 256):
        c = centers[start : start + 256]
        available = (cdist(c, obs[:, :3]) - obs[:, 3]).min(1) - 1e-5
        r[start : start + 256] = np.minimum(r[start : start + 256], available)
    pool.extend(np.column_stack([centers[r > 0.010], r[r > 0.010]]))
pool = np.array(pool)
patches = t.copy()
front = []
while len(t):
    if len(front) >= 96:
        raise ValueError(
            f"front chassis patch budget exhausted: {len(t)} remaining triangles"
        )
    mid = t.mean(1)
    _, idx = np.unique(np.floor(mid / 0.010).astype(int), axis=0, return_index=True)
    sample = t[idx[:: max(1, len(idx) // 1600)]]
    scores = []
    for start in range(0, len(pool), 200):
        v = pool[start : start + 200]
        hits = np.ones((len(sample), len(v)), bool)
        for point in range(3):
            hits &= cdist(sample[:, point], v[:, :3]) <= v[:, 3] - 1e-9
        scores.extend(hits.sum(0))
    best = pool[np.argmax(scores)]
    if max(scores) == 0:
        b = enclosing(t[0])
        if (np.linalg.norm(obs[:, :3] - b[:3], axis=1) - obs[:, 3]).min() <= b[3]:
            if b[3] < 0.0001:
                raise ValueError(
                    f"tool intersects remaining base patch {b}, {len(t)} left"
                )
            t = np.vstack([t[1:], subdivide(t[:1], b[3] * 0.8)])
            continue
        best = b
    front.append(best)
    t = t[~(np.linalg.norm(t - best[:3], axis=2) <= best[3] - 1e-9).all(1)]
front = np.array(front)
# Remove redundant candidates only if every assigned face still has
# a whole-face witness. Subdivided fallback cells are kept conservatively.
covered = np.ones((len(patches), len(front)), dtype=bool)
for vertex in range(3):
    covered &= cdist(patches[:, vertex], front[:, :3]) <= front[:, 3] - 1e-9
if covered.any(1).all():
    counts = covered.sum(1)
    keep = np.ones(len(front), dtype=bool)
    for i in np.argsort(covered.sum(0)):
        if np.all(counts[covered[:, i]] > 1):
            keep[i] = False
            counts -= covered[:, i]
    front = front[keep]
set_balls(
    "base_link",
    np.vstack([remaining, front, radar_balls]),
    "10 inherited chassis balls; two front upper regions locally re-covered on CAD; both radar housings complete",
)
fit_report["base_link"].update(
    front_replacement_balls=len(front), radar_balls=len(radar_balls)
)
# The last midpoint sweep also exposes excess volume in a shoulder ball.
# Preserve its certified CAD area by re-covering residual surface patches.
sh = balls(sph, "shoulder_link")
obstructions = []
for q in seeds["base_refinement_q"] + seeds["shoulder_sweep_q"]:
    f = fk(sph, q)
    for n in [
        "flange_link",
        "cam_suction_top_link",
        "cam_suction_bottom_link",
        "suction_cup_link",
        "solenoid_valve_link",
    ]:
        v = balls(sph, n)
        t = np.linalg.inv(f["shoulder_link"]) @ f[n]
        v[:, :3] = v[:, :3] @ t[:3, :3].T + t[:3, 3]
        obstructions.extend(v)
obs = np.array(obstructions)


def shoulder_cap(c):
    return (np.linalg.norm(c - obs[:, :3], axis=1) - obs[:, 3]).min() - 1e-5


sh[:, 3] = np.minimum(sh[:, 3], [shoulder_cap(c) for c in sh[:, :3]])
assert (sh[:, 3] > 0).all()
t = subdivide(source_tri["shoulder_Link"].astype(float), 0.010)
for b in sh:
    t = t[~(np.linalg.norm(t - b[:3], axis=2) <= b[3] - 1e-9).all(1)]
if len(t):
    extra = partition(
        t, 1, 24 - len(sh), lambda b: b[3] / max(1e-6, min(0.08, shoulder_cap(b[:3])))
    )
    sh = np.vstack([sh, extra])
set_balls(
    "shoulder_link",
    sh,
    "new camera clearance; retained CAD surface re-proved including residual patches",
)
from prune import prune_groups

for name, values in prune_groups(sph, old, dst / "meshes").items():
    previous = fit_report[name].copy()
    set_balls(name, values, previous["policy"])
    fit_report[name] = {
        **previous,
        **fit_report[name],
        "prior_to_pruning": previous["count"],
    }
v = balls(sph, "base_link")
inside = cdist(v[:, :3], v[:, :3]) + v[:, 3, None] < v[None, :, 3] - 1e-12
removed = inside.any(1)
assert not removed[: len(remaining) + len(front)].any()
previous = fit_report["base_link"].copy()
set_balls("base_link", v[~removed], previous["policy"])
fit_report["base_link"].update(
    front_replacement_balls=len(front),
    radar_balls_before_pruning=len(radar_balls),
    radar_balls=len(radar_balls) - int(removed.sum()),
)
validate_links(sph)
print("total", len(sph.findall(".//collision")))
# Hard group budgets include the fixed bodies merged into each parent.
limits = {
    "base_link": (122, 0.235),
    "shoulder_link": (24, 0.200),
    "upper_arm_link": (6, 0.100),
    "elbow_link": (3, 0.090),
    "lower_arm_link": (104, 0.060),
    "wrist_link": (160, 0.055),
    "mast_link": (24, 0.060),
    "cam_chest_link": (1, 0.025),
    **{f"wheel_{corner}_y_link": (4, 0.095) for corner in ("fl", "fr", "bl", "br")},
}
for name, row in fit_report.items():
    if not row["count"]:
        continue
    if name in limits:
        row["maximum"], row["radius_cap_m"] = limits[name]
    if (
        row["count"] > row["maximum"]
        or not 0.001
        <= row["min_radius_m"]
        <= row["max_radius_m"]
        <= row["radius_cap_m"]
    ):
        raise ValueError(f"outside sphere budget: {name}")
if len(sph.findall(".//collision")) > 864:
    raise ValueError("release sphere budget exceeded")
write_xml(sph, dst / "urdf/sculptor_spheres.urdf")
save("verification/sphere_generation.json", fit_report)
print({k: v["count"] for k, v in fit_report.items()}, flush=True)

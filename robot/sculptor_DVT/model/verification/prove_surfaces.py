"""Prove each complete surface cover against the raw CAD in its own frame."""

import argparse, json, struct, subprocess, sys, tempfile
from pathlib import Path
import xml.etree.ElementTree as E

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
a = p.parse_args()
model = Path(__file__).resolve().parents[1]
old = a.repo / "DVT_model_1110/verification"
sys.path.insert(0, str(old))
from generate_spheres import balls, pose, sha
from generate_collision import records
from link_names import CAD_LINKS

s = E.parse(model / "urdf/sculptor_spheres.urdf").getroot()
tool = old / "sphere_tools"
proof = {}
with tempfile.TemporaryDirectory() as folder:
    temp = Path(folder)
    binary = temp / "prove"
    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-I/usr/include/eigen3",
            "-I" + str(tool / "include"),
            str(tool / "prove_cover.cc"),
            str(tool / "sphere_cover.cc"),
            "-lcrypto",
            "-ltinyxml2",
            "-o",
            str(binary),
        ],
        check=True,
    )
    for file in sorted((model / "source_meshes").glob("*.STL")):
        source = file.stem
        if source in [
            "base_link",
            "upper_arm_Link",
            "elbow_Link",
            "lower_arm_Link",
        ] or source.startswith(("mast_", "cam_mast_")):
            continue
        name = CAD_LINKS.get(source, source)
        if source.startswith("wheel_"):
            name = CAD_LINKS[source.replace("_p_", "_y_")]
            v = balls(s, name)[3:] if "_p_" in source else balls(s, name)[:3]
        elif source == "flange_Link":
            t = pose(s.find("joint[@name='solenoid_valve_joint']/origin"))
            valve = balls(s, "solenoid_valve_link")
            valve[:, :3] = valve[:, :3] @ t[:3, :3].T + t[:3, 3]
            v = np.vstack([balls(s, name), valve])
        elif source.endswith("_radar"):
            t = pose(s.find(f"joint[@name='{source}_joint']/origin"))
            v = balls(s, "base_link")
            v[:, :3] = (v[:, :3] - t[:3, 3]) @ t[:3, :3]
        else:
            v = balls(s, name)
            if name == "cam_suction_top_link":
                v[:, :2] *= -1
        _, rec = records(file)
        np.savetxt(temp / "balls", v, fmt="%.17g")
        cells = 0
        for i in range(0, len(rec), 50000):
            part = rec[i : i + 50000]
            patch = temp / "part.STL"
            patch.write_bytes(bytes(80) + struct.pack("<I", len(part)) + part.tobytes())
            cells += int(
                subprocess.check_output(
                    [str(binary), str(patch), str(temp / "balls")], text=True
                )
            )
        proof[source] = dict(triangles=len(rec), proof_cells=cells, sha256=sha(file))
report = dict(
    sphere_sha256=sha(model / "urdf/sculptor_spheres.urdf"),
    proof_sources={
        f.name: sha(f)
        for f in [
            tool / "prove_cover.cc",
            tool / "sphere_cover.cc",
            tool / "cover_io.h",
            tool / "include/safety/sphere_cover.h",
        ]
    },
    complete_cad_surfaces=proof,
)
(model / "verification/surface_proof.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(len(proof), "CAD surfaces proved")

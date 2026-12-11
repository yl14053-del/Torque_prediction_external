"""Bind audit inputs, both compiled probes and consumer configuration to this delivery."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy
import scipy
import vtk
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--audit", type=Path, required=True)
parser.add_argument("--core", type=Path, required=True)
args = parser.parse_args()
folder = Path(__file__).resolve().parent
model = folder.parent
control = args.core / "config/control/arm_command_bridge.yaml"
config = yaml.safe_load(control.read_text())
bridge = next(iter(config.values()))["ros__parameters"]
data = {
    name: json.loads((args.audit / name / "consumer.json").read_text())
    for name in ("runtime", "raw")
}
assert (
    data["runtime"]["consumer_body_capacity"] == data["runtime"]["test_body_capacity"]
)
assert (
    data["runtime"]["source_hashes"]["include/safety/fcl_geometry.h"]
    == data["runtime"]["test_header_sha256"]
)
data["versions"] = dict(
    python=sys.version,
    numpy=numpy.__version__,
    scipy=scipy.__version__,
    vtk=vtk.vtkVersion.GetVTKVersion(),
)
data["control"] = {
    k: v for k, v in bridge.items() if k.startswith("joint_") or k.endswith("_by_joint")
}
data["control_sha256"] = hashlib.sha256(control.read_bytes()).hexdigest()
data["consumer_urdf_references"] = {}
for name in (
    "sculptor_inference_runtime/config/models/camera_projection_v19.json",
    "sculptor_quest_link/config/calib/SE-DVT-02.json",
):
    source = json.loads((args.core.parent / name).read_text())
    data["consumer_urdf_references"][name] = source.get("provenance", source)[
        "urdf_sha256"
    ]
inputs = [
    *folder.glob("*.py"),
    folder / "fitting_poses.json",
    folder / "input_hashes.json",
    *model.glob("*collision_model.json"),
    *model.glob("urdf/*.urdf"),
    *model.glob("meshes/*.STL"),
    model.parent / "tools/derive_dvt_1208.py",
]
data["verified_inputs_sha256"] = {
    str(p.relative_to(model.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(inputs)
}
(folder / "consumer_provenance.json").write_text(json.dumps(data, indent=2) + "\n")

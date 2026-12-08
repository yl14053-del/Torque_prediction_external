"""Extract one unchanged native cup from the existing multi-cup binary STL.

Regenerate the reusable visual asset with: python -m suction_collection.cup_mesh
Only XY translation is applied; shape, dimensions, normals and Z are preserved.
"""
import hashlib
from pathlib import Path
import numpy as np
from . import config as C
from .storage import write_json

STL_DTYPE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def extract_native_cup():
    source = C.ROOT/"robot/sculptor_EVT/meshes/suction_cup_Link.STL"
    raw = source.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84+50*count:
        raise ValueError("expected the original binary STL")
    triangles = np.frombuffer(raw, dtype=STL_DTYPE, offset=84, count=count)
    # Weld vertices within 1um to identify disconnected cups without remeshing.
    points, inverse = np.unique(np.round(triangles["vertices"].reshape(-1, 3), 6), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    parent = np.arange(len(points))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in faces:
        root = find(a)
        parent[find(b)], parent[find(c)] = root, root
    labels = np.array([find(int(x)) for x in faces[:, 0]])
    candidates = []
    for label in np.unique(labels):
        mask = labels == label
        vertices = triangles["vertices"][mask].reshape(-1, 3)
        if mask.sum() >= 1000 and np.all(np.ptp(vertices, axis=0) > .03):
            candidates.append((float(vertices[:, 2].max()), int(label), mask))
    if not candidates:
        raise ValueError("no native cup component found")
    _, _, mask = max(candidates, key=lambda item: (item[0], -item[1]))
    cup = triangles[mask].copy()
    vertices = cup["vertices"].reshape(-1, 3)
    lo, hi = vertices.min(0).copy(), vertices.max(0).copy()
    offset = (lo+hi)/2
    offset[2] = 0
    cup["vertices"] -= offset
    folder = Path(__file__).with_name("assets")
    folder.mkdir(exist_ok=True)
    asset = folder/"suction_cup_single.STL"
    header = b"Native Sculptor EVT cup; original triangles, XY centred".ljust(80, b" ")
    asset.write_bytes(header+len(cup).to_bytes(4, "little")+cup.tobytes())
    write_json(asset.with_suffix(".json"), {
        "source": str(source.relative_to(C.ROOT)),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_cup_count": len(candidates), "source_triangles": count,
        "extracted_triangles": len(cup), "xy_translation_m": (-offset).tolist(),
        "source_component_bounds_m": [lo.tolist(), hi.tolist()],
        "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "operation": "one connected native cup; XY translation only; no scaling or remeshing",
    })
    print(f"Extracted native cup: {len(cup)} triangles from {len(candidates)} cups -> {asset}")


if __name__ == "__main__":
    extract_native_cup()

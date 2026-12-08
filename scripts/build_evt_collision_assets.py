#!/usr/bin/env python3
"""Generate EVT convex collision parts offline from collision_meshes/*.STL.

Optional build dependencies: numpy, scipy, trimesh, vhacdx==0.1.1.
The collector itself loads only the generated NPZ and JSON (NumPy + MuJoCo).
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import vhacdx
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'robot/sculptor_EVT/collision_meshes'
OUTPUT = ROOT/'suction_collection/assets/collision'
SETTINGS = dict(maxConvexHulls=32, resolution=1000000, minimumVolumePercentErrorAllowed=1.,
                maxRecursionDepth=10, shrinkWrap=True, maxNumVerticesPerCH=64, asyncACD=False)


def cover_source_triangles(mesh, parts):
    """Keep every source triangle inside at least one generated convex part.

    Shrink-wrapped voxel decompositions can omit narrow protrusions. Expand
    the nearest part by all three vertices of each uncovered source triangle;
    keep the old vertices, so already covered surfaces cannot be lost.
    """
    vertices = np.asarray(mesh.vertices)
    scores = []
    for part in parts:
        eq = ConvexHull(part).equations
        violation = np.maximum(np.max(vertices@eq[:, :3].T+eq[:, 3], axis=1), 0.)
        scores.append(np.max(violation[mesh.faces], axis=1))
    scores = np.asarray(scores)
    owner = np.argmin(scores, axis=0)
    missing = np.min(scores, axis=0) > 1e-8
    covered = []
    for i, part in enumerate(parts):
        faces = mesh.faces[missing & (owner == i)]
        points = np.unique(np.r_[part, vertices[faces.ravel()]], axis=0)
        covered.append(points[ConvexHull(points).vertices])
    return covered, int(np.sum(missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--links', nargs='*', help='optional subset; other generated assets are retained')
    args = ap.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    urdf = ROOT/'robot/sculptor_EVT/urdf/SE01-A0-000 Sculptor EVT_URDF_1010(simplified).SLDASM.urdf'
    root = ET.parse(urdf).getroot()
    for link in root.findall('link'):
        name = link.get('name')
        element = link.find('collision/geometry/mesh')
        if element is None or name == 'suction_cup_Link' or (args.links and name not in args.links):
            continue
        source = SOURCE/Path(element.get('filename')).name
        manifest_path = OUTPUT/(name+'.json')
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        cached = None
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if (old['source_sha256'] == source_hash and old['settings'] == SETTINGS and
                    old.get('faces_encoding') == 'vtk_triangles'):
                if old.get('coverage') == 'all_source_triangles':
                    print(name, 'already generated', flush=True)
                    continue
                with np.load(OUTPUT/(name+'.npz')) as data:
                    cached = [data[k].copy() for k in sorted(data.files)]
        started = time.monotonic()
        mesh = trimesh.load(source, force='mesh', process=True)
        print(name, 'decomposing', len(mesh.faces), 'triangles', flush=True)
        # The binding expects VTK cells: [3,a,b,c, 3,d,e,f, ...], not Nx3 indices.
        faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel().astype(np.uint32)
        raw = (vhacdx.compute_vhacd(np.asarray(mesh.vertices, np.float64), faces, **SETTINGS)
               if cached is None else [(p, None) for p in cached])
        if not raw:
            raise RuntimeError(f'{name}: convex decomposition returned no parts')
        parts, added = cover_source_triangles(mesh, [np.asarray(v, np.float64) for v, _ in raw])
        arrays = {f'part_{i:03d}': vertices for i, vertices in enumerate(parts)}
        asset = OUTPUT/(name+'.npz')
        np.savez_compressed(asset, **arrays)
        entry = {'source': str(source.relative_to(ROOT)), 'source_sha256': source_hash,
                 'settings': SETTINGS, 'generator': 'V-HACD via vhacdx 0.1.1; SI metres; link-local coordinates',
                 'faces_encoding': 'vtk_triangles',
                 'coverage': 'all_source_triangles', 'recovered_source_triangles': added,
                 'parts': len(parts), 'vertices_per_part': [len(v) for v in arrays.values()],
                 'asset_sha256': hashlib.sha256(asset.read_bytes()).hexdigest(),
                 'build_seconds': round(time.monotonic()-started, 3)}
        manifest_path.write_text(json.dumps(entry, indent=2)+'\n')
        print(name, len(parts), 'convex parts', entry['build_seconds'], 's', flush=True)


if __name__ == '__main__':
    main()

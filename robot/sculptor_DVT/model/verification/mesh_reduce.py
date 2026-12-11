"""Simplify independent CAD components, retaining small detail when error is high."""

import ctypes as C
import ctypes.util
import os

import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray


def surface(points, faces):
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(points, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(faces.ravel().astype(np.int64), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    return pd


def maximum_deviation(points, faces, queries):
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(surface(points, faces))
    loc.BuildLocator()
    closest = [0.0, 0.0, 0.0]
    i, j, d = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    worst = 0.0
    for x in queries:
        loc.FindClosestPoint(x, closest, i, j, d)
        worst = max(worst, float(d))
    return worst**0.5


def parts(pd):
    lib = C.CDLL(
        os.getenv("DVT_MESHOPT_LIBRARY")
        or ctypes.util.find_library("meshoptimizer")
        or "libmeshoptimizer.so.2d"
    )
    simplify = lib.meshopt_simplify
    simplify.restype = C.c_size_t
    simplify.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_size_t,
        C.c_size_t,
        C.c_float,
        C.c_uint,
        C.POINTER(C.c_float),
    ]
    points = vtk_to_numpy(pd.GetPoints().GetData())
    faces = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    graph = coo_matrix(
        (np.ones(faces.size, np.uint8), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
        (len(points), len(points)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    ids = labels[faces[:, 0]]
    out = []
    for index in np.unique(ids):
        original = faces[ids == index]
        vertices, idx = np.unique(original, return_inverse=True)
        pos = np.ascontiguousarray(points[vertices], dtype=np.float32)
        src = idx.astype(np.uint32).ravel()
        dest = np.empty_like(src)
        scale = float(np.ptp(pos, axis=0).max())
        if len(original) <= 100 or not scale:
            out.append(pos[src].reshape(-1, 3, 3))
            continue
        error = 0.00065
        val = C.c_float()
        count = simplify(
            dest.ctypes.data,
            src.ctypes.data,
            len(src),
            pos.ctypes.data,
            len(pos),
            12,
            min(216, len(src)),
            error / scale,
            0,
            C.byref(val),
        )
        chosen = dest[:count].reshape(-1, 3)
        # Small fittings may have long, thin rods. Keep original faces if
        # simplification drops a tip even though its averaged quadric error is low.
        if len(original) < 3000 and (
            not count or maximum_deviation(pos, chosen, pos) > 0.0014
        ):
            chosen = src.reshape(-1, 3)
        out.append(pos[chosen].reshape(-1, 3, 3))
    return np.concatenate(out)

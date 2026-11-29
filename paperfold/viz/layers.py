"""Paper layers of a folded airplane and their effect on the centre of mass.

Every facet of the fold engine is one layer of the sheet in its folded 3D position; the mass model weighs each by
area x grammage, so a spot where folds stack n layers weighs n times a single layer. ``layer_data`` returns a
top-view layer-count map of the near-horizontal parts and the centre of mass a single-thickness airplane of the same
outline would have (for comparison: folding the nose moves the CoM forward by 15-40 mm on typical designs).
"""
from __future__ import annotations

import numpy as np


def layer_data(plane, nx: int = 360, ny: int = 300) -> dict:
    from matplotlib.path import Path as MPath
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    eng = plane.engine
    V3 = plane.mesh.V3
    hor, ver, area = [], [], 0.0
    for i, f in enumerate(eng.facets):
        if i not in plane.pose.T:
            continue
        M = plane.align @ plane.pose.T[i]
        xy = np.asarray(f.poly.exterior.coords)[:-1]
        P = (np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ M.T)[:, :3]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        (hor if abs(n[2]) > 0.7 * np.linalg.norm(n) else ver).append(P)
        area += f.poly.area
    gx = np.linspace(V3[:, 0].min(), V3[:, 0].max(), nx)
    gy = np.linspace(V3[:, 1].min(), V3[:, 1].max(), ny)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.c_[GX.ravel(), GY.ravel()]
    count = np.zeros(len(pts))
    for P in hor:
        count += MPath(P[:, :2]).contains_points(pts)
    count = count.reshape(GX.shape)
    uh = unary_union([Polygon(P[:, :2]).buffer(0) for P in hor])
    uv = unary_union([Polygon(P[:, [0, 2]]).buffer(0) for P in ver]) if ver else None
    a_u = uh.area + (uv.area if uv is not None else 0.0)
    x_single = (uh.centroid.x * uh.area + (uv.centroid.x * uv.area if uv is not None else 0.0)) / a_u
    return {"gx": gx, "gy": gy, "count": count, "max_layers": int(count.max()), "x_single": float(x_single),
            "cg": np.asarray(plane.cg, float), "paper_area": area, "outline_area": a_u, "x_nose": float(V3[:, 0].min()),
            "x_tail": float(V3[:, 0].max())}

"""Stacked paper layers for the structural model: physical offsets and frictionless contact coupling.

Review (2026-11-30): the first structural model placed stacked layers at the same position and tied every vertex
to the nearest *flat* triangle of the other layer in all three directions. On non-matching meshes that locks
(the vertex is pinned to the chord plane of a curved neighbour): the bending stiffness of a two-layer stack came out
mesh dependent between 2.6 D and 5.9 D (benchmark B2, scripts/struct_bench.py), and layers could neither slip nor
separate. Here instead

* every layer sits at its physical height in the stack (stacking height x paper thickness along the layer normal,
  heights from the fold engine's layer order per coplanar group, as in the fold renderer);
* a vertex is coupled to the facing layer **only in the normal direction** (closed, frictionless contact): layers
  carry each other's transverse loads but slide freely. The facing surface is evaluated with a local quadratic
  least-squares fit through that layer's nearby vertices, so constant-curvature bending of a stack produces no
  spurious gap (no locking);
* ``bonded`` adds the tangential components (no slip at the mid-surfaces) - with the physical offsets that is the
  laminate (upper bound).
Composite action that comes from the geometry - creases joining layers, clamped roots - is captured by the mesh
itself, without a calibration factor.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def stack_info(plane, ang_tol: float = 0.9995, dist_tol: float = 1e-3) -> dict:
    """Per-triangle layer key (coplanar group, stacking height) and per-vertex unit offset (height x normal).

    Stub planes (benchmarks) may carry ``plane.stack`` = {"tri_key": (m,), "vert_offset": (n,3)} directly."""
    if getattr(plane, "stack", None) is not None:
        return plane.stack
    from shapely.geometry import Polygon

    from ..viz.foldrender import _heights
    eng = plane.engine
    mesh = plane.mesh
    n_fac = len(eng.facets)
    info = []
    for fi, f in enumerate(eng.facets):
        if fi not in plane.pose.T:
            info.append(None)
            continue
        M = plane.facet_T(fi)
        sgn = -1.0 if f.flipped else 1.0
        nrm = sgn * M[:3, 2] / np.linalg.norm(M[:3, 2])
        xy = np.asarray(f.poly.exterior.coords)[:-1]
        P = (np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ M.T)[:, :3]
        info.append((nrm, float(nrm @ P.mean(0)), P))
    parent = list(range(n_fac))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n_fac):
        for j in range(i + 1, n_fac):
            if info[i] is None or info[j] is None:
                continue
            if info[i][0] @ info[j][0] > ang_tol and abs(info[i][1] - info[j][1]) < dist_tol:
                parent[find(i)] = find(j)
    height = np.zeros(n_fac, int)
    groups: dict[int, list[int]] = {}
    for i in range(n_fac):
        if info[i] is not None:
            groups.setdefault(find(i), []).append(i)
    for members in groups.values():
        if len(members) < 2:
            continue
        n = info[members[0]][0]
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        polys = [Polygon(np.c_[info[m][2] @ u, info[m][2] @ v]).buffer(0) for m in members]
        for m, x in zip(members, _heights(polys, np.array([eng.facets[m].layer for m in members]))):
            height[m] = x
    group = np.array([find(i) for i in range(n_fac)])
    tf = mesh.tri_facet
    tri_key = group[tf] * 1000 + height[tf]
    # vertex offsets: mean over the incident triangles' facets (crease vertices sit between their layers)
    nf = np.array([info[i][0] if info[i] is not None else np.zeros(3) for i in range(n_fac)])
    off_t = height[tf][:, None] * nf[tf]                  # (m,3) per triangle, in units of the paper thickness
    n_v = len(mesh.V3)
    acc = np.zeros((n_v, 3))
    cnt = np.zeros(n_v)
    for k in range(3):
        np.add.at(acc, mesh.F[:, k], off_t)
        np.add.at(cnt, mesh.F[:, k], 1.0)
    return {"tri_key": tri_key, "vert_offset": acc / np.maximum(cnt, 1)[:, None], "height": height}


def _quad_weights(P, p0, n, rho):
    """Weights w (k,) with sum w_i z_i = value at p0 of the weighted least-squares quadratic z(xi, eta) through
    points P (k,3) (z along n). Falls back to a plane fit when the quadratic is ill-conditioned."""
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    d = P - p0
    xi, eta = d @ u / rho, d @ v / rho              # dimensionless: keeps the normal matrix well conditioned
    W = np.exp(-(xi ** 2 + eta ** 2))
    for B in (np.c_[np.ones_like(xi), xi, eta, xi * xi, xi * eta, eta * eta], np.c_[np.ones_like(xi), xi, eta]):
        if len(xi) < B.shape[1] + 1:
            continue
        A = B.T @ (W[:, None] * B)
        if np.linalg.cond(A) > 1e10:
            continue
        return np.linalg.solve(A, B.T * W)[0]               # first row of (B^T W B)^-1 B^T W
    return None


def build_contacts(X, F, tri_key, tol: float, h: float, max_nb: int = 16):
    """Vertex -> facing-layer couplings. Returns (v (m,), nb (m,K) vertex ids padded with -1, w (m,K), n (m,3),
    d0 (m,3) rest offset vector)."""
    n_v = len(X)
    cent = X[F].mean(1)
    e1 = X[F[:, 1]] - X[F[:, 0]]
    e2 = X[F[:, 2]] - X[F[:, 0]]
    tn = np.cross(e1, e2)
    tn /= np.maximum(np.linalg.norm(tn, axis=1), 1e-30)[:, None]
    vert_tris = [[] for _ in range(n_v)]
    for t, tri in enumerate(F):
        for v in tri:
            vert_tris[v].append(t)
    vkeys = [set(tri_key[ts]) for ts in vert_tris]
    # vertices of each layer key (for the quadratic fits)
    key_verts: dict[int, np.ndarray] = {}
    for k in np.unique(tri_key):
        key_verts[k] = np.unique(F[tri_key == k])
    key_tree = {k: cKDTree(X[vs]) for k, vs in key_verts.items()}
    tree = cKDTree(cent)
    rho = 1.6 * h
    out_v, out_nb, out_w, out_n, out_d0 = [], [], [], [], []
    from .shell import _closest_bary
    for v in range(n_v):
        if not vert_tris[v]:
            continue
        best = None
        for t in tree.query_ball_point(X[v], tol + 1.5 * h):
            if tri_key[t] in vkeys[v] or v in F[t]:
                continue
            w, dist = _closest_bary(X[v], X[F[t]])
            if dist < tol and (best is None or dist < best[0]):
                best = (dist, t, w)
        if best is None:
            continue
        _, t, wb = best
        k = tri_key[t]
        p0 = (wb[:, None] * X[F[t]]).sum(0)
        nrm = tn[t]
        vs = key_verts[k]
        idx = key_tree[k].query_ball_point(p0, 2.2 * h)
        cand = vs[idx]
        if len(cand) > max_nb:
            dd = np.linalg.norm(X[cand] - p0, axis=1)
            cand = cand[np.argsort(dd)[:max_nb]]
        ww = _quad_weights(X[cand], p0, nrm, rho) if len(cand) >= 4 else None
        if ww is None:                         # tiny layer piece: the flat triangle (old behaviour, normal only)
            cand, ww = F[t], wb
        nb = np.full(max_nb, -1, int)
        wpad = np.zeros(max_nb)
        nb[:len(cand)] = cand
        wpad[:len(cand)] = ww
        out_v.append(v)
        out_nb.append(nb)
        out_w.append(wpad)
        out_n.append(nrm)
        out_d0.append(X[v] - (ww[:, None] * X[cand]).sum(0))
    if not out_v:
        z = np.zeros((0, max_nb))
        return np.zeros(0, int), z.astype(int), z, np.zeros((0, 3)), np.zeros((0, 3))
    return (np.array(out_v), np.array(out_nb), np.array(out_w), np.array(out_n), np.array(out_d0))


def contact_matrix(v, nb, w, nrm, n_dof_nodes: int, bonded: bool):
    """Sparse constraint operator G (rows = gap components, cols = 3 n dofs): gap = G u (linear, rest frame).

    Normal contact: one row per coupling, n . (u_v - sum w_i u_i). Bonded: three rows (full relative displacement)."""
    import scipy.sparse as sp
    rows, cols, vals = [], [], []
    r = 0
    for c in range(len(v)):
        dirs = np.eye(3) if bonded else nrm[c][None, :]
        for d in dirs:
            for k in range(3):
                rows.append(r); cols.append(3 * v[c] + k); vals.append(d[k])
                for j in range(nb.shape[1]):
                    if nb[c, j] < 0:
                        break
                    rows.append(r); cols.append(3 * nb[c, j] + k); vals.append(-w[c, j] * d[k])
            r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, 3 * n_dof_nodes))

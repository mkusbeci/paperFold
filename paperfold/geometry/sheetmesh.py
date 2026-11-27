"""Conforming triangle mesh of the (unfolded) sheet, mapped to 3D.

The sheet is meshed facet by facet in sheet coordinates with constrained
Delaunay triangulation (``triangle``).  Facet boundaries are pre-subdivided at
a uniform spacing (after inserting every global vertex that lies on them) so
that neighbouring facets share identical boundary nodes.  Nodes are merged
only across *creases* (paper is continuous there); along cuts/slits they stay
duplicated, so slits are real boundaries.

The resulting mesh represents every physical layer of paper, which makes it
the right model for mass properties and for the structural (aeroelastic)
solver.  Coincident layers are handled by the structural model with tie
constraints; the aerodynamic model uses a separate *envelope* mesh (see
``paperfold.aero.panels``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import triangle as tr
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from .fold import FoldEngine
from .kinematics import Link, Pose


@dataclass
class SheetMesh:
    V2: np.ndarray            # (n,2) sheet coords
    F: np.ndarray             # (m,3) triangles
    tri_facet: np.ndarray     # (m,) facet index of each triangle
    vert_facet: np.ndarray    # (n,) one facet owning each vertex
    crease_edges: np.ndarray  # (k,2) vertex pairs lying on creases
    crease_step: np.ndarray   # (k,) fold step of each crease edge
    boundary_edges: np.ndarray
    V3: np.ndarray = field(default=None)   # (n,3) world coordinates (set by place())

    @property
    def tri_area_sheet(self) -> np.ndarray:
        a = self.V2[self.F[:, 1]] - self.V2[self.F[:, 0]]
        b = self.V2[self.F[:, 2]] - self.V2[self.F[:, 0]]
        return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])

    def place(self, pose: Pose, align: np.ndarray | None = None) -> np.ndarray:
        V3 = np.zeros((len(self.V2), 3))
        for fi in np.unique(self.vert_facet):
            idx = np.where(self.vert_facet == fi)[0]
            if fi not in pose.T:
                V3[idx] = np.nan
                continue
            T = pose.T[fi] if align is None else align @ pose.T[fi]
            h = np.c_[self.V2[idx], np.zeros(len(idx)), np.ones(len(idx))]
            V3[idx] = (h @ T.T)[:, :3]
        self.V3 = V3
        return V3


def _ring_with_inserts(coords, all_pts_tree, all_pts, h):
    """Subdivide a closed ring: insert global vertices on edges, then uniform spacing."""
    pts = np.asarray(coords)[:-1]
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        L = np.linalg.norm(b - a)
        if L < 1e-12:
            continue
        d = (b - a) / L
        cand = all_pts_tree.query_ball_point(0.5 * (a + b), 0.5 * L + 1e-7)
        ts = [0.0]
        for c in cand:
            p = all_pts[c]
            t = (p - a) @ d
            if 1e-7 < t < L - 1e-7 and abs((p - a) @ np.array([-d[1], d[0]])) < 1e-7:
                ts.append(t)
        ts.append(L)
        ts = np.unique(np.round(np.array(ts), 10))
        for k in range(len(ts) - 1):
            t0, t1 = ts[k], ts[k + 1]
            seg = t1 - t0
            m = max(1, int(np.ceil(seg / h - 1e-9)))
            for j in range(m):
                out.append(a + d * (t0 + seg * j / m))
    return np.array(out)


class _Snapper:
    """Cluster nearly coincident points (fold-engine round-off) to one representative."""

    def __init__(self, pts, tol):
        pts = np.asarray(pts)
        tree = cKDTree(pts)
        parent = np.arange(len(pts))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, j in tree.query_pairs(tol):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
        roots = np.array([find(i) for i in range(len(pts))])
        self.rep = pts[roots]
        self.tree = tree
        self.tol = tol

    def __call__(self, p):
        d, i = self.tree.query(p)
        return self.rep[i] if d <= self.tol else np.asarray(p, float)

    def ring(self, coords):
        out = []
        for c in np.asarray(coords)[:-1]:
            q = self(c)
            if not out or np.linalg.norm(q - out[-1]) > 1e-12:
                out.append(q)
        while len(out) > 1 and np.linalg.norm(out[0] - out[-1]) < 1e-12:
            out.pop()
        return out

    def polygon(self, poly: Polygon) -> Polygon:
        ext = self.ring(poly.exterior.coords)
        if len(ext) < 3:
            return Polygon()
        holes = [self.ring(r.coords) for r in poly.interiors]
        return Polygon(ext, [h for h in holes if len(h) >= 3])


def build_sheet_mesh(eng: FoldEngine, links: list[Link], h: float = 0.006, snap_tol: float = 2e-4) -> SheetMesh:
    facets = eng.facets
    raw = []
    for f in facets:
        raw.extend(np.asarray(f.poly.exterior.coords)[:-1])
        for r in f.poly.interiors:
            raw.extend(np.asarray(r.coords)[:-1])
    for c in list(eng.creases) + list(eng.cuts):
        raw.extend([c.a, c.b])
    snap = _Snapper(np.array(raw), snap_tol)
    polys = [snap.polygon(f.poly) for f in facets]
    # global key points (snapped)
    key = []
    for pg in polys:
        key.extend(np.asarray(pg.exterior.coords)[:-1])
        for r in pg.interiors:
            key.extend(np.asarray(r.coords)[:-1])
    for c in list(eng.creases) + list(eng.cuts):
        key.extend([snap(c.a), snap(c.b)])
    key = np.unique(np.round(np.array(key), 12), axis=0)
    tree = cKDTree(key)

    Vs, Fs, tf, vf = [], [], [], []
    offset = 0
    max_area = 0.5 * h * h * 0.9
    for fi, f in enumerate(facets):
        fpoly = polys[fi]
        if fpoly.is_empty or not fpoly.is_valid or fpoly.area < 1e-10:
            continue
        rings = [fpoly.exterior] + list(fpoly.interiors)
        verts, segs, holes = [], [], []
        for ri, ring in enumerate(rings):
            pts = _ring_with_inserts(ring.coords, tree, key, h)
            base = len(verts)
            verts.extend(pts)
            n = len(pts)
            segs.extend([[base + k, base + (k + 1) % n] for k in range(n)])
            if ri > 0:
                holes.append(Polygon(ring.coords).representative_point().coords[0])
        data = {"vertices": np.array(verts), "segments": np.array(segs)}
        if holes:
            data["holes"] = np.array(holes)
        try:
            t = tr.triangulate(data, f"pYq28a{max_area:.10f}")
        except Exception:
            t = tr.triangulate(data, "pY")
        V = t["vertices"]
        F = t["triangles"]
        # drop triangles outside the polygon (safety)
        cent = V[F].mean(axis=1)
        keep = np.array([fpoly.buffer(1e-9).contains(Point(c)) for c in cent])
        F = F[keep]
        Vs.append(V)
        Fs.append(F + offset)
        tf.append(np.full(len(F), fi))
        vf.append(np.full(len(V), fi))
        offset += len(V)
    V2 = np.vstack(Vs)
    F = np.vstack(Fs)
    tri_facet = np.concatenate(tf)
    vert_facet = np.concatenate(vf)

    # merge vertices across creases
    parent = np.arange(len(V2))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    vtree = cKDTree(V2)
    crease_pts_step = {}
    for L in links:
        seg = L.shared
        if seg.length < 1e-9:
            continue
        a = snap(np.array(seg.coords[0]))
        b = snap(np.array(seg.coords[-1]))
        if np.linalg.norm(b - a) < 1e-9:
            continue
        cand = vtree.query_ball_point(0.5 * (a + b), 0.5 * np.linalg.norm(b - a) + 1e-6)
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        on = [c for c in cand if abs((V2[c] - a) @ nrm) < 1e-5
              and -1e-5 <= (V2[c] - a) @ d <= np.linalg.norm(b - a) + 1e-5
              and vert_facet[c] in (L.left, L.right)]
        on_l = [c for c in on if vert_facet[c] == L.left]
        on_r = [c for c in on if vert_facet[c] == L.right]
        if not on_l or not on_r:
            continue
        rt = cKDTree(V2[on_r])
        for c in on_l:
            dd, k = rt.query(V2[c])
            if dd < 1e-6:
                ra, rb = find(c), find(on_r[k])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                crease_pts_step[min(ra, rb)] = L.step
    roots = np.array([find(i) for i in range(len(V2))])
    uniq, inv = np.unique(roots, return_inverse=True)
    V2m = V2[uniq]
    Fm = inv[F]
    vfm = vert_facet[uniq]
    # drop degenerate triangles (collapsed by merging or slivers)
    a = V2m[Fm[:, 1]] - V2m[Fm[:, 0]]
    b = V2m[Fm[:, 2]] - V2m[Fm[:, 0]]
    ar = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    ok = (ar > 1e-11) & (Fm[:, 0] != Fm[:, 1]) & (Fm[:, 1] != Fm[:, 2]) & (Fm[:, 0] != Fm[:, 2])
    Fm = Fm[ok]
    tri_facet = tri_facet[ok]

    # edges
    E = np.sort(np.vstack([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]]), axis=1)
    Eu, counts = np.unique(E, axis=0, return_counts=True)
    boundary = Eu[counts == 1]
    # crease edges: interior edges whose triangles belong to different facets
    tri_of_edge = {}
    for t_i, tri_ in enumerate(Fm):
        for a_, b_ in ((tri_[0], tri_[1]), (tri_[1], tri_[2]), (tri_[2], tri_[0])):
            tri_of_edge.setdefault((min(a_, b_), max(a_, b_)), []).append(t_i)
    link_step = {}
    for L in links:
        link_step[(min(L.left, L.right), max(L.left, L.right))] = L.step
    ce, cs = [], []
    for e, ts in tri_of_edge.items():
        if len(ts) == 2:
            fa, fb = tri_facet[ts[0]], tri_facet[ts[1]]
            if fa != fb:
                ce.append(e)
                cs.append(link_step.get((min(fa, fb), max(fa, fb)), -1))
    return SheetMesh(V2m, Fm, tri_facet, vfm, np.array(ce, dtype=int).reshape(-1, 2), np.array(cs, dtype=int),
                     boundary)

"""Aerodynamic envelope surfaces and vortex-lattice panelling.

Stacked paper layers that lie in the same plane are aerodynamically a single
thin lifting surface.  ``envelope_surfaces`` groups the folded facets of a
``PaperPlane`` into planar groups (normal within ``ang_tol``, plane offset
within ``dist_tol``, touching or overlapping) and returns the union outline of
each group in an in-plane (xi, eta) frame where xi is the projection of the
freestream (+x, aft) on the plane.

``lattice`` then builds a structured quad mesh per surface: spanwise strips in
eta, each split chordwise between the local leading and trailing edges.  This
is the classic VLM layout (Katz & Plotkin) and gives accurate lift, induced
drag and moments for thin surfaces of arbitrary planform such as wings,
keels, winglets and elevator flaps.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from ..geometry.fold import polygons_of


@dataclass
class Surface:
    origin: np.ndarray        # point on the plane
    e_xi: np.ndarray          # in-plane unit vector along the flow projection
    e_eta: np.ndarray         # in-plane unit vector, e_eta = n x e_xi
    normal: np.ndarray
    poly: Polygon             # outline in (xi, eta)
    facets: list              # facet indices
    name: str = ""

    def to_world(self, xi, eta) -> np.ndarray:
        xi = np.asarray(xi)[..., None]
        eta = np.asarray(eta)[..., None]
        return self.origin + xi * self.e_xi + eta * self.e_eta


@dataclass
class Lattice:
    """Structured quad lattice over all surfaces.

    P   : (N, 4, 3) panel corners (le-left, le-right, te-right, te-left) in world coords
    R   : (N, 4, 3) vortex ring corners (shifted 1/4 panel aft)
    C   : (N, 3) collocation points (3/4 panel)
    n   : (N, 3) unit normals
    area: (N,)
    surf, row, col : indices; row 0 = leading edge row
    te  : (N,) bool, last row (sheds a wake)
    le  : (N,) bool, first row
    free_le, free_side_l, free_side_r : bool flags for leading / side edges that
          are free (not touching another surface) -> used by the suction analogy
    """
    P: np.ndarray
    R: np.ndarray
    C: np.ndarray
    n: np.ndarray
    area: np.ndarray
    surf: np.ndarray
    row: np.ndarray
    col: np.ndarray
    te: np.ndarray
    le: np.ndarray
    nrows: np.ndarray       # rows per panel's surface
    free_le: np.ndarray
    free_side_l: np.ndarray
    free_side_r: np.ndarray
    surfaces: list = field(default_factory=list)

    @property
    def N(self):
        return len(self.C)

    def copy_with_points(self, P_new: np.ndarray) -> "Lattice":
        """Rebuild rings/collocation/normals after moving panel corners (aeroelastic update)."""
        R, C, n, area = _ring_geometry(P_new, self.te)
        return Lattice(P_new, R, C, n, area, self.surf, self.row, self.col, self.te, self.le, self.nrows,
                       self.free_le, self.free_side_l, self.free_side_r, self.surfaces)


def _facet_world_polygon(plane, fi):
    f = plane.engine.facets[fi]
    T = plane.facet_T(fi)
    c = np.asarray(f.poly.exterior.coords)
    h = np.c_[c, np.zeros(len(c)), np.ones(len(c))]
    return (h @ T.T)[:, :3], T[:3, 2], T[:3, 3]


def envelope_surfaces(plane, ang_tol_deg: float = 1.0, dist_tol: float = 1.0e-3,
                      min_area: float = 2e-5) -> list[Surface]:
    eng = plane.engine
    idx = [i for i in range(len(eng.facets)) if i in plane.pose.T]
    data = {}
    for i in idx:
        W, n, o = _facet_world_polygon(plane, i)
        data[i] = (W, n / np.linalg.norm(n), W.mean(0))
    # union-find over facets
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_tol = np.cos(np.radians(ang_tol_deg))
    for a_i, i in enumerate(idx):
        Wi, ni, ci = data[i]
        for j in idx[a_i + 1:]:
            Wj, nj, cj = data[j]
            if abs(ni @ nj) < cos_tol:
                continue
            if np.abs((Wj - Wi[0]) @ ni).max() > dist_tol:
                continue
            # overlap / touch test in i's plane
            e1, e2 = _plane_basis(ni)
            pi = Polygon((Wi - Wi[0]) @ np.c_[e1, e2])
            pj = Polygon((Wj - Wi[0]) @ np.c_[e1, e2])
            if pi.buffer(5e-4).intersects(pj):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    groups = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)

    surfaces = []
    for g, members in groups.items():
        # area-weighted mean normal with consistent orientation
        ref = data[members[0]][1]
        ns = []
        for m in members:
            nm = data[m][1]
            ns.append(nm if nm @ ref >= 0 else -nm)
        n = np.mean(ns, axis=0)
        n /= np.linalg.norm(n)
        # orientation convention: prefer +z, then +y
        if abs(n[2]) > 0.3:
            n = n if n[2] > 0 else -n
        else:
            n = n if n[1] >= 0 else -n
        x = np.array([1.0, 0, 0])
        e_xi = x - n * (x @ n)
        if np.linalg.norm(e_xi) < 0.2:      # surface facing the flow: skip (rare)
            continue
        e_xi /= np.linalg.norm(e_xi)
        e_eta = np.cross(n, e_xi)
        allW = np.vstack([data[m][0] for m in members])
        origin = allW.mean(0)
        origin = origin - n * ((origin - allW.mean(0)) @ n)
        polys = []
        for m in members:
            W = data[m][0]
            loc = np.c_[(W - origin) @ e_xi, (W - origin) @ e_eta]
            pg = Polygon(loc).buffer(0)
            if pg.area > 1e-9:
                polys.append(pg)
        if not polys:
            continue
        U = unary_union([p.buffer(3e-4, join_style=2) for p in polys]).buffer(-3e-4, join_style=2)
        for k, pg in enumerate(polygons_of(U)):
            if pg.area < min_area:
                continue
            pg = Polygon(pg.exterior.coords)   # fill holes
            surfaces.append(Surface(origin, e_xi, e_eta, n, pg.simplify(2e-4), list(members), name=f"S{len(surfaces)}"))
    return surfaces


def _plane_basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def _intervals(poly: Polygon, eta: float):
    """xi extent of the polygon at a given eta (min/max over all crossings)."""
    x0, y0, x1, y1 = poly.bounds
    line = LineString([(x0 - 1, eta), (x1 + 1, eta)])
    inter = line.intersection(poly)
    if inter.is_empty:
        return None
    xs = []
    for g in getattr(inter, "geoms", [inter]):
        if hasattr(g, "coords"):
            xs.extend(c[0] for c in g.coords)
    if not xs:
        return None
    return min(xs), max(xs)


def _ring_geometry(P: np.ndarray, te: np.ndarray):
    """Vortex rings shifted 1/4 panel aft, collocation at 3/4 chord."""
    le_l, le_r, te_r, te_l = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    R = np.empty_like(P)
    R[:, 0] = le_l + 0.25 * (te_l - le_l)
    R[:, 1] = le_r + 0.25 * (te_r - le_r)
    R[:, 2] = te_r + 0.25 * (te_r - le_r)
    R[:, 3] = te_l + 0.25 * (te_l - le_l)
    C = 0.5 * ((le_l + 0.75 * (te_l - le_l)) + (le_r + 0.75 * (te_r - le_r)))
    n = np.cross(te_r - le_l, le_r - te_l)
    nn = np.linalg.norm(n, axis=1)
    n = n / np.maximum(nn, 1e-15)[:, None]
    area = 0.5 * nn
    return R, C, n, area


def lattice(surfaces: list[Surface], panel: float = 0.008, n_chord_min: int = 3, n_chord_max: int = 12,
            touch_tol: float = 1.5e-3) -> Lattice:
    Ps, surf_i, rows, cols, tes, les, nrows_l = [], [], [], [], [], [], []
    side_l_pts, side_r_pts, le_pts = [], [], []
    for si, S in enumerate(surfaces):
        x0, y0, x1, y1 = S.poly.bounds
        span = y1 - y0
        ns = max(2, int(np.ceil(span / panel)))
        # cosine-ish spacing in span (refines towards tips)
        t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, ns + 1)))
        etas = y0 + span * (0.15 * t + 0.85 * np.linspace(0, 1, ns + 1))
        eps = 1e-5
        etas[0] += eps
        etas[-1] -= eps
        ext = [_intervals(S.poly, e) for e in etas]
        chord_med = np.median([b - a for a, b in [e for e in ext if e]] or [panel])
        nc = int(np.clip(np.ceil(chord_med / panel), n_chord_min, n_chord_max))
        for j in range(ns):
            ea, eb = ext[j], ext[j + 1]
            if ea is None or eb is None:
                continue
            for i in range(nc):
                fa0, fa1 = i / nc, (i + 1) / nc
                le_l = (ea[0] + fa0 * (ea[1] - ea[0]), etas[j])
                le_r = (eb[0] + fa0 * (eb[1] - eb[0]), etas[j + 1])
                te_r = (eb[0] + fa1 * (eb[1] - eb[0]), etas[j + 1])
                te_l = (ea[0] + fa1 * (ea[1] - ea[0]), etas[j])
                quad = np.array([le_l, le_r, te_r, te_l])
                Ps.append(S.to_world(quad[:, 0], quad[:, 1]))
                surf_i.append(si)
                rows.append(i)
                cols.append(j)
                tes.append(i == nc - 1)
                les.append(i == 0)
                nrows_l.append(nc)
    P = np.array(Ps)
    # drop degenerate panels (strips collapsing to a point at tips / apexes)
    q_area = 0.5 * np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 1] - P[:, 3]), axis=1)
    keep = q_area > 1e-9
    P = P[keep]
    surf_i = [x for x, k in zip(surf_i, keep) if k]
    rows = [x for x, k in zip(rows, keep) if k]
    cols = [x for x, k in zip(cols, keep) if k]
    tes = [x for x, k in zip(tes, keep) if k]
    les = [x for x, k in zip(les, keep) if k]
    nrows_l = [x for x, k in zip(nrows_l, keep) if k]
    te = np.array(tes)
    R, C, n, area = _ring_geometry(P, te)
    surf_i = np.array(surf_i)
    # free edges: an edge is "attached" if its midpoint lies within touch_tol of another surface
    others = []
    for si, S in enumerate(surfaces):
        others.append(S)

    def touches(pt, si):
        for sj, S in enumerate(surfaces):
            if sj == si:
                continue
            d = (pt - S.origin) @ S.normal
            if abs(d) > touch_tol:
                continue
            loc = ((pt - S.origin) @ S.e_xi, (pt - S.origin) @ S.e_eta)
            if S.poly.buffer(touch_tol).contains(_pt(loc)):
                return True
        return False

    N = len(P)
    free_le = np.zeros(N, bool)
    free_l = np.zeros(N, bool)
    free_r = np.zeros(N, bool)
    cols = np.array(cols)
    rows = np.array(rows)
    for k in range(N):
        s = surf_i[k]
        if rows[k] == 0:
            free_le[k] = not touches(0.5 * (P[k, 0] + P[k, 1]), s)
        same = (surf_i == s)
        if cols[k] == cols[same].min():
            free_l[k] = not touches(0.5 * (P[k, 0] + P[k, 3]), s)
        if cols[k] == cols[same].max():
            free_r[k] = not touches(0.5 * (P[k, 1] + P[k, 2]), s)
    return Lattice(P, R, C, n, area, surf_i, rows, cols, te, np.array(les), np.array(nrows_l),
                   free_le, free_l, free_r, surfaces)


def _pt(loc):
    from shapely.geometry import Point
    return Point(loc)

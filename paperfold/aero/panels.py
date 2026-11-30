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
    flaps: list = field(default_factory=list)   # [(polygon in this surface's (xi, eta), flap normal)]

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
    nrot: np.ndarray = None   # (N,3,3) normal rotation (control-surface deflection), identity elsewhere

    @property
    def N(self):
        return len(self.C)

    def copy_with_points(self, P_new: np.ndarray) -> "Lattice":
        """Rebuild rings/collocation/normals after moving panel corners (aeroelastic update)."""
        R, C, n, area = _ring_geometry(P_new, self.te)
        if self.nrot is not None:
            n = np.einsum("kij,kj->ki", self.nrot, n)
        return Lattice(P_new, R, C, n, area, self.surf, self.row, self.col, self.te, self.le, self.nrows,
                       self.free_le, self.free_side_l, self.free_side_r, self.surfaces, self.nrot)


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
    return _merge_flaps(_split_overlaps(surfaces))


def _merge_flaps(surfaces: list[Surface], ang_max: float = 30.0, area_ratio: float = 0.25,
                 touch: float = 2e-3) -> list[Surface]:
    """Elevator flaps / small deflected tabs become part of their parent surface (AVL-style control
    surface): the flap outline is added to the parent polygon and the deflection is applied later by
    rotating the normals of the panels in that region.  Separate lattices for a wing and a flap behind
    a hinge (wakes sweeping across the flap) are numerically fragile."""
    out = list(surfaces)
    changed = True
    while changed:
        changed = False
        for s_ in sorted(out, key=lambda q: q.poly.area):
            for B in out:
                if B is s_ or s_.poly.area > area_ratio * B.poly.area:
                    continue
                if abs(B.normal @ s_.normal) < np.cos(np.radians(ang_max)):
                    continue
                c = np.asarray(s_.poly.exterior.coords)
                w = s_.to_world(c[:, 0], c[:, 1])
                if np.abs((w - B.origin) @ B.normal).min() > touch:
                    continue
                proj = Polygon(np.c_[(w - B.origin) @ B.e_xi, (w - B.origin) @ B.e_eta]).buffer(0)
                if proj.distance(B.poly) > touch or proj.area < 1e-8:
                    continue
                # a control surface sits at the parent's trailing edge (rear half, reaching the TE);
                # small pieces elsewhere (folded nose flaps...) stay separate lifting surfaces
                bx0, _, bx1, _ = B.poly.bounds
                px0, _, px1, _ = proj.bounds
                if px1 < bx1 - 5e-3 or px0 < bx0 + 0.5 * (bx1 - bx0):
                    continue
                nf = s_.normal if s_.normal @ B.normal > 0 else -s_.normal
                merged = unary_union([B.poly.buffer(touch * 0.5, join_style=2), proj.buffer(touch * 0.5, join_style=2)])
                merged = merged.buffer(-touch * 0.5, join_style=2)
                polys = polygons_of(merged)
                if not polys:
                    continue
                B.poly = Polygon(max(polys, key=lambda q: q.area).exterior.coords)
                B.flaps.append((proj, nf))
                B.flaps.extend(s_.flaps)
                B.facets = list(B.facets) + list(s_.facets)
                out = [q for q in out if q is not s_]
                changed = True
                break
            if changed:
                break
    return out


def _area_centroid(S: Surface) -> np.ndarray:
    c = S.poly.centroid
    return S.to_world(c.x, c.y)


def _split_overlaps(surfaces: list[Surface], ang_max: float = 15.0, dist_max: float = 6e-3,
                    min_overlap: float = 2e-6) -> list[Surface]:
    """Nearly coplanar surfaces that overlap in projection (e.g. both wings of a lock design extending
    across the centre line, or a flap lying over a wing) make the vortex lattice near-singular and
    double the lift.  Split every such pair along the bisector plane between their area centroids."""
    from shapely.geometry import box as sbox
    cos_max = np.cos(np.radians(ang_max))
    for i in range(len(surfaces)):
        for j in range(i + 1, len(surfaces)):
            A, B = surfaces[i], surfaces[j]
            if abs(A.normal @ B.normal) < cos_max:
                continue
            if abs((_area_centroid(B) - A.origin) @ A.normal) > dist_max + 0.5 * np.sqrt(B.poly.area):
                continue
            # project B's outline into A's plane coordinates
            Bc = np.asarray(B.poly.exterior.coords)
            Bw = B.to_world(Bc[:, 0], Bc[:, 1])
            Bp = Polygon(np.c_[(Bw - A.origin) @ A.e_xi, (Bw - A.origin) @ A.e_eta]).buffer(0)
            if A.poly.intersection(Bp).area < min_overlap:
                continue
            m = 0.5 * (_area_centroid(A) + _area_centroid(B))
            d = _area_centroid(B) - _area_centroid(A)
            if np.linalg.norm(d) < 1e-6:
                continue
            d /= np.linalg.norm(d)
            for S, sgn in ((A, 1.0), (B, -1.0)):
                # keep points with sgn * (X - m).d <= 0  ->  a + bx*xi + by*eta <= 0
                a0 = sgn * (S.origin - m) @ d
                bx, by = sgn * (S.e_xi @ d), sgn * (S.e_eta @ d)
                x0, y0, x1, y1 = S.poly.bounds
                big = sbox(x0 - 1, y0 - 1, x1 + 1, y1 + 1)
                nrm = np.hypot(bx, by)
                if nrm < 1e-9:
                    continue
                # half plane as a large polygon: line a0 + bx*xi + by*eta = 0
                p0 = -a0 * np.array([bx, by]) / nrm ** 2
                t = np.array([-by, bx]) / nrm
                g = -np.array([bx, by]) / nrm          # direction into the kept side
                hp = Polygon([p0 - 5 * t, p0 + 5 * t, p0 + 5 * t + 5 * g, p0 - 5 * t + 5 * g])
                clipped = S.poly.intersection(hp.intersection(big))
                polys = polygons_of(clipped)
                if polys:
                    S.poly = max(polys, key=lambda q: q.area)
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


def _edge_line(poly: Polygon, e_edge: float, width: float, slope_max: float = 0.12):
    """The straight polygon edge at the end eta = e_edge of a surface (wing root on the centre plane, tip
    chord at a winglet fold): (xi_min, xi_max, eta(xi)), following the boundary chain from the extreme vertex
    while it runs roughly along xi.  None when the end of the surface is a point (swept tip)."""
    c = np.asarray(poly.exterior.coords)[:-1]
    n = len(c)
    if n < 3:
        return None
    k = int(np.argmin(np.abs(c[:, 1] - e_edge)))
    chain = [k]
    for step in (1, -1):
        j, sgn = k, 0
        for _ in range(n - 1):
            nj = (j + step) % n
            d = c[nj] - c[j]
            if abs(d[0]) < 1e-9 or abs(d[1]) > slope_max * abs(d[0]) + 1e-5:
                break
            if sgn and np.sign(d[0]) != sgn:
                break
            sgn = np.sign(d[0])
            if nj in chain:
                break
            (chain.append if step == 1 else chain.insert)(*((nj,) if step == 1 else (0, nj)))
            j = nj
    v = c[chain]
    o = np.argsort(v[:, 0])
    xs, es = v[o, 0], v[o, 1]
    if np.ptp(xs) < 1e-3 or np.any(np.diff(xs) <= 0):
        return None
    inward = 1.0 if e_edge <= np.mean(c[:, 1]) else -1.0
    lim = e_edge + inward * 0.75 * width               # never reach the next station

    def f(xi, xs=xs, es=es):
        e = float(np.interp(xi, xs, es))
        return min(e, lim) if inward > 0 else max(e, lim)
    return xs[0], xs[-1], f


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
        # end stations that are real edges (wing root on the centre plane, tip chord): the strip boundary
        # follows the edge line.  Dihedral plus incidence tilt a root edge by up to ~1 mm in (xi, eta); a
        # constant-eta station then cut it along a short piece only and the end strip became a wedge - a
        # slot along the centre line in the VLM and in the CFD surface ("cut bug", fixed 2026-11-29).
        eta_fn = [None] * (ns + 1)
        for j, e_edge in ((0, y0), (ns, y1)):
            ed = _edge_line(S.poly, e_edge, etas[1] - etas[0] if j == 0 else etas[-1] - etas[-2])
            if ed is not None:
                ext[j] = (ed[0], ed[1])
                eta_fn[j] = ed[2]

        def corner(j, e, f):
            xi = e[0] + f * (e[1] - e[0])
            return (xi, etas[j] if eta_fn[j] is None else eta_fn[j](xi))

        chord_med = np.median([b - a for a, b in [e for e in ext if e]] or [panel])
        nc = int(np.clip(np.ceil(chord_med / panel), n_chord_min, n_chord_max))
        for j in range(ns):
            ea, eb = ext[j], ext[j + 1]
            if ea is None or eb is None:
                continue
            for i in range(nc):
                fa0, fa1 = i / nc, (i + 1) / nc
                le_l = corner(j, ea, fa0)
                le_r = corner(j + 1, eb, fa0)
                te_r = corner(j + 1, eb, fa1)
                te_l = corner(j, ea, fa1)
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
    # control-surface deflections: rotate the normals of panels inside flap regions
    nrot = np.repeat(np.eye(3)[None], N, axis=0)
    for k in range(N):
        S = surfaces[surf_i[k]]
        if not S.flaps:
            continue
        cxy = ((C[k] - S.origin) @ S.e_xi, (C[k] - S.origin) @ S.e_eta)
        for poly, nf in S.flaps:
            if poly.buffer(1e-4).contains(_pt(cxy)):
                nrot[k] = _rot_between(S.normal, nf)
                break
    n = np.einsum("kij,kj->ki", nrot, n)
    return Lattice(P, R, C, n, area, surf_i, rows, cols, te, np.array(les), np.array(nrows_l),
                   free_le, free_l, free_r, surfaces, nrot)


def _rot_between(a, b) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _pt(loc):
    from shapely.geometry import Point
    return Point(loc)


def deflect_flaps(lat0: Lattice, P: np.ndarray | None = None) -> np.ndarray:
    """Panel corners with the control-surface deflections applied *geometrically* (for CFD surfaces).

    The VLM merges elevator flaps into their parent surface and only rotates the normals (``nrot``); the
    lattice points stay in the parent plane.  For an STL that is wrong: every flap panel corner aft of the
    hinge is rotated about the hinge line (axis n_parent x n_flap through the flap's forward edge) with the
    same rotation that maps the normals.  ``P`` (default ``lat0.P``) may be the aeroelastically displaced
    lattice; the rotation is computed on ``lat0`` and added to it.  The slits at the flap sides open as gaps,
    as on the folded sheet."""
    P0 = lat0.P
    P = (P0 if P is None else P).copy()
    for si, S in enumerate(lat0.surfaces):
        if not S.flaps:
            continue
        ks = np.where(lat0.surf == si)[0]
        if not len(ks):
            continue
        c_par = _area_centroid(S)
        for poly, nf in S.flaps:
            R = _rot_between(S.normal, nf)
            if np.allclose(R, np.eye(3)):
                continue
            d = np.cross(S.normal, nf)
            d /= np.linalg.norm(d)
            m = np.cross(d, S.normal)
            w = S.to_world(*np.asarray(poly.exterior.coords).T)
            c_flap = S.to_world(poly.centroid.x, poly.centroid.y)
            if m @ (c_flap - c_par) < 0:
                m = -m
            h0 = w[np.argmin(w @ m)]
            zone = poly.buffer(1e-4)
            for k in ks:
                cxy = ((lat0.C[k] - S.origin) @ S.e_xi, (lat0.C[k] - S.origin) @ S.e_eta)
                if not zone.contains(_pt(cxy)):
                    continue
                for j in range(4):
                    r = P0[k, j] - h0
                    if r @ m > 1e-7:
                        P[k, j] += (R - np.eye(3)) @ r
    return P

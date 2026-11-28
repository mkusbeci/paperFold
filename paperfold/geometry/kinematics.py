"""Rigid-origami forward kinematics: flat-folded facets -> 3D shape.

Each crease links two facets.  With the facet on the left of the crease
(sheet coords, a->b) called L and the one on the right R:

    T_L = T_R @ Rot(a->b, s * angle)

where ``angle`` is the 3D fold angle of the fold step that created the crease
(180 deg = flat folded) and ``s`` the side sign recorded by the fold engine.
Starting from a root facet (the keel), a breadth-first traversal of the
crease graph assigns a 4x4 transform (sheet (u, v, 0) -> world) to every
facet.  Loops in the crease graph are consistent as long as only "outer"
folds (wings, winglets, elevators, dihedral) are partially opened, which is
how paper airplanes are made.

Finally the model is aligned with the *geometry frame* used throughout the
project:

    x : aft (nose at x = 0, tail at x > 0), the freestream direction
    y : right wing (starboard)
    z : up
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from shapely.geometry import LineString, Point

from .fold import Crease, FoldEngine, apply_mat_pts


def rot_axis(a, b, ang) -> np.ndarray:
    """4x4 rotation by ang (rad, right-handed) about the axis through a->b in the z=0 plane."""
    a3 = np.array([a[0], a[1], 0.0])
    k = np.array([b[0] - a[0], b[1] - a[1], 0.0])
    k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = a3 - R @ a3
    return T


@dataclass
class Link:
    left: int          # facet index (into engine.facets)
    right: int
    a: np.ndarray      # crease segment (sheet coords) a->b
    b: np.ndarray
    step: int
    s: int
    flat_open: bool    # True if the crease is unfolded in the flat state (relation = identity)
    shared: LineString  # actual shared segment between the two facets (sheet coords)


def find_links(eng: FoldEngine, tol: float = 2e-6) -> list[Link]:
    """Detect crease adjacency between final facets."""
    facets = eng.facets
    links: list[Link] = []
    bnds = [f.poly.boundary for f in facets]
    boxes = [f.poly.bounds for f in facets]
    # latest crease record wins when several records lie on the same line
    creases = sorted(eng.creases, key=lambda c: c.step, reverse=True)
    for i in range(len(facets)):
        for j in range(i + 1, len(facets)):
            bi, bj = boxes[i], boxes[j]
            if bi[0] > bj[2] + tol or bj[0] > bi[2] + tol or bi[1] > bj[3] + tol or bj[1] > bi[3] + tol:
                continue
            shared = bnds[i].intersection(bnds[j].buffer(tol))
            if shared.length < 1e-5:
                continue
            for c in creases:
                cl = c.line().buffer(tol)
                on = shared.intersection(cl)
                if on.length < 1e-5:
                    continue
                d = c.b - c.a
                d = d / np.linalg.norm(d)
                nrm = np.array([-d[1], d[0]])
                # probe at the middle of the shared part
                mid = np.array(on.interpolate(0.5, normalized=True).coords[0])
                probe = mid + nrm * 2e-5
                if facets[i].poly.buffer(1e-9).contains(Point(probe)):
                    left, right = i, j
                elif facets[j].poly.buffer(1e-9).contains(Point(probe)):
                    left, right = j, i
                else:
                    continue
                seg = _as_line(on, d)
                if seg.length < 1e-4:
                    # facets touching only at a vertex where crease lines cross are not hinged to each other
                    break
                rel = np.linalg.inv(facets[right].M) @ facets[left].M
                flat_open = np.allclose(rel, np.eye(3), atol=1e-6)
                if not flat_open and not np.allclose(rel, _reflection(c.a, c.b), atol=1e-6):
                    # the flat-folded placements are not related by this crease (the engine separated the two
                    # facets, i.e. the paper is torn there): a hinge here would put the facet in the wrong place
                    break
                links.append(Link(left, right, c.a.copy(), c.b.copy(), c.step, c.s, flat_open, seg))
                break
    return links


def _reflection(a, b) -> np.ndarray:
    """3x3 (2D homogeneous) reflection about the line through a and b."""
    a = np.asarray(a, float)
    d = (np.asarray(b, float) - a) / np.linalg.norm(np.asarray(b, float) - a)
    n = np.array([-d[1], d[0]])
    R = np.eye(2) - 2 * np.outer(n, n)
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2] = a - R @ a
    return M


def crease_gaps(eng: FoldEngine, pose: "Pose") -> list[tuple[int, float]]:
    """[(crease index, gap)] for creases whose two facets do not meet in the 3D pose (torn paper), gap in m."""
    out = []
    for k, c in enumerate(eng.creases):
        a, b = np.asarray(c.a, float), np.asarray(c.b, float)
        d = b - a
        if np.linalg.norm(d) < 1e-4:
            continue
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        mid = 0.5 * (a + b)
        side = []
        for s in (1, -1):
            pt = Point(mid + s * n * 2e-5)
            side.append(next((i for i, f in enumerate(eng.facets) if f.poly.buffer(1e-9).contains(pt)), None))
        if None in side or side[0] == side[1] or side[0] not in pose.T or side[1] not in pose.T:
            continue
        P = np.array([[*a, 0, 1], [*b, 0, 1]])
        g = float(np.abs((P @ pose.T[side[0]].T)[:, :3] - (P @ pose.T[side[1]].T)[:, :3]).max())
        if g > 1e-5:
            out.append((k, g))
    return out


def _as_line(geom, d) -> LineString:
    """Collapse a (multi)line lying on a crease line to its extreme points along d."""
    coords = []
    if isinstance(geom, LineString):
        coords = list(geom.coords)
    for g in getattr(geom, "geoms", []):
        if isinstance(g, LineString):
            coords.extend(g.coords)
    if len(coords) < 2:
        return LineString([(0, 0), (0, 0)])
    pts = np.array(coords)
    t = pts @ np.asarray(d)
    return LineString([pts[np.argmin(t)], pts[np.argmax(t)]])


@dataclass
class Pose:
    """3D pose of every facet."""
    T: dict[int, np.ndarray]                     # facet index -> 4x4 (sheet -> world)
    angles: dict[int, float]                     # step -> angle used (deg)
    links: list[Link]
    root: int
    unreached: list[int] = field(default_factory=list)

    def world(self, facet_idx: int, sheet_pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(sheet_pts, float))
        h = np.c_[pts, np.zeros(len(pts)), np.ones(len(pts))]
        return (h @ self.T[facet_idx].T)[:, :3]


def solve_pose(eng: FoldEngine, root_sheet_pt, angles: Optional[dict[int, float]] = None,
               links: Optional[list[Link]] = None, progress: Optional[float] = None) -> Pose:
    """Compute facet transforms.

    angles   : override of 3D fold angle per step index (deg).
    progress : if given (0..n_steps), animate the fold sequence: folds before
               floor(progress) are flat (180), the current one is partially
               folded, later ones are unfolded (0).  Final 3D angles are only
               applied when progress is None.
    """
    if links is None:
        links = find_links(eng)
    step_angle = {}
    for k, st in enumerate(eng.steps):
        if st.kind != "fold":
            continue
        if progress is None:
            step_angle[k] = st.angle
        else:
            fold_ids = eng.fold_steps()
            order = fold_ids.index(k)
            if order < int(progress):
                step_angle[k] = 180.0
            elif order == int(progress):
                step_angle[k] = 180.0 * (progress - int(progress))
            else:
                step_angle[k] = 0.0
    if angles:
        step_angle.update(angles)

    root = min(range(len(eng.facets)), key=lambda i: eng.facets[i].poly.distance(Point(root_sheet_pt)))
    adj: dict[int, list[Link]] = {}
    for L in links:
        adj.setdefault(L.left, []).append(L)
        adj.setdefault(L.right, []).append(L)

    # root transform: its flat-folded placement embedded in 3D
    T = {}
    M = eng.facets[root].M
    T0 = np.eye(4)
    T0[:2, :2] = M[:2, :2]
    T0[:2, 3] = M[:2, 2]
    if np.linalg.det(M[:2, :2]) < 0:
        T0[2, 2] = -1.0     # keep it a proper rotation (mirror flips the normal)
    T[root] = T0
    q = deque([root])
    while q:
        i = q.popleft()
        for L in adj.get(i, []):
            j = L.left if L.right == i else L.right
            if j in T:
                continue
            ang = 0.0 if L.flat_open and progress is None else np.radians(step_angle.get(L.step, 180.0))
            if L.flat_open and progress is None:
                ang = 0.0
            phi = L.s * ang
            if j == L.left:     # child is the left facet
                T[j] = T[i] @ rot_axis(L.a, L.b, phi)
            else:
                T[j] = T[i] @ rot_axis(L.a, L.b, -phi)
            q.append(j)
    unreached = [i for i in range(len(eng.facets)) if i not in T]
    return Pose(T, step_angle, links, root, unreached)


def world_point(eng: FoldEngine, pose: Pose, sheet_pt) -> np.ndarray:
    pt = Point(sheet_pt)
    cands = [i for i in pose.T]
    i = min(cands, key=lambda k: eng.facets[k].poly.distance(pt))
    return pose.world(i, [sheet_pt])[0]


def alignment(eng: FoldEngine, pose: Pose, nose, tail, right, left) -> np.ndarray:
    """4x4 transform from kinematic world to the geometry frame (x aft, y right, z up, nose at x=0)."""
    N = world_point(eng, pose, nose)
    Tl = world_point(eng, pose, tail)
    Rw = world_point(eng, pose, right)
    Lw = world_point(eng, pose, left)
    x = Tl - N
    x /= np.linalg.norm(x)
    y = Rw - Lw
    y -= x * (y @ x)
    if np.linalg.norm(y) < 1e-9:
        y = np.cross([0, 0, 1.0], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    # keel must hang below the wings: keel line (N..Tl) below wing points
    wing_mid = 0.5 * (Rw + Lw)
    keel_mid = 0.5 * (N + Tl)
    if (keel_mid - wing_mid) @ z > 0:
        y = -y
        z = np.cross(x, y)
    R = np.vstack([x, y, z])          # rows: new axes
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = -R @ N
    return A

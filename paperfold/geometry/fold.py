"""Flat-folding engine for a single sheet of paper.

Concepts
--------
* **Sheet coordinates** (u, v) in metres: the unfolded sheet, origin at the
  bottom-left corner, u to the right, v up.  For A4 portrait u in [0, 0.210],
  v in [0, 0.297].  By convention the *nose* of the airplane is at the top
  (large v) of the sheet, like the "UP" arrow on printed fold templates.
* **Folded coordinates** (X, Y): the plane of the table on which the paper is
  being folded.  Every facet carries an isometry ``M`` (3x3 homogeneous 2D
  matrix, possibly a reflection) mapping sheet -> folded coordinates, and an
  integer ``layer`` (higher = closer to the viewer).
* A **fold** is a line in folded coordinates.  Selected facets on the moving
  side are split along the line and reflected across it (a flat 180 deg
  fold).  ``valley`` folds bring the moving part on top (towards the viewer),
  ``mountain`` folds tuck it underneath.  Every fold records crease segments
  in sheet coordinates together with the rotation sign needed later by the
  3D kinematics (see ``kinematics.py``).
* Each fold also has a final **3D angle** (degrees, 180 = fully folded flat,
  90 = right angle, 0 = unfolded).  The flat engine always executes folds at
  180 deg; the 3D angles are applied afterwards by rigid-origami forward
  kinematics over the crease graph.
* A **cut** is a straight segment in folded coordinates through the selected
  layers.  A cut that fully crosses a facet can discard the separated piece; a
  partial cut is a *slit* (used e.g. for elevator flaps).  Design rule for the
  project: at most 3 cuts per airplane, no glue.

The engine records every operation in ``steps`` so that the GUI can draw
folding instructions, a printable crease-pattern template and animate the
fold sequence.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Union

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, GeometryCollection
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

A4_W = 0.210
A4_H = 0.297
MIN_AREA = 2e-8      # m^2 (0.02 mm^2): facets smaller than this are dropped
GEOM_TOL = 1e-7      # m


# --------------------------------------------------------------------------- 2D helpers
def mat_translate(t) -> np.ndarray:
    m = np.eye(3)
    m[:2, 2] = t
    return m


def mat_reflect_line(p, d) -> np.ndarray:
    """Reflection across the line through p with direction d."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    r = np.eye(3)
    r[:2, :2] = 2.0 * np.outer(d, d) - np.eye(2)
    return mat_translate(p) @ r @ mat_translate(-np.asarray(p, float))


def mat_rotate(angle, c=(0.0, 0.0)) -> np.ndarray:
    ca, sa = np.cos(angle), np.sin(angle)
    r = np.eye(3)
    r[:2, :2] = [[ca, -sa], [sa, ca]]
    return mat_translate(c) @ r @ mat_translate(-np.asarray(c, float))


def apply_mat(m: np.ndarray, geom: BaseGeometry) -> BaseGeometry:
    return affinity.affine_transform(geom, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]])


def apply_mat_pts(m: np.ndarray, pts) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))
    return pts @ m[:2, :2].T + m[:2, 2]


def half_plane(p, d, left=True, size=10.0) -> Polygon:
    """Large polygon covering the half plane left (or right) of directed line p + t d."""
    p = np.asarray(p, float)
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]]) * (1 if left else -1)
    a = p - d * size
    b = p + d * size
    return Polygon([a, b, b + n * size, a + n * size])


def polygons_of(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > MIN_AREA else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out = []
        for g in geom.geoms:
            out.extend(polygons_of(g))
        return out
    return []


def side_of(p, d, x) -> float:
    """>0 if x is left of the directed line p + t d."""
    return d[0] * (x[1] - p[1]) - d[1] * (x[0] - p[0])


def clean(poly: Polygon) -> Polygon:
    poly = poly.buffer(0)
    if isinstance(poly, Polygon):
        return Polygon(poly.exterior.coords, [i.coords for i in poly.interiors]).simplify(1e-9)
    return poly


# --------------------------------------------------------------------------- data classes
@dataclass
class Facet:
    id: int
    poly: Polygon            # in sheet coordinates
    M: np.ndarray            # sheet -> folded (3x3)
    layer: int

    @property
    def flipped(self) -> bool:
        return np.linalg.det(self.M[:2, :2]) < 0

    def folded_poly(self) -> Polygon:
        return apply_mat(self.M, self.poly)

    def rep_point(self) -> np.ndarray:
        return np.array(self.poly.representative_point().coords[0])


@dataclass
class Crease:
    """Crease segment in sheet coordinates.

    Convention: the facet on the *left* of a->b (in sheet coordinates) is the
    part that moved during the fold.  ``s`` is the local-z side (+1/-1, in the
    frame of the facet on the right) towards which the left facet rotates.  In
    3D: T_left = T_right @ Rot(axis=a->b, angle = s * angle).
    """
    a: np.ndarray
    b: np.ndarray
    step: int
    s: int

    def line(self) -> LineString:
        return LineString([self.a, self.b])


@dataclass
class Cut:
    a: np.ndarray            # sheet coords
    b: np.ndarray
    step: int


@dataclass
class Step:
    kind: str                # 'fold' | 'cut' | 'flip' | 'rotate'
    name: str = ""
    p: Optional[list] = None          # folded-coords line / segment
    q: Optional[list] = None
    fold_type: str = "valley"
    angle: float = 180.0              # final 3D angle (deg)
    role: str = ""                    # semantic tag: centre, wing_r, wing_l, winglet, elevator, nose ...
    description: str = ""
    outline_before: Optional[list] = None   # folded-coords outline polygons (for instructions)
    moving_point: Optional[list] = None
    cut_index: Optional[int] = None


Selector = Union[None, Callable[[Facet], bool], BaseGeometry]


class FoldError(RuntimeError):
    pass


# --------------------------------------------------------------------------- engine
class FoldEngine:
    """Constructive flat-folding simulator (see module docstring)."""

    def __init__(self, width: float = A4_W, height: float = A4_H, max_cuts: int = 3):
        self.width = width
        self.height = height
        self.max_cuts = max_cuts
        sheet = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
        self._next_id = 0
        self.facets: list[Facet] = [self._new_facet(sheet, np.eye(3), 0)]
        self.creases: list[Crease] = []
        self.cuts: list[Cut] = []
        self.steps: list[Step] = []
        self.n_cuts = 0
        self.discarded: list[Polygon] = []   # sheet-coords pieces removed by cuts
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ utils
    def _new_facet(self, poly, M, layer) -> Facet:
        f = Facet(self._next_id, clean(poly), M.copy(), int(layer))
        self._next_id += 1
        return f

    def copy(self) -> "FoldEngine":
        return copy.deepcopy(self)

    @property
    def sheet(self) -> Polygon:
        return Polygon([(0, 0), (self.width, 0), (self.width, self.height), (0, self.height)])

    def _selected(self, sel: Selector) -> list[Facet]:
        if sel is None:
            return list(self.facets)
        if callable(sel):
            return [f for f in self.facets if sel(f)]
        # geometry in sheet coordinates
        return [f for f in self.facets if sel.covers(Point(f.rep_point())) or sel.intersection(f.poly).area > 0.5 * f.poly.area]

    def outline(self) -> BaseGeometry:
        """Union of all facets in folded coordinates."""
        return unary_union([f.folded_poly().buffer(1e-7) for f in self.facets]).buffer(-1e-7)

    def outline_coords(self) -> list:
        return [list(map(list, p.exterior.coords)) for p in polygons_of(self.outline())]

    def bounds(self):
        return self.outline().bounds

    def locate(self, sheet_pt) -> np.ndarray:
        """Folded coordinates of a sheet point."""
        pt = Point(sheet_pt)
        best = None
        for f in self.facets:
            d = f.poly.distance(pt)
            if best is None or d < best[0]:
                best = (d, f)
        return apply_mat_pts(best[1].M, [sheet_pt])[0]

    def facet_at(self, sheet_pt) -> Facet:
        pt = Point(sheet_pt)
        return min(self.facets, key=lambda f: f.poly.distance(pt))

    def layers_at(self, folded_pt) -> int:
        pt = Point(folded_pt)
        return sum(1 for f in self.facets if f.folded_poly().buffer(1e-9).contains(pt))

    # ------------------------------------------------------------------ operations
    def fold(self, p, q, moving_point, kind: str = "valley", select: Selector = None,
             region: Optional[BaseGeometry] = None, angle: float = 180.0,
             name: str = "", role: str = "", description: str = "") -> "FoldEngine":
        """Fold along the line p->q (folded coordinates).

        moving_point : a folded-coords point on the side that moves.
        kind         : 'valley' (moving part ends on top) or 'mountain' (underneath).
        select       : restrict to some facets (callable, or sheet-coords geometry).
        region       : folded-coords polygon limiting the moving part (for flaps
                       bounded by slits).  Boundaries of the region inside the
                       paper must coincide with cuts, otherwise a warning is issued.
        angle        : final 3D fold angle in degrees (180 = flat).
        """
        p = np.asarray(p, float)
        q = np.asarray(q, float)
        d = q - p
        if np.linalg.norm(d) < 1e-9:
            raise FoldError("degenerate fold line")
        d /= np.linalg.norm(d)
        mp = np.asarray(moving_point, float)
        sgn = side_of(p, d, mp)
        if abs(sgn) < 1e-12:
            raise FoldError("moving point lies on the fold line")
        moving_left = sgn > 0
        hp_mov = half_plane(p, d, left=moving_left)
        hp_stay = half_plane(p, d, left=not moving_left)
        if region is not None:
            mov_zone = hp_mov.intersection(region)
            stay_zone = None  # complement computed per facet
        else:
            mov_zone = hp_mov
        R = mat_reflect_line(p, d)
        step_idx = len(self.steps)
        self.steps.append(Step("fold", name=name, p=p.tolist(), q=q.tolist(), fold_type=kind, angle=float(angle),
                               role=role, description=description, outline_before=self.outline_coords(),
                               moving_point=mp.tolist()))

        sel = self._selected(select)
        sel_ids = {f.id for f in sel}
        moving_parts: list[tuple[Facet, Polygon]] = []   # (source facet, sheet poly of moving part)
        split_ids: set[int] = set()                       # source facets cut in two by the fold line
        new_facets: list[Facet] = []
        old_facets = list(self.facets)
        for f in self.facets:
            if f.id not in sel_ids:
                new_facets.append(f)
                continue
            fp = f.folded_poly()
            mov = fp.intersection(mov_zone)
            if mov.area < MIN_AREA:
                new_facets.append(f)
                continue
            stay = fp.difference(mov_zone)
            Minv = np.linalg.inv(f.M)
            for mpoly in polygons_of(mov):
                moving_parts.append((f, clean(apply_mat(Minv, mpoly))))
            stay_polys = polygons_of(stay)
            if stay_polys:
                split_ids.add(f.id)
            for spoly in stay_polys:
                new_facets.append(self._new_facet(apply_mat(Minv, spoly), f.M, f.layer))
            if region is not None:
                self._check_region_boundary(f, mov, region, hp_mov, LineString([p - d * 10, p + d * 10]))
        if not moving_parts:
            self.warnings.append(f"step {step_idx} '{name}': nothing to fold")
            return self

        # layers: stack reversal
        all_layers = [f.layer for f in self.facets]
        mov_layers = [src.layer for src, _ in moving_parts]
        if kind == "valley":
            top = max(all_layers)
            mtop = max(mov_layers)
            new_layer = lambda L: top + 1 + (mtop - L)
        elif kind == "mountain":
            bot = min(all_layers)
            mbot = min(mov_layers)
            new_layer = lambda L: bot - 1 - (L - mbot)
        else:
            raise FoldError(f"unknown fold kind {kind}")
        for src, spoly in moving_parts:
            new_facets.append(self._new_facet(spoly, R @ src.M, new_layer(src.layer)))

        # crease segments ----------------------------------------------------------
        line = LineString([p - d * 10, p + d * 10])
        s_world = 1 if kind == "valley" else -1
        sources = {}
        for src, spoly in moving_parts:
            sources.setdefault(src.id, (src, []))[1].append(spoly)
        for src, mpolys in sources.values():
            fp_raw = src.folded_poly()
            Minv = np.linalg.inv(src.M)
            mov_union = unary_union(mpolys).buffer(1e-9)
            if src.id in split_ids:
                # interior part of the fold line inside this facet
                seg = line.intersection(fp_raw.buffer(1e-9)).difference(fp_raw.boundary.buffer(1e-7))
                if region is not None:
                    seg = seg.intersection(region.buffer(1e-7))
                s_local = s_world * (-1 if src.flipped else 1)
                for s_geom in _segments_of(seg):
                    self._add_crease(s_geom, Minv, mov_union, step_idx, s_local)
            else:
                # facet moved entirely: re-fold of an existing crease lying on the fold line?
                on_line = fp_raw.boundary.intersection(line.buffer(1e-7))
                if on_line.length < 1e-6:
                    continue
                on_sheet = apply_mat(Minv, on_line)
                for c in list(self.creases):
                    ov = c.line().buffer(2e-6).intersection(on_sheet)
                    if ov.length < 1e-5:
                        continue
                    # neighbour across the crease (it stays): find its flip state
                    mid = np.array(ov.centroid.coords[0])
                    dd = c.b - c.a
                    nrm = np.array([-dd[1], dd[0]]) / np.linalg.norm(dd)
                    nb = None
                    for g in old_facets:
                        if g.id == src.id:
                            continue
                        for sgn_ in (1, -1):
                            if g.poly.buffer(1e-9).contains(Point(mid + sgn_ * nrm * 2e-5)):
                                nb = g
                    if nb is None or nb.id in sources:
                        continue
                    s_local = s_world * (-1 if nb.flipped else 1)
                    seg_f = apply_mat(src.M, LineString([c.a, c.b]).intersection(ov.buffer(1e-7)))
                    for s_geom in _segments_of(seg_f):
                        self._add_crease(s_geom, Minv, mov_union, step_idx, s_local)
        self.facets = new_facets
        return self

    def _add_crease(self, seg_folded: LineString, Minv, mov_union, step_idx, s_local):
        a_f, b_f = np.array(seg_folded.coords[0]), np.array(seg_folded.coords[-1])
        if np.linalg.norm(b_f - a_f) < 1e-6:
            return
        a_s, b_s = apply_mat_pts(Minv, [a_f, b_f])
        ds = b_s - a_s
        mid = 0.5 * (a_s + b_s)
        nrm = np.array([-ds[1], ds[0]]) / np.linalg.norm(ds)
        # orient so that the moving part is on the left (sheet coords)
        if not mov_union.contains(Point(mid + nrm * 1e-5)):
            a_s, b_s = b_s, a_s
        self.creases.append(Crease(np.array(a_s), np.array(b_s), step_idx, s_local))

    def _check_region_boundary(self, f: Facet, mov: BaseGeometry, region: BaseGeometry, hp_mov, fold_line):
        """Warn if a region-limited fold would tear paper (region edge not on a cut)."""
        if not self.cuts:
            self.warnings.append("region-limited fold without cuts: paper would tear")
            return
        fp = f.folded_poly()
        Minv = np.linalg.inv(f.M)
        bnd = region.boundary.intersection(hp_mov).intersection(fp.buffer(-1e-6)).difference(fold_line.buffer(1e-6))
        if bnd.length < 1e-6:
            return
        bnd_sheet = apply_mat(Minv, bnd)
        cut_union = unary_union([LineString([c.a, c.b]).buffer(1e-5) for c in self.cuts])
        torn = bnd_sheet.difference(cut_union).length
        if torn > 1e-4:
            self.warnings.append(f"region fold tears {torn*1000:.1f} mm of paper (no cut there)")

    def cut(self, p, q, select: Selector = None, discard_point=None, name: str = "",
            description: str = "") -> "FoldEngine":
        """Cut along segment p->q (folded coords) through the selected layers."""
        if self.n_cuts >= self.max_cuts:
            raise FoldError(f"design rule: at most {self.max_cuts} cuts")
        p = np.asarray(p, float)
        q = np.asarray(q, float)
        step_idx = len(self.steps)
        self.steps.append(Step("cut", name=name, p=p.tolist(), q=q.tolist(), description=description,
                               outline_before=self.outline_coords(), cut_index=self.n_cuts))
        self.n_cuts += 1
        seg = LineString([p, q])
        sel_ids = {f.id for f in self._selected(select)}
        new_facets = []
        d = (q - p) / np.linalg.norm(q - p)
        for f in self.facets:
            if f.id not in sel_ids:
                new_facets.append(f)
                continue
            fp = f.folded_poly()
            inter = seg.intersection(fp.buffer(1e-9))
            pieces = list(_segments_of(inter))
            if not pieces:
                new_facets.append(f)
                continue
            Minv = np.linalg.inv(f.M)
            for sg in pieces:
                a_s, b_s = apply_mat_pts(Minv, [sg.coords[0], sg.coords[-1]])
                if np.linalg.norm(b_s - a_s) > 1e-6:
                    self.cuts.append(Cut(a_s, b_s, step_idx))
            # does the cut separate the facet?  split with a long line restricted to segment
            if discard_point is not None:
                left = fp.intersection(half_plane(p, d, True))
                right = fp.intersection(half_plane(p, d, False))
                crosses = all(polygons_of(g) for g in (left, right)) and seg.buffer(1e-7).intersection(fp).length >= \
                    LineString([p - d * 10, p + d * 10]).intersection(fp).length - 1e-6
                if crosses:
                    keep_left = side_of(p, d, discard_point) < 0
                    keep = left if keep_left else right
                    gone = right if keep_left else left
                    for kp in polygons_of(keep):
                        new_facets.append(self._new_facet(apply_mat(Minv, kp), f.M, f.layer))
                    for gp in polygons_of(gone):
                        self.discarded.append(apply_mat(Minv, gp))
                    continue
            new_facets.append(f)
        self.facets = new_facets
        return self

    def flip(self, name: str = "Turn the paper over") -> "FoldEngine":
        """Turn the stack over (reflect about the vertical axis through its centre)."""
        x0, y0, x1, y1 = self.bounds()
        cx = 0.5 * (x0 + x1)
        F = mat_reflect_line((cx, 0.0), (0.0, 1.0))
        self.steps.append(Step("flip", name=name, outline_before=self.outline_coords()))
        for f in self.facets:
            f.M = F @ f.M
            f.layer = -f.layer
        return self

    def rotate(self, angle_deg: float, name: str = "Rotate") -> "FoldEngine":
        x0, y0, x1, y1 = self.bounds()
        c = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        Rm = mat_rotate(np.radians(angle_deg), c)
        self.steps.append(Step("rotate", name=name, angle=angle_deg, outline_before=self.outline_coords()))
        for f in self.facets:
            f.M = Rm @ f.M
        return self

    # ------------------------------------------------------------------ queries
    def fold_steps(self) -> list[int]:
        return [i for i, s in enumerate(self.steps) if s.kind == "fold"]

    def summary(self) -> dict:
        return {
            "n_facets": len(self.facets),
            "n_creases": len(self.creases),
            "n_cuts": self.n_cuts,
            "n_steps": len(self.steps),
            "max_layers": max(1, self._max_overlap()),
            "warnings": list(self.warnings),
        }

    def _max_overlap(self) -> int:
        polys = [f.folded_poly() for f in self.facets]
        best = 0
        for i, pi in enumerate(polys):
            c = Point(pi.representative_point())
            best = max(best, sum(1 for pj in polys if pj.buffer(1e-9).contains(c)))
        return best


def _segments_of(geom) -> Iterable[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(_segments_of(g))
        return out
    return []

"""High-contrast fold-sequence rendering (PyVista) for promo videos.

Makes folds readable where plain rendering shows coplanar paper-on-paper as one surface:
* per-facet geometry with a small offset between stacked layers (cast shadows + visible edges)
* front / back of the sheet in different colours (every fold that turns the paper over shows)
* dark outlines on all facet edges (creases, flap edges, slits)
* low grazing key light with shadow mapping + soft fill + ambient occlusion
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

FRONT = "#f6f1e4"
BACK = "#a9cbe8"
EDGE = "#3a3f46"


def _heights(polys, layers):
    """Topological stacking height: 1 + max height of overlapping facets below (strictly increasing)."""
    order = np.argsort(layers)
    # outlines shrunk by 0.2 mm (edge contacts do not stack); slivers that vanish under that shrink keep a tiny
    # one - otherwise they got height 0 and "landed" through the whole stack in the fold animation
    fp = []
    for p in polys:
        q = p.buffer(-2e-4)
        fp.append(q if not q.is_empty else p.buffer(-1e-6))
    h = np.zeros(len(polys), int)
    for a_i, i in enumerate(order):
        best = -1
        for j in order[:a_i]:
            if layers[j] < layers[i] and not fp[i].is_empty and fp[i].intersects(fp[j]):
                ov = fp[i].intersection(fp[j]).area
                if ov > min(2e-6, 0.25 * min(fp[i].area, fp[j].area)):
                    best = max(best, h[j])
        h[i] = best + 1
    return h


def step_heights(params, final_engine) -> dict:
    """{engine step index: array of stacking heights of the FINAL facets in the state after that step}."""
    from shapely.geometry import Point
    from ..geometry import fold as F
    from ..geometry.designs import build
    snaps = []
    originals = {k: getattr(F.FoldEngine, k) for k in ("fold", "cut", "flip", "rotate")}

    def wrap(fn):
        def w(self, *a, **k):
            r = fn(self, *a, **k)
            snaps.append([(f.folded_poly(), f.poly, f.layer) for f in self.facets])
            return r
        return w
    try:
        for k, fn in originals.items():
            setattr(F.FoldEngine, k, wrap(fn))
        build(params)
    finally:
        for k, fn in originals.items():
            setattr(F.FoldEngine, k, fn)
    reps = [Point(f.rep_point()) for f in final_engine.facets]
    out = {}
    for si, snap in enumerate(snaps):
        h = _heights([x[0] for x in snap], np.array([x[2] for x in snap]))
        hf = np.zeros(len(reps), int)
        for fi, pt in enumerate(reps):
            for j, (_, sp, _) in enumerate(snap):
                if sp.buffer(1e-7).contains(pt):
                    hf[fi] = h[j]
                    break
        out[si] = hf
    return out


def shape_heights(eng, T: dict, model=None, ang_tol: float = 0.9995, dist_tol: float = 1e-3) -> np.ndarray:
    """Stacking heights for a 3D (shaped) pose: only facets that are coplanar AND overlapping in 3D are stacked.

    The flat-folded heights (``step_heights``) chain through the whole sheet (30+ levels on 12-fold designs);
    applied in the opened 3D shape they push wings, keel and flaps millimetres apart ("disintegrated" paper).
    Here facets are grouped by their 3D plane (same flat-up normal, plane distance < dist_tol) and heights
    are computed per group from the layer order, so offsets stay a few levels deep."""
    from shapely.geometry import Polygon
    n_fac = len(eng.facets)
    info = []
    for fi, f in enumerate(eng.facets):
        M = T.get(fi)
        if M is None:
            info.append(None)
            continue
        M = model @ M if model is not None else M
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
            ni, di, _ = info[i]
            nj, dj, _ = info[j]
            if ni @ nj > ang_tol and abs(di - dj) < dist_tol:
                parent[find(i)] = find(j)
    h = np.zeros(n_fac, int)
    groups = {}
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
        hh = _heights(polys, np.array([eng.facets[m].layer for m in members]))
        for m, x in zip(members, hh):
            h[m] = x
    return h


def fold_offsets(eng, solve, H: dict, fsteps: list, gap: float, p: float, cache: dict, T: dict | None = None,
                 blend=(0.3, 0.7)):
    """Layer stacking during the fold animation -> (dlocal, shift).

    ``dlocal``: offset along each facet's own local z; ``shift``: (n, 3) world translation added after the pose.
    Root causes of paper passing through paper in the old animation (offsets added to world z, stacking of the last
    completed fold): (1) a rotating flap kept world-vertical offsets, so its own layers collapsed and inverted past
    90° and it sank into the layers it lands on, popping on top only when the fold completed; (2) all layers of a
    flap rotated about one crease axis at the base of the stack, so the upper layers swung sideways (d·sin θ) into
    the stationary stack across the crease.

    Now each moving layer turns about its OWN hinge height h = (d_pre + d_post) / 2 (world, d = stacking height x
    gap): a 180° turn takes it exactly from d_pre to d_post, the layers stay nested like U-bends and bulge away from
    the stationary stack, as paper wrapping round a crease does. Stationary layers (whose heights may change, e.g.
    lifted by a mountain fold under them) blend from d_pre to d_post while the flap is steep (``blend``)."""
    n_f = len(fsteps)
    i = min(int(p), n_f - 1)
    t = p - i
    nfac = len(eng.facets)
    if i not in cache:
        T0, T1 = solve(float(i)).T, solve(i + 1 - 1e-6).T

        def sgn(Tx):
            return np.array([np.sign(Tx[fi][2, 2]) if fi in Tx and abs(Tx[fi][2, 2]) > 0.5 else 1.0
                             for fi in range(nfac)])
        h_pre = (H[fsteps[i - 1]] if i > 0 else np.zeros(nfac)) * gap
        h_post = H[fsteps[i]] * gap
        moving = np.array([fi in T0 and fi in T1 and not np.allclose(T0[fi][:3, :3], T1[fi][:3, :3], atol=1e-6)
                           for fi in range(nfac)])
        # a mountain fold slides the moved part UNDER the stack: the stacking re-baselines and lifts the stationary
        # layers by up to `lift`. Animate it relative to the stationary stack (post heights - lift: the moved
        # layers descend, their bends bulge outwards) and raise the whole stack rigidly by `lift` at the end.
        st = ~moving & np.array([fi in T0 for fi in range(nfac)])
        lift = float(max(0.0, (h_post - h_pre)[st].max())) if st.any() else 0.0
        cache[i] = dict(T0=T0, s0=sgn(T0), s1=sgn(T1), h_pre=h_pre, h_post=h_post - lift, moving=moving, lift=lift)
    c = cache[i]
    if T is None:
        T = solve(p).T
    u = float(np.clip((t - blend[0]) / (blend[1] - blend[0]), 0.0, 1.0))
    w = u * u * (3 - 2 * u)
    ue = float(np.clip((t - 0.85) / 0.15, 0.0, 1.0))
    raise_z = c["lift"] * ue * ue * (3 - 2 * ue)            # rigid lift of everything, end of a mountain fold
    mv = c["moving"]
    dlocal = np.where(mv, c["s0"] * c["h_pre"], c["s0"] * ((1 - w) * c["h_pre"] + w * c["h_post"]))
    shift = np.zeros((nfac, 3))
    shift[:, 2] = raise_z
    hinge = 0.5 * (c["h_pre"] + c["h_post"])
    ez = np.array([0.0, 0.0, 1.0])
    for fi in np.where(mv)[0]:
        if fi not in T:
            continue
        R = T[fi][:3, :3] @ c["T0"][fi][:3, :3].T          # rotation of this flap so far in the current fold
        shift[fi] += (np.eye(3) - R) @ (hinge[fi] * ez)
    return dlocal, shift


def fold_penetrations(params, n: int = 21, gap: float = 4e-4, min_area: float = 1e-6, margin: float = 1e-3) -> dict:
    """Paper-through-paper check of the fold animation (no rendering): {fold step name: number of events}.

    Event = a vertex of a moving facet crosses the plane of a flat stationary facet between two samples while
    inside that facet's outline shrunk by ``margin`` (crease / edge contacts excluded); facets smaller than
    ``min_area`` (slivers) are ignored. Uses the same layer offsets as ``fold_frames``."""
    from shapely.geometry import Point, Polygon
    from shapely.prepared import prep
    from ..geometry.designs import build
    from ..geometry.kinematics import solve_pose
    from ..model import PaperPlane
    from ..web import services as sv
    plane = PaperPlane(build(sv.full_params(params)))
    eng, mesh = plane.engine, plane.mesh
    fsteps = eng.fold_steps()
    n_f = len(fsteps)
    H = step_heights(sv.full_params(params), eng)
    verts = {}
    for fi in range(len(eng.facets)):
        t = np.where(mesh.tri_facet == fi)[0]
        if len(t) and eng.facets[fi].poly.area >= min_area:
            verts[fi] = mesh.V2[np.unique(mesh.F[t])]
    solve = lambda q: solve_pose(eng, plane.design.root_pt, links=plane.links, progress=min(q, n_f - 1e-6))  # noqa: E731
    cache, out = {}, {}
    for i in range(n_f):
        prev, cnt = None, 0
        for t in np.linspace(0, 1, n):
            p = min(i + t, n_f - 1e-6) if t < 1 else i + 1 - 1e-6
            pose = solve(p)
            dl, sh = fold_offsets(eng, solve, H, fsteps, gap, p, cache, T=pose.T)
            W = {fi: (np.c_[v, np.full(len(v), dl[fi]), np.ones(len(v))] @ pose.T[fi].T)[:, :3] + sh[fi]
                 for fi, v in verts.items() if fi in pose.T}
            if prev is not None:
                mov = [fi for fi in W if fi in prev and np.abs(W[fi] - prev[fi]).max() > 1e-6]
                for s in W:
                    if s in mov or np.ptp(W[s][:, 2]) > 1e-6:
                        continue
                    xy = np.asarray(eng.facets[s].poly.exterior.coords)[:-1]
                    ring = (np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ pose.T[s].T)[:, :2]
                    poly = Polygon(ring).buffer(-margin)
                    if poly.is_empty:
                        continue
                    pp, zs = prep(poly), W[s][0, 2]
                    for m in mov:
                        a, b = prev[m][:, 2] - zs, W[m][:, 2] - zs
                        for c in np.where(a * b < 0)[0]:
                            if pp.contains(Point(W[m][c, :2])) and pp.contains(Point(prev[m][c, :2])):
                                cnt += 1
            prev = W
        out[eng.steps[fsteps[i]].name] = cnt
    return out


class FoldScene:
    def __init__(self, plane, gap: float = 5e-4, window=(1920, 1080), shadows: bool = True, ssao: bool = True,
                 table: bool = True):
        import pyvista as pv
        self.pv = pv
        self.plane = plane
        eng, mesh = plane.engine, plane.mesh
        self.eng = eng
        self.idx, self.loc = [], []
        tris, base = [], 0
        # local stacking rank: how many overlapping facets lie below this one in the flat-folded state
        fp = [f.folded_poly().buffer(-2e-4) for f in eng.facets]
        rank = {}
        for i, f in enumerate(eng.facets):
            r = 0
            for j, g in enumerate(eng.facets):
                if j != i and g.layer < f.layer and not fp[i].is_empty and fp[i].intersects(fp[j])                         and fp[i].intersection(fp[j]).area > 2e-6:
                    r += 1
            rank[i] = min(r, 10)
        for fi in range(len(eng.facets)):
            t = np.where(mesh.tri_facet == fi)[0]
            if not len(t):
                continue
            F = mesh.F[t]
            used, inv = np.unique(F, return_inverse=True)
            f = eng.facets[fi]
            z = (-1.0 if f.flipped else 1.0) * rank[fi] * gap
            self.loc.append((fi, np.c_[mesh.V2[used], np.full(len(used), z), np.ones(len(used))]))
            tris.append(inv.reshape(-1, 3) + base)
            base += len(used)
        F = np.vstack(tris)
        self.F = F
        # crease strips: at every hinge (crease link between two facets) a thin strip of paper joins the two facets'
        # edges as drawn, so the exaggerated layer spacing never shows as a gap at a fold (paper bends round it)
        self.hinges = []
        for L in getattr(plane, "links", []) or []:
            c = np.asarray(L.shared.coords)
            if len(c) >= 2 and np.linalg.norm(c[-1] - c[0]) > 1e-4:
                self.hinges.append((L.left, L.right, c[0].copy(), c[-1].copy()))
        self.hinge_gap = 0.0
        pts = np.zeros((base, 3))
        self.poly = pv.PolyData(pts, np.c_[np.full(len(F), 3), F].ravel())
        # facet outlines (boundary edges of each facet patch)
        self.pl = pv.Plotter(off_screen=True, window_size=window, lighting="none")
        pl = self.pl
        pl.set_background("#2a3038", top="#5d6f84")
        if table:
            cx, cy, ext = eng.width / 2, eng.height / 2, max(eng.width, eng.height)
            self.table = pl.add_mesh(pv.Plane(center=(cx, cy, -0.012), direction=(0, 0, 1), i_size=4.5 * ext,
                                              j_size=4.0 * ext),
                                     color="#7a5a40", ambient=0.25, specular=0.05)
        actor = pl.add_mesh(self.poly, color=FRONT, ambient=0.18, diffuse=0.85, specular=0.12, specular_power=20,
                            smooth_shading=False)
        try:
            actor.backface_prop = pv.Property(color=BACK, ambient=0.18, diffuse=0.85, specular=0.1)
        except Exception:
            pass
        self.actor = actor
        self.edges = None
        self.strip = None
        if self.hinges:
            nh = len(self.hinges)
            faces = np.hstack([[3, 4 * k, 4 * k + 1, 4 * k + 2, 3, 4 * k, 4 * k + 2, 4 * k + 3] for k in range(nh)])
            self.strip = pv.PolyData(np.zeros((4 * nh, 3)), faces)
            sa = pl.add_mesh(self.strip, color=FRONT, ambient=0.18, diffuse=0.85, specular=0.12, smooth_shading=False)
            try:
                sa.backface_prop = pv.Property(color=BACK, ambient=0.18, diffuse=0.85, specular=0.1)
            except Exception:
                pass
        key = pv.Light(position=(-0.6, -0.9, 0.55), focal_point=(0.105, 0.15, 0.0), color="white", intensity=0.95,
                       light_type="scene light")
        key.positional = False
        fill = pv.Light(position=(0.8, 0.4, 1.2), focal_point=(0.105, 0.15, 0.0), color="#dfe8ff", intensity=0.35,
                        light_type="scene light")
        rim = pv.Light(position=(0.1, 1.2, 0.3), focal_point=(0.105, 0.15, 0.0), color="#ffe2c0", intensity=0.25,
                       light_type="scene light")
        for L in (key, fill, rim):
            pl.add_light(L)
        if shadows:
            try:
                pl.enable_shadows()
            except Exception:
                pass
        if ssao:
            try:
                pl.enable_ssao(radius=0.004, bias=0.0005, kernel_size=64)
            except Exception:
                pass
        pl.enable_anti_aliasing("ssaa")

    def update(self, T: dict, model: np.ndarray | None = None, zworld: np.ndarray | None = None,
               local_offsets: bool = True, zlocal: np.ndarray | None = None, dlocal: np.ndarray | None = None,
               shift: np.ndarray | None = None):
        """``dlocal``: raw offset along each facet's local z (``fold_offsets``); ``zlocal``: offset along the facet's
        outward normal (sign from the final flipped state); ``zworld``: added to world z after the transform."""
        pts = self.poly.points
        k = 0
        eff = {}
        for fi, h in self.loc:
            M = T.get(fi)
            n = len(h)
            if M is None:
                pts[k:k + n] = np.nan
            else:
                if model is not None:
                    M = model @ M
                if dlocal is not None:
                    hh = np.c_[h[:, :2], np.full(len(h), dlocal[fi]), h[:, 3]]
                elif zlocal is not None:
                    sgn = -1.0 if self.eng.facets[fi].flipped else 1.0
                    hh = np.c_[h[:, :2], np.full(len(h), sgn * zlocal[fi]), h[:, 3]]
                else:
                    hh = h if local_offsets else np.c_[h[:, :2], np.zeros(len(h)), h[:, 3]]
                pts[k:k + n] = (hh @ M.T)[:, :3]
                add = np.zeros(3)
                if zworld is not None:
                    add[2] += zworld[fi]
                if shift is not None:
                    add += shift[fi]
                pts[k:k + n] += add
                eff[fi] = (M, float(hh[0, 2]), add)
            k += n
        self.poly.points = pts
        if self.strip is not None:
            sp = np.full((4 * len(self.hinges), 3), np.nan)
            gap = 0.0
            for j, (fl, fr, a, b) in enumerate(self.hinges):
                if fl not in eff or fr not in eff:
                    continue
                q = []
                for fi in (fl, fr):
                    M, dz, add = eff[fi]
                    q.append([(M @ np.array([a[0], a[1], dz, 1.0]))[:3] + add, (M @ np.array([b[0], b[1], dz, 1.0]))[:3] + add])
                sp[4 * j:4 * j + 4] = [q[0][0], q[0][1], q[1][1], q[1][0]]
                gap = max(gap, float(np.linalg.norm(q[0][0] - q[1][0])), float(np.linalg.norm(q[0][1] - q[1][1])))
            self.strip.points = sp
            self.hinge_gap = gap
        # outlines: feature/boundary edges of the triangulated per-facet patches
        if self.edges is not None:
            self.pl.remove_actor(self.edges)
        e = self.poly.extract_feature_edges(boundary_edges=True, feature_edges=True, manifold_edges=False,
                                            non_manifold_edges=False, feature_angle=20)
        self.edges = self.pl.add_mesh(e, color=EDGE, line_width=2.2, lighting=False)

    def shot(self):
        self.pl.camera.clipping_range = (0.08, 2.5)     # tight near/far -> depth precision for thin layers
        self.pl.render()                               # camera-only changes do not trigger a redraw
        return self.pl.screenshot(return_img=True)


def fold_frames(params, fps=30, sec_per_fold=1.8, turntable_sec=6.0, window=(1920, 1080), turntable_radius=0.55):
    """Yield (rgb frame, caption) for the fold sequence + final turntable (no text drawn on the frames)."""
    from ..geometry.designs import build
    from ..geometry.kinematics import solve_pose
    from ..model import PaperPlane
    from ..web import services as sv
    plane = PaperPlane(build(sv.full_params(params)))
    eng = plane.engine
    sc = FoldScene(plane, window=window)
    pl = sc.pl
    fsteps = eng.fold_steps()
    n_f = len(fsteps)
    H = step_heights(sv.full_params(params), eng)
    gap = 4e-4
    shape_gap = 1.5e-4
    Hs = shape_heights(eng, plane.pose.T)
    steps = [eng.steps[k] for k in fsteps]
    nfold = int(sec_per_fold * fps * (n_f + 1))
    foc = dist = None
    cache = {}
    solve = lambda q: solve_pose(eng, plane.design.root_pt, links=plane.links, progress=min(q, n_f - 1e-6))  # noqa: E731
    try:
        for k in range(nfold):
            p = (n_f + 1) * k / max(nfold - 1, 1)
            if p <= n_f:
                pose = solve(p)
                i = min(int(p), n_f - 1)
                txt = f"step {i + 1}/{n_f}:  {steps[i].name}  ({steps[i].fold_type} fold)"
            else:
                f0 = min(1.0, p - n_f)
                # offsets settle to the small 3D-shape offsets first (first 30 %), the creases turn afterwards:
                # turning while the flat-stack offsets (several mm) are still applied pulled hinged parts apart
                u = float(np.clip(f0 / 0.3, 0.0, 1.0))
                f = u * u * (3 - 2 * u)                                   # offset blend
                g_ = float(np.clip((f0 - 0.25) / 0.75, 0.0, 1.0))
                g = g_ * g_ * (3 - 2 * g_)                                # crease angles
                ang = {s: 180 + (eng.steps[s].angle - 180) * g for s in fsteps}
                pose = solve_pose(eng, plane.design.root_pt, links=plane.links, angles=ang, progress=n_f)
                txt = "shape it: open the wings, set dihedral and elevators"
            if p <= n_f:        # each layer wraps round its own hinge height (see fold_offsets)
                dl, sh = fold_offsets(eng, solve, H, fsteps, gap, min(p, n_f - 1e-6), cache, T=pose.T)
                sc.update(pose.T, dlocal=dl, shift=sh)
            else:       # shaping: flat-stack offsets blend out, 3D coplanar-group offsets blend in (both local)
                fold_offsets(eng, solve, H, fsteps, gap, n_f - 1e-6, cache)
                c_end = cache[n_f - 1]
                d_end = c_end["s1"] * (c_end["h_post"] + c_end["lift"])
                sgn = np.array([-1.0 if fc.flipped else 1.0 for fc in eng.facets])
                sc.update(pose.T, dlocal=d_end * (1 - f) + sgn * Hs * shape_gap * f)
            # camera: gentle orbit, following the (shrinking) paper so landscape sheets stay in frame
            P_ = sc.poly.points
            P_ = P_[np.isfinite(P_).all(1)]
            cen = 0.5 * (P_.min(0) + P_.max(0))
            diag = float(np.linalg.norm((P_.max(0) - P_.min(0))[:2]))
            foc = cen if foc is None else 0.92 * foc + 0.08 * cen
            dist = max(0.28, 1.45 * diag) if dist is None else 0.92 * dist + 0.08 * max(0.28, 1.45 * diag)
            a = -1.25 + 0.35 * np.sin(np.pi * k / nfold)
            R = dist / np.sqrt(1 + 0.86 ** 2)
            pl.camera_position = [(foc[0] + R * np.cos(a), foc[1] + R * np.sin(a), foc[2] + 0.86 * R), tuple(foc),
                                  (0, 0, 1)]
            yield sc.shot(), txt
        # turntable in the flight frame: final-state stacking heights along each facet's own normal
        sc.table.SetVisibility(False)
        try:
            pl.disable_shadows()
        except Exception:
            pass
        sc.update(plane.pose.T, model=plane.align, zlocal=Hs * shape_gap)
        c = np.nanmean(sc.poly.points, axis=0)
        nt = int(turntable_sec * fps)
        for k in range(nt):
            a = 2 * np.pi * k / nt
            pl.camera_position = [(c[0] + turntable_radius * np.cos(a), c[1] + turntable_radius * np.sin(a),
                                   c[2] + 0.44 * turntable_radius), tuple(c), (0, 0, 1)]
            txt = (f"{plane.mass * 1e3:.2f} g  ·  span {plane.extents()['span'] * 1e3:.0f} mm  ·  "
                   "front of the sheet cream, back blue")
            yield sc.shot(), txt
    finally:
        pl.close()


def render_fold_video_v2(params, name="", out_dir=None, fps=30, sec_per_fold=1.8, turntable_sec=6.0,
                         window=(1920, 1080), progress=None) -> dict:
    import imageio.v2 as imageio
    from ..web import services as sv
    from .overlay import caption
    out_dir = Path(out_dir or sv.PROMO_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"paperfold_fold_v2_{(name or 'design').replace(' ', '_')}_{int(time.time())}.mp4"
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=8)
    n = 0
    title = f"Folding the {name}" if name else "Folding"
    for img, txt in fold_frames(params, fps, sec_per_fold, turntable_sec, window):
        w.append_data(caption(img, title, txt, brand="paperFold"))
        n += 1
        if progress and n % 15 == 0:
            progress(min(0.99, n / 600), txt)
    w.close()
    return {"path": str(path), "frames": n}


def still(params, progress_value: float, out_png: str, window=(1600, 900), **scene_kw):
    """Single test frame at a given fold progress (0..n_folds)."""
    import imageio.v2 as imageio
    from ..geometry.designs import build
    from ..geometry.kinematics import solve_pose
    from ..model import PaperPlane
    from ..web import services as sv
    plane = PaperPlane(build(sv.full_params(params)))
    sc = FoldScene(plane, window=window, **scene_kw)
    n_f = len(plane.engine.fold_steps())
    solve = lambda q: solve_pose(plane.engine, plane.design.root_pt, links=plane.links,  # noqa: E731
                                 progress=min(q, n_f - 1e-6))
    pose = solve(progress_value)
    H = step_heights(sv.full_params(params), plane.engine)
    fs = plane.engine.fold_steps()
    dl, sh = fold_offsets(plane.engine, solve, H, fs, 4e-4, min(progress_value, n_f - 1e-6), {}, T=pose.T)
    sc.update(pose.T, dlocal=dl, shift=sh)
    sc.pl.camera_position = [(0.105 + 0.42 * np.cos(-1.1), 0.14 + 0.42 * np.sin(-1.1), 0.36), (0.105, 0.14, 0.0), (0, 0, 1)]
    imageio.imwrite(out_png, sc.shot())
    sc.pl.close()

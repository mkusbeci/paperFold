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
    fp = [p.buffer(-2e-4) for p in polys]
    h = np.zeros(len(polys), int)
    for a_i, i in enumerate(order):
        best = -1
        for j in order[:a_i]:
            if layers[j] < layers[i] and not fp[i].is_empty and fp[i].intersects(fp[j]) and                     fp[i].intersection(fp[j]).area > 2e-6:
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
               local_offsets: bool = True, zlocal: np.ndarray | None = None):
        pts = self.poly.points
        k = 0
        for fi, h in self.loc:
            M = T.get(fi)
            n = len(h)
            if M is None:
                pts[k:k + n] = np.nan
            else:
                if model is not None:
                    M = model @ M
                if zlocal is not None:
                    sgn = -1.0 if self.eng.facets[fi].flipped else 1.0
                    hh = np.c_[h[:, :2], np.full(len(h), sgn * zlocal[fi]), h[:, 3]]
                else:
                    hh = h if local_offsets else np.c_[h[:, :2], np.zeros(len(h)), h[:, 3]]
                pts[k:k + n] = (hh @ M.T)[:, :3]
                if zworld is not None:
                    pts[k:k + n, 2] += zworld[fi]
            k += n
        self.poly.points = pts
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
    try:
        for k in range(nfold):
            p = (n_f + 1) * k / max(nfold - 1, 1)
            if p <= n_f:
                pose = solve_pose(eng, plane.design.root_pt, links=plane.links, progress=min(p, n_f - 1e-6))
                i = min(int(p), n_f - 1)
                txt = f"step {i + 1}/{n_f}:  {steps[i].name}  ({steps[i].fold_type} fold)"
            else:
                f = min(1.0, p - n_f)
                ang = {s: 180 + (eng.steps[s].angle - 180) * f for s in fsteps}
                pose = solve_pose(eng, plane.design.root_pt, links=plane.links, angles=ang, progress=n_f)
                txt = "shape it: open the wings, set dihedral and elevators"
            done = min(int(p), n_f)                     # folds completed -> stacking of that state
            z = H[fsteps[done - 1]] * gap if done > 0 else np.zeros(len(eng.facets))
            if p <= n_f:
                sc.update(pose.T, zworld=z, local_offsets=False)
            else:       # shaping: flat-sheet offsets blend out, 3D coplanar-group offsets blend in
                sc.update(pose.T, zworld=z * (1 - f), zlocal=Hs * shape_gap * f)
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
    pose = solve_pose(plane.engine, plane.design.root_pt, links=plane.links, progress=min(progress_value, n_f - 1e-6))
    H = step_heights(sv.full_params(params), plane.engine)
    fs = plane.engine.fold_steps()
    done = min(int(progress_value), n_f)
    z = H[fs[done - 1]] * 4e-4 if done > 0 else np.zeros(len(plane.engine.facets))
    sc.update(pose.T, zworld=z, local_offsets=False)
    sc.pl.camera_position = [(0.105 + 0.42 * np.cos(-1.1), 0.14 + 0.42 * np.sin(-1.1), 0.36), (0.105, 0.14, 0.0), (0, 0, 1)]
    imageio.imwrite(out_png, sc.shot())
    sc.pl.close()

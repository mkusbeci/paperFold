"""Variants of the LinkedIn CFD reel (scripts/cfd_reel.py): other scenes and rendering styles, ~10 s each.

    uv run python scripts/cfd_reels.py --variant qcrit|smoke|laser|alpha|versus|pressure|all
                                       [--size 1080x1080] [--stills 2,5,8]

qcrit     Q-criterion vortex cores (iso-surfaces) drawn behind the champion, light studio look, orbit
smoke     smoke-tunnel look: a smoke rake, pulses flowing over the wing and winding into the tip vortices
laser     PIV look: one green laser sheet sweeps from nose to wake, tracer particles with motion streaks
alpha     angle-of-attack sweep 0 -> 16 deg (wind frame, the airplane pitches up), wake planes + CL / CD counter
versus    classic arrow vs champion at the same alpha and speed, split screen, same planes and colour scale
pressure  pressure coefficient on both sides of the paper + a spanwise slice through the CFD cells

All from the RANS solutions in data/cfd (OpenFOAM k-omega SST, 5 m/s, elastic shape). Output:
<promo>/linkedin_cfd_reel/variants/paperfold_cfd_<variant>_<format>.mp4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cfd_reel as cr  # noqa: E402
from paperfold.viz import overlay as ov  # noqa: E402

OUT = cr.PROMO / "linkedin_cfd_reel" / "variants"
TRACK_A = cr.PROMO / "soundtracks" / "05_short_clips_and_reels_A.mp3"
TRACK_B = cr.PROMO / "soundtracks" / "05_short_clips_and_reels_B.mp3"
FPS = 30
P0 = np.array([0.0, 0.0, 0.01])
EY = np.array([0.0, 1.0, 0.0])
REPO = "github.com/mkusbeci/paperFold"


def smooth(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def orbit(c, r, az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.asarray(c) + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


# ------------------------------------------------------------------------------------------------ overlay
def overlay(img, t, title, sub, foot, t_end=8.4, light=False, t_in=0.2):
    im = Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).copy()
    W, H = im.size
    mx, my = int(0.05 * W), int(0.045 * H)
    fg, acc = ((25, 32, 40), (196, 112, 0)) if light else (ov.FG, ov.ACCENT)
    a_in = min(1.0, max(0.0, (t - t_in) / 0.5))
    if a_in > 0:
        top = im.copy()
        if not light:
            ov._band(top, 0, int(0.22 * H), 0.85, 0.0)
            ov._band(top, int(0.86 * H), H, 0.0, 0.85)
        ov.draw_text(top, title, (mx, my, W - mx, my + int(0.08 * H)), int(0.044 * H), fg, bold=True, max_lines=2,
                     shadow=not light)
        ov.draw_text(top, sub, (mx, my + int(0.085 * H), W - mx, my + int(0.15 * H)), int(0.027 * H), acc,
                     max_lines=2, shadow=not light)
        ov.draw_text(top, foot, (mx, int(0.885 * H), W - mx - int(0.16 * W), H - my), int(0.024 * H), fg,
                     valign="bottom", max_lines=2, shadow=not light)
        ov.draw_text(top, "paperFold", (W - mx - int(0.15 * W), H - my - int(0.04 * H), W - mx, H - my),
                     int(0.03 * H), acc, bold=True, align="right", valign="bottom", shadow=not light)
        im = Image.blend(im, top, a_in)
    a_end = min(1.0, max(0.0, (t - t_end) / 0.5))
    if a_end > 0:
        arr = np.asarray(im).astype(np.float32) * 0.28 + np.array([5, 8, 12], np.float32) * 0.72
        card = Image.fromarray(arr.astype(np.uint8))
        ov.draw_text(card, "paperFold", (mx, int(0.30 * H), W - mx, int(0.42 * H)), int(0.085 * H), ov.ACCENT,
                     bold=True, align="center", valign="bottom")
        ov.draw_text(card, "fold engine  ·  paper aeroelasticity  ·  vortex lattice + OpenFOAM RANS  ·  "
                           "6-DOF flight  ·  optimisation",
                     (mx + int(0.04 * W), int(0.45 * H), W - mx - int(0.04 * W), int(0.58 * H)), int(0.032 * H),
                     ov.FG, align="center", max_lines=3)
        ov.draw_text(card, f"open source:  {REPO}", (mx, int(0.62 * H), W - mx, int(0.70 * H)), int(0.036 * H),
                     ov.BLUE, bold=True, align="center", max_lines=1)
        im = Image.blend(im, card, a_end)
    return np.asarray(im)


def label(img, text, box, size, color=ov.FG, align="left"):
    im = Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).copy()
    ov.draw_text(im, text, box, size, color, bold=True, align=align, max_lines=2)
    return np.asarray(im)


def plotter(size, bg=("#05080c", "#18222e")):
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background(bg[0], top=bg[1])
    pl.enable_anti_aliasing("ssaa")
    return pl


def shot(pl):
    pl.render()
    return np.asarray(pl.screenshot(return_img=True))[..., :3]


def add_paper(pl, D, color="#f6f1e4", edge="#8a7f6a", ambient=0.25, diffuse=0.8):
    pl.add_mesh(D["paper"], color=color, specular=0.25, ambient=ambient, diffuse=diffuse)
    pl.add_mesh(D["paper"].extract_feature_edges(25), color=edge, line_width=1.2)


def s_of(points, uh):
    return (np.asarray(points) - P0) @ uh


# ------------------------------------------------------------------------------------------------ scenes
class Scene:
    dur = 10.0
    t_end = 8.4
    music = (TRACK_B, 1.6)
    light = False
    title = sub = foot = ""

    def __init__(self, size):
        self.W, self.H = size

    def render(self, t):           # -> rgb array without text
        raise NotImplementedError

    def frame(self, t):
        return overlay(self.render(t), t, self.title, self.sub, self.foot, self.t_end, self.light)


class QCrit(Scene):
    music = (TRACK_B, 1.6)
    light = True
    title = "The vortex cores behind a paper airplane"
    sub = "RANS CFD of the champion  ·  α = 8°, V = 5 m/s  ·  Q-criterion iso-surfaces"
    foot = "solid: vortex cores (Q·(L/V)² = 3)  ·  glass: weaker swirl (0.45)  ·  red / blue: sense of rotation"

    def __init__(self, size):
        super().__init__(size)
        D = cr.load(cr.case_dir(), qcrit=True)
        self.D = D
        m = D["m"]
        far = m.threshold(0.004, scalars="dist")
        self.iso = []
        for lev, op in ((3.0, 1.0), (0.45, 0.25)):
            c = far.contour([lev], scalars="Q").clean()
            c["s"] = s_of(c.points, D["uh"])
            keep = c.extract_points(c["s"] < 0.62, adjacent_cells=False).extract_surface(algorithm=None)
            # drop specks: tiny connected pieces
            keep = keep.connectivity("all")
            rid = np.asarray(keep.cell_data["RegionId"])
            ids, cnt = np.unique(rid, return_counts=True)
            keep = keep.extract_cells(np.isin(rid, ids[cnt > 60]))
            keep = keep.extract_surface(algorithm=None).smooth(n_iter=30)
            keep["s"] = s_of(keep.points, D["uh"])
            self.iso.append((keep, op))
        pl = plotter(size, ("#eef2f6", "#cfd9e4"))
        pl.enable_depth_peeling(number_of_peels=6)
        add_paper(pl, D, color="#fffdf6", edge="#47423a", ambient=0.3)
        self.pl, self.dyn = pl, []

    def render(self, t):
        pl, D = self.pl, self.D
        for a in self.dyn:
            pl.remove_actor(a)
        self.dyn = []
        s_rev = -0.02 + 0.17 * t
        for iso, op in self.iso:
            part = iso.clip_scalar(scalars="s", value=s_rev, invert=True)
            if part.n_points:
                self.dyn.append(pl.add_mesh(part, scalars="ws", cmap="RdBu_r", clim=(-4, 4), opacity=op,
                                            smooth_shading=True, specular=0.4, show_scalar_bar=False))
        u = smooth(t / 8.4)
        c = np.array([0.14 + 0.12 * smooth(t / 5), 0, 0.02])
        pos = orbit(c, 0.68 + 0.14 * u, 210 + 240 * u, 30 - 8 * np.sin(np.pi * u))
        pl.camera_position = [tuple(pos), tuple(c), (0, 0, 1)]
        pl.camera.view_angle = 30
        return shot(pl)


class Smoke(Scene):
    music = (TRACK_A, 2.0)
    title = "Smoke tunnel – in the computer"
    sub = "RANS CFD of the study champion  ·  α = 8°, V = 5 m/s  ·  ≈40× slow motion"
    foot = "smoke lines from a rake ahead of the wing  ·  near the tips they are drawn into the two vortices"
    SLOW = 40.0
    PERIOD = 0.012                 # physical seconds between brightness pulses

    def __init__(self, size):
        super().__init__(size)
        D = cr.load(cr.case_dir())
        self.D = D
        m, uh = D["m"], D["uh"]
        en = np.cross(uh, EY)
        seeds = [P0 + uh * (-0.06) + EY * y + en * 0.004 for y in np.linspace(-0.12, 0.12, 25)]
        sl = m.slice(normal=uh, origin=P0 + uh * 0.19)
        for sgn in (-1, 1):            # streams released right next to the two cores
            w = np.where(np.sign(sl.points[:, 1]) == sgn, np.abs(sl["ws"]), 0.0)
            core = sl.points[np.argmax(w)]
            for r in (0.005, 0.010):
                for th in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                    seeds.append(core + r * (np.cos(th) * EY + np.sin(th) * en))
        st = m.streamlines_from_source(pv.PolyData(np.array(seeds)), vectors="U", max_length=1.0,
                                       max_steps=8000, integration_direction="forward",
                                       initial_step_length=0.1, terminal_speed=1e-3)
        n_rake = 25
        st.cell_data["core"] = (np.asarray(st.cell_data["SeedIds"]) >= n_rake).astype(float)
        st = st.cell_data_to_point_data(pass_cell_data=False)
        # rake lines start at the rake; core streams appear when the rake smoke reaches the trailing edge
        tau = np.asarray(st["IntegrationTime"]).copy()
        tau[np.asarray(st.point_data["core"]) > 0.5] += 0.19 / D["V"] + 0.012
        st["tau"] = tau
        self.st = st.tube(radius=0.0006, n_sides=6)
        self.tau_t = np.asarray(self.st["tau"])
        self.s_t = s_of(self.st.points, uh)
        pl = plotter(size, ("#020306", "#0d1520"))
        pl.enable_depth_peeling(number_of_peels=6)
        add_paper(pl, D, color="#e9e4d6", edge="#6f6656", ambient=0.3)
        self.actor = None
        self.pl = pl

    def render(self, t):
        pl = self.pl
        tp = min(t, 8.3) / self.SLOW                           # physical time since the smoke was switched on
        front = np.clip((tp - self.tau_t) / 0.002, 0, 1)       # smoke front advancing from the rake
        pulse = 0.72 + 0.28 * np.cos(2 * np.pi * (self.tau_t - tp) / self.PERIOD)
        fade = np.clip((0.75 - self.s_t) / 0.2, 0, 1)
        self.st["b"] = front * pulse * fade
        if self.actor is not None:
            pl.remove_actor(self.actor)
        self.actor = pl.add_mesh(self.st, scalars="b", cmap="bone", clim=(0, 1),
                                 opacity=[0.0, 0.3, 0.6, 0.85, 1.0], lighting=False, show_scalar_bar=False)
        u_ = smooth(t / 8.4)
        c = np.array([0.17 + 0.08 * u_, 0, 0.02])
        pos = orbit(c, 0.62 - 0.04 * u_, 228 + 80 * u_, 52 - 14 * u_)
        pl.camera_position = [tuple(pos), tuple(c), (0, 0, 1)]
        pl.camera.view_angle = 32
        return shot(pl)


class Laser(Scene):
    music = (TRACK_B, 40.0)
    title = "A laser sheet through the wake of a paper airplane"
    sub = "RANS CFD of the champion, shown like a PIV experiment  ·  α 8°, 5 m/s"
    foot = "tracer particles lit by the sheet, streaks = their motion across the sheet  ·  the swirl is the tip " \
           "vortex pair"

    def __init__(self, size):
        super().__init__(size)
        D = cr.load(cr.case_dir())
        self.D = D
        uh = D["uh"]
        self.en = np.cross(uh, EY)
        rng = np.random.default_rng(3)
        n = 9000
        self.yy = rng.uniform(-0.16, 0.16, n)
        self.nn = rng.uniform(-0.09, 0.12, n)
        pl = plotter(size, ("#010203", "#070b10"))
        pl.add_mesh(D["paper"], color="#bdb7a8", ambient=0.12, diffuse=0.55, specular=0.1)
        pl.add_mesh(D["paper"].extract_feature_edges(25), color="#4a463e", line_width=1.0)
        self.pl, self.dyn = pl, []

    @staticmethod
    def sheet_s(t):
        keys = [(0.0, -0.06), (1.2, 0.0), (4.4, 0.19), (6.0, 0.25), (8.3, 0.45)]
        for (t0, s0), (t1, s1) in zip(keys, keys[1:]):
            if t <= t1:
                return s0 + (s1 - s0) * smooth((t - t0) / (t1 - t0))
        return keys[-1][1]

    def render(self, t):
        pl, D = self.pl, self.D
        uh, en = D["uh"], self.en
        for a in self.dyn:
            pl.remove_actor(a)
        self.dyn = []
        s = self.sheet_s(min(t, 8.3))
        o = P0 + uh * s
        pts = o + np.outer(self.yy, EY) + np.outer(self.nn, en)
        smp = pv.PolyData(pts).sample(D["m"])
        ok = (np.asarray(smp["vtkValidPointMask"]) > 0) & (np.asarray(smp["dist"]) > 0.0015)
        up = np.asarray(smp["up"])[ok]
        vin = np.outer(up @ EY, EY) + np.outer(up @ en, en)
        p1 = pts[ok]
        p0 = p1 - vin * 0.012                                   # 1 m/s -> 12 mm streak
        mag = np.linalg.norm(vin, axis=1) / D["V"]
        nseg = len(p1)
        xyz = np.empty((2 * nseg, 3))
        xyz[0::2], xyz[1::2] = p0, p1
        lines = np.hstack([np.full((nseg, 1), 2), np.arange(2 * nseg).reshape(-1, 2)]).ravel()
        seg = pv.PolyData(xyz, lines=lines)
        seg["b"] = np.repeat(np.clip(0.35 + 4 * mag, 0, 1), 2)
        self.dyn.append(pl.add_mesh(seg, scalars="b", cmap=_green(), clim=(0, 1),
                                    line_width=1.6, lighting=False, show_scalar_bar=False))
        dots = pv.PolyData(p1[mag > 0.02])
        if dots.n_points:
            self.dyn.append(pl.add_mesh(dots, color="#c8ffb8", point_size=2.2, lighting=False))
        # the sheet glow and where it hits the paper
        c = [o + a * EY + b * en for a, b in ((-0.17, -0.10), (0.17, -0.10), (0.17, 0.13), (-0.17, 0.13))]
        self.dyn.append(pl.add_mesh(pv.PolyData(np.array(c), faces=[4, 0, 1, 2, 3]), color="#3dff5a", opacity=0.05,
                                    lighting=False))
        cut = D["paper"].slice(normal=uh, origin=o)
        if cut.n_points:
            self.dyn.append(pl.add_mesh(cut, color="#b9ffad", line_width=4, lighting=False))
        u = smooth(t / 8.3)
        cf = np.array([0.06 + 0.5 * o[0], 0.0, 0.015])
        pos = orbit(cf, 0.46 + 0.16 * u, 318 + 4 * u, 24 - 4 * u)
        pl.camera_position = [tuple(pos), tuple(cf), (0, 0, 1)]
        pl.camera.view_angle = 32
        return shot(pl)


def _green():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("laser", ["#0b3d12", "#2fd14a", "#d6ffcc"])


class Alpha(Scene):
    music = (TRACK_A, 9.4)
    title = "More lift, stronger tip vortices"
    sub = "RANS CFD of the champion  ·  α 0° → 16°, 5 m/s  ·  air flows left to right"
    foot = "wake planes behind the airplane  ·  red / blue: streamwise vorticity  ·  arrows: swirl of the air"
    ALPHAS = (0.0, 4.0, 8.0, 12.0, 16.0)
    HOLD, FADE = 1.2, 0.6
    STATIONS = (0.21, 0.29, 0.38, 0.48, 0.60)

    def __init__(self, size):
        super().__init__(size)
        self.states = []
        for a in self.ALPHAS:
            run = cr.find_run(cr.DESIGN, a)
            D = cr.load(Path(run["case_dir"]))
            pl = plotter(size)
            pl.enable_depth_peeling(number_of_peels=8)
            cg = np.array(D["meta"]["case"]["ref"]["cg"])
            rot = lambda g: g.rotate_y(a, point=cg, inplace=False)          # noqa: E731  wind frame
            paper = rot(D["paper"])
            pl.add_mesh(paper, color="#f6f1e4", specular=0.25, ambient=0.25)
            pl.add_mesh(paper.extract_feature_edges(25), color="#8a7f6a", line_width=1.2)
            R = cr.Reel.__new__(cr.Reel)          # reuse the plane sampler of the main reel
            R.D = D
            R.ey, R.en = EY, np.cross(D["uh"], EY)
            R.p0 = P0
            ny, nn = 150, 100
            yy, zz = np.meshgrid(np.linspace(*cr.PATCH_Y, ny), np.linspace(*cr.PATCH_N, nn), indexing="ij")
            R.loc = yy[..., None] * R.ey + zz[..., None] * R.en
            R.grid_shape = (ny, nn)
            ay, an = np.meshgrid(np.linspace(cr.PATCH_Y[0] + 0.01, cr.PATCH_Y[1] - 0.01, 19),
                                 np.linspace(cr.PATCH_N[0] + 0.01, cr.PATCH_N[1] - 0.01, 13), indexing="ij")
            R.aloc = ay[..., None] * R.ey + an[..., None] * R.en
            R.arrow = pv.Arrow(tip_length=0.35, tip_radius=0.12, shaft_radius=0.035)
            tf = np.clip(np.abs(np.linspace(-1, 1, 41)) ** 0.9 * 1.25 - 0.08, 0, 0.95)
            for s in self.STATIONS:
                smp, origin, arrows = R.plane(s)
                pl.add_mesh(rot(smp), scalars="ws", cmap="RdBu_r", clim=(-cr.WS_LIM, cr.WS_LIM), opacity=tf,
                            show_scalar_bar=False, lighting=False)
                if arrows is not None:
                    pl.add_mesh(rot(arrows), color="#eef4fa", opacity=0.7, lighting=False)
                c = [origin + p * R.ey + q * R.en for p, q in ((cr.PATCH_Y[0], cr.PATCH_N[0]),
                                                               (cr.PATCH_Y[1], cr.PATCH_N[0]),
                                                               (cr.PATCH_Y[1], cr.PATCH_N[1]),
                                                               (cr.PATCH_Y[0], cr.PATCH_N[1]))]
                pl.add_mesh(rot(pv.lines_from_points(np.array(c + [c[0]]))), color="#9cc9ff", opacity=0.35,
                            line_width=1.4)
            cfd = run["cfd"]
            self.states.append(dict(pl=pl, alpha=a, CL=cfd["CL"], CD=cfd["CD"]))
            print("alpha state", a, flush=True)

    def state_at(self, t):
        per = self.HOLD + self.FADE
        k = int(t // per)
        if k >= len(self.states) - 1:
            return len(self.states) - 1, None, 0.0
        f = (t - k * per - self.HOLD) / self.FADE
        return k, k + 1, smooth(f) if f > 0 else 0.0

    def cam(self, pl, t):
        u = smooth(t / 8.4)
        c = np.array([0.22, 0.0, 0.03])
        pl.camera_position = [tuple(orbit(c, 0.84, 258 + 42 * u, 18)), tuple(c), (0, 0, 1)]
        pl.camera.view_angle = 30

    def render(self, t):
        k, k2, f = self.state_at(t)
        S = self.states[k]
        self.cam(S["pl"], t)
        img = shot(S["pl"]).astype(np.float32)
        vals = {x: S[x] for x in ("alpha", "CL", "CD")}
        if k2 is not None and f > 0:
            S2 = self.states[k2]
            self.cam(S2["pl"], t)
            img = (1 - f) * img + f * shot(S2["pl"]).astype(np.float32)
            if f >= 0.5:            # the counter shows only computed RANS points (no interpolated values)
                vals = {x: S2[x] for x in ("alpha", "CL", "CD")}
        img = img.astype(np.uint8)
        W, H = self.W, self.H
        txt = f"α = {vals['alpha']:4.1f}°    CL = {vals['CL']:+.2f}    CD = {vals['CD']:.3f}"
        return label(img, txt, (int(0.05 * W), int(0.215 * H), int(0.95 * W), int(0.27 * H)), int(0.036 * H),
                     ov.FG)


class Versus(Scene):
    music = (TRACK_B, 80.0)
    title = "Classic dart vs the optimised paper airplane"
    sub = "RANS CFD, same speed and angle of attack (5 m/s, α 8°), same colour scale"
    foot = "red / blue: streamwise vorticity  ·  more lift, stronger tip vortices  ·  in flight: 9.9 m vs 16.2 m"

    def __init__(self, size):
        super().__init__(size)
        W, H = size
        self.split = "h" if W > H else "v"            # wide: side by side, square: stacked
        if self.split == "v":
            self.boxes = [(0, int(0.16 * H), W, int(0.52 * H)), (0, int(0.525 * H), W, int(0.885 * H))]
        else:
            self.boxes = [(0, int(0.18 * H), W // 2 - 2, int(0.87 * H)), (W // 2 + 2, int(0.18 * H), W, int(0.87 * H))]
        self.reels = []
        for (x0, y0, x1, y1), (design, name) in zip(self.boxes, ((463, "classic arrow"),
                                                                 (cr.DESIGN, "paperFold champion"))):
            run = cr.find_run(design, 8.0)
            D = cr.load(Path(run["case_dir"]))
            R = cr.Reel(D, (x1 - x0, y1 - y0))
            R.cam = self._cam_v if self.split == "v" else self._cam_h
            cfd = run["cfd"]
            self.reels.append((R, f"{name}  ·  CL {cfd['CL']:.2f}  ·  L/D {cfd['CL'] / cfd['CD']:.1f}"))

    @staticmethod
    def _cam_v(t):
        u = smooth(min(t, cr.T_STOP) / cr.T_STOP)
        c = np.array([0.15 + 0.11 * u, 0.0, 0.015])
        return orbit(c, 0.46 + 0.04 * u, 232 + 66 * u, 24), c, 30

    @staticmethod
    def _cam_h(t):
        u = smooth(min(t, cr.T_STOP) / cr.T_STOP)
        c = np.array([0.12 + 0.12 * u, 0.0, 0.015])
        return orbit(c, 0.62 + 0.06 * u, 222 + 80 * u, 26), c, 30

    def render(self, t):
        W, H = self.W, self.H
        g = np.linspace(0, 1, H)[:, None, None]
        out = (np.array([5, 8, 12], float) * (1 - g) + np.array([24, 34, 46], float) * g)
        out = np.repeat(out, W, axis=1).astype(np.uint8)
        for k, ((R, lab), (x0, y0, x1, y1)) in enumerate(zip(self.reels, self.boxes)):
            img = R.frame(t, overlay=False)
            pw, ph = x1 - x0, y1 - y0
            img = label(img, lab, (int(0.04 * pw), int(0.05 * ph), int(0.96 * pw), int(0.05 * ph) + int(0.12 * ph)),
                        int(0.075 * ph) if self.split == "v" else int(0.04 * ph), ov.BLUE if k == 0 else ov.ACCENT)
            out[y0:y1, x0:x1] = img
        return out


class Pressure(Scene):
    music = (TRACK_A, 5.0)
    title = "Where the lift comes from"
    sub = "RANS CFD of the champion  ·  α = 8°, V = 5 m/s  ·  pressure coefficient Cp"
    foot = "blue: suction on top  ·  red: pressure underneath  ·  the moving slice shows every CFD cell"

    def __init__(self, size):
        super().__init__(size)
        D = cr.load(cr.case_dir())
        self.D = D
        import final_video as fv
        raw = pv.read(str(fv._ensure_internal_vtk(Path(cr.case_dir()))))
        raw = raw.clip_box([-0.05, 0.26, -0.16, 0.16, -0.045, 0.065], invert=False)
        raw.cell_data["Cp"] = np.asarray(raw.cell_data["p"]) / (0.5 * D["V"] ** 2)
        self.raw = raw
        pl = plotter(size, ("#05080c", "#1a2533"))
        self.clim = (-0.5, 0.5)
        for sd in D["sides"]:      # each baffle side, pushed 0.3 mm into its own fluid (patch normals point out)
            sd = sd.compute_normals(cell_normals=False, point_normals=True, auto_orient_normals=False,
                                    consistent_normals=False, split_vertices=False)
            sd.points = sd.points - 0.0003 * sd["Normals"]
            pl.add_mesh(sd, scalars="Cp", cmap="coolwarm", clim=self.clim, show_scalar_bar=False,
                        smooth_shading=True, specular=0.2, ambient=0.2)
        pl.add_mesh(D["paper"].extract_feature_edges(25), color="#1a1a1a", line_width=1.0)
        self.pl, self.dyn = pl, []

    def render(self, t):
        pl = self.pl
        for a in self.dyn:
            pl.remove_actor(a)
        self.dyn = []
        y = -0.12 + 0.24 * smooth((t - 0.6) / 5.4)
        a_sl = min(1.0, max(0.0, (t - 0.4) / 0.4)) * min(1.0, max(0.0, (6.4 - t) / 0.5))
        if a_sl > 0.01:
            sl = self.raw.slice(normal="y", origin=(0, y, 0))
            if sl.n_cells:
                self.dyn.append(pl.add_mesh(sl, scalars="Cp", cmap="coolwarm", clim=self.clim, opacity=0.88 * a_sl,
                                            show_edges=True, edge_color="#0d1218", line_width=0.4,
                                            show_scalar_bar=False, lighting=False))
        u = smooth((t - 6.0) / 2.4)
        c = np.array([0.095, 0.0, 0.01])
        az = 232 + 40 * smooth(t / 8.4)
        el = 30 - 66 * u
        pl.camera_position = [tuple(orbit(c, 0.44, az, el)), tuple(c), (0, 0, 1)]
        pl.camera.view_angle = 30
        img = shot(pl)
        # small colour legend
        W, H = self.W, self.H
        x0, y0, w, h = int(0.05 * W), int(0.78 * H), int(0.30 * W), int(0.018 * H)
        import matplotlib
        cm = matplotlib.colormaps["coolwarm"]
        bar = (np.array([cm(v)[:3] for v in np.linspace(0, 1, w)]) * 255).astype(np.uint8)
        img = img.copy()
        img[y0:y0 + h, x0:x0 + w] = bar[None, :, :]
        img = label(img, f"Cp {self.clim[0]:+.1f}", (x0, y0 + h + 4, x0 + w // 2, y0 + h + int(0.04 * H)),
                    int(0.022 * H))
        img = label(img, f"{self.clim[1]:+.1f}", (x0 + w // 2, y0 + h + 4, x0 + w, y0 + h + int(0.04 * H)),
                    int(0.022 * H), align="right")
        return img


VARIANTS = {"qcrit": QCrit, "smoke": Smoke, "laser": Laser, "alpha": Alpha, "versus": Versus, "pressure": Pressure}


def render_video(name, sc: Scene, out: Path, tag: str):
    silent = out / f"_silent_{name}_{tag}.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{sc.W}x{sc.H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                            "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)],
                           stdin=subprocess.PIPE)
    n = int(sc.dur * FPS)
    for i in range(n):
        enc.stdin.write(np.ascontiguousarray(sc.frame(i / FPS)).tobytes())
        if i % 60 == 0:
            print(f"{name}: frame {i}/{n}", flush=True)
    enc.stdin.close()
    enc.wait()
    final = out / f"paperfold_cfd_{name}_{tag}.mp4"
    track, off = sc.music
    d = sc.dur
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-ss", str(off), "-i", str(track),
                    "-filter_complex", f"[1:a]atrim=0:{d},asetpts=PTS-STARTPTS,afade=t=in:d=0.3,"
                                       f"afade=t=out:st={d - 1.6}:d=1.6,volume=0.9[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    silent.unlink()
    print("wrote", final, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="all")
    ap.add_argument("--size", default="1080x1080")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stills", default="")
    a = ap.parse_args()
    size = tuple(int(x) for x in a.size.split("x"))
    tag = "square" if size[0] == size[1] else ("wide" if size[0] > size[1] else "portrait")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(VARIANTS) if a.variant == "all" else a.variant.split(",")
    for name in names:
        sc = VARIANTS[name](size)
        if a.stills:
            for t in (float(x) for x in a.stills.split(",")):
                Image.fromarray(sc.frame(t)).save(out / f"still_{name}_{tag}_{t:05.2f}.png")
            print("stills", name, flush=True)
        else:
            render_video(name, sc, out, tag)
        sc.__dict__.clear()


if __name__ == "__main__":
    main()

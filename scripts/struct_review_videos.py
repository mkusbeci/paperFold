"""Review videos for the structural model review (v1 vs v2 vs v2b), 1920x1080, captions, no music.

    uv run python scripts/struct_review_videos.py [--only 1,2,3,4,5,6] [--stills]

1 benchmarks        V-section (membrane), folded strip (layer coupling), cantilever plate (bending element)
2 layers            how v2 models stacked layers: physical offsets, contact couplings, opening contacts in flight
3 deformation       v1 / v2 / v2b deformed shapes, speed sweep 3 -> 9 m/s at alpha 8, CL / Cm / static margin
4 modes             first mode shapes and frequencies, v1 / v2 / v2b
5 bench test        the proposed measurement: clamp the keel, small weight at the trailing-edge tip
6 rans and flights  RANS polars on v1 / v2 / v2b shapes and the RANS-anchored throws (needs flights_*.json)
Output: OneDrive archive/human_in_the_loop/07_structural_model_review/NN_*.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paperfold.viz import overlay as ov  # noqa: E402

OUT = Path(r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\07_structural_model_review")
W, H, FPS = 1920, 1080, 30
TOP, BOT = 150, 950                  # panel band
MODELS = [("v1", "v1 (current)", "membrane ×0.01 · glued layers · D ×10"),
          ("v2", "v2 (frictionless layers)", "full membrane · contact · measured D"),
          ("v2b", "v2b (bonded layers)", "full membrane · no slip · measured D")]
DESIGNS = {591: "champion (Nakamura lock, 591)", 463: "classic arrow (463)"}


def smooth(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


# ------------------------------------------------------------------------------------------- framing
class Video:
    def __init__(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / f"{name}.mp4"
        self.p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                   f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                   "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                                  stdin=subprocess.PIPE)
        self.n = 0
        self.stills = None

    def add(self, img, repeat=1):
        b = np.ascontiguousarray(img[..., :3]).astype(np.uint8).tobytes()
        for _ in range(repeat):
            self.p.stdin.write(b)
            self.n += 1
        if self.stills is not None and self.n % (4 * FPS) < repeat:
            Image.fromarray(img).save(self.stills / f"{self.path.stem}_{self.n // FPS:03d}.png")

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        print("wrote", self.path, f"{self.n / FPS:.1f} s", flush=True)


def canvas():
    g = np.linspace(0, 1, H)[:, None, None]
    a = np.array([7, 10, 14], float) * (1 - g) + np.array([22, 31, 42], float) * g
    return np.repeat(a, W, axis=1).astype(np.uint8)


def frame(panels, labels, title, sub="", foot="", label_cols=None):
    img = canvas()
    n = len(panels)
    pw = W // n
    for i, p in enumerate(panels):
        x0 = i * pw
        img[TOP:TOP + p.shape[0], x0:x0 + p.shape[1]] = p[..., :3]
    im = Image.fromarray(img)
    ov.draw_text(im, title, (50, 22, W - 50, 80), 40, ov.FG, bold=True, max_lines=1)
    if sub:
        ov.draw_text(im, sub, (50, 84, W - 50, 140), 26, ov.ACCENT, max_lines=2)
    for i, lab in enumerate(labels):
        col = (label_cols or [ov.FG] * n)[i]
        ov.draw_text(im, lab, (i * pw + 24, TOP + 12, (i + 1) * pw - 24, TOP + 150), 24, col, bold=False,
                     max_lines=5)
    if foot:
        ov.draw_text(im, foot, (50, BOT + 18, W - 50, H - 20), 25, ov.FG, max_lines=3)
    return np.asarray(im)


def card(title, sub, sec, v: Video):
    img = ov.card(W, H, title, sub)
    v.add(img, int(sec * FPS))


class Panel:
    def __init__(self, w, h=BOT - TOP):
        self.pl = pv.Plotter(off_screen=True, window_size=(w, h))
        self.pl.set_background("#0b1016", top="#1b2633")
        self.pl.enable_anti_aliasing("ssaa")

    def shot(self, items, cam):
        pl = self.pl
        pl.clear_actors()
        for mesh, kw in items:
            pl.add_mesh(mesh, **kw)
        pos, foc, va = cam
        pl.camera_position = [tuple(pos), tuple(foc), (0, 0, 1)]
        pl.camera.view_angle = va
        pl.render()
        return np.asarray(pl.screenshot(return_img=True))


def surf(X, F):
    return pv.PolyData(X, np.c_[np.full(len(F), 3), F].ravel())


def orbit(c, r, az, el):
    az, el = np.radians(az), np.radians(el)
    return np.asarray(c) + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def defl_kw(clim, bar=False):
    kw = dict(scalars="u", cmap="inferno", clim=clim, smooth_shading=True, show_scalar_bar=bar)
    if bar:
        kw["scalar_bar_args"] = {"title": "|u| mm", "color": "white", "vertical": True, "position_x": 0.86,
                                 "position_y": 0.08, "height": 0.45, "title_font_size": 14, "label_font_size": 12}
    return kw


# ------------------------------------------------------------------------------------------- 1 benchmarks
def video_benchmarks(stills):
    import struct_bench as sb
    from paperfold.structure.shell import PaperShell
    v = Video("01_benchmarks_why_v1_is_wrong")
    v.stills = stills
    card("Structural model review – benchmarks", "Three tests with analytic answers: what the current model (v1) gets "
         "wrong, and the new model (v2)", 3.0, v)
    pw = W // 3
    # ---- B3 V-section
    h = 0.004
    res = {}
    for key, cfg in (("v1", dict(membrane_factor=0.01)), ("v2", dict(membrane_factor=1.0))):
        V2, F = sb.rect_mesh(0.1, 0.04, h, x_lines=(0.0,), y_lines=(0.02,), x0=-sb.CLAMP)
        g = np.radians(30)
        x, s = V2[:, 0], V2[:, 1] - 0.02
        V3 = np.c_[x, s * np.cos(g), np.abs(s) * np.sin(g)]
        facet = (V2[F].mean(1)[:, 1] > 0.02).astype(int)
        crease = sb.edges_on(V2, F, lambda p: abs(p[1] - 0.02) < 1e-12)
        sh = sb.make_shell(sb._Plane(sb._Mesh(V2, V3, F, crease, facet)), cfg)
        tip = np.where((x > 0.1 - 1e-9) & (np.abs(s) < 1e-9))[0]
        f = np.zeros((len(V2), 3))
        f[tip, 2] = 1e-3 / len(tip)
        U = sb.linear_solve(sh, np.where(x < 1e-9)[0], f)
        res[key] = (sh.X0, F, U, U[tip, 2].mean())
    X0, F, _, _ = res["v2"]
    I = sb.T * 0.02 ** 3 * np.sin(np.radians(30)) ** 2 / 6
    xx = np.clip(X0[:, 0], 0, None)
    w_beam = 1e-3 * xx ** 2 * (3 * 0.1 - xx) / (6 * sb.E * I)
    Ub = np.c_[np.zeros((len(X0), 2)), w_beam]
    wa = w_beam.max()
    disp = 0.03 / wa                                   # analytic tip shown as 30 mm
    panels = [Panel(pw) for _ in range(3)]
    cases = [("v1", res["v1"][2], res["v1"][3] / wa), ("v2", res["v2"][2], res["v2"][3] / wa), ("beam", Ub, 1.0)]
    for k in range(int(9 * FPS)):
        t = k / FPS
        lam = smooth(t / 2.5)
        cam = (orbit((0.05, 0, 0.0), 0.31, 235 + 20 * smooth(t / 9), 22), (0.05, 0, -0.005), 30)
        imgs = []
        for (key, U, ratio), P in zip(cases, panels):
            sc = disp / (ratio if key == "v1" else 1.0)   # v1 drawn at 1/83 of the scale, else it leaves the frame
            m = surf(X0 + lam * sc * U, F)
            m["u"] = np.linalg.norm(U, axis=1) * sc * 1e3
            imgs.append(P.shot([(surf(X0, F), dict(color="#7d8a97", opacity=0.25)),
                                (m, defl_kw((0, 30)))], cam))
        labs = [f"v1 – membrane ×0.01\ntip deflection = {res['v1'][3] / wa:.0f} × beam theory\n(drawn at 1/{res['v1'][3] / wa:.0f} "
                f"of the scale)", f"v2 – full membrane\ntip deflection = {res['v2'][3] / wa:.2f} × beam theory",
                "beam theory\nw = P L³ / 3 E I,  I = t b³ sin²γ / 6"]
        v.add(frame(imgs, labs, "1 · V-section cantilever: stiffness from in-plane (membrane) action",
                    "two 20 mm paper plates joined by a crease, 30° each side, 1 mN at the tip – like keel + wing "
                    "or a folded wing root",
                    "A folded section is stiff because bending it stretches the paper in-plane. v1 scales the membrane "
                    "by 0.01 (for Newton convergence) and comes out ~90× too flexible; v1 then multiplies D by 10 "
                    "everywhere – two errors that partly cancel.", [ov.BLUE, ov.ACCENT, ov.FG]))
    # ---- B2 folded strip
    L = 0.1
    V2, F = sb.rect_mesh(2 * L + sb.CLAMP, 0.02, h, x_lines=(0.0, L, 2 * L), x0=-sb.CLAMP)
    x = V2[:, 0]
    X3 = np.where(x <= L + 1e-12, x, 2 * L - x)
    lh = np.where(x < L - 1e-12, 0.0, np.where(x > L + 1e-12, 1.0, 0.5))
    facet = (V2[F].mean(1)[:, 0] > L).astype(int)
    crease = sb.edges_on(V2, F, lambda p: abs(p[0] - L) < 1e-12)
    out = {}
    for key, cfg in (("v1", dict(membrane_factor=0.01)),
                     ("v2", dict(membrane_factor=1.0, layers="contact", offsets=True)),
                     ("v2b", dict(membrane_factor=1.0, layers="bonded", offsets=True, contact_factor=1e3))):
        plane = sb._Plane(sb._Mesh(V2, np.c_[X3, V2[:, 1], np.zeros(len(V2))], F, crease, facet),
                          {"tri_key": facet.copy(), "vert_offset": np.c_[np.zeros((len(V2), 2)), lh]})
        sh = sb.make_shell(plane, cfg)
        tip = np.where(np.abs(x - L) < 1e-9)[0]
        f = np.zeros((len(V2), 3))
        f[tip, 2] = 1e-3 / len(tip)
        U = sb.linear_solve(sh, np.where((x < 1e-9) | (x > 2 * L - 1e-9))[0], f)
        w1 = 1e-3 * L ** 3 / (3 * sb.D1 * 0.02)
        Xd = np.c_[X3, V2[:, 1], lh * 0.004]                  # layers drawn 4 mm apart so both are visible
        out[key] = (Xd, U, w1 / U[tip, 2].mean())
    for k in range(int(9 * FPS)):
        t = k / FPS
        lam = smooth(t / 2.5)
        cam = (orbit((0.05, 0.01, 0.0), 0.30, 240 + 25 * smooth(t / 9), 24), (0.05, 0.01, 0.0), 30)
        imgs = []
        for key, P in zip(("v1", "v2", "v2b"), panels):
            Xd, U, de = out[key]
            sc = 0.02 / (1e-3 * L ** 3 / (3 * sb.D1 * 0.02) / 4.57)
            m = surf(Xd + lam * sc * U, F)
            m["u"] = np.linalg.norm(U, axis=1) * sc * 1e3
            imgs.append(P.shot([(m, defl_kw((0, 25)))], cam))
        labs = ["v1 – coincident layers glued to flat triangles\nD_eff = 5.9 / 3.5 / 2.6 D\nat 8 / 4 / 2 mm mesh (locking)",
                f"v2 – physical offsets, frictionless contact\nD_eff = {out['v2'][2]:.2f} D  (analytic 4.57 D)",
                f"v2b – bonded layers (no slip)\nD_eff = {out['v2b'][2]:.2f} D  (laminate 8 D)"]
        v.add(frame(imgs, labs, "2 · Strip folded in half: how stacked layers work together",
                    "two layers joined by the crease at the tip, both roots clamped, 1 mN at the crease "
                    "(layers drawn 4 mm apart)",
                    "Bounds: free slip 2 D, crease-connected 4.57 D, laminate 8 D. v1's ties pin each node to the "
                    "other layer's flat triangles: the stiffness depends on the mesh, not on physics. v2 couples the "
                    "layers only normally, on a curvature-exact fit – mesh independent.", [ov.BLUE, ov.ACCENT, ov.FG]))
    card("Bending element: fine", "cantilever plate (one layer): 1.2 / 1.01 / 1.04 × plate theory at 8 / 4 / 2 mm "
         "mesh, same in v1 and v2 – the planes use 8 mm (5 mm checked: within 2 %)", 3.5, v)
    v.close()


# ------------------------------------------------------------------------------------------- shared plane data
_cache = {}


def plane_models(did):
    """{model: (am, modal)} for a design (cached)."""
    if did in _cache:
        return _cache[did]
    from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic
    from paperfold.model import PaperPlane
    from paperfold.surrogate import db
    params = db.get_design(did)["params"]
    out = {}
    for key, _, _ in MODELS:
        plane = PaperPlane.from_params(params)
        am = AeroelasticModel(plane, shell_kwargs={"model": key})
        out[key] = (am, ModalAeroelastic(am, n_modes=12))
        print("model", did, key, flush=True)
    _cache[did] = out
    return out


def cam_for(X, t, az0=228, daz=40, el=26, r=1.0, aspect=0.8):
    """Camera that fits the whole plane: distance from the bounding radius and the panel's narrower field of view."""
    c = 0.5 * (X.min(0) + X.max(0))
    R = 0.5 * np.linalg.norm(np.ptp(X, axis=0))
    half = np.arctan(np.tan(np.radians(15)) * min(1.0, aspect))
    return (orbit(c, r * 1.08 * R / np.sin(half), az0 + daz * t, el), c, 30)


# ------------------------------------------------------------------------------------------- 2 layers
def video_layers(stills, did=591):
    from paperfold.aero.vlm import FlowCondition
    v = Video("02_how_v2_models_layers")
    v.stills = stills
    am, mm = plane_models(did)["v2"]
    sh = am.shell
    X0, F = sh.X0, sh.F
    off = sh.stack["vert_offset"]
    hgt = sh.stack["tri_key"] % 1000
    c = sh.contacts
    U = mm.solve(FlowCondition(V=9.0, alpha=8.0)).U
    g = sh.contact_gaps(U)
    sgn = np.sign((c["d0"] * c["n"]).sum(1))
    opening = g * sgn
    P = Panel(W, BOT - TOP)
    dur = 22.0
    for k in range(int(dur * FPS)):
        t = k / FPS
        ex = 1 + 24 * smooth((t - 1.0) / 3.0) * (1 - smooth((t - 17.0) / 3.0))     # spread the stack x25, then back
        Xd = sh.X0 + off * sh.t * (ex - 1)
        m = surf(Xd, F)
        m.cell_data["h"] = hgt.astype(float)
        items = [(m, dict(scalars="h", cmap="viridis", clim=(0, max(1, hgt.max())), show_edges=False,
                          scalar_bar_args={"title": "stacking height", "color": "white", "vertical": True,
                                           "position_x": 0.92, "position_y": 0.1, "height": 0.4}))]
        phase = "offsets"
        if 6.0 < t < 18.5:
            a = c["v"]
            tgt = Xd[a] - c["d0"] * ex                                 # facing-layer point (approx.)
            pts = np.vstack([Xd[a], tgt])
            n = len(a)
            lines = np.c_[np.full(n, 2), np.arange(n), np.arange(n) + n].ravel()
            ln = pv.PolyData(pts, lines=lines)
            if t < 11.5:
                items.append((ln, dict(color="#6cf08a", line_width=1.5)))
                phase = "links"
            else:
                ln.cell_data["open"] = np.where(opening > 1e-9, 1.0, 0.0)
                items.append((ln, dict(scalars="open", cmap=["#4fb3ff", "#ff5a4f"], clim=(0, 1), line_width=2,
                                       show_scalar_bar=False)))
                phase = "open"
        img = P.shot(items, cam_for(X0, t / dur, az0=300, daz=-60, el=34, r=0.5, aspect=W / (BOT - TOP)))
        sub = {"offsets": "every layer at its physical height in the stack (heights from the fold order; drawn ×25 "
                          "apart, 0.1 mm per layer in the model)",
               "links": f"{len(c['v'])} contact couplings: each vertex is held against the facing layer in the normal "
                        "direction only – layers slide (frictionless), no glue",
               "open": f"flight load (α 8°, 9 m/s): blue = pressed together, red = would open "
                       f"({100 * (opening > 1e-9).mean():.0f} %) – releasing them changes CL / Cm by < 5 %"}[phase]
        v.add(frame([img], [], f"How v2 models stacked layers – {DESIGNS[did]}", sub,
                    "v1 placed all layers at the same position and tied every node in 3D to the nearest flat "
                    "triangle of the other layer (glue that locks). v2: offsets + frictionless contact; v2b: the "
                    "same with no slip (bonded) as the upper bound."))
    v.close()


# ------------------------------------------------------------------------------------------- 3 deformation
def video_deformation(stills):
    from paperfold.aero.vlm import FlowCondition
    v = Video("03_deformation_v1_v2_v2b")
    v.stills = stills
    pw = W // 3
    panels = [Panel(pw) for _ in range(3)]
    for did in (591, 463):
        mods = plane_models(did)
        Vs = np.linspace(3.0, 9.0, 13)
        data = {}
        for key, _, _ in MODELS:
            am, mm = mods[key]
            rows = []
            for V in Vs:
                r = {a: mm.solve(FlowCondition(V=float(V), alpha=a)) for a in (7.0, 8.0, 9.0)}
                sm = -(r[9.0].coeffs["Cm"] - r[7.0].coeffs["Cm"]) / (r[9.0].coeffs["CL"] - r[7.0].coeffs["CL"])
                rows.append((r[8.0].U, r[8.0].coeffs["CL"], r[8.0].coeffs["Cm"], sm, r[8.0].aero_rigid.CL))
            data[key] = rows
        vmax = max(np.linalg.norm(rw[0], axis=1).max() for rows in data.values() for rw in rows) * 1e3
        dur = 16.0
        for k in range(int(dur * FPS)):
            t = k / FPS
            s = smooth((t - 1.0) / 11.0) * (len(Vs) - 1)
            i0 = int(min(s, len(Vs) - 2))
            fr = s - i0
            imgs, labs = [], []
            for (key, name, desc), P in zip(MODELS, panels):
                am, _ = mods[key]
                X0, F = am.shell.X0, am.shell.F
                a, b = data[key][i0], data[key][i0 + 1]
                U = (1 - fr) * a[0] + fr * b[0]
                CL, Cm, sm = [(1 - fr) * a[j] + fr * b[j] for j in (1, 2, 3)]
                m = surf(X0 + 5 * U, F)
                m["u"] = np.linalg.norm(U, axis=1) * 1e3
                imgs.append(P.shot([(surf(X0, F), dict(color="#7d8a97", opacity=0.18)),
                                    (m, defl_kw((0, vmax), bar=(key == "v2b")))],
                                   cam_for(X0, t / dur, az0=222, daz=36, el=24, r=0.95)))
                V = (1 - fr) * Vs[i0] + fr * Vs[i0 + 1]
                labs.append(f"{name}\n{desc}\nV {V:.1f} m/s · max {np.linalg.norm(U, axis=1).max() * 1e3:.1f} mm\n"
                            f"CL {CL:.3f} (rigid {a[4]:.3f}) · Cm {Cm:+.3f}\nstatic margin {100 * sm:+.1f} %")
            v.add(frame(imgs, labs, f"Aeroelastic deformation – {DESIGNS[did]}",
                        "linear modal aeroelastic model at α = 8°, speed 3 → 9 m/s, deformation drawn ×5 "
                        "(same colour scale in all panels)",
                        "Measured paper stiffness (v2, v2b) bends the single-layer outer wing up at the trailing edge: "
                        "the aft wing unloads, the plane pitches up – margin lost with speed. Bonded layers (v2b) help "
                        "multi-layer wings (arrow) far more than the lock's single-layer panels.",
                        [ov.BLUE, ov.ACCENT, ov.FG]))
    v.close()


# ------------------------------------------------------------------------------------------- 4 modes
def video_modes(stills):
    v = Video("04_mode_shapes")
    v.stills = stills
    pw = W // 3
    panels = [Panel(pw) for _ in range(3)]
    for did in (591, 463):
        mods = plane_models(did)
        for j in range(3):
            dur = 4.5
            for k in range(int(dur * FPS)):
                t = k / FPS
                imgs, labs = [], []
                for (key, name, _), P in zip(MODELS, panels):
                    am, mm = mods[key]
                    X0, F = am.shell.X0, am.shell.F
                    phi = mm.Phi[:, j].reshape(-1, 3)
                    phi = phi / np.linalg.norm(phi, axis=1).max() * 0.012
                    a = np.sin(2 * np.pi * 0.9 * t)
                    m = surf(X0 + a * phi, F)
                    m["u"] = np.abs(a) * np.linalg.norm(phi, axis=1) * 1e3
                    imgs.append(P.shot([(m, defl_kw((0, 12)))], cam_for(X0, 0.3, az0=225, daz=0, el=26, r=0.95)))
                    labs.append(f"{name}\nmode {j + 1}: {mm.freq_hz[j]:.1f} Hz")
                v.add(frame(imgs, labs, f"Mode shapes – {DESIGNS[did]}",
                            "clamped keel, mass-normalised modes drawn with 12 mm amplitude (shape only)",
                            "A flick test with a phone slow-motion video (240 fps) measures mode 1: v1 ≈ 24 Hz, "
                            "v2 12-16 Hz, v2b 19-21 Hz.", [ov.BLUE, ov.ACCENT, ov.FG]))
    v.close()


# ------------------------------------------------------------------------------------------- 5 bench test
def video_bench_test(stills, grams=0.2):
    import scipy.sparse.linalg as spla
    from struct_test_prediction import corner_nodes
    v = Video("05_bench_test_to_decide")
    v.stills = stills
    card("A bench test decides between the models", f"Fold the design, clamp the keel (binder clip or two rulers), "
         f"lay a {grams:g} g weight on the trailing-edge wing tip – a 2.5 × 10 cm strip of the same 80 gsm paper weighs "
         f"0.2 g – and measure how far the corner drops (ruler or photo against a grid).", 5.0, v)
    pw = W // 3
    panels = [Panel(pw) for _ in range(3)]
    for did in (591, 463):
        mods = plane_models(did)
        sol = {}
        for key, _, _ in MODELS:
            sh = mods[key][0].shell
            _, _, Hm = sh.energy_grad_hess(sh.X0)
            free = sh.free
            te, _ = corner_nodes(sh.X0)
            f = np.zeros(3 * sh.n)
            f[3 * te + 2] = -grams * 1e-3 * 9.81
            u = np.zeros(3 * sh.n)
            u[free] = spla.spsolve(Hm[free][:, free].tocsc(), f[free])
            sol[key] = (sh, u.reshape(-1, 3), te)
        vmax = max(np.linalg.norm(s[1], axis=1).max() for s in sol.values()) * 1e3
        dur = 9.0
        for k in range(int(dur * FPS)):
            t = k / FPS
            lam = smooth((t - 1.0) / 2.0)
            imgs, labs = [], []
            for (key, name, _), P in zip(MODELS, panels):
                sh, U, te = sol[key]
                X0, F = sh.X0, sh.F
                m = surf(X0 + lam * U, F)
                m["u"] = np.linalg.norm(U, axis=1) * 1e3
                keel = pv.PolyData(X0[sh.fixed]).glyph(geom=pv.Cube(x_length=0.004, y_length=0.004, z_length=0.004),
                                                       scale=False, orient=False)
                wt = pv.Cube(center=X0[te] + lam * U[te] + [0, 0, 0.003], x_length=0.012, y_length=0.006,
                             z_length=0.004)
                imgs.append(P.shot([(m, defl_kw((0, vmax))), (keel, dict(color="#8899aa")),
                                    (wt, dict(color="#ffb547"))],
                                   cam_for(X0, 0.2, az0=215, daz=0, el=18, r=0.9)))
                labs.append(f"{name}\ncorner drop {-U[te, 2] * 1e3:.1f} mm\n(true scale)")
            v.add(frame(imgs, labs, f"Predicted bench test – {DESIGNS[did]}",
                        f"keel clamped (grey), {grams:g} g on the trailing-edge wing tip (orange), linear statics",
                        "Champion: v1 vs measured stiffness differ ~5×. Arrow: frictionless vs bonded layers differ ~3× – "
                        "the arrow test measures how much the folded layers slip, the open question of v2.",
                        [ov.BLUE, ov.ACCENT, ov.FG]))
    v.close()


# ------------------------------------------------------------------------------------------- 6 rans + flights
def video_rans_flights(stills):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sqlite3
    v = Video("06_rans_and_flights")
    v.stills = stills
    dbs = {"v1": ROOT / "data" / "paperfold.db", "v2": ROOT / "data" / "struct_dev" / "paperfold_v2.db",
           "v2b": ROOT / "data" / "struct_dev" / "paperfold_v2b.db"}
    cols = {"v1": "#4fb3ff", "v2": "#ff9f43", "v2b": "#6ee08a"}
    pts = {}
    for key, p in dbs.items():
        con = sqlite3.connect(p)
        for did in (591, 463):
            rows = con.execute("select alpha, cfd from cfd_runs where design_id=? and status='done' and V=5 and beta=0 "
                               "order by alpha", (did,)).fetchall()
            pts[(key, did)] = [(a, json.loads(c)) for a, c in rows]
    flights = {k: json.loads((ROOT / "data" / "struct_dev" / f"flights_{k}.json").read_text())
               for k in dbs if (ROOT / "data" / "struct_dev" / f"flights_{k}.json").exists()}
    plt.rcParams.update({"font.size": 15, "text.color": "#dde6ee", "axes.labelcolor": "#dde6ee",
                         "xtick.color": "#c0ccd8", "ytick.color": "#c0ccd8", "axes.edgecolor": "#56677a"})
    nfr = int(14 * FPS)
    for k in range(nfr):
        prog = smooth(k / (0.6 * nfr))
        fig = plt.figure(figsize=(W / 100, (BOT - TOP) / 100), dpi=100, facecolor="#0e141b")
        for j, did in enumerate((591, 463)):
            for i, (q, lab) in enumerate((("CL", "CL"), ("Cm", "Cm about the CG"))):
                ax = fig.add_axes([0.06 + 0.25 * (2 * j + i), 0.14, 0.19, 0.72], facecolor="#121a23")
                for key in ("v1", "v2", "v2b"):
                    pp = pts.get((key, did), [])
                    if not pp:
                        continue
                    n = max(1, int(round(prog * len(pp))))
                    a = [x[0] for x in pp][:n]
                    y = [x[1][q] for x in pp][:n]
                    ax.plot(a, y, "o-", color=cols[key], lw=2.2, ms=6, label=key)
                ax.axhline(0, color="#56677a", lw=0.8)
                ax.set_xlabel("α [°]")
                ax.set_title(f"{DESIGNS[did].split(' (')[0]}: {lab}", fontsize=14, color="#e8eef4")
                ax.set_xlim(-1, 17)
                if i == 0 and j == 0:
                    ax.legend(facecolor="#121a23", edgecolor="#56677a", fontsize=12)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        plt.close(fig)
        fl = []
        for key in ("v1", "v2", "v2b"):
            f = flights.get(key, {}).get("designs", {})
            if f:
                c, a = f.get("591", {}), f.get("463", {})
                def trim(r):
                    t_ = r.get("rans_trim")                  # stable trim from the RANS points alone
                    return ("%.1f° / %.0f %%" % (t_["alpha"], 100 * t_["sm"])) if t_ else "none"
                fl.append(f"{key}: champion {c.get('distance', float('nan')):.1f} m (RANS trim {trim(c)}) vs arrow "
                          f"{a.get('distance', float('nan')):.1f} m ({trim(a)})")
        v.add(frame([img], [], "RANS on the v1 / v2 / v2b deformed shapes (5 m/s) and the RANS-anchored throws",
                    "same OpenFOAM set-up; only the elastic shape differs. Stable = Cm falls as α rises",
                    "  ·  ".join(fl) if fl else ""))
    v.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="1,2,3,4,5,6")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    stills = None
    if a.stills:
        stills = ROOT / "data" / "struct_dev" / "video_stills"
        stills.mkdir(parents=True, exist_ok=True)
    fns = {"1": video_benchmarks, "2": video_layers, "3": video_deformation, "4": video_modes, "5": video_bench_test,
           "6": video_rans_flights}
    for k in a.only.split(","):
        fns[k](stills)


if __name__ == "__main__":
    main()

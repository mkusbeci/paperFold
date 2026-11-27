"""Long promo video of the full paperFold workflow (1080p MP4 -> promo folder).

Chapters: title -> 1 design & fold -> 2 aero & aeroelastics -> 3 RANS CFD -> 4 surrogate training
-> 5 optimisation -> 6 flight (baseline vs optimised) -> end card.

    uv run python scripts/make_workflow_video.py [--optim data/optim/glide.json] [--fps 30]
"""
import argparse
import json
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from paperfold.aero.vlm import VLM, FlowCondition, G2B
from paperfold.geometry.designs import PRESETS, build, default_params
from paperfold.geometry.kinematics import solve_pose
from paperfold.model import PaperPlane
from paperfold.surrogate import db
from paperfold.web import services as sv

W, H = 1920, 1080
BG = "#0f1419"
ACC, ACC2 = "#4fb3ff", "#ffb547"
pv.OFF_SCREEN = True
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": "#0b1016", "axes.edgecolor": "#2a3644",
                     "text.color": "#dde6ee", "axes.labelcolor": "#dde6ee", "xtick.color": "#8b9bab",
                     "ytick.color": "#8b9bab", "font.size": 15, "axes.grid": True, "grid.color": "#1d2731"})


class Video:
    def __init__(self, path, fps):
        self.fps = fps
        self.w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=8,
                                    ffmpeg_params=["-pix_fmt", "yuv420p"])
        self.n = 0
        self.last = None

    def add(self, img, repeat=1):
        img = np.asarray(img)[..., :3]
        if img.shape[:2] != (H, W):
            from PIL import Image
            img = np.asarray(Image.fromarray(img).resize((W, H)))
        for _ in range(repeat):
            self.w.append_data(img)
            self.n += 1
        self.last = img

    def hold(self, sec):
        if self.last is not None:
            self.add(self.last, int(sec * self.fps))

    def fade_from(self, img, sec=0.5):
        if self.last is None:
            return
        a, b = self.last.astype(float), np.asarray(img)[..., :3].astype(float)
        for k in range(int(sec * self.fps)):
            t = (k + 1) / (sec * self.fps)
            self.add(((1 - t) * a + t * b).astype(np.uint8))

    def close(self):
        self.w.close()


def fig_img(fig):
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def card(title, sub="", num=None):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.text(0.5, 0.56, title, ha="center", va="center", fontsize=58, weight="bold", color="#dde6ee")
    if num is not None:
        fig.text(0.5, 0.70, f"{num}", ha="center", fontsize=40, color=ACC2, weight="bold")
    fig.text(0.5, 0.44, sub, ha="center", va="center", fontsize=24, color="#8b9bab")
    fig.text(0.98, 0.03, "paperFold", ha="right", fontsize=16, color=ACC2)
    return fig_img(fig)


def caption_plotter(pl, text, sub=""):
    pl.add_text(text, position=(30, H - 70), font_size=20, color="white", name="cap")
    if sub:
        pl.add_text(sub, position=(30, H - 110), font_size=13, color="#ffb547", name="sub")
    pl.add_text("paperFold", position="lower_right", font_size=12, color="#ffb547", name="brand")


# ------------------------------------------------------------------------------------------ chapters
def chapter_fold(v, params, name, title="1 · Design & fold: one A4 sheet, no glue, <= 3 cuts"):
    plane = PaperPlane(build(params))
    eng, mesh = plane.engine, plane.mesh
    nf = len(eng.fold_steps())
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#1a2028", top="#45566a")
    pl.add_mesh(pv.Plane(center=(0.105, 0.15, -0.003), direction=(0, 0, 1), i_size=0.7, j_size=0.6), color="#6b4f3a")
    poly = pv.PolyData(np.c_[mesh.V2, np.zeros(len(mesh.V2))], np.c_[np.full(len(mesh.F), 3), mesh.F].ravel())
    pl.add_mesh(poly, color="#fbf8ef", specular=0.2)
    pl.camera_position = [(0.105, -0.30, 0.42), (0.105, 0.14, 0.0), (0, 0, 1)]
    steps = [eng.steps[k] for k in eng.fold_steps()]
    per = int(1.3 * v.fps)
    for k in range(per * (nf + 1)):
        p = (nf + 1) * k / (per * (nf + 1) - 1)
        if p <= nf:
            pose = solve_pose(eng, plane.design.root_pt, links=plane.links, progress=min(p, nf - 1e-6))
            i = min(int(p), nf - 1)
            sub = f"step {i + 1}/{nf}: {steps[i].name} ({steps[i].fold_type})"
        else:
            f = min(1.0, p - nf)
            ang = {s: 180 + (eng.steps[s].angle - 180) * f for s in eng.fold_steps()}
            pose = solve_pose(eng, plane.design.root_pt, links=plane.links, angles=ang, progress=nf)
            sub = "shape it: wings, dihedral, elevators"
        poly.points = mesh.place(pose)
        caption_plotter(pl, title, sub)
        v.add(pl.screenshot(return_img=True))
    # turntable with mass properties
    poly.points = mesh.place(plane.pose, plane.align)
    pl.clear_actors()
    pl.add_mesh(poly, color="#fbf8ef", specular=0.2, show_edges=True, edge_color="#c8c2b4", line_width=0.3)
    pl.add_mesh(pv.Sphere(radius=0.004, center=plane.cg), color="#ff3355")
    c = mesh.V3.mean(0)
    n = int(4 * v.fps)
    for k in range(n):
        a = 2 * np.pi * k / n
        pl.camera_position = [(c[0] - 0.36 * np.cos(a), c[1] + 0.36 * np.sin(a), c[2] + 0.16), tuple(c), (0, 0, 1)]
        caption_plotter(pl, f"{name}: {plane.mass*1e3:.2f} g · span {plane.extents()['span']*1e3:.0f} mm",
                        f"CG (red) at {plane.cg[0]*1e3:.0f} mm from the nose · exact mass/inertia from all paper layers")
        v.add(pl.screenshot(return_img=True))
    pl.close()


def chapter_aero(v, params):
    am, modal = sv.get_aero(params)
    plane = sv.get_plane(params)
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#0a0e12", top="#1c2530")
    alphas = np.r_[np.linspace(0, 14, 22), np.linspace(14, 6, 10)]
    # streamlines at alpha = 8 (expensive, once)
    cond8 = FlowCondition(V=5, alpha=8)
    mr8, r8 = modal.deformed(cond8)
    lat8 = am.displaced_lattice(mr8.U)
    vlm8 = VLM(lat8, ref_point=plane.cg, **am.ref)
    r8 = vlm8.solve(cond8)
    b = vlm8.b
    seeds = np.array([[-0.06, y, plane.cg[2] + dz] for y in np.linspace(-0.55 * b, 0.55 * b, 11) for dz in (-0.01, 0.01, 0.025)])
    lines = vlm8.streamlines(cond8, r8.gamma, seeds, length=0.55, ds=0.006)
    sl = pv.MultiBlock([pv.lines_from_points(l) for l in lines]).combine()
    c = plane.mesh.V3.mean(0)
    total = len(alphas) * 4
    for k in range(total):
        a = alphas[k // 4]
        cond = FlowCondition(V=5, alpha=float(a))
        mr = modal.solve(cond)
        lat = am.displaced_lattice(mr.U * 3.0)
        vl = VLM(lat, ref_point=plane.cg, **am.ref) if k % 4 == 0 else vl
        res = vl.solve(cond) if k % 4 == 0 else res
        P = lat.P
        quads = pv.PolyData(P.reshape(-1, 3), np.c_[np.full(len(P), 4), np.arange(4 * len(P)).reshape(-1, 4)].ravel())
        quads.cell_data["dCp"] = res.dCp
        pl.clear_actors()
        pl.add_mesh(quads, scalars="dCp", cmap="coolwarm", clim=(-1.0, 1.0), show_edges=True, edge_color="#203040",
                    line_width=0.4, scalar_bar_args={"title": "pressure jump dCp", "color": "white", "position_x": 0.72})
        pl.add_mesh(sl, color="#7fdbca", line_width=1.6, opacity=0.8)
        pl.add_mesh(pv.Sphere(radius=0.004, center=plane.cg), color="#ff3355")
        F = res.F / max(np.linalg.norm(res.F), 1e-9) * 0.08
        pl.add_mesh(pv.Arrow(start=plane.cg, direction=F, scale=0.09), color=ACC2)
        ang = 0.9 + 0.6 * k / total
        pl.camera_position = [(c[0] - 0.42 * np.cos(ang), c[1] - 0.42 * np.sin(ang), c[2] + 0.2), tuple(c), (0, 0, 1)]
        caption_plotter(pl, "2 · Aerodynamics + aeroelasticity (vortex lattice + paper shell, modal coupling)",
                        f"alpha {a:4.1f} deg   CL {res.CL:.3f}   L/D {res.LD:.2f}   Cm {res.Cm:+.4f}   "
                        f"wing deflection {mr.max_deflection*1e3:.1f} mm (shown x3)")
        v.add(pl.screenshot(return_img=True))
    pl.close()


def chapter_cfd(v):
    runs = [r for r in db.runs("done") if r["case_dir"] and r["cfd"]]
    runs = sorted(runs, key=lambda r: -abs(r["alpha"] - 10))[-6:]
    from paperfold.viz.cfdview import render_run
    imgs = []
    for r in runs:
        p = render_run(r["id"], size=(1600, 900))
        if p:
            imgs.append((r, imageio.imread(p)[..., :3]))
    # coverage plot
    allr = db.runs()
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    for st, col in (("done", "#4cd39b"), ("queued", "#8b9bab"), ("running", "#ffd166"), ("failed", "#ff6b6b")):
        rr = [r for r in allr if r["status"] == st]
        ax.scatter([r["alpha"] for r in rr], [r["V"] for r in rr], s=90, color=col, label=f"{st} ({len(rr)})")
    ax.set_xlabel("angle of attack [deg]"); ax.set_ylabel("airspeed [m/s]")
    ax.legend(facecolor="#161d25", edgecolor="#2a3644")
    ax.set_title("3 · RANS CFD dataset: OpenFOAM k-omega SST on the deformed paper (snappyHexMesh baffles)", fontsize=22, pad=18)
    v.fade_from(fig_img(fig), 0.5)
    v.hold(2.5)
    for r, im in imgs:
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = fig.add_axes([0.04, 0.04, 0.92, 0.84]); ax.imshow(im); ax.axis("off")
        fig.text(0.04, 0.93, f"run {r['id']}: alpha {r['alpha']:.1f}  beta {r['beta']:.1f}  V {r['V']:.1f} m/s   "
                             f"CL RANS {r['cfd']['CL']:.3f} vs VLM {r['lofi']['CL']:.3f}   CD {r['cfd']['CD']:.4f} vs {r['lofi']['CD']:.4f}",
                 fontsize=20)
        v.fade_from(fig_img(fig), 0.4)
        v.hold(1.6)


def chapter_surrogate(v):
    from paperfold.surrogate.models import TARGETS, GPSurrogate
    from paperfold.surrogate.pipeline import dataset, load_model, predict_delta
    X, Y, info = dataset()
    order = np.random.default_rng(1).permutation(len(X))
    X, Y = X[order], Y[order]
    j = TARGETS.index("CZ")
    ns = list(range(8, len(X) - 3, max(2, (len(X) - 11) // 8)))
    curve = []
    test = slice(len(X) - max(6, len(X) // 4), len(X))
    Xt, Yt = X[test], Y[test]
    for n in ns:
        m = GPSurrogate(restarts=0).fit(X[:n], Y[:n])
        mu, sd = m.predict(Xt)
        curve.append(float(np.sqrt(((mu[:, j] - Yt[:, j]) ** 2).mean())))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W / 100, H / 100), dpi=100)
        lim = [min(Yt[:, j].min(), mu[:, j].min()) - 0.02, max(Yt[:, j].max(), mu[:, j].max()) + 0.02]
        a1.plot(lim, lim, "--", color="#4a5a6c")
        a1.errorbar(Yt[:, j], mu[:, j], yerr=2 * sd[:, j], fmt="o", color=ACC2, ms=9, ecolor="#ffb54766")
        a1.set_xlabel("true  dCZ = RANS - VLM"); a1.set_ylabel("GP prediction (+-2 sigma)"); a1.set_title(f"held-out runs, trained on n = {n}")
        a2.plot(ns[:len(curve)], curve, "o-", color=ACC, lw=3, ms=9)
        a2.set_xlim(ns[0] - 1, ns[-1] + 1); a2.set_xlabel("CFD runs used for training"); a2.set_ylabel("RMSE of dCZ")
        a2.set_title("learning curve")
        fig.suptitle("4 · Multi-fidelity surrogate: Gaussian process learns the VLM -> RANS correction", fontsize=24)
        v.fade_from(fig_img(fig), 0.25)
        v.hold(0.6)
    # correction on a preset polar
    model, _ = load_model("gp")
    if model is not None:
        params = dict(default_params(), **PRESETS["arrow"])
        sw = sv.aero_sweep(params, V=5.0, use_surrogate=True)
        a = np.array(sw["alpha"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W / 100, H / 100), dpi=100)
        for key, lab, col, ls in (("rigid", "rigid VLM", "#8b9bab", "--"), ("elastic", "elastic VLM", ACC, "-"),
                                  ("surrogate", "VLM + GP correction", ACC2, "-")):
            if key in sw:
                a1.plot(a, [x["CL"] for x in sw[key]], ls, color=col, lw=3, label=lab)
                a2.plot(a, [x["Cm"] for x in sw[key]], ls, color=col, lw=3, label=lab)
        if sw.get("surrogate"):
            s = np.array([x["sCL"] for x in sw["surrogate"]]); m = np.array([x["CL"] for x in sw["surrogate"]])
            a1.fill_between(a, m - 2 * s, m + 2 * s, color=ACC2, alpha=0.2)
        for p in sw.get("cfd", []):
            a1.plot(p["alpha"], p["CL"], "o", color="#ff6b6b", ms=11)
            a2.plot(p["alpha"], p["Cm"], "o", color="#ff6b6b", ms=11)
        a1.plot([], [], "o", color="#ff6b6b", label="RANS")
        a1.set_xlabel("alpha [deg]"); a1.set_ylabel("CL"); a1.legend(facecolor="#161d25")
        a2.set_xlabel("alpha [deg]"); a2.set_ylabel("Cm about CG")
        fig.suptitle("arrow preset at 5 m/s: low fidelity, CFD-corrected surrogate (+-2 sigma) and RANS points"
                     if sw.get("surrogate") else
                     "arrow preset at 5 m/s: correction gated off until it beats the low-fidelity model - active learning keeps adding RANS runs",
                     fontsize=22)
        v.fade_from(fig_img(fig), 0.5)
        v.hold(3.0)


def planform(params):
    p = PaperPlane(build(params))
    V, F = p.mesh.V3, p.mesh.F
    return V, F


def chapter_optim(v, res):
    hist = res["history"]
    best_so_far, bi = [], []
    b = -1e9
    for i, h in enumerate(hist):
        if h["score"] > b:
            b, bidx = h["score"], i
        best_so_far.append(b); bi.append(bidx)
    cache = {}
    for i in range(1, len(hist) + 1, max(1, len(hist) // 20)):
        k = bi[i - 1]
        if k not in cache:
            cache[k] = planform(hist[k]["params"])
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        a1 = fig.add_axes([0.06, 0.12, 0.5, 0.72])
        sc = [h["score"] for h in hist[:i]]
        cols = [{"start": "#ffffff", "explore": ACC, "local": ACC2}[h["phase"]] for h in hist[:i]]
        a1.scatter(range(i), np.clip(sc, -1.5, None), c=cols, s=70)
        a1.plot(range(i), np.clip(best_so_far[:i], -1.5, None), color="#4cd39b", lw=3)
        dist = res.get("objective") == "distance"
        a1.set_xlim(-1, len(hist)); a1.set_ylim(-1.6 if not dist else 0, max(6, max(best_so_far) * 1.1))
        a1.set_xlabel("design evaluation (fold + mesh + aeroelastic aero table + 6-DOF throw)" if dist else
                      "design evaluation (fold + mesh + modal aeroelastic + surrogate)")
        a1.set_ylabel("distance of a 6.5 m/s throw from 1.8 m [m]" if dist else "trimmed glide ratio L/D (penalised)")
        a1.scatter([], [], c=ACC, label="exploration (LHS)"); a1.scatter([], [], c=ACC2, label="local search"); a1.plot([], [], color="#4cd39b", label="best so far")
        a1.legend(facecolor="#161d25", loc="lower right")
        a2 = fig.add_axes([0.60, 0.12, 0.37, 0.72])
        Vb, Fb = cache[bi[i - 1]]
        a2.tripcolor(Vb[:, 1], -Vb[:, 0], Fb, np.ones(len(Fb)), cmap="Greys", edgecolors="none", alpha=0.9, vmin=0, vmax=1.4)
        V0, F0 = cache.setdefault(0, planform(hist[0]["params"]))
        a2.triplot(V0[:, 1], -V0[:, 0], F0, color="#ff6b6b", lw=0.15, alpha=0.4)
        a2.set_aspect("equal"); a2.axis("off")
        h = hist[bi[i - 1]]
        a2.set_title(f"best design: L/D {h.get('LD', 0):.2f} @ alpha {h.get('alpha', 0):.1f} deg, "
                     f"static margin {100 * h.get('margin', 0):.1f} %\n(red mesh: starting arrow preset)", fontsize=15)
        fig.suptitle("5 · Optimisation: maximise trimmed glide ratio, statically stable, one A4 sheet", fontsize=24)
        v.fade_from(fig_img(fig), 0.15)
        v.hold(0.35)
    v.hold(2.0)


def _quatR(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def chapter_flight(v, designs):
    from paperfold.optimize import LAUNCH
    launch = dict(LAUNCH)
    flights = []
    for name, params, color, dy in designs:
        d = sv.run_flight(params, launch, {}, True, save=True, design_name=name)
        flights.append((name, d, color, dy))
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#b5d6f0", top="#3a73b8")
    pl.add_mesh(pv.Plane(center=(12, 0, 0), direction=(0, 0, 1), i_size=40, j_size=12, i_resolution=40, j_resolution=12),
                color="#6a9a55", show_edges=True, edge_color="#86b06f")
    actors = []
    for name, d, color, dy in flights:
        V0 = np.array(d["mesh"]["V"]); F = np.array(d["mesh"]["F"])
        m = pv.PolyData(V0.copy(), np.c_[np.full(len(F), 3), F].ravel())
        pl.add_mesh(m, color="#fbf8ef")
        actors.append((m, V0, np.array(d["Phi"]), np.array(d["eta"]), np.array(d["cg"])))
    tmax = max(d["traj"]["t"][-1] for _, d, _, _ in flights)
    n = int((tmax + 1.0) * v.fps)
    trail_actors = []
    for k in range(n):
        t = k / v.fps
        for a in trail_actors:
            pl.remove_actor(a)
        trail_actors = []
        xs, txt = [], []
        for (name, d, color, dy), (m, V0, Phi, eta, cg) in zip(flights, actors):
            T = d["traj"]
            tt = np.array(T["t"])
            i = int(np.clip(np.searchsorted(tt, min(t, tt[-1])) - 1, 0, len(tt) - 1))
            R = _quatR(T["qw"][i], T["qx"][i], T["qy"][i], T["qz"][i])
            U = Phi @ eta[i] if len(eta) else 0
            Vb = (G2B @ ((V0 + U) - cg).T).T
            Ve = Vb @ R.T + np.array([T["x"][i], T["y"][i] + dy, -T["h"][i]])
            m.points = np.c_[Ve[:, 0], Ve[:, 1], -Ve[:, 2]] * np.array([1, 1, 1])
            pts = np.c_[T["x"][:i + 1], np.array(T["y"][:i + 1]) + dy, T["h"][:i + 1]]
            if i > 1:
                trail_actors.append(pl.add_mesh(pv.lines_from_points(pts), color=color, line_width=4))
            xs.append(T["x"][i])
            txt.append(f"{name}: {np.hypot(T['x'][i], T['y'][i]):5.2f} m   alt {T['h'][i]:4.2f} m   V {T['V'][i]:4.2f} m/s")
        xc = float(np.mean(xs))
        pl.camera_position = [(xc - 1.0, -5.5, 1.6), (xc + 1.0, 0.0, 0.9), (0, 0, 1)]
        caption_plotter(pl, "6 · 6-DOF flight: " + flights[0][1]["stats"]["model"] + " aero tables + live aeroelastic wing flex",
                        "    |    ".join(txt))
        v.add(pl.screenshot(return_img=True))
    pl.close()
    return flights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optim", default="data/optim/distance.json")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    out_dir = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"paperfold_full_workflow_{int(time.time())}.mp4"
    res = json.loads(Path(a.optim).read_text())
    base = dict(default_params(), **PRESETS[res.get("start", "arrow")])
    best = res["best"]
    v = Video(path, a.fps)
    t0 = time.time()
    v.add(card("paperFold", "from one sheet of A4 paper to a CFD-trained, simulated flight"), int(1.5 * a.fps))
    v.fade_from(card("paperFold", "fold  ·  vortex lattice  ·  paper shell aeroelasticity  ·  OpenFOAM RANS  ·  "
                                  "Gaussian-process surrogate  ·  optimisation  ·  6-DOF flight"), 0.6)
    v.hold(2.5)
    for num, title, sub, fn in (
            (1, "Design & fold", "parametric fold sequences, rigid-origami kinematics", lambda: chapter_fold(v, base, "arrow preset")),
            (2, "Aero & aeroelastics", "vortex lattice with vortex lift, discrete-shell paper, modal coupling", lambda: chapter_aero(v, base)),
            (3, "RANS CFD", "OpenFOAM on the aeroelastically deformed sheet", lambda: chapter_cfd(v)),
            (4, "Surrogate training", "learn the correction from low fidelity to RANS, with uncertainty", lambda: chapter_surrogate(v)),
            (5, "Optimisation", "fly furthest from the same throw" if res.get("objective") == "distance"
             else "best trimmed glide ratio that is still statically stable", lambda: chapter_optim(v, res)),
            (6, "Flight", "baseline arrow vs optimised design, same throw", None)):
        v.fade_from(card(title, sub, num), 0.5)
        v.hold(1.5)
        if fn:
            fn()
            print(f"chapter {num} done, frames {v.n}, {time.time() - t0:.0f}s", flush=True)
    flights = chapter_flight(v, [("arrow", base, "#ff6b6b", -0.4), ("optimised", best, ACC2, 0.4)])
    st = {n: d["stats"] for n, d, _, _ in flights}
    v.fade_from(card("paperFold",
                     f"arrow {st['arrow']['distance']:.1f} m  ->  optimised {st['optimised']['distance']:.1f} m from a 1.8 m launch   ·   "
                     f"{len(db.runs('done'))} RANS runs  ·  surrogate corrections only where they beat the low-fidelity model"), 0.6)
    v.hold(3.5)
    v.close()
    print("saved", path, v.n, "frames", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

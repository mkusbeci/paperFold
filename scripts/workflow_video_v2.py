"""Longer full-workflow promo video (v2): longer design & optimisation chapters and a slow,
comparative multi-design flight chapter with three camera passes.

    uv run python scripts/workflow_video_v2.py [--optim data/optim/distance.json] [--fps 30]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_workflow_video as mv  # noqa: E402
from make_workflow_video import ACC2, H, W, Video, card, caption_plotter, fig_img, plt, pv, _quatR  # noqa: E402

from paperfold.aero.vlm import G2B
from paperfold.geometry.designs import PRESETS, build, default_params
from paperfold.model import PaperPlane
from paperfold.surrogate import db
from paperfold.web import services as sv


def crease_figure(params, name):
    d = sv.design_payload(params)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0.30, 0.06, 0.40, 0.84])
    ax.add_patch(plt.Rectangle((0, 0), 210, 297, color="#fbfaf5"))
    for c in d["creases"]:
        if c["mv"] == "flat":
            continue
        col, ls = ("#1f77d0", (0, (6, 4))) if c["mv"] == "valley" else ("#d0342c", (0, (8, 3, 2, 3)))
        ax.plot([c["a"][0] * 1e3, c["b"][0] * 1e3], [c["a"][1] * 1e3, c["b"][1] * 1e3], color=col, ls=ls, lw=1.6)
    for c in d["cuts"]:
        ax.plot([c["a"][0] * 1e3, c["b"][0] * 1e3], [c["a"][1] * 1e3, c["b"][1] * 1e3], color="k", lw=2.5)
    ax.set_xlim(-5, 215)
    ax.set_ylim(-5, 302)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.5, 0.95, f"printable A4 template of the {name}: blue = valley, red = mountain, black = cut",
             ha="center", fontsize=22)
    fig.text(0.04, 0.5, f"{d['summary']['n_creases']} creases\n{d['summary']['n_cuts']} cuts\n"
                        f"mass {d['mass'] * 1e3:.2f} g\nspan {d['extents']['span'] * 1e3:.0f} mm\n"
                        f"wing area {d['S'] * 1e4:.0f} cm2\naspect ratio {d['AR']:.2f}",
             fontsize=24, va="center", color=ACC2)
    return fig_img(fig)


def lineup(v, items, seconds, caption, sub=""):
    """Rotating side-by-side 3D line-up. items: [(label, params, color)]."""
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#1a2028", top="#45566a")
    n = len(items)
    for k, (label, params, color) in enumerate(items):
        p = PaperPlane(build(params))
        off = np.array([0, (k - (n - 1) / 2) * 0.22, 0])
        c0 = p.mesh.V3.mean(0)
        m = pv.PolyData(p.mesh.V3 - c0 + off, np.c_[np.full(len(p.mesh.F), 3), p.mesh.F].ravel())
        pl.add_mesh(m, color="#fbf8ef", specular=0.2)
        pl.add_mesh(pv.Sphere(radius=0.004, center=p.cg - c0 + off), color=color)
        pl.add_point_labels([[0.0, off[1], 0.07]], [label], font_size=22, text_color=color, shape=None,
                            show_points=False, always_visible=True)
    nf = int(seconds * v.fps)
    R = 0.32 + 0.22 * n
    for k in range(nf):
        a = 0.6 + 0.9 * np.sin(np.pi * k / nf)
        pl.camera_position = [(-R * np.cos(a), -R * np.sin(a), 0.35 * R), (0, 0, 0), (0, 0, 1)]
        caption_plotter(pl, caption, sub)
        v.add(pl.screenshot(return_img=True))
    pl.close()


def chapter_flight(v, designs, launch, slow=0.5, prefix="6 · "):
    flights = []
    for name, params, color in designs:
        d = sv.run_flight(params, launch, {}, True, save=True, design_name=name)
        flights.append((name, d, color))
    n = len(flights)
    offs = [(k - (n - 1) / 2) * 0.7 for k in range(n)]
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#b5d6f0", top="#3a73b8")
    pl.add_mesh(pv.Plane(center=(10, 0, 0), direction=(0, 0, 1), i_size=36, j_size=14, i_resolution=36, j_resolution=14),
                color="#6a9a55", show_edges=True, edge_color="#86b06f")
    for xm in range(0, 21, 2):
        pl.add_point_labels([[xm, offs[0] - 0.9, 0.02]], [f"{xm} m"], font_size=18, text_color="white", shape=None,
                            show_points=False, always_visible=True)
    acts = []
    for (name, d, color), dy in zip(flights, offs):
        V0 = np.array(d["mesh"]["V"])
        F = np.array(d["mesh"]["F"])
        m = pv.PolyData(V0.copy(), np.c_[np.full(len(F), 3), F].ravel())
        pl.add_mesh(m, color="#fbf8ef")
        pl.add_point_labels([[-0.3, dy, d["traj"]["h"][0] + 0.25]], [name], font_size=18, text_color=color, shape=None,
                            show_points=False, always_visible=True)
        acts.append((m, V0, np.array(d["Phi"]), np.array(d["eta"]), np.array(d["cg"])))
    tmax = max(d["traj"]["t"][-1] for _, d, _ in flights)
    for pname, rate, ptxt in (("side", slow, "side view, half speed"), ("chase", slow, "from behind the thrower, half speed"),
                              ("top", 0.8, "ground track from above")):
        nfr = int((tmax / rate + 1.0) * v.fps)
        trails = []
        for k in range(nfr):
            t = k / v.fps * rate
            for a in trails:
                pl.remove_actor(a)
            trails = []
            xs, txt = [], []
            for (name, d, color), (m, V0, Phi, eta, cg), dy in zip(flights, acts, offs):
                T = d["traj"]
                tt = np.array(T["t"])
                i = int(np.clip(np.searchsorted(tt, min(t, tt[-1])) - 1, 0, len(tt) - 1))
                R = _quatR(T["qw"][i], T["qx"][i], T["qy"][i], T["qz"][i])
                U = Phi @ eta[i] if len(eta) else 0
                Ve = (G2B @ ((V0 + U) - cg).T).T @ R.T + np.array([T["x"][i], T["y"][i] + dy, -T["h"][i]])
                m.points = np.c_[Ve[:, 0], Ve[:, 1], -Ve[:, 2]]
                if i > 1:
                    pts = np.c_[T["x"][:i + 1], np.array(T["y"][:i + 1]) + dy, T["h"][:i + 1]]
                    trails.append(pl.add_mesh(pv.lines_from_points(pts), color=color, line_width=4))
                xs.append(T["x"][i])
                txt.append(f"{name} {np.hypot(T['x'][i], T['y'][i]):4.1f} m")
            xc = float(np.mean(xs))
            if pname == "side":
                pl.camera_position = [(xc - 0.2, -4.6, 1.3), (xc + 0.6, 0.0, 1.0), (0, 0, 1)]
            elif pname == "chase":
                pl.camera_position = [(xc - 3.2, 0.0, 2.3), (xc + 2.0, 0.0, 0.7), (0, 0, 1)]
            else:
                pl.camera_position = [(xc + 0.4, 0.0, 6.0), (xc + 0.4, 0.0, 0.0), (1, 0, 0)]
            caption_plotter(pl, f"{prefix}Same throw, {n} designs ({ptxt})", "   |   ".join(txt))
            v.add(pl.screenshot(return_img=True))
        for a in trails:
            pl.remove_actor(a)
    pl.close()
    # animated comparison of flight paths + results table
    nfr = int(5.0 * v.fps)
    for k in range(0, nfr, 3):
        f = (k + 1) / nfr
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W / 100, H / 100), dpi=100, gridspec_kw={"width_ratios": [1.5, 1]})
        rows = []
        for name, d, color in flights:
            T = d["traj"]
            m = max(2, int(f * len(T["t"])))
            a1.plot(T["x"][:m], T["h"][:m], color=color, lw=4, label=name)
            s = d["stats"]
            g = s["glide_ratio_overall"]
            rows.append([name, f"{s['distance']:.2f}", f"{s['flight_time']:.2f}", f"{g:.2f}" if g else "-",
                         f"{s['max_altitude']:.2f}"])
        a1.set_xlabel("distance [m]")
        a1.set_ylabel("altitude [m]")
        a1.set_ylim(0, max(max(d["traj"]["h"]) for _, d, _ in flights) + 0.25)
        a1.legend(facecolor="#161d25", fontsize=17)
        a1.set_title(f"flight paths from the same {launch['speed']} m/s throw at {launch['height']} m")
        a2.axis("off")
        tb = a2.table(cellText=rows, colLabels=["design", "dist m", "time s", "glide", "max alt m"], loc="center",
                      cellLoc="center", colWidths=[0.42, 0.15, 0.15, 0.13, 0.17])
        tb.auto_set_font_size(False)
        tb.set_fontsize(21)
        tb.scale(1.25, 3.2)
        for _, cell in tb.get_celld().items():
            cell.set_facecolor("#161d25")
            cell.set_edgecolor("#2a3644")
            cell.get_text().set_color("#dde6ee")
        fig.suptitle(f"{prefix}Flight data collection", fontsize=24)
        v.add(fig_img(fig), 3)
    v.hold(3.0)
    return flights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optim", default="data/optim/distance.json")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    from paperfold.optimize import LAUNCH
    out_dir = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"paperfold_full_workflow_v2_{int(time.time())}.mp4"
    res = json.loads(Path(a.optim).read_text())
    P = lambda n: dict(default_params(), **PRESETS[n])  # noqa: E731
    base = P(res.get("start", "arrow"))
    best = res["best"]
    v = Video(path, a.fps)
    t0 = time.time()
    v.add(card("paperFold", "from one sheet of A4 paper to a CFD-trained, simulated flight"), int(1.5 * a.fps))
    v.fade_from(card("paperFold", "fold  ·  vortex lattice  ·  paper shell aeroelasticity  ·  OpenFOAM RANS  ·  "
                                  "Gaussian-process surrogate  ·  optimisation  ·  6-DOF flight"), 0.6)
    v.hold(2.5)

    def design():
        mv.chapter_fold(v, base, "arrow preset")
        v.fade_from(crease_figure(base, "arrow"), 0.6)
        v.hold(3.5)
        lineup(v, [("dart", P("dart_elevator"), "#4fb3ff"), ("arrow", base, "#ff6b6b"),
                   ("winglet dart", P("winglet_dart"), "#c792ea"), ("glider", P("glider"), "#7fdbca")], 6.0,
               "1 · Design family", "parametric fold sequences from the same A4 sheet - dots mark the centre of gravity")

    def optim():
        mv.chapter_optim(v, res)
        v.hold(1.0)
        lineup(v, [("arrow (start)", base, "#ff6b6b"), ("optimised", best, ACC2)], 5.0, "5 · Optimisation result",
               "start vs optimum")

    chapters = [
        (1, "Design & fold", "parametric fold sequences, rigid-origami kinematics", design),
        (2, "Aero & aeroelastics", "vortex lattice with vortex lift, discrete-shell paper, modal coupling",
         lambda: mv.chapter_aero(v, base)),
        (3, "RANS CFD", "OpenFOAM on the aeroelastically deformed sheet", lambda: mv.chapter_cfd(v)),
        (4, "Surrogate training", "learn the correction from low fidelity to RANS, with uncertainty",
         lambda: mv.chapter_surrogate(v)),
        (5, "Optimisation", "fly furthest from the same throw" if res.get("objective") == "distance"
         else "best trimmed glide ratio that is still statically stable", optim),
        (6, "Flight", "four designs, one throw, three camera views, half speed", None)]
    for num, title, sub, fn in chapters:
        v.fade_from(card(title, sub, num), 0.5)
        v.hold(1.5)
        if fn:
            fn()
            print(f"chapter {num} done, frames {v.n}, {time.time() - t0:.0f}s", flush=True)
    flights = chapter_flight(v, [("dart", P("dart_elevator"), "#4fb3ff"), ("arrow", base, "#ff6b6b"),
                                 ("winglet dart", P("winglet_dart"), "#c792ea"), ("optimised", best, ACC2)], LAUNCH)
    st = {n: d["stats"] for n, d, _ in flights}
    v.fade_from(card("paperFold",
                     f"arrow {st['arrow']['distance']:.1f} m  ->  optimised {st['optimised']['distance']:.1f} m from the same throw   ·   "
                     f"{len(db.runs('done'))} RANS runs  ·  surrogate corrections only where they beat the low-fidelity model"), 0.6)
    v.hold(4.0)
    v.close()
    print("saved", path, v.n, "frames", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

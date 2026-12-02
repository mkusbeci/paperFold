"""Chase-camera video of one throw flown with three modelling approaches side by side.

    uv run python scripts/chase_video.py --design 730 --height 10 [--speed 1.0] [--frames 0,90,300]

Needs data/tower/<design>_h<height>/tower.json (scripts/tower_compare.py) and the coupled URANS flight
(data/urans_flight/<design>_v1_throw0[_h<height>]). Three chase cameras follow
  * the surrogate flight (GP surrogate: VLM + learned RANS correction, quasi-steady 6-DOF),
  * the RANS + aeroelastic flight (table anchored on steady RANS of the CFD-consistent elastic shape, static FSI),
  * the fully coupled URANS + aeroelastic + 6-DOF flight (paper coloured by the CFD surface pressure),
each at true scale, with the other two trails and airplanes in the same scene. Bottom: side and plan view with
live markers. Output: OneDrive archive/human_in_the_loop/13_chase_tower/chase_<design>_h<height>.mp4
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
from tower_video import state, world  # noqa: E402

OUT = Path(r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\13_chase_tower")
W, H, FPS = 1920, 1080, 30
PW, PH = 630, 560                     # one chase panel
TOPY = 128                            # panels start below the title band
APPROACH = {"gp": ("Surrogate", "GP: VLM + learned RANS correction", "#c77dff"),
            "rans_fsi": ("RANS + aeroelastic", "steady RANS on the CFD-consistent elastic shape", "#4fb3ff"),
            "urans": ("Fully coupled URANS", "unsteady RANS + elastic paper + 6-DOF", "#ffb547")}


def heading(d, t, dt=0.15):
    """Horizontal flight direction (unit vector, scene x/y) around time t, smoothed over +-dt."""
    a, b = state(d, max(t - dt, 0.0)), state(d, t + dt)
    v = np.array([b["x"] - a["x"], b["y"] - a["y"]])
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([1.0, 0.0])


def chart(res, keys, t, height, size=(W, H - TOPY - PH - 50)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "text.color": "#dde6ee", "axes.labelcolor": "#dde6ee",
                         "xtick.color": "#c0ccd8", "ytick.color": "#c0ccd8", "axes.edgecolor": "#56677a"})
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor="#0e141b")
    a0 = fig.add_axes([0.04, 0.17, 0.55, 0.72])
    a1 = fig.add_axes([0.65, 0.17, 0.33, 0.72])
    xmax = max(max(res[k]["x"]) for k in keys)
    ymax = max(3.0, max(max(abs(v) for v in res[k]["y"]) for k in keys) * 1.3)
    for ax in (a0, a1):
        ax.set_facecolor("#121a23")
        ax.grid(alpha=0.2)
    for k in keys:
        d = res[k]
        tt = np.asarray(d["t"])
        m = tt <= t + 1e-9
        col = APPROACH[k][2]
        lw = 3.2 if k == "urans" else 2.2
        landed = t >= tt[-1] - 1e-9
        lab = APPROACH[k][0] + (f": {d['stats']['distance']:.1f} m" if landed else "")
        a0.plot(np.asarray(d["x"])[m], np.asarray(d["h"])[m], color=col, lw=lw, label=lab)
        a1.plot(np.asarray(d["x"])[m], np.asarray(d["y"])[m], color=col, lw=lw)
        s = state(d, t)
        a0.plot([s["x"]], [s["h"]], "o", color=col, ms=8)
        a1.plot([s["x"]], [s["y"]], "o", color=col, ms=8)
    a0.add_patch(plt.Rectangle((-1.0, 0), 1.0, height, color="#5b6b7c"))
    a0.set_xlim(-1.5, xmax * 1.04)
    a0.set_ylim(0, max(max(max(res[k]["h"]) for k in keys), height) * 1.12)
    a0.set_xlabel("forward distance [m]"); a0.set_ylabel("height [m]")
    a0.set_title("side view", color="#e8eef4", fontsize=13)
    a0.legend(facecolor="#121a23", edgecolor="#56677a", fontsize=11, loc="upper right")
    a1.set_xlim(-1.5, xmax * 1.04); a1.set_ylim(-ymax, ymax)
    a1.set_xlabel("forward distance [m]"); a1.set_ylabel("sideways [m]")
    a1.set_title("plan view", color="#e8eef4", fontsize=13)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=730)
    ap.add_argument("--height", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=1.0, help="flight seconds per video second")
    ap.add_argument("--urans", default="")
    ap.add_argument("--archive", default=str(OUT))
    ap.add_argument("--name", default="run-8 champion")
    ap.add_argument("--frames", default="", help="test: comma-separated frame indices rendered as stills only")
    a = ap.parse_args()
    td = ROOT / "data" / "tower" / f"{a.design}_h{a.height:g}"
    res = json.loads((td / "tower.json").read_text())
    keys = [k for k in APPROACH if k in res]
    if a.urans:
        ud = Path(a.urans)
    else:
        ud = ROOT / "data" / "urans_flight" / (f"{a.design}_v1_throw0" + ("" if a.height == 1.8 else f"_h{a.height:g}"))
    meta = json.loads((ud / "steady" / "case.json").read_text())
    cg = np.array(meta["case"]["ref"]["cg"])
    fl = json.loads((ud / "flight.json").read_text())
    rec = fl["records"]
    trec = np.array([r["t"] for r in rec])
    surf = {round(float(p.name), 6): p for p in (ud / "urans" / "postProcessing" / "paperSurface").iterdir() if p.is_dir()}
    base = [pv.read(str(surf[min(surf)] / nm)) for nm in ("paper.vtk", "paperSlave.vtk") if (surf[min(surf)] / nm).exists()]
    model = base[0].merge(base[1:]) if len(base) > 1 else base[0]
    tend = max(res[k]["t"][-1] for k in keys)
    n_frames = int(np.ceil(tend / a.speed * FPS)) + 1
    out = Path(a.archive)
    out.mkdir(parents=True, exist_ok=True)
    name = f"chase_{a.design}_h{a.height:g}"
    only = [int(v) for v in a.frames.split(",")] if a.frames else None
    enc = None if only else subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(out / f"{name}.mp4")], stdin=subprocess.PIPE)

    # static scene: ground grid (1 m), 5 m distance lines, tower, landing-zone posts
    xmax = max(max(res[k]["x"]) for k in keys) + 10
    ground = pv.Plane(center=(xmax / 2 - 3, 0, 0), direction=(0, 0, 1), i_size=xmax + 6, j_size=40,
                      i_resolution=int(xmax + 6), j_resolution=40)
    turf = pv.Plane(center=(xmax / 2 - 3, 0, -0.01), direction=(0, 0, 1), i_size=xmax + 200, j_size=240)
    tower = pv.Box(bounds=(-1.0, 0.0, -0.5, 0.5, 0.0, a.height))
    posts = [pv.Box(bounds=(x - 0.03, x + 0.03, -0.03 + yy, 0.03 + yy, 0.0, 1.2))
             for x in range(5, int(xmax), 5) for yy in (-3.0, 3.0)]
    lines5 = [pv.Line((x, -20, 0.005), (x, 20, 0.005)) for x in range(5, int(xmax), 5)]
    labels = np.array([[x, 3.0, 1.45] for x in range(5, int(xmax), 5)], float)
    plots = []
    for k in keys:
        p = pv.Plotter(off_screen=True, window_size=(PW, PH))
        p.set_background("#5d7d9c", top="#a9c4dc")
        p.enable_anti_aliasing("ssaa")
        p.add_mesh(turf, color="#3f5a3b")
        p.add_mesh(ground, color="#86a07c", style="wireframe", opacity=0.55, line_width=1)
        for ln in lines5:
            p.add_mesh(ln, color="#e9f0e4", line_width=3)
        for b in posts:
            p.add_mesh(b, color="#f0f0f0")
        p.add_point_labels(labels, [f"{int(x)} m" for x in labels[:, 0]], font_size=16, text_color="white",
                           shape=None, show_points=False, always_visible=False)
        p.add_mesh(tower, color="#6b7a88")
        plots.append(p)
    canvas0 = np.zeros((H, W, 3), np.uint8)
    g = np.linspace(0, 1, H)[:, None, None]
    canvas0[:] = (np.array([7, 10, 14], float) * (1 - g) + np.array([22, 31, 42], float) * g).astype(np.uint8)
    frame = None
    for fi in (only or range(n_frames)):
        t = min(fi * a.speed / FPS, tend)
        # current airplanes of every approach (world frame) and their trails
        ships, trails = {}, {}
        for k in keys:
            d = res[k]
            s = state(d, t)
            if k == "urans":
                kk = int(np.searchsorted(trec, t + 1e-9)) - 1
                r = rec[max(kk, 0)]
                sd = surf.get(round(r["t"], 6))
                parts = []
                if sd is not None:
                    for nm in ("paper.vtk", "paperSlave.vtk"):
                        f = sd / nm
                        if f.exists():
                            mm = pv.read(str(f))
                            mm["Cp"] = np.asarray(mm.cell_data["p"]) / (0.5 * r["V"] ** 2)
                            mm.points = world(mm.points, cg, np.array([s["x"], s["y"], -s["h"]]), s["roll"], s["pitch"],
                                              s["yaw"])
                            parts.append(mm)
                ships[k] = parts
            else:
                m = model.copy()
                m.points = world(m.points, cg, np.array([s["x"], s["y"], -s["h"]]), s["roll"], s["pitch"], s["yaw"])
                ships[k] = [m]
            tt = np.asarray(d["t"])
            msk = tt <= t + 1e-9
            P = np.c_[np.asarray(d["x"])[msk], np.asarray(d["y"])[msk], np.asarray(d["h"])[msk]]
            P = np.vstack([P, [s["x"], s["y"], s["h"]]])
            trails[k] = P
        canvas = canvas0.copy()
        im = None
        for j, (k, p) in enumerate(zip(keys, plots)):
            for nm in [n for n in p.actors if n.startswith("dyn_")]:
                p.remove_actor(nm)
            s = state(res[k], t)
            P = np.array([s["x"], s["y"], s["h"]])
            hd = heading(res[k], t)
            cam = P + np.r_[-0.75 * hd, 0.0] + np.array([0.0, 0.0, 0.24])
            foc = P + np.r_[0.25 * hd, 0.0] + np.array([0.0, 0.0, -0.02])
            for kk in keys:
                if len(trails[kk]) > 1:
                    p.add_mesh(pv.lines_from_points(trails[kk]), color=APPROACH[kk][2],
                               line_width=4 if kk == k else 2, opacity=1.0 if kk == k else 0.6, name=f"dyn_tr_{kk}")
                if kk != k and np.linalg.norm(trails[kk][-1] - cam) < 1.5:
                    continue                           # a ghost right next to the camera would hide the view
                for q, mm in enumerate(ships[kk]):
                    if kk == "urans" and kk == k:      # own panel: CFD surface pressure
                        p.add_mesh(mm, scalars="Cp", cmap="coolwarm", clim=(-0.5, 0.5), show_scalar_bar=False,
                                   smooth_shading=True, ambient=0.35, name=f"dyn_s_{kk}_{q}")
                    else:                              # other approaches: translucent ghosts in their colour
                        p.add_mesh(mm, color=APPROACH[kk][2], smooth_shading=True, opacity=1.0 if kk == k else 0.45,
                                   ambient=0.45, name=f"dyn_s_{kk}_{q}")
            p.camera_position = [tuple(cam), tuple(foc), (0, 0, 1)]
            p.camera.view_angle = 42
            p.camera.clipping_range = (0.05, 400)
            p.render()
            img = np.asarray(p.screenshot(return_img=True))[..., :3]
            x0 = 10 + j * (PW + 6)
            canvas[TOPY:TOPY + PH, x0:x0 + PW] = img
        ch = chart(res, keys, t, a.height)
        y0 = TOPY + PH + 44
        canvas[y0:y0 + ch.shape[0], :] = ch[:, :W]
        im = Image.fromarray(canvas)
        ov.draw_text(im, f"{'Tower' if a.height > 3 else 'Hand'} throw from {a.height:g} m, chase view: design {a.design} ({a.name}), three ways to "
                         "simulate the same flight", (30, 14, W - 30, 62), 34, ov.FG, bold=True, max_lines=1)
        ov.draw_text(im, f"same release: {fl['throw']['speed']:g} m/s, pitch {fl['throw']['pitch']:g}°  ·  true-scale "
                         "airplanes, camera 0.75 m behind  ·  white lines every 5 m  ·  other approaches as ghosts  ·  "
                         "URANS paper coloured by pressure (Cp)", (30, 66, W - 30, 112), 21, ov.ACCENT, max_lines=1)
        for j, k in enumerate(keys):
            x0 = 10 + j * (PW + 6)
            d = res[k]
            s = state(d, t)
            done = t >= d["t"][-1] - 1e-9
            col = tuple(int(APPROACH[k][2][i:i + 2], 16) for i in (1, 3, 5))
            ov.draw_text(im, APPROACH[k][0], (x0 + 12, TOPY + 8, x0 + PW - 12, TOPY + 44), 28, col, bold=True,
                         max_lines=1)
            ov.draw_text(im, APPROACH[k][1], (x0 + 12, TOPY + 44, x0 + PW - 12, TOPY + 70), 17, ov.FG, max_lines=1)
            info = (f"landed at {d['stats']['distance']:.1f} m" if done else
                    f"{s['x']:5.1f} m  ·  h {s['h']:4.1f} m  ·  {s['V']:4.1f} m/s  ·  α {s['alpha']:4.1f}°  ·  "
                    f"bank {int(round(s['roll'])):+d}°")
            ov.draw_text(im, info, (x0 + 12, TOPY + PH - 40, x0 + PW - 12, TOPY + PH - 8), 21,
                         col if done else ov.FG, bold=done, max_lines=1)
        ov.draw_text(im, f"t = {t:5.2f} s", (W - 260, TOPY + PH + 8, W - 30, TOPY + PH + 40), 24, ov.FG, max_lines=1)
        frame = np.asarray(im)
        if only:
            Image.fromarray(frame).save(td / f"chase_{fi:04d}.png")
        else:
            enc.stdin.write(np.ascontiguousarray(frame).tobytes())
    if enc:
        for _ in range(int(4 * FPS)):
            enc.stdin.write(np.ascontiguousarray(frame).tobytes())
        enc.stdin.close()
        enc.wait()
        print("wrote", out / f"{name}.mp4")


if __name__ == "__main__":
    main()

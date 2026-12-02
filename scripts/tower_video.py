"""Review video of the 10 m tower throw: one design, one release, every modelling approach.

    uv run python scripts/tower_video.py [--design 463] [--height 10] [--speed 1.0] [--urans DIR --archive DIR --name TEXT]

Needs data/tower/<design>_h<height>/tower.json (scripts/tower_compare.py) and, for the close-up, the URANS flight
(data/urans_flight/<design>_v1_throw0_h<height>). Top: wide 3D scene with the tower, every approach's trajectory and a
(8x enlarged) airplane at its current position; bottom left: close-up of the URANS paper surface (colour =
Cp, true scale). bottom right: side view, airspeed and angle of attack against time with a time cursor.
Output: OneDrive archive/human_in_the_loop/11_tower_throw/tower_<design>_h<height>.mp4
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

from paperfold.flight.sim import euler_to_quat, quat_to_R  # noqa: E402
from paperfold.viz import overlay as ov  # noqa: E402
from tower_compare import COLOR, LABEL, OUT  # noqa: E402

W, H, FPS = 1920, 1080, 30
G2B = np.diag([-1.0, 1.0, -1.0])
ZUP = np.diag([1.0, 1.0, -1.0])
ORDER = ("vlm", "gp", "calibrated", "rans", "rans_bl", "rans_fsi", "urans")
SHORT = {"vlm": "VLM (no RANS)", "gp": "GP surrogate", "calibrated": "study fast model",
         "rans": "RANS-anchored", "rans_bl": "RANS, resolved wall", "rans_fsi": "RANS, CFD-consistent shape",
         "urans": "URANS coupled"}


def world(Xg, cg, pos_ned, roll, pitch, yaw, scale=1.0):
    R = quat_to_R(euler_to_quat(np.radians(roll), np.radians(pitch), np.radians(yaw)))
    xb = (G2B @ (np.asarray(Xg) - cg).T).T * scale
    return (ZUP @ (np.asarray(pos_ned)[:, None] + R @ xb.T)).T


def state(d, t):
    """Interpolated state of a flight at time t (held at the landing point after the end)."""
    tt = np.asarray(d["t"])
    t = min(t, tt[-1])
    return {q: float(np.interp(t, tt, d[q])) for q in ("x", "y", "h", "V", "alpha", "pitch", "roll", "yaw")}


def chart(res, keys, t, height, size=(1400, 430)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "text.color": "#dde6ee", "axes.labelcolor": "#dde6ee",
                         "xtick.color": "#c0ccd8", "ytick.color": "#c0ccd8", "axes.edgecolor": "#56677a"})
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor="#0e141b")
    a0 = fig.add_axes([0.045, 0.14, 0.38, 0.76])
    a1 = fig.add_axes([0.48, 0.14, 0.235, 0.76])
    a2 = fig.add_axes([0.755, 0.14, 0.235, 0.76])
    tmax = max(res[k]["t"][-1] for k in keys)
    xmax = max(max(res[k]["x"]) for k in keys)
    for ax in (a0, a1, a2):
        ax.set_facecolor("#121a23")
        ax.grid(alpha=0.2)
    for k in keys:
        d = res[k]
        tt = np.asarray(d["t"])
        m = tt <= t + 1e-9
        lw = 3.0 if k == "urans" else 1.6
        a0.plot(np.asarray(d["x"])[m], np.asarray(d["h"])[m], color=COLOR[k], lw=lw,
                label=f"{SHORT[k]}: {d['stats']['distance']:.1f} m" if (t >= tt[-1] - 1e-9) else SHORT[k])
        s = state(d, t)
        a0.plot([s["x"]], [s["h"]], "o", color=COLOR[k], ms=7 if k == "urans" else 5)
        a1.plot(tt[m], np.asarray(d["V"])[m], color=COLOR[k], lw=lw)
        a2.plot(tt[m], np.asarray(d["alpha"])[m], color=COLOR[k], lw=lw)
    a0.set_xlim(0, xmax * 1.03)
    a0.set_ylim(0, height + 1.0)
    a0.set_xlabel("forward distance [m]")
    a0.set_ylabel("height [m]")
    a0.set_title("side view", color="#e8eef4", fontsize=13)
    a0.legend(facecolor="#121a23", edgecolor="#56677a", fontsize=9, loc="upper right")
    for ax, lab, lim in ((a1, "airspeed [m/s]", (0, 12)), (a2, "angle of attack [°]", (-5, 25))):
        ax.set_xlim(0, tmax)
        ax.set_ylim(*lim)
        ax.axvline(t, color="#56677a", lw=1)
        ax.set_title(lab, color="#e8eef4", fontsize=12)
        ax.set_xlabel("time [s]")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=463)
    ap.add_argument("--height", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=1.0, help="flight seconds per video second")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--frames", default="", help="test: comma-separated frame indices to render as stills only")
    ap.add_argument("--urans", default="", help="URANS flight folder (default data/urans_flight/<design>_v1_throw0_h<height>)")
    ap.add_argument("--archive", default=str(OUT), help="output folder of the video")
    ap.add_argument("--name", default="arrow", help="what the design is, for the title")
    a = ap.parse_args()
    out = Path(a.archive)
    td = ROOT / "data" / "tower" / f"{a.design}_h{a.height:g}"
    res = json.loads((td / "tower.json").read_text())
    keys = [k for k in ORDER if k in res]
    ud = Path(a.urans) if a.urans else ROOT / "data" / "urans_flight" / f"{a.design}_v1_throw0_h{a.height:g}"
    meta = json.loads((ud / "steady" / "case.json").read_text())
    cg = np.array(meta["case"]["ref"]["cg"])
    fl = json.loads((ud / "flight.json").read_text())
    rec = fl["records"]
    surf = {round(float(p.name), 6): p for p in (ud / "urans" / "postProcessing" / "paperSurface").iterdir()
            if p.is_dir()}
    base = [pv.read(str(surf[min(surf)] / nm)) for nm in ("paper.vtk", "paperSlave.vtk")
            if (surf[min(surf)] / nm).exists()]
    model = base[0].merge(base[1:]) if len(base) > 1 else base[0]
    tend = max(res[k]["t"][-1] for k in keys)
    n_frames = int(np.ceil(tend / a.speed * FPS)) + 1
    out.mkdir(parents=True, exist_ok=True)
    name = f"tower_{a.design}_h{a.height:g}"
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")],
                           stdin=subprocess.PIPE)
    wide = pv.Plotter(off_screen=True, window_size=(W, 470))
    wide.set_background("#0b1016", top="#22303f")
    wide.enable_anti_aliasing("ssaa")
    close = pv.Plotter(off_screen=True, window_size=(520, 430))
    close.set_background("#0b1016", top="#22303f")
    close.enable_anti_aliasing("ssaa")
    xmax = max(max(res[k]["x"]) for k in keys)
    tower = pv.Box(bounds=(-1.0, 0.0, -0.5, 0.5, 0.0, a.height))
    ground = pv.Plane(center=(xmax / 2, 0, 0), direction=(0, 0, 1), i_size=xmax + 8, j_size=16,
                      i_resolution=int(xmax + 8) // 2, j_resolution=8)
    trec = np.array([r["t"] for r in rec])
    pp = {k: [] for k in keys}
    only = [int(v) for v in a.frames.split(",")] if a.frames else None
    for fi in (only or range(n_frames)):
        t = min(fi * a.speed / FPS, tend)
        wide.clear_actors()
        wide.add_mesh(ground, color="#3a4a5c", style="wireframe", opacity=0.45)
        wide.add_mesh(tower, color="#5b6b7c", opacity=0.9)
        for k in keys:
            d = res[k]
            tt = np.asarray(d["t"])
            m = tt <= t + 1e-9
            P = np.c_[np.asarray(d["x"])[m], np.asarray(d["y"])[m], np.asarray(d["h"])[m]]
            if len(P) > 1:
                wide.add_mesh(pv.lines_from_points(P), color=COLOR[k], line_width=5 if k == "urans" else 3)
            s = state(d, t)
            g = model.copy()
            g.points = world(g.points, cg, np.array([s["x"], s["y"], -s["h"]]), s["roll"], s["pitch"], s["yaw"],
                             scale=8.0)
            wide.add_mesh(g, color=COLOR[k], smooth_shading=True)
        foc = np.array([(xmax - 2.0) / 2, 0.0, a.height * 0.42])
        dist = (xmax + 6.0) / 2 / (np.tan(np.radians(10.0)) * W / 470)
        wide.camera_position = [tuple(foc + np.array([0.0, -dist, dist * 0.12])), tuple(foc), (0, 0, 1)]
        wide.camera.view_angle = 20
        wide.render()
        img3d = np.asarray(wide.screenshot(return_img=True))[..., :3]
        # close-up: URANS paper surface with Cp (last chunk at or before t)
        k = int(np.searchsorted(trec, t + 1e-9)) - 1
        r = rec[max(k, 0)]
        sd = surf.get(round(r["t"], 6))
        close.clear_actors()
        if sd is not None:
            pos = np.array([0.0, 0.0, 0.0])
            for nm in ("paper.vtk", "paperSlave.vtk"):
                f = sd / nm
                if f.exists():
                    mm = pv.read(str(f))
                    mm["Cp"] = np.asarray(mm.cell_data["p"]) / (0.5 * r["V"] ** 2)
                    mm.points = world(mm.points, cg, pos, r["roll"], r["pitch"], r["yaw"])
                    close.add_mesh(mm, scalars="Cp", cmap="coolwarm", clim=(-0.4, 0.4), show_scalar_bar=False,
                                   smooth_shading=True)
            close.camera_position = [(-0.40, -0.55, 0.33), (0.0, 0.0, 0.0), (0, 0, 1)]
            close.camera.view_angle = 30
        close.render()
        imgc = np.asarray(close.screenshot(return_img=True))[..., :3]
        ch = chart(res, keys, t, a.height)
        g = np.linspace(0, 1, H)[:, None, None]
        canvas = np.repeat((np.array([7, 10, 14], float) * (1 - g) + np.array([22, 31, 42], float) * g), W, axis=1)
        canvas = canvas.astype(np.uint8)
        canvas[135:605, :] = img3d
        canvas[610:1040, 0:520] = imgc
        canvas[610:1040, 520:1920] = ch[:, :1400]
        im = Image.fromarray(canvas)
        ov.draw_text(im, f"{'Tower throw' if a.height > 3 else 'Hand throw'} from {a.height:g} m: design {a.design} ({a.name}), one release, "
                         f"{len(keys)} modelling approaches", (40, 18, W - 40, 70), 36, ov.FG, bold=True, max_lines=1)
        ov.draw_text(im, f"{fl['throw']['speed']:g} m/s, pitch {fl['throw']['pitch']:g}° · quasi-steady 6-DOF on "
                         "VLM / surrogate / calibrated / RANS-anchored tables vs coupled URANS + aeroelastics + 6-DOF "
                         "(orange, thick) · airplanes drawn 8x enlarged",
                     (40, 74, W - 40, 132), 22, ov.ACCENT, max_lines=2)
        ov.draw_text(im, "URANS close-up: paper surface, colour = Cp", (12, 616, 510, 644), 18, ov.FG, max_lines=1)
        ov.draw_text(im, f"t = {t:.2f} s   URANS: V = {r['V']:.2f} m/s, α = {r['alpha']:.1f}°, "
                         f"bank {r['roll']:.1f}°, deflection {r['defl_mm']:.2f} mm"
                         + ("   (landed)" if t >= trec[-1] and rec[-1]["h"] <= 0 else ""),
                     (40, 1045, W - 40, 1078), 24, ov.FG, max_lines=1)
        frame = np.asarray(im)
        enc.stdin.write(np.ascontiguousarray(frame).tobytes())
        if only or (a.stills and fi % 60 == 0):
            Image.fromarray(frame).save(td / f"still_{fi:04d}.png")
    for _ in range(int(4 * FPS)):
        enc.stdin.write(np.ascontiguousarray(frame).tobytes())
    enc.stdin.close()
    enc.wait()
    print("wrote", out / f"{name}.mp4")


if __name__ == "__main__":
    main()

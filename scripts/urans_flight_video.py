"""Review video + comparison figure of the coupled URANS flight vs the quasi-steady flight simulation.

    uv run python scripts/urans_flight_video.py [--dir data/urans_flight/591_v1_throw0] [--stills]

Left: the deformed CFD paper surface of every 10 ms chunk (colour = Cp), flown along the URANS trajectory; a ghost
(translucent) flies the quasi-steady RANS-anchored trajectory of the study. Right: trajectory, angle of attack, pitch,
CL and wing deflection against time. One frame per chunk at 30 fps (~3.3x slow motion).
Output: OneDrive archive/human_in_the_loop/08_urans_flight/ (+ comparison PNG).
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

from paperfold.flight.sim import euler_to_quat, quat_to_R  # noqa: E402
from paperfold.viz import overlay as ov  # noqa: E402

OUT = Path(r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\08_urans_flight")
W, H, FPS = 1920, 1080, 30
G2B = np.diag([-1.0, 1.0, -1.0])
ZUP = np.diag([1.0, 1.0, -1.0])            # NED -> x fwd, y, z up (display)


def world(Xg, cg, pos_ned, roll, pitch, yaw, scale=1.0):
    """Geometry-frame points -> display world (z up)."""
    R = quat_to_R(euler_to_quat(np.radians(roll), np.radians(pitch), np.radians(yaw)))
    xb = (G2B @ (np.asarray(Xg) - cg).T).T * scale
    return (ZUP @ (np.asarray(pos_ned)[:, None] + R @ xb.T)).T


def load(d: Path):
    fl = json.loads((d / "flight.json").read_text())
    ref = json.loads((d / "reference.json").read_text())
    meta = json.loads((d / "steady" / "case.json").read_text())
    surf = {}
    base = d / "urans" / "postProcessing" / "paperSurface"
    for p in base.iterdir():
        if p.is_dir():
            surf[round(float(p.name), 6)] = p
    return fl, ref, meta, surf


def chart(fl, ref, k, size=(860, 860)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "text.color": "#dde6ee", "axes.labelcolor": "#dde6ee",
                         "xtick.color": "#c0ccd8", "ytick.color": "#c0ccd8", "axes.edgecolor": "#56677a"})
    R = fl["records"][: k + 1]
    t = np.array([0.0] + [r["t"] for r in R])
    first = fl["records"][0]
    q0 = {"x": 0.0, "h": fl["throw"]["height"], "alpha": fl["throw"]["pitch"], "pitch": fl["throw"]["pitch"],
          "CL": first["CL"], "defl_mm": first["defl_mm"]}
    ser = lambda key: np.array([q0[key]] + [r[key] for r in R])  # noqa: E731
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor="#0e141b")
    axs = [fig.add_axes([0.11, 0.70, 0.38, 0.25]), fig.add_axes([0.11, 0.38, 0.38, 0.22]),
           fig.add_axes([0.58, 0.38, 0.38, 0.22]), fig.add_axes([0.11, 0.07, 0.38, 0.22]),
           fig.add_axes([0.58, 0.07, 0.38, 0.22])]
    cols = {"urans": "#ffb547", "anchored": "#4fb3ff", "lofi": "#8b9bab"}
    labs = {"urans": "URANS + aeroelastic (this run)", "anchored": "quasi-steady, RANS-anchored (study)",
            "lofi": "quasi-steady, fast model"}
    tmax = max(ref["anchored"]["t"][-1], ref["lofi"]["t"][-1], t[-1])
    for ax in axs:
        ax.set_facecolor("#121a23")
    # trajectory
    ax = axs[0]
    for kind in ("lofi", "anchored"):
        ax.plot(ref[kind]["x"], ref[kind]["h"], color=cols[kind], lw=1.6, label=labs[kind] + f" ({ref[kind]['distance']:.1f} m)")
    ax.plot(ser("x"), ser("h"), color=cols["urans"], lw=2.6, label=labs["urans"])
    ax.set_xlim(0, max(ref["anchored"]["x"][-1], ref["lofi"]["x"][-1]) * 1.05)
    ax.set_ylim(0, max(max(ref["lofi"]["h"]), max(ref["anchored"]["h"]), float(ser("h").max())) + 0.2)
    ax.set_xlabel("forward distance [m]")
    ax.set_ylabel("height [m]")
    ax.set_title("side view", fontsize=12, color="#e8eef4")
    # plan view: the URANS plane turns; the quasi-steady tables are symmetric (no lateral motion)
    axp = fig.add_axes([0.58, 0.70, 0.38, 0.25])
    axp.set_facecolor("#121a23")
    for kind in ("lofi", "anchored"):
        axp.plot(ref[kind]["x"], np.zeros(len(ref[kind]["x"])), color=cols[kind], lw=1.6,
                 label=labs[kind] + f" ({ref[kind]['distance']:.1f} m)")
    axp.plot(ser("x"), np.array([0.0] + [r["y"] for r in R]), color=cols["urans"], lw=2.6, label=labs["urans"])
    axp.set_xlim(ax.get_xlim())
    axp.set_ylim(-6, 2)
    axp.set_xlabel("forward distance [m]")
    axp.set_ylabel("sideways [m]")
    axp.set_title("plan view (from above)", fontsize=12, color="#e8eef4")
    axp.legend(facecolor="#121a23", edgecolor="#56677a", fontsize=8, loc="lower right")
    for ax, key, rk, lab in ((axs[1], "alpha", "alpha", "angle of attack [°]"), (axs[2], "pitch", "pitch", "pitch [°]"),
                             (axs[3], "CL", "CL", "lift coefficient CL")):
        for kind in ("lofi", "anchored"):
            ax.plot(ref[kind]["t"], ref[kind][rk], color=cols[kind], lw=1.3)
        ax.plot(t, ser(key), color=cols["urans"], lw=2.0)
        ax.set_xlim(0, tmax)
        ax.set_title(lab, fontsize=12, color="#e8eef4")
    ax = axs[4]
    ax.plot(t, ser("defl_mm"), color=cols["urans"], lw=2.0)
    ax.set_xlim(0, tmax)
    ax.set_ylim(0, max(1.0, float(ser("defl_mm").max()) * 1.2))
    ax.set_title("max wing deflection [mm] (URANS)", fontsize=12, color="#e8eef4")
    for ax in axs[1:]:
        ax.set_xlabel("time [s]")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "urans_flight" / "591_v1_throw0"))
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    d = Path(a.dir)
    fl, ref, meta, surf = load(d)
    cg = np.array(meta["case"]["ref"]["cg"])
    V0 = fl["throw"]["speed"]
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"urans_flight_{d.name}"
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / f"{name}.mp4")],
                           stdin=subprocess.PIPE)
    pl = pv.Plotter(off_screen=True, window_size=(1060, 900))
    pl.set_background("#0b1016", top="#22303f")
    pl.enable_anti_aliasing("ssaa")
    rec = fl["records"]
    ra = ref["anchored"]
    tr = np.array(ra["t"])
    ghost_src = None
    path_u = []
    n = len(rec)
    for k in range(0, n, a.every):
        r = rec[k]
        key = round(r["t"], 6)
        sd = surf.get(key)
        if sd is None:
            continue
        pl.clear_actors()
        meshes = []
        for nm in ("paper.vtk", "paperSlave.vtk"):
            f = sd / nm
            if f.exists():
                m = pv.read(str(f))
                m["Cp"] = np.asarray(m.cell_data["p"]) / (0.5 * r["V"] ** 2)
                meshes.append(m)
        pos = np.array([r["x"], r["y"], -r["h"]])
        if ghost_src is None:
            ghost_src = meshes[0].copy()
        for m in meshes:
            m.points = world(m.points, cg, pos, r["roll"], r["pitch"], r["yaw"])
            pl.add_mesh(m, scalars="Cp", cmap="coolwarm", clim=(-1.2, 1.2), show_scalar_bar=False, smooth_shading=True)
        # ghost: quasi-steady anchored flight at the same time
        i = int(np.argmin(np.abs(tr - r["t"])))
        gpos = np.array([ra["x"][i], 0.0, -ra["h"][i]])
        g = ghost_src.copy()
        g.points = world(g.points, cg, gpos, 0.0, ra["pitch"][i], 0.0)
        pl.add_mesh(g, color="#4fb3ff", opacity=0.35)
        path_u.append(ZUP @ pos)
        if len(path_u) > 1:
            pl.add_mesh(pv.lines_from_points(np.array(path_u)), color="#ffb547", line_width=3)
        gp = np.c_[np.array(ra["x"][:i + 1]), np.zeros(i + 1), np.array(ra["h"][:i + 1])]
        if len(gp) > 1:
            pl.add_mesh(pv.lines_from_points(gp), color="#4fb3ff", line_width=2, opacity=0.6)
        # ground grid
        x0 = ZUP @ pos
        gr = pv.Plane(center=(x0[0], 0, 0), direction=(0, 0, 1), i_size=4, j_size=2, i_resolution=16, j_resolution=8)
        pl.add_mesh(gr, color="#3a4a5c", style="wireframe", opacity=0.5)
        foc = x0 + np.array([0.02, 0, 0])
        pl.camera_position = [tuple(foc + np.array([-0.55, -0.75, 0.32])), tuple(foc), (0, 0, 1)]
        pl.camera.view_angle = 30
        pl.render()
        img3d = np.asarray(pl.screenshot(return_img=True))[..., :3]
        ch = chart(fl, ref, k)
        g = np.linspace(0, 1, H)[:, None, None]
        canvas = np.repeat((np.array([7, 10, 14], float) * (1 - g) + np.array([22, 31, 42], float) * g), W, axis=1)
        canvas = canvas.astype(np.uint8)
        canvas[140:140 + 900, 0:1060] = img3d
        canvas[140:140 + 860, 1060:1920] = ch[:, :860]
        im = Image.fromarray(canvas)
        ov.draw_text(im, f"Free flight: unsteady RANS + aeroelastics + 6-DOF – design {fl['design']} "
                         f"(structural model {fl['structure']})",
                     (40, 20, W - 40, 72), 36, ov.FG, bold=True, max_lines=1)
        ov.draw_text(im, f"standard throw {V0:g} m/s, pitch {fl['throw']['pitch']:g}°, from {fl['throw']['height']:g} m · "
                         "OpenFOAM k-ω SST, body-fixed mesh, MRF rotation, mesh motion · coupled every 10 ms · "
                         "ghost (blue) = quasi-steady flight of the study",
                     (40, 76, W - 40, 132), 22, ov.ACCENT, max_lines=2)
        ov.draw_text(im, f"t = {r['t']:.2f} s   V = {r['V']:.2f} m/s   α = {r['alpha']:.1f}°   pitch = {r['pitch']:.1f}°   "
                         f"CL = {r['CL']:.3f}   deflection {r['defl_mm']:.1f} mm   colour: Cp",
                     (40, 1040, W - 40, 1075), 24, ov.FG, max_lines=1)
        frame = np.asarray(im)
        enc.stdin.write(np.ascontiguousarray(frame).tobytes())
        if a.stills and k % 50 == 0:
            Image.fromarray(frame).save(ROOT / "data" / "urans_flight" / f"still_{k:04d}.png")
    # final: hold the comparison chart full screen
    ch = chart(fl, ref, n - 1, size=(1840, 940))
    canvas = np.zeros((H, W, 3), np.uint8) + 12
    canvas[120:120 + 940, 40:40 + 1840] = ch
    im = Image.fromarray(canvas)
    last = rec[-1]
    gd = float(np.hypot(last['x'], last['y']))
    ov.draw_text(im, f"URANS flight: {gd:.1f} m from launch ({last['x']:.1f} m forward, {abs(last['y']):.1f} m "
                     f"{'left' if last['y'] < 0 else 'right'}, heading {last['yaw']:+.0f}°) in {last['t']:.2f} s · "
                     f"quasi-steady RANS-anchored {ref['anchored']['distance']:.1f} m · fast model "
                     f"{ref['lofi']['distance']:.1f} m (both straight)",
                 (40, 30, W - 40, 100), 34, ov.FG, bold=True, max_lines=1)
    final = np.asarray(im)
    Image.fromarray(final).save(OUT / f"{name}_comparison.png")
    for _ in range(int(5 * FPS)):
        enc.stdin.write(np.ascontiguousarray(final).tobytes())
    enc.stdin.close()
    enc.wait()
    print("wrote", OUT / f"{name}.mp4")


if __name__ == "__main__":
    main()

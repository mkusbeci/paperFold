"""Short LinkedIn reel (~10 s): the champion flies through cross-flow slice planes, the tip vortices roll up.

    uv run python scripts/cfd_reel.py [--size 1080x1080] [--out <promo>/linkedin_cfd_reel] [--stills 1,4,8]

Data: the RANS solution (OpenFOAM k-omega SST, 5 m/s) of the study champion (design 591) at alpha = 8 deg, the
condition closest to its trim (6.9 deg). The CFD frame is fixed to the airplane; the slice planes are fixed in the
air, so in this frame they travel aft along the free-stream direction - the airplane "passes through" them, and every
plane it has passed keeps showing the wake that the airplane left in it (streamwise vorticity omega.u / |U|,
normalised with the airplane length L and V). Streamlines from the trailing edge are revealed as far as the airplane
has flown. Needs the internal-field VTK of the case (written on demand with foamToVTK in WSL, see final_video.py).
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

from paperfold.surrogate import db  # noqa: E402
from paperfold.viz import overlay as ov  # noqa: E402

PROMO = Path(r"C:\Users\mkusb\OneDrive\paperFold")
MUSIC = PROMO / "soundtracks" / "05_short_clips_and_reels_B.mp3"
DESIGN, ALPHA = 591, 8.0
FPS, DUR = 30, 10.0

# plane schedule (body frame, metres along the free-stream direction from the nose; video seconds)
S0, S1 = -0.14, 0.62            # planes appear ahead of the nose, fade out far behind the tail
VP = 0.115                      # plane speed in video m/s (real 5 m/s -> ~43x slow motion)
DT = 0.52                       # a new plane every DT seconds
T_STOP = 8.3                    # time slows to a stop here (end card)
WS_LIM = 3.0                    # colour limit of omega_s * L / V
PATCH_Y, PATCH_N = (-0.15, 0.15), (-0.085, 0.115)


def find_run(design=DESIGN, alpha=ALPHA) -> dict:
    for r in db.runs("done"):
        if r["design_id"] == design and abs(r["alpha"] - alpha) < 1e-6 and r["V"] == 5.0 and r["beta"] == 0:
            return r
    raise SystemExit(f"no RANS run of design {design} at alpha {alpha}")


def case_dir(design=DESIGN, alpha=ALPHA) -> Path:
    return Path(find_run(design, alpha)["case_dir"])


def load(case: Path, qcrit: bool = False):
    import final_video as fv          # foamToVTK helper (internal field)
    vtk = fv._ensure_internal_vtk(case)
    meta = json.loads((case / "case.json").read_text())
    U = np.array(meta["U"], float)
    V = float(np.linalg.norm(U))
    uh = U / V
    L = meta["case"]["ref"]["length"]
    paper = pv.read(str(sorted(case.glob("VTK/paper/*.vtk"))[-1])).extract_surface(algorithm=None).triangulate()
    m = pv.read(str(vtk)).clip_box([-0.3, 1.0, -0.3, 0.3, -0.25, 0.4], invert=False).cell_data_to_point_data()
    m = m.compute_derivative(scalars="U", vorticity=True, gradient=False, qcriterion=qcrit)
    ws = m["vorticity"] @ uh * L / V
    # the sheet is a zero-thickness baffle: point averaging across it gives meaningless gradients on the paper
    d = np.abs(m.compute_implicit_distance(paper)["implicit_distance"])
    ws[d < 0.003] = 0.0
    m["ws"] = ws
    m["dist"] = d
    if qcrit:
        q = np.asarray(m["qcriterion"]) * (L / V) ** 2
        q[d < 0.003] = 0.0
        m["Q"] = q
    m["Cp"] = (np.asarray(m["p"]) if "p" in m.array_names else np.zeros(m.n_points)) / (0.5 * V * V)
    m["up"] = m["U"] - U                                            # perturbation velocity (air frame)
    m = m.extract_cells(np.arange(m.n_cells))                       # plain unstructured grid for resampling
    sides = []
    for patch in ("paper", "paper_slave"):
        f = sorted(case.glob(f"VTK/{patch}/*.vtk"))
        if f:
            sd = pv.read(str(f[-1])).extract_surface(algorithm=None).triangulate()
            sd = sd.cell_data_to_point_data()
            sd["Cp"] = np.asarray(sd["p"]) / (0.5 * V * V)
            sides.append(sd)
    return dict(meta=meta, U=U, V=V, uh=uh, L=L, paper=paper, m=m, cells=meta.get("cells"), sides=sides,
                alpha=float(meta["case"]["alpha"]))


class Reel:
    def __init__(self, D, size):
        self.D = D
        self.W, self.H = size
        uh = D["uh"]
        self.ey = np.array([0.0, 1.0, 0.0])
        self.en = np.cross(uh, self.ey)                              # "up" across the flow
        self.p0 = np.array([0.0, 0.0, 0.01])
        ny, nn = 150, 100
        yy, zz = np.meshgrid(np.linspace(*PATCH_Y, ny), np.linspace(*PATCH_N, nn), indexing="ij")
        self.loc = (yy[..., None] * self.ey + zz[..., None] * self.en)          # (ny, nn, 3)
        self.grid_shape = (ny, nn)
        ay, an = np.meshgrid(np.linspace(PATCH_Y[0] + 0.01, PATCH_Y[1] - 0.01, 19),
                             np.linspace(PATCH_N[0] + 0.01, PATCH_N[1] - 0.01, 13), indexing="ij")
        self.aloc = ay[..., None] * self.ey + an[..., None] * self.en
        self.arrow = pv.Arrow(tip_length=0.35, tip_radius=0.12, shaft_radius=0.035)
        self.stream = self._streamlines()
        pl = pv.Plotter(off_screen=True, window_size=(self.W, self.H))
        pl.set_background("#05080c", top="#18222e")
        pl.enable_depth_peeling(number_of_peels=8)
        pl.enable_anti_aliasing("ssaa")
        pl.add_mesh(D["paper"], color="#f6f1e4", smooth_shading=False, specular=0.25, ambient=0.25)
        pl.add_mesh(D["paper"].extract_feature_edges(25), color="#8a7f6a", line_width=1.2)
        self.pl = pl
        self.dyn = []
        self.cam = None            # optional t -> (position, focal point, view angle)

    # ------------------------------------------------------------------ data
    def _streamlines(self):
        D = self.D
        m, uh = D["m"], D["uh"]
        P = D["paper"].points
        # seeds: small rings around the two vortex cores just behind the trailing edge (core = max |omega_s|)
        s_te = (P - self.p0) @ uh
        sl = m.slice(normal=uh, origin=self.p0 + uh * (s_te.max() + 0.02))
        tips = []
        for sgn in (-1, 1):
            w = np.where(np.sign(sl.points[:, 1]) == sgn, np.abs(sl["ws"]), 0.0)
            core = sl.points[np.argmax(w)]
            for r in (0.004, 0.008):
                for t in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                    tips.append(core + r * (np.cos(t) * self.ey + np.sin(t) * self.en))
        out = []
        for pts, col, rad in ((np.array(tips), "#ffe3a8", 0.0006),):
            st = m.streamlines_from_source(pv.PolyData(pts), vectors="U", max_length=1.0, max_steps=6000,
                                           integration_direction="forward", initial_step_length=0.2,
                                           terminal_speed=1e-4)
            st = st.tube(radius=rad, n_sides=8)
            st["s"] = (st.points - self.p0) @ uh
            out.append((st, col))
        return out

    def plane(self, s):
        D = self.D
        origin = self.p0 + D["uh"] * s
        pts = (origin + self.loc).reshape(-1, 3, order="F")
        g = pv.StructuredGrid()
        g.points = pts
        g.dimensions = (*self.grid_shape, 1)
        smp = g.sample(D["m"])
        ws = np.asarray(smp["ws"]).copy()
        ws[np.asarray(smp["vtkValidPointMask"]) == 0] = 0.0
        smp["ws"] = ws
        # in-plane perturbation velocity on a coarse grid -> arrows (the swirl around the cores, in the air frame)
        ga = pv.PolyData((origin + self.aloc).reshape(-1, 3))
        ga = ga.sample(D["m"])
        up = np.asarray(ga["up"])
        vin = np.outer(up @ self.ey, self.ey) + np.outer(up @ self.en, self.en)
        mag = np.linalg.norm(vin, axis=1)
        ok = (np.asarray(ga["vtkValidPointMask"]) > 0) & (mag > 0.07 * D["V"])
        arrows = None
        if ok.any():
            pa = pv.PolyData(ga.points[ok])
            pa["v"] = vin[ok] / mag[ok, None]
            pa["m"] = np.clip(mag[ok] / D["V"], 0, 0.3)
            arrows = pa.glyph(orient="v", scale="m", factor=0.055, geom=self.arrow)
        return smp, origin, arrows

    # ------------------------------------------------------------------ timeline
    @staticmethod
    def sim_time(t):
        """Video time -> 'flight' time: runs at speed 1, eases to a stop at T_STOP."""
        ease = 0.9
        if t < T_STOP - ease:
            return t
        u = min(1.0, (t - (T_STOP - ease)) / (2 * ease))
        return T_STOP - ease + 2 * ease * (u - u * u / 2)

    def frame(self, t, overlay=True):
        D, pl = self.D, self.pl
        for a in self.dyn:
            pl.remove_actor(a)
        self.dyn = []
        ts = self.sim_time(t)
        # slice planes: plane k spawned at k*DT, travels aft with the air
        k = 0
        s_reveal = S0 + VP * ts
        while k * DT <= ts:
            s = S0 + VP * (ts - k * DT)
            k += 1
            if s > S1:
                continue
            fade = min(1.0, (s - S0) / 0.06, (S1 - s) / 0.12)
            if fade <= 0.01:
                continue
            smp, origin, arrows = self.plane(s)
            tf = np.clip(np.abs(np.linspace(-1, 1, 41)) ** 0.9 * 1.25 - 0.08, 0, 0.95) * fade
            self.dyn.append(pl.add_mesh(smp, scalars="ws", cmap="RdBu_r", clim=(-WS_LIM, WS_LIM), opacity=tf,
                                        show_scalar_bar=False, lighting=False))
            if arrows is not None:
                self.dyn.append(pl.add_mesh(arrows, color="#eef4fa", opacity=0.75 * fade, lighting=False))
            # the glass sheet and its frame
            c = [origin + a * self.ey + b * self.en for a, b in ((PATCH_Y[0], PATCH_N[0]), (PATCH_Y[1], PATCH_N[0]),
                                                                 (PATCH_Y[1], PATCH_N[1]), (PATCH_Y[0], PATCH_N[1]))]
            quad = pv.PolyData(np.array(c), faces=[4, 0, 1, 2, 3])
            self.dyn.append(pl.add_mesh(quad, color="#7fb8ff", opacity=0.05 * fade, lighting=False))
            self.dyn.append(pl.add_mesh(pv.lines_from_points(np.array(c + [c[0]])), color="#9cc9ff",
                                        opacity=0.4 * fade, line_width=1.4))
        # streamlines as far as the airplane has flown
        for st, col in self.stream:
            part = st.clip_scalar(scalars="s", value=s_reveal, invert=True)
            if part.n_points:
                self.dyn.append(pl.add_mesh(part, color=col, opacity=0.85, smooth_shading=True))
        # camera: front-left 3/4 -> rear-left 3/4, slowly pulling back
        u = np.clip(t / T_STOP, 0, 1)
        u = u * u * (3 - 2 * u)
        az = np.radians(212 + 96 * u)
        el = np.radians(26 - 4 * u)
        r = 0.50 + 0.15 * u
        c = np.array([0.09 + 0.16 * u, 0.0, 0.012 + 0.010 * u])
        pos = c + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        va = 30 if self.W <= self.H else 26
        if self.cam is not None:
            pos, c, va = self.cam(t)
        pl.camera_position = [tuple(pos), tuple(c), (0, 0, 1)]
        pl.camera.view_angle = va
        pl.render()
        img = pl.screenshot(return_img=True)
        return self.overlay(img, t) if overlay else np.asarray(img)[..., :3]

    def overlay(self, img, t):
        W, H = self.W, self.H
        D = self.D
        im = Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).copy()
        mx, my = int(0.05 * W), int(0.045 * H)
        a_in = min(1.0, max(0.0, (t - 0.2) / 0.5))
        if a_in > 0:
            top = im.copy()
            ov._band(top, 0, int(0.22 * H), 0.85, 0.0)
            ov.draw_text(top, "Tip vortices rolling up behind a paper airplane",
                         (mx, my, W - mx, my + int(0.08 * H)), int(0.044 * H), ov.FG, bold=True, max_lines=2)
            ov.draw_text(top, f"RANS CFD of the study champion  ·  α = {ALPHA:.0f}°, V = {D['V']:.0f} m/s  ·  "
                              f"≈{5 / VP:.0f}× slow motion",
                         (mx, my + int(0.085 * H), W - mx, my + int(0.15 * H)), int(0.027 * H), ov.ACCENT,
                         max_lines=2)
            ov._band(top, int(0.86 * H), H, 0.0, 0.85)
            ov.draw_text(top, "planes fixed in the air  ·  red / blue: streamwise vorticity of the two counter-rotating "
                              "tip vortices  ·  arrows: swirl of the air",
                         (mx, int(0.885 * H), W - mx - int(0.16 * W), H - my), int(0.024 * H), ov.FG,
                         valign="bottom", max_lines=2)
            ov.draw_text(top, "paperFold", (W - mx - int(0.15 * W), H - my - int(0.04 * H), W - mx, H - my),
                         int(0.03 * H), ov.ACCENT, bold=True, align="right", valign="bottom")
            im = Image.blend(im, top, a_in)
        # end card over the frozen frame
        a_end = min(1.0, max(0.0, (t - (T_STOP + 0.1)) / 0.5))
        if a_end > 0:
            card = im.copy()
            arr = np.asarray(card).astype(np.float32) * 0.28 + np.array([5, 8, 12], np.float32) * 0.72
            card = Image.fromarray(arr.astype(np.uint8))
            ov.draw_text(card, "paperFold", (mx, int(0.30 * H), W - mx, int(0.42 * H)), int(0.085 * H), ov.ACCENT,
                         bold=True, align="center", valign="bottom")
            ov.draw_text(card, "fold engine  ·  paper aeroelasticity  ·  vortex lattice + OpenFOAM RANS  ·  "
                               "6-DOF flight  ·  optimisation",
                         (mx + int(0.04 * W), int(0.45 * H), W - mx - int(0.04 * W), int(0.58 * H)),
                         int(0.032 * H), ov.FG, align="center", max_lines=3)
            ov.draw_text(card, "open source:  github.com/mkusbeci/paperFold",
                         (mx, int(0.62 * H), W - mx, int(0.70 * H)), int(0.036 * H), ov.BLUE, bold=True,
                         align="center", max_lines=1)
            im = Image.blend(im, card, a_end)
        return np.asarray(im)


def mux_music(video: Path, out: Path):
    dur = DUR
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-ss", "1.6", "-i", str(MUSIC),
           "-filter_complex", f"[1:a]atrim=0:{dur},asetpts=PTS-STARTPTS,afade=t=in:d=0.3,"
                              f"afade=t=out:st={dur - 1.6}:d=1.6,volume=0.9[a]",
           "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1080x1080")
    ap.add_argument("--out", default=str(PROMO / "linkedin_cfd_reel"))
    ap.add_argument("--stills", default="", help="comma-separated times: write PNGs only")
    a = ap.parse_args()
    size = tuple(int(x) for x in a.size.split("x"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    case = case_dir()
    print("case", case, flush=True)
    D = load(case)
    R = Reel(D, size)
    tag = "square" if size[0] == size[1] else ("wide" if size[0] > size[1] else "portrait")
    if a.stills:
        for t in (float(x) for x in a.stills.split(",")):
            Image.fromarray(R.frame(t)).save(out / f"still_{tag}_{t:05.2f}.png")
            print("still", t, flush=True)
        return
    silent = out / f"_silent_{tag}.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                            "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)],
                           stdin=subprocess.PIPE)
    n = int(DUR * FPS)
    for i in range(n):
        enc.stdin.write(np.ascontiguousarray(R.frame(i / FPS)).tobytes())
        if i % 30 == 0:
            print(f"frame {i}/{n}", flush=True)
    enc.stdin.close()
    enc.wait()
    final = out / f"paperfold_cfd_reel_{tag}.mp4"
    mux_music(silent, final)
    silent.unlink()
    print("wrote", final)


if __name__ == "__main__":
    main()

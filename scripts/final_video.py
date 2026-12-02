"""Final long-form promo video (~5 min): the whole paperFold workflow in depth, driven by a study's results.

    uv run python scripts/final_video.py [--study data/study_run5] [--fps 30] [--out DIR] [--chapters 0,1,...]
                                         [--preview]

Chapters: 0 opening + pipeline · 1 design & fold · 2 paper structure & aeroelasticity · 3 aerodynamics (VLM)
· 4 RANS CFD · 5 RANS calibration & surrogate · 6 the search (study) · 7 RANS acceptance · 8 flight (calm + gusts)
· 9 results.  With ``<study>/report/acceptance.json`` (``scripts/rans_acceptance.py``) the champion is the
RANS-accepted design and flights use RANS-anchored aero tables (``paperfold.flight.anchor``).

All on-screen text is drawn by ``paperfold.viz.overlay`` (measured, wrapped and shrunk to stay inside a
title-safe margin) - no VTK text actors or matplotlib titles. Writes ``paperfold_final_<ts>.mp4`` and
``..._chapters.json`` (chapter start times, used to switch soundtracks). ``--preview`` also writes one PNG per
second for checking.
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
import workflow_video_v2 as w2  # noqa: E402
from make_workflow_video import ACC, ACC2, H, W, _quatR, plt, pv  # noqa: E402

from paperfold.aero.vlm import G2B, VLM, FlowCondition
from paperfold.geometry.designs import PRESETS, build, default_params
from paperfold.geometry.families import FAMILY_PRESETS
from paperfold.model import PaperPlane
from paperfold.optimize import LAUNCH
from paperfold.surrogate import db
from paperfold.viz import overlay as ov
from paperfold.web import services as sv

ROOT = Path(__file__).resolve().parents[1]
FAM_COL = {"classic": "#4fb3ff", "lock": "#ff6b6b", "wide": "#4cd39b"}
FAM_NAME = {"classic": "arrow-type", "lock": "Nakamura lock", "wide": "wide glider"}
P = lambda n: dict(default_params(), **PRESETS[n])  # noqa: E731
TOP = 0.78          # matplotlib axes stay below this fraction of the height (overlay band above)
plt.rcParams.update({"font.size": 17, "axes.titlesize": 19, "legend.fontsize": 16})


# ----------------------------------------------------------------------------------------------- film
class Film:
    def __init__(self, path, fps, preview_dir=None):
        import imageio.v2 as imageio
        self.fps = fps
        self.w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=8,
                                    ffmpeg_params=["-pix_fmt", "yuv420p"])
        self.n = 0
        self.last = None
        self.cap = ("", "", "")
        self.chapters = []
        self.preview = Path(preview_dir) if preview_dir else None
        if self.preview:
            self.preview.mkdir(parents=True, exist_ok=True)

    @property
    def t(self):
        return self.n / self.fps

    def caption(self, title="", sub="", info=""):
        self.cap = (title, sub, info)

    def _fit(self, img):
        img = np.asarray(img)[..., :3]
        if img.shape[:2] != (H, W):
            from PIL import Image
            img = np.asarray(Image.fromarray(img.astype(np.uint8)).resize((W, H)))
        return img.astype(np.uint8)

    def _write(self, img, repeat=1):
        for _ in range(int(repeat)):
            self.w.append_data(img)
            if self.preview is not None and self.n % self.fps == 0:
                import imageio.v2 as imageio
                imageio.imwrite(self.preview / f"f{self.n // self.fps:04d}.png", img[::2, ::2])
            self.n += 1
        self.last = img

    def add(self, img, repeat=1, overlay=True):
        img = self._fit(img)
        if overlay:
            img = ov.caption(img, *self.cap)
        self._write(img, repeat)

    def raw(self, img, repeat=1):
        self._write(self._fit(img), repeat)

    def hold(self, sec):
        if self.last is not None:
            self._write(self.last, int(sec * self.fps))

    def fade_to(self, img, sec=0.5, overlay=False):
        img = self._fit(img)
        if overlay:
            img = ov.caption(img, *self.cap)
        if self.last is None:
            self._write(img)
            return
        a, b = self.last.astype(np.float32), img.astype(np.float32)
        nf = max(1, int(sec * self.fps))
        for k in range(nf):
            t = (k + 1) / nf
            self._write(((1 - t) * a + t * b).astype(np.uint8))

    # compatibility with make_workflow_video / workflow_video_v2 helpers
    def fade_from(self, img, sec=0.5):
        self.fade_to(img, sec, overlay=True)

    def chapter(self, num, title, sub, foot="", hold=2.2):
        self.chapters.append({"num": num, "title": title, "t": round(self.t, 2)})
        self.fade_to(ov.card(W, H, title, sub, num, foot), 0.5)
        self.hold(hold)

    def close(self):
        self.w.close()


FILM: Film = None


def _cap(pl, text, sub=""):                 # replaces the VTK caption helper of the older scripts
    FILM.caption(text, sub)


mv.caption_plotter = _cap
w2.caption_plotter = _cap


def shot(pl):
    """Render, then grab: PyVista does not redraw when only the camera moved (stale frame otherwise)."""
    pl.render()
    return pl.screenshot(return_img=True)


def aero_markers(params, V: float = 5.0, anchor: dict | None = None) -> dict | None:
    """CG, neutral point, centre of pressure and lift / drag directions (geometry frame, x aft) from the same
    aero table the flight simulator and the study's stability check use.

    Trimmed glide (stable trim at 2-16 deg): the CP coincides with the CG (Cm = 0). Without a stable trim the
    markers are drawn at alpha = 8 deg (x_cp = x_cg - Cm c / CL) and the label says so.
    Neutral point: x_np = x_cg + SM c, SM = -dCm/dCL."""
    try:
        p = sv.full_params(params)
        plane = sv.get_plane(p)
        if anchor:
            import copy
            from paperfold.flight.anchor import anchor_points, anchor_table
            tab = copy.deepcopy(sv.get_table(p, False))
            anchor_table(tab, anchor_points(anchor), retrim_alpha=anchor.get("retrim_alpha"))
        else:
            tab = sv.get_table(p, True)
        c = float(tab.c)
        cg = np.array(plane.cg, float)
        tr = tab.trim(V, 2.0, 16.0)
        a0 = tr["alpha"] if tr else 8.0
        sm = tr["sm"] if tr else tab.static_margin(a0, V)
        w = tab.wind_coeffs(a0, 0, V)
        cm = tab.coeffs(a0, 0.0, V)[4]
        x_cp = cg[0] - cm * c / max(w["CL"], 1e-6)
        ar = np.radians(a0)
        return {"cg": cg, "np": cg + np.array([sm * c, 0, 0]), "cp": np.array([x_cp, 0.0, cg[2]]), "alpha": a0,
                "LD": w["CL"] / max(w["CD"], 1e-6), "sm": sm, "trimmed": tr is not None,
                "L_dir": np.array([-np.sin(ar), 0, np.cos(ar)]), "D_dir": np.array([np.cos(ar), 0, np.sin(ar)])}
    except Exception as e:
        print("aero_markers failed:", e)
        return None


def lineup(v, items, seconds, caption, sub="", aero=True):
    """Rotating side-by-side 3D line-up. items: [(label, params, color[, anchor])].

    Markers: CG = sphere in the design colour; neutral point = white sphere; arrows = lift (up) and drag (aft)
    through the centre of pressure of the trimmed glide at 5 m/s, drag drawn at lift length / (L/D)."""
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#1a2028", top="#45566a")
    n = len(items)
    Lr = 0.075
    for k, it in enumerate(items):
        label, params, color = it[:3]
        anc = it[3] if len(it) > 3 else None
        p = PaperPlane(build(params))
        off = np.array([0, (k - (n - 1) / 2) * 0.24, 0])
        c0 = p.mesh.V3.mean(0)
        m = pv.PolyData(p.mesh.V3 - c0 + off, np.c_[np.full(len(p.mesh.F), 3), p.mesh.F].ravel())
        pl.add_mesh(m, color="#fbf8ef", specular=0.2)
        mk = aero_markers(params, anchor=anc) if aero else None
        if mk is None:
            pl.add_mesh(pv.Sphere(radius=0.006, center=p.cg - c0 + off), color=color)
        else:
            # markers sit inside the paper stack -> draw them as pins: a stalk from the true point up to a head
            # just above the highest paper, so they are visible from any camera angle
            sh = -c0 + off
            ztop = float(p.mesh.V3[:, 2].max() - c0[2]) + 0.014
            for pt, col, r in ((mk["cg"], color, 0.0068), (mk["np"], "white", 0.0052)):
                base = pt + sh
                head = np.array([base[0], base[1], ztop])
                pl.add_mesh(pv.Line(base, head), color=col, line_width=3)
                pl.add_mesh(pv.Sphere(radius=r, center=head), color=col)
            cp = mk["cp"] + sh
            cph = np.array([cp[0], cp[1], ztop])
            pl.add_mesh(pv.Arrow(start=cph, direction=mk["L_dir"], scale=Lr, tip_length=0.25, tip_radius=0.08,
                                 shaft_radius=0.025), color="#4cd39b")
            pl.add_mesh(pv.Arrow(start=cph, direction=mk["D_dir"], scale=max(Lr / mk["LD"], 0.012), tip_length=0.35,
                                 tip_radius=0.12, shaft_radius=0.04), color="#ff6b6b")
            label = label + "\n" + (f"L/D {mk['LD']:.1f} · margin {100 * mk['sm']:.0f} %" if mk["trimmed"]
                                    else f"no stable trim (margin {100 * mk['sm']:.0f} % at 8°)")
        # label right above this airplane's markers (a fixed point in space drifted onto the neighbours)
        lab_pt = np.asarray(p.cg, float) - c0 + off
        lab_pt[2] = float(p.mesh.V3[:, 2].max() - c0[2]) + 0.045
        pl.add_point_labels([lab_pt], [label], font_size=22, text_color=color, shape=None,
                            show_points=False, always_visible=True)
    nf = int(seconds * v.fps)
    R = 0.30 + 0.20 * n
    for k in range(nf):
        a = 0.75 + 0.7 * np.sin(np.pi * k / nf)
        pl.camera_position = [(-R * np.cos(a), -R * np.sin(a), 0.36 * R), (0, 0, -0.01), (0, 0, 1)]
        v.caption(caption, sub)
        img = shot(pl)
        if k == 0:
            v.fade_to(img, 0.5, overlay=True)
        else:
            v.add(img)
    pl.close()


def fig_img(fig):
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def new_fig():
    return plt.figure(figsize=(W / 100, H / 100), dpi=100)


# ----------------------------------------------------------------------------------------------- data
def rscore(r):
    """Ranking score of an acceptance record: the study's own score version ('score', v3 from run 8), else v2."""
    return r.get("score", r.get("score_v2", 0))


class StudyData:
    def __init__(self, folder: Path):
        self.folder = folder
        self.evals = [json.loads(x) for x in (folder / "evals.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        self.state = json.loads((folder / "state.json").read_text())
        hp = folder / "report" / "hall_of_fame.json"
        self.hof = json.loads(hp.read_text()) if hp.exists() else []
        if not self.hof:
            ok = sorted([e for e in self.evals if e.get("valid")], key=lambda e: -e["score"])
            self.hof = ok[:10]
            for e in self.hof:
                e["final"] = e["score"]
        self.winner = self.lofi_winner = self.hof[0]
        self.score_v = self.state.get("score", "v1")
        ap_ = folder / "report" / "acceptance.json"
        self.acc = json.loads(ap_.read_text()) if ap_.exists() else None
        # low-fidelity winner = the RANS-screened design with the best low-fidelity score (the stage-D hall of fame #1
        # was re-ranked with a surrogate correction and never swept in RANS itself)
        self.lofi_anchor = None
        scr = [r for r in (self.acc or {}).get("screen", []) if r.get("params")]
        if scr:
            r = max(scr, key=lambda r: r["lofi_score"])
            self.lofi_winner = {"family": r["family"], "params": r["params"], "score": r["lofi_score"],
                                "final": r["lofi_score"], "design_id": r["id"], "screen": r,
                                "trim_alpha_5": (r.get("lofi") or {}).get("trim_alpha_5")}
            self.lofi_anchor = {"design_id": r["id"],
                                "retrim_alpha": ((r.get("raw_trim") or {}).get("5.0") or {}).get("alpha")}
        # stage G (run 8+): the champion is the best design accepted on CFD-consistent elastic shapes, and every
        # champion / arrow / finalist flight and marker uses those RANS points
        self.study_champion = (self.acc or {}).get("champion")
        self.fsi = bool((self.acc or {}).get("champion_fsi"))
        c = (self.acc or {}).get("champion_fsi") or self.study_champion
        if c:
            self.winner = {"family": c["family"], "params": c["params"], "distance": c["distance"], "worst": c["worst"],
                           "gust_mean": c["gust_mean"], "score": rscore(c), "design_id": c["id"],
                           "disturbed": c.get("disturbed"), "rans_Cn_beta": c.get("rans_Cn_beta"),
                           "rans_trim": c["rans_trim"], "accepted": True,
                           "elevator_from": c.get("elevator_from"), "elevator": c.get("elevator"), "from": c.get("from")}

    def anchor(self, params, retrim_alpha=None):
        """RANS anchor for a design with an alpha sweep in the database (None otherwise)."""
        from rans_acceptance import find_design
        did = find_design(params)
        return {"design_id": did, "retrim_alpha": retrim_alpha} if did is not None else None

    def anc(self, did):
        """Anchor dict of a finalist / champion / arrow: CFD-consistent shapes when stage G ran and has its points."""
        if did is None:
            return None
        from paperfold.flight.anchor import fsi_points
        return {"design_id": did, "retrim_alpha": None,
                "shapes": "fsi" if self.fsi and len(fsi_points(did)) >= 4 else None}

    def arrow_ref(self):
        """(params, anchor) of the classic arrow as swept in RANS (design 'arrow'; the preset's elevator was retuned
        later), else the current preset without an anchor."""
        from rans_acceptance import find_design
        rows = db.q("select id, params from designs where name='arrow' order by id")
        for r in rows:
            prm = dict(sv.full_params(db.loads(r["params"])), family="classic")
            did = find_design(prm)
            if did is not None:
                return prm, self.anc(did)
        return P("arrow"), None

    def accepted_others(self, n=2):
        fin = [r for r in (self.acc or {}).get("final_fsi" if self.fsi else "final", []) if r.get("accepted")]
        return [r for r in fin if r["id"] != self.winner.get("design_id")][:n]

    def champions(self):
        out = {}
        fc = self.state.get("final_calib")
        for fam in ("classic", "lock", "wide"):
            ok = [e for e in self.evals if e.get("family") == fam and e.get("valid")
                  and (fc is None or e.get("calibration") == fc)]
            if ok:
                out[fam] = max(ok, key=lambda e: e["score"])
        return out

    @property
    def stability(self):
        return any("static_margin" in e for e in self.evals[:400])

    def score_text(self):
        t = {"v3": "score = 0.40 × mean distance + 0.20 × worst throw + 0.25 × distance in gusts + 0.15 × disturbed "
                   "throws",
             "v2": "score = 0.45 × mean distance + 0.25 × worst throw + 0.30 × distance in gusts"}.get(
            self.score_v, "score = 0.6 × mean distance + 0.4 × worst throw")
        return t + ("  ·  only statically stable designs (≥ 3 % margin)" if self.stability else "") + (
            "  ·  lateral modes may not double faster than 2 s" if self.score_v == "v3" else "")

    @property
    def lateral(self):
        """Run 8+: lateral acceptance (RANS sideslip runs) was part of the study."""
        return self.score_v == "v3"


def fold_count(params):
    return len(PaperPlane(build(sv.full_params(params))).engine.fold_steps())


# ----------------------------------------------------------------------------------------------- 0 opening
def ch_opening(f: Film, S: StudyData):
    n = len(S.evals)
    f.raw(ov.card(W, H, "The search for the ultimate paper airplane",
                  "one A4 sheet  ·  no glue  ·  at most three cuts",
                  foot=f"{n:,} designs folded, meshed and flown in simulation  ·  checked with RANS CFD"), 1)
    f.hold(4.5)
    # animated pipeline diagram
    boxes = [  # (x, y, w, h, label, colour)
        (0.04, 0.50, 0.15, 0.13, "design\nparameters", "#c792ea"),
        (0.22, 0.50, 0.15, 0.13, "fold engine\n(origami kinematics)", "#4fb3ff"),
        (0.40, 0.50, 0.15, 0.13, "mesh, mass,\nlayers", "#4fb3ff"),
        (0.58, 0.50, 0.17, 0.13, "paper shell FEM\n+ vortex lattice", "#4cd39b"),
        (0.78, 0.50, 0.18, 0.13, "aero tables\n(modal aeroelastic)", "#4cd39b"),
        (0.78, 0.20, 0.18, 0.13, "6-DOF flights\ncalm + gusts", "#ffb547"),
        (0.56, 0.20, 0.17, 0.13, "score &\nrules check", "#ffb547"),
        (0.30, 0.20, 0.20, 0.13, "evolution strategy\n(per family)", "#c792ea"),
        (0.58, 0.74 - 0.03, 0.17, 0.11, "OpenFOAM RANS", "#ff6b6b"),
        (0.78, 0.74 - 0.03, 0.18, 0.11, "RANS calibration\n(quality-gated)", "#ff6b6b"),
    ]
    arrows = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0), (3, 8), (8, 9), (9, 4)]
    nb = len(boxes)
    per = 0.75
    for k in range(nb + 1):
        fig = new_fig()
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        fig.patch.set_facecolor("#0f1419")
        for i, (x, y, w, h, lab, col) in enumerate(boxes[:k]):
            ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=col + "33", edgecolor=col, lw=3))
            ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=19, color="#e8eef4")
        for a, b in arrows:
            if a < k and b < k:
                xa, ya, wa, ha_ = boxes[a][:4]
                xb, yb, wb, hb = boxes[b][:4]
                pa = np.array([xa + wa / 2, ya + ha_ / 2]); pb = np.array([xb + wb / 2, yb + hb / 2])
                d = pb - pa
                # leave from / arrive at the box edges
                def edge(p, w_, h_, d_):
                    s = min((w_ / 2) / (abs(d_[0]) + 1e-9), (h_ / 2) / (abs(d_[1]) + 1e-9))
                    return p + d_ * s
                ax.annotate("", xy=edge(pb, wb, hb, -d), xytext=edge(pa, wa, ha_, d),
                            arrowprops=dict(arrowstyle="-|>", color="#8b9bab", lw=2.2, mutation_scale=22))
        f.caption("How a design is judged",
                  "every candidate is folded from the flat sheet, analysed as an elastic structure and flown")
        f.fade_to(fig_img(fig), 0.25, overlay=True)
        f.hold(per if k < nb else 4.0)


# ----------------------------------------------------------------------------------------------- 1 design
def ch_design(f: Film, S: StudyData):
    win = S.winner["params"]
    f.chapter(1, "Design & fold", "a fold language for one A4 sheet: valley and mountain folds, flips, "
                                  "at most three cuts, no glue")
    from paperfold.viz.foldrender import fold_frames
    nfold = fold_count(win)
    spf = max(1.2, min(2.0, 17.0 / (nfold + 1)))
    first = True
    for img, txt in fold_frames(win, fps=f.fps, sec_per_fold=spf, turntable_sec=7.0, turntable_radius=0.5):
        f.caption("1 · Folding the champion of the study", txt)
        if first:
            f.fade_to(img, 0.5, overlay=True)
            first = False
        else:
            f.add(img)
    # crease template
    f.caption("Printable crease pattern of the champion", "blue dashed = valley fold  ·  red dash-dot = mountain fold"
                                                           "  ·  black = cut")
    f.fade_to(template_frame(win), 0.6, overlay=True)
    f.hold(5.0)
    # the three families
    items = [("arrow-type", P("arrow"), FAM_COL["classic"]),
             ("Nakamura lock", dict(default_params(), **FAMILY_PRESETS["nakamura"]), FAM_COL["lock"]),
             ("wide glider", dict(default_params(), **FAMILY_PRESETS["wide_glider"]), FAM_COL["wide"])]
    lineup(f, items, 8.0, "Three airplane families, one parametric fold language",
           "coloured sphere: centre of gravity  ·  white: neutral point  ·  arrows: lift (green) and drag (red) "
           "in the trimmed glide")
    # a second fold sequence: the Nakamura lock, quicker
    lock = dict(default_params(), **FAMILY_PRESETS["nakamura"])
    nl = fold_count(lock)
    for img, txt in fold_frames(lock, fps=f.fps, sec_per_fold=max(0.9, 9.0 / (nl + 1)), turntable_sec=3.0,
                                turntable_radius=0.5):
        f.caption("The Nakamura lock family: a locking flap holds the layers together", txt)
        f.add(img)


def template_frame(params):
    d = sv.design_payload(params)
    fig = new_fig()
    fig.patch.set_facecolor("#0f1419")
    sw, sh = d["sheet"]["w"] * 1e3, d["sheet"]["h"] * 1e3
    ax = fig.add_axes([0.36, 0.10, 0.52, TOP - 0.12])
    ax.add_patch(plt.Rectangle((0, 0), sw, sh, color="#fbfaf5"))
    for c in d["creases"]:
        if c["mv"] == "flat":
            continue
        col, ls = ("#1f77d0", (0, (6, 4))) if c["mv"] == "valley" else ("#d0342c", (0, (8, 3, 2, 3)))
        ax.plot([c["a"][0] * 1e3, c["b"][0] * 1e3], [c["a"][1] * 1e3, c["b"][1] * 1e3], color=col, ls=ls, lw=1.8)
    for c in d["cuts"]:
        ax.plot([c["a"][0] * 1e3, c["b"][0] * 1e3], [c["a"][1] * 1e3, c["b"][1] * 1e3], color="k", lw=2.8)
    ax.set_xlim(-5, sw + 5); ax.set_ylim(-5, sh + 5); ax.set_aspect("equal"); ax.axis("off")
    img = fig_img(fig)
    from PIL import Image
    im = Image.fromarray(img)
    txt = (f"{d['summary']['n_creases']} creases\n{d['summary']['n_cuts']} cuts\nmass {d['mass'] * 1e3:.2f} g\n"
           f"span {d['extents']['span'] * 1e3:.0f} mm\nlength {d['extents']['length'] * 1e3:.0f} mm\n"
           f"wing area {d['S'] * 1e4:.0f} cm²\naspect ratio {d['AR']:.2f}")
    ov.draw_text(im, txt, (int(0.06 * W), int(0.30 * H), int(0.33 * W), int(0.88 * H)), 44, ov.ACCENT,
                 spacing=1.35)
    return np.asarray(im)


# ----------------------------------------------------------------------------------------------- 2 structure
def layers_view(f: Film, S: StudyData):
    """Where the weight is: layer-count map of the champion; the CoM moves from where a single-thickness airplane
    would have it (behind the neutral point) to its real position as the stacked layers are counted."""
    from matplotlib.colors import BoundaryNorm
    from paperfold.viz.layers import layer_data
    win = S.winner["params"]
    plane = sv.get_plane(win)
    ld = layer_data(plane)
    anc = S.anc(S.winner.get("design_id"))
    mk = aero_markers(win, anchor=anc)
    nmax = ld["max_layers"]
    cmap = plt.get_cmap("YlOrBr", nmax)
    norm = BoundaryNorm(np.arange(0.5, nmax + 1.5), cmap.N)
    x0, x1 = ld["gx"][0] * 1e3, ld["gx"][-1] * 1e3
    y0, y1 = ld["gy"][0] * 1e3, ld["gy"][-1] * 1e3
    xs, xc = ld["x_single"] * 1e3, ld["cg"][0] * 1e3
    xnp = mk["np"][0] * 1e3 if mk else None
    nfr = int(2.5 * f.fps)
    for k in range(nfr + 1):
        u = min(1.0, max(0.0, (k - 0.2 * nfr) / (0.8 * nfr)))
        u = u * u * (3 - 2 * u)
        fig = new_fig()
        ax = fig.add_axes([0.07, 0.10, 0.62, TOP - 0.14])
        im = ax.imshow(np.where(ld["count"] > 0, ld["count"], np.nan), extent=(x0, x1, y0, y1), origin="lower",
                       cmap=cmap, norm=norm, interpolation="nearest")
        cax = fig.add_axes([0.70, 0.14, 0.012, TOP - 0.22])
        cb = fig.colorbar(im, cax=cax, ticks=range(1, nmax + 1))
        cb.set_label("layers of paper", fontsize=15)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("distance from the nose [mm]")
        ax.set_ylabel("span [mm]")
        ax.plot(xs, 0, "o", ms=22, mfc="none", mec="#aab4c0", mew=3)
        ax.annotate("", xy=(xs + u * (xc - xs), 0), xytext=(xs, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#ff6b6b", lw=3, mutation_scale=26))
        if xnp is not None:
            ax.plot(xnp, 0, "o", ms=16, color="white", mec="k", mew=2)
        ax.plot(xs + u * (xc - xs), 0, "o", ms=22, color="#ff6b6b", mec="k", mew=2)
        from PIL import Image
        img = Image.fromarray(fig_img(fig))
        txt = (f"{plane.mass * 1e3:.2f} g = one A4 sheet\n\nup to {nmax} layers at the nose\n\n"
               f"grey ring: CoM if the airplane were one layer thick\n\nred: CoM with every folded layer "
               f"({xs - xc:.0f} mm further forward)\n\n" + ("white: neutral point" + (
                   " - the CoM must be ahead of it" if xnp is not None else "") if xnp is not None else ""))
        ov.draw_text(img, txt, (int(0.76 * W), int(0.24 * H), int(0.97 * W), int(0.92 * H)), 26, ov.FG, shadow=False)
        f.caption("2 · Where the weight is: every fold stacks another layer of paper",
                  "two layers weigh twice as much as one - the folded nose makes the airplane nose-heavy, and that is "
                  "what lets it glide")
        if k == 0:
            f.fade_to(np.asarray(img), 0.5, overlay=True)
        else:
            f.add(np.asarray(img))
    f.hold(5.0)


def ch_structure(f: Film, S: StudyData):
    win = S.winner["params"]
    f.chapter(2, "Paper structure & aeroelasticity",
              "80 g/m² paper as a discrete elastic shell: every layer, crease and lock modelled; "
              "linear modal coupling with the aerodynamics")
    layers_view(f, S)
    plane = sv.get_plane(win)
    am, modal = sv.get_aero(win)
    V0 = plane.mesh.V3
    F = plane.mesh.F
    Phi = modal.Phi
    freqs = modal.freq_hz
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#0a0e12", top="#1c2530")
    mesh = pv.PolyData(V0.copy(), np.c_[np.full(len(F), 3), F].ravel())
    mesh["|u|"] = np.zeros(len(V0))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("paper_disp", ["#f6f1e4", "#ffd08a", "#ff8a3d", "#e8384f"])
    pl.add_mesh(mesh, scalars="|u|", cmap=cmap, clim=(0, 1), show_edges=True, edge_color="#b9b2a3", line_width=0.2,
                show_scalar_bar=False, specular=0.2)
    pl.add_mesh(pv.Sphere(radius=0.004, center=plane.cg), color="#4fb3ff")
    c = V0.mean(0)
    nmodes = min(4, Phi.shape[1])
    per = int(3.2 * f.fps)
    for j in range(nmodes):
        u = Phi[:, j].reshape(-1, 3)
        u = u / (np.abs(u).max() + 1e-12) * 0.018
        mag = np.linalg.norm(u, axis=1)
        for k in range(per):
            s = np.sin(2 * np.pi * 1.5 * k / f.fps)
            mesh.points = V0 + s * u
            mesh["|u|"] = mag / (mag.max() + 1e-12) * abs(s)
            a = 0.7 + 0.5 * (j * per + k) / (nmodes * per)
            pl.camera_position = [(c[0] - 0.27 * np.cos(a), c[1] - 0.27 * np.sin(a), c[2] + 0.15), tuple(c), (0, 0, 1)]
            f.caption(f"2 · Vibration mode {j + 1} of the folded paper:  {freqs[j]:.1f} Hz",
                      "keel clamped, inertia relief  ·  bending stiffness calibrated against published "
                      "paper-airplane flight data  ·  motion exaggerated")
            img = shot(pl)
            if j == 0 and k == 0:
                f.fade_to(img, 0.4, overlay=True)
            else:
                f.add(img)
    pl.close()
    # deflection vs speed + divergence screen
    from paperfold.aero.vlm import FlowCondition as FC
    Vs = np.linspace(2, 15, 27)
    defl = [modal.solve(FC(V=float(v), alpha=8.0)).max_deflection * 1e3 for v in Vs]
    dv = [e.get("divergence_speed") for e in S.evals if "divergence_speed" in e]
    dv_f = np.array([x if x is not None else 99.0 for x in dv])
    n_rej = sum(1 for e in S.evals if str(e.get("why", "")).startswith("aeroelastic divergence"))
    fig = new_fig()
    a1 = fig.add_axes([0.07, 0.11, 0.38, TOP - 0.15])
    a2 = fig.add_axes([0.56, 0.11, 0.38, TOP - 0.15])
    a1.plot(Vs, defl, "o-", color=ACC2, lw=3)
    a1.set_xlabel("airspeed [m/s]"); a1.set_ylabel("max. wing deflection at α = 8° [mm]")
    a1.axvspan(5, 8, color=ACC, alpha=0.15)
    a1.text(6.5, max(defl) * 0.92, "throw\nspeeds", ha="center", color=ACC, fontsize=16)
    a1.set_title("champion: static deflection", fontsize=18)
    bins = np.r_[np.arange(0, 40, 2), 100]
    a2.hist(np.clip(dv_f, 0, 41), bins=np.arange(0, 43, 1.5), color="#4cd39b", alpha=0.85, log=True)
    a2.axvline(12, color="#ff6b6b", lw=3)
    a2.set_xlabel("static divergence speed [m/s]  (≥ 40 = none)"); a2.set_ylabel("designs (log scale)")
    a2.set_title(f"{n_rej:,} designs rejected: wing diverges below 12 m/s", fontsize=18)
    f.caption("Static aeroelasticity: the wing bends under load",
              "(Ω² − q·A) η = q·Q₀ in the lowest elastic modes  ·  divergence speed from the same model")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(6.0)


# ----------------------------------------------------------------------------------------------- 3 aero
def ch_aero(f: Film, S: StudyData):
    win = S.winner["params"]
    f.chapter(3, "Aerodynamics", "vortex lattice on the folded envelope surfaces  ·  vortex lift (Polhamus)  ·  "
                                 "Trefftz-plane induced drag  ·  elastic deformation at every angle")
    am, modal = sv.get_aero(win)
    plane = sv.get_plane(win)
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#0a0e12", top="#1c2530")
    cond8 = FlowCondition(V=5, alpha=8)
    mr8 = modal.solve(cond8)
    lat8 = am.displaced_lattice(mr8.U)
    vlm8 = VLM(lat8, ref_point=plane.cg, **am.ref)
    r8 = vlm8.solve(cond8)
    b = vlm8.b
    seeds = np.array([[-0.06, y, plane.cg[2] + dz] for y in np.linspace(-0.55 * b, 0.55 * b, 11)
                      for dz in (-0.01, 0.01, 0.025)])
    lines = vlm8.streamlines(cond8, r8.gamma, seeds, length=0.55, ds=0.006)
    sl = pv.MultiBlock([pv.lines_from_points(l) for l in lines]).combine()
    c = plane.mesh.V3.mean(0)
    alphas = np.r_[np.linspace(0, 16, 33), np.linspace(16, 7, 18)]
    per = 6
    total = len(alphas) * per
    vl = res = None
    for k in range(total):
        a = alphas[k // per]
        cond = FlowCondition(V=5, alpha=float(a))
        if k % per == 0:
            mr = modal.solve(cond)
            lat = am.displaced_lattice(mr.U * 3.0)
            vl = VLM(lat, ref_point=plane.cg, **am.ref)
            res = vl.solve(cond)
            P_ = lat.P
            quads = pv.PolyData(P_.reshape(-1, 3), np.c_[np.full(len(P_), 4), np.arange(4 * len(P_)).reshape(-1, 4)].ravel())
            quads.cell_data["dCp"] = res.dCp
            pl.clear_actors()
            pl.add_mesh(quads, scalars="dCp", cmap="coolwarm", clim=(-1.0, 1.0), show_edges=True, edge_color="#203040",
                        line_width=0.4, scalar_bar_args={"title": "ΔCp", "color": "white", "position_x": 0.86,
                                                         "position_y": 0.25, "vertical": True, "height": 0.45,
                                                         "width": 0.04, "label_font_size": 14, "title_font_size": 16})
            pl.add_mesh(sl, color="#7fdbca", line_width=1.6, opacity=0.75)
            pl.add_mesh(pv.Sphere(radius=0.004, center=plane.cg), color="#ff3355")
            Fv = res.F / max(np.linalg.norm(res.F), 1e-9)
            pl.add_mesh(pv.Arrow(start=plane.cg, direction=Fv, scale=0.09), color=ACC2)
        ang = 0.9 + 0.7 * k / total
        pl.camera_position = [(c[0] - 0.42 * np.cos(ang), c[1] - 0.42 * np.sin(ang), c[2] + 0.2), tuple(c), (0, 0, 1)]
        f.caption("3 · Vortex lattice + elastic paper, angle-of-attack sweep at 5 m/s",
                  f"α {a:4.1f}°   CL {res.CL:.3f}   L/D {res.LD:.2f}   Cm {res.Cm:+.4f}   "
                  f"wing deflection {mr.max_deflection * 1e3:.1f} mm (shown ×3)",
                  "pressure jump on the lattice  ·  streamlines of the induced flow at α = 8°  ·  orange: aero force")
        img = shot(pl)
        if k == 0:
            f.fade_to(img, 0.4, overlay=True)
        else:
            f.add(img)
    pl.close()
    # polars: rigid vs elastic vs RANS
    sw = sv.aero_sweep(win, V=5.0, use_surrogate=False)
    a = np.array(sw["alpha"])
    fig = new_fig()
    axs = [fig.add_axes([0.07 + 0.32 * i, 0.12, 0.25, TOP - 0.16]) for i in range(3)]
    for key, lab, col, ls in (("rigid", "rigid VLM", "#8b9bab", "--"), ("elastic", "elastic VLM", ACC, "-")):
        if key in sw:
            axs[0].plot(a, [x["CL"] for x in sw[key]], ls, color=col, lw=3, label=lab)
            axs[1].plot(a, [x["CL"] / max(x["CD"], 1e-4) for x in sw[key]], ls, color=col, lw=3, label=lab)
            axs[2].plot(a, [x["Cm"] for x in sw[key]], ls, color=col, lw=3, label=lab)
    for p in sw.get("cfd", []):
        if abs(p.get("V", 5.0) - 5.0) < 0.5:
            axs[0].plot(p["alpha"], p["CL"], "o", color="#ff6b6b", ms=12)
            axs[1].plot(p["alpha"], p["CL"] / max(p["CD"], 1e-4), "o", color="#ff6b6b", ms=12)
            axs[2].plot(p["alpha"], p["Cm"], "o", color="#ff6b6b", ms=12)
    axs[0].plot([], [], "o", color="#ff6b6b", label="RANS (OpenFOAM)")
    axs[0].legend(facecolor="#161d25", fontsize=14, loc="upper left")
    for ax_, yl in zip(axs, ("lift coefficient CL", "lift / drag", "pitching moment Cm about CG")):
        ax_.set_xlabel("angle of attack α [°]"); ax_.set_ylabel(yl)
    for ax_ in axs:
        ax_.set_xlim(-3, 24)
    axs[1].set_ylim(0, 9)
    f.caption("The champion's polars at 5 m/s: low fidelity vs RANS",
              "negative Cm slope = statically stable  ·  red: RANS of this exact design")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(6.0)


# ----------------------------------------------------------------------------------------------- 4 CFD
def _winner_runs(win):
    out = []
    for r in db.runs("done"):
        if not r["cfd"] or not r["case_dir"]:
            continue
        d = db.get_design(r["design_id"])
        if all(abs(d["params"].get(k, 1e9) - v) < 1e-6 for k, v in win.items() if isinstance(v, float)):
            out.append(r)
    return sorted(out, key=lambda r: (r["V"], r["alpha"]))


def _ensure_internal_vtk(case: Path) -> Path | None:
    vt = sorted(case.glob("VTK/*.vtk"))
    if vt:
        return vt[-1]
    import subprocess
    lin = "/mnt/" + str(case.resolve()).replace("\\", "/").replace(":", "").lower()[0] + "/" + \
          str(case.resolve()).replace("\\", "/").split(":", 1)[1].lstrip("/")
    cmd = (f"source /opt/openfoam14/etc/bashrc >/dev/null 2>&1; cd '{lin}' && foamToVTK -latestTime -noFaceZones "
           f"-fields '(U p)' -excludePatches '(farfield)' > log.foamToVTK_int 2>&1")
    subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-c", cmd], env=dict(os.environ, MSYS_NO_PATHCONV="1"))
    vt = sorted(case.glob("VTK/*.vtk"))
    return vt[-1] if vt else None


def ch_cfd(f: Film, S: StudyData):
    win = S.winner["params"]
    runs = _winner_runs(win)
    n_done = len(db.runs("done"))
    f.chapter(4, "RANS CFD", f"OpenFOAM k-ω SST on the deformed paper  ·  snappyHexMesh baffles  ·  "
                             f"{n_done} runs on 28 threads")
    pick = [r for r in runs if abs(r["V"] - 5) < 0.5 and abs(r["alpha"] - 12) < 0.6] or \
           sorted(runs, key=lambda r: abs(r["alpha"] - 12))[:1]
    if pick:
        r = pick[0]
        case = Path(r["case_dir"])
        vtk = _ensure_internal_vtk(case)
        meta = json.loads((case / "case.json").read_text())
        Vinf = meta["case"]["V"]
        paper_f = sorted(case.glob("VTK/paper/*.vtk"))
        if vtk and paper_f:
            m = pv.read(str(vtk)).clip_box([-0.15, 0.8, -0.25, 0.25, -0.15, 0.22], invert=False)
            mp = m.cell_data_to_point_data()
            paper = pv.read(str(paper_f[-1])).cell_data_to_point_data()
            paper["Cp"] = paper["p"] / (0.5 * Vinf ** 2)
            ref = meta["case"]["ref"]
            span = ref["b"]
            L = ref.get("length", 0.2)
            pl = pv.Plotter(off_screen=True, window_size=(W, H))
            pl.set_background("#070b10", top="#1c2836")
            sbar = {"title": "Cp", "color": "white", "position_x": 0.88, "position_y": 0.22, "vertical": True,
                    "height": 0.45, "width": 0.035, "label_font_size": 14, "title_font_size": 16}
            # (a) the mesh: a cut through the symmetry plane
            sl_mesh = m.slice(normal="y", origin=(0.1, 0.0, 0.0)).clip_box([-0.08, 0.45, -1, 1, -0.12, 0.16], invert=False)
            pl.add_mesh(sl_mesh, color="#2a3644", show_edges=True, edge_color="#7f8fa3", line_width=0.6)
            pl.add_mesh(paper, scalars="Cp", cmap="coolwarm", clim=(-1.2, 0.6), scalar_bar_args=sbar)
            nfr = int(5.5 * f.fps)
            c = np.array([L * 0.55, 0.0, 0.01])
            for k in range(nfr):
                a = -1.35 + 0.35 * k / nfr
                pl.camera_position = [(c[0] + 0.33 * np.cos(a), c[1] + 0.33 * np.sin(a), c[2] + 0.06), tuple(c), (0, 0, 1)]
                f.caption("4 · Mesh: hex-dominant, refined to 1.5 mm at the paper",
                          f"{r.get('cells') or meta.get('cells') or 137000:,} cells  ·  the sheet is a zero-thickness "
                          "baffle  ·  cut through the symmetry plane",
                          f"run {r['id']}:  α = {r['alpha']:.0f}°,  V = {Vinf:.0f} m/s")
                img = shot(pl)
                if k == 0:
                    f.fade_to(img, 0.4, overlay=True)
                else:
                    f.add(img)
            pl.clear_actors()
            # (b) streamlines growing + tip vortices
            seeds = pv.Line((-0.05, -0.55 * span, -0.012), (-0.05, 0.55 * span, -0.012), resolution=44)
            tip = np.array([[L * 0.86 + 0.01 * np.cos(t), s * 0.5 * span + 0.012 * np.cos(t), 0.03 + 0.012 * np.sin(t)]
                            for s in (-1, 1) for t in np.linspace(0, 2 * np.pi, 16)])
            st1 = mp.streamlines_from_source(seeds, vectors="U", max_length=1.0, max_steps=5000)
            st2 = mp.streamlines_from_source(pv.PolyData(tip), vectors="U", max_length=0.7, max_steps=5000)
            for s_ in (st1, st2):
                s_["|U|/V"] = np.linalg.norm(s_["U"], axis=1) / Vinf
            pl.add_mesh(paper, scalars="Cp", cmap="coolwarm", clim=(-1.2, 0.6), scalar_bar_args=sbar)
            nfr = int(11 * f.fps)
            act = []
            for k in range(nfr):
                xr = -0.06 + 0.9 * min(1.0, k / (0.55 * nfr))
                for a_ in act:
                    pl.remove_actor(a_)
                act = []
                for s_, cm in ((st1, "viridis"), (st2, "plasma")):
                    part = s_.clip_box([-1, xr, -1, 1, -1, 1], invert=False)
                    if part.n_points > 1:
                        act.append(pl.add_mesh(part.tube(radius=0.0007), scalars="|U|/V", cmap=cm, clim=(0.7, 1.3),
                                               show_scalar_bar=False))
                a = -2.2 + 0.9 * k / nfr
                rr = 0.42 - 0.06 * k / nfr
                pl.camera_position = [(c[0] + rr * np.cos(a), c[1] + rr * np.sin(a), c[2] + 0.2), tuple(c + [0.06, 0, 0]),
                                      (0, 0, 1)]
                f.caption("Streamlines from the RANS solution: the tip vortices roll up",
                          f"surface colour: pressure coefficient  ·  lines coloured by local speed |U|/V  ·  "
                          f"CL {r['cfd']['CL']:.3f}  CD {r['cfd']['CD']:.4f}",
                          f"run {r['id']}:  α = {r['alpha']:.0f}°,  V = {Vinf:.0f} m/s")
                f.add(shot(pl))
            pl.clear_actors()
            for a_ in act:
                pl.remove_actor(a_)
            # (c) cross-flow planes marching downstream: streamwise vorticity
            mv_ = mp.compute_derivative(scalars="U", vorticity=True, gradient=False)
            pl.add_mesh(paper, color="#fbf8ef", opacity=1.0)
            nfr = int(6 * f.fps)
            sact = None
            for k in range(nfr):
                x = L * 0.4 + (0.55 - L * 0.4) * k / nfr
                sl = mv_.slice(normal="x", origin=(x, 0, 0)).clip_box([-1, 1, -0.7 * span, 0.7 * span, -0.08, 0.14],
                                                                      invert=False)
                if sact is not None:
                    pl.remove_actor(sact)
                if sl.n_points:
                    sl["ωx"] = sl["vorticity"][:, 0] * L / Vinf
                    sact = pl.add_mesh(sl, scalars="ωx", cmap="RdBu_r", clim=(-6, 6), opacity=0.92,
                                       scalar_bar_args=dict(sbar, title="ωx·L/V"))
                pl.camera_position = [(-0.30, -0.36, 0.24), (0.3, 0.0, 0.02), (0, 0, 1)]
                f.caption("Streamwise vorticity, plane marching downstream",
                          f"x = {x * 1e3:.0f} mm behind the nose  ·  the two tip vortices carry the induced drag",
                          f"run {r['id']}:  α = {r['alpha']:.0f}°,  V = {Vinf:.0f} m/s")
                f.add(shot(pl))
            pl.close()
    # (d) VLM vs RANS parity over all runs
    allr = [r for r in db.runs("done") if r["cfd"] and r["lofi"] and r["lofi"].get("max_deflection", 0) < 0.0199]
    keys = [("CL", "lift CL"), ("CD", "drag CD"), ("Cm", "pitching moment Cm")]
    nfr = 14
    for k in range(1, nfr + 1):
        m_ = int(len(allr) * k / nfr)
        fig = new_fig()
        axs = [fig.add_axes([0.06 + 0.32 * i, 0.11, 0.25, TOP - 0.15]) for i in range(3)]
        for ax_, (key, lab) in zip(axs, keys):
            xs = np.array([r["lofi"][key] for r in allr]); ys = np.array([r["cfd"][key] for r in allr])
            lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
            ax_.plot([lo, hi], [lo, hi], "--", color="#4a5a6c")
            ax_.scatter(xs[:m_], ys[:m_], s=26, color=ACC2, alpha=0.75)
            rms = np.sqrt(np.mean((xs - ys) ** 2))
            ax_.set_xlabel(f"VLM (low fidelity) {lab}"); ax_.set_ylabel(f"RANS {lab}")
            ax_.set_xlim(lo, hi); ax_.set_ylim(lo, hi)
            ax_.text(0.04, 0.92, f"RMS diff {rms:.3f}", transform=ax_.transAxes, fontsize=17, color="#dde6ee")
        f.caption("Low fidelity vs RANS on the same deformed shapes",
                  f"{len(allr)} runs with the real elevator geometry: presets, Latin hypercube, active learning, "
                  f"RANS acceptance")
        f.fade_to(fig_img(fig), 0.12, overlay=True)
        f.hold(0.2)
    f.hold(4.0)
    flap_fix_frame(f, S)
    slot_fix_frame(f, S)


def slot_fix_frame(f: Film, S: StudyData):
    """The centre-line slot (found by the author in a draft of this video): lattice before / after + RANS Cm."""
    idp = ROOT / "data" / "rootfix_ids.json"
    if not idp.exists():
        return
    import paperfold.aero.panels as pn
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    from paperfold.web.services import full_params
    ids = {int(k): v for k, v in json.loads(idp.read_text()).items()}
    d = db.get_design(458)
    if d is None:
        return
    plane = PaperPlane(build(full_params(d["params"])))
    Ssurf = pn.envelope_surfaces(plane)
    fix = pn._edge_line
    try:
        pn._edge_line = lambda *a, **k: None
        old = pn.lattice(Ssurf)
    finally:
        pn._edge_line = fix
    new = pn.lattice(Ssurf)

    def quads(P):
        return pv.PolyData(P.reshape(-1, 3), np.c_[np.full(len(P), 4), np.arange(4 * len(P)).reshape(-1, 4)].ravel())

    pl = pv.Plotter(off_screen=True, window_size=(W, H), shape=(1, 2), border=False)
    for k, lat in enumerate((old, new)):
        pl.subplot(0, k)
        pl.set_background("#0a0e12", top="#1c2530")
        hz = np.abs(lat.n[:, 2]) > 0.5
        pl.add_mesh(quads(lat.P[hz]), color="#f3efe3", show_edges=True, edge_color="#203040", line_width=0.6)
        if (~hz).any():
            pl.add_mesh(quads(lat.P[~hz]), color="#9fb3c8", show_edges=True, edge_color="#203040", line_width=0.6)
    A = [sum(lat.area[np.abs(lat.n[:, 2]) > 0.5]) for lat in (old, new)]
    c = plane.mesh.V3.mean(0)
    nfr = int(6 * f.fps)
    for i in range(nfr):
        a = -2.4 + 1.2 * i / nfr
        cam = [(c[0] + 0.34 * np.cos(a), c[1] + 0.34 * np.sin(a), c[2] + 0.30), tuple(c), (0, 0, 1)]
        for k in range(2):
            pl.subplot(0, k)
            pl.camera_position = cam
        f.caption("Spotted by the author in a draft of this video: a slot along the centre line",
                  f"left: the old mesh covers {100 * A[0] / A[1]:.0f} % of the wing (run-6 champion)  ·  right: fixed  ·  "
                  "the vortex lattice is also the CFD surface",
                  "the root strip was cut along a short piece only: a wedge-shaped gap at the wing root")
        img = shot(pl)
        f.add(img) if i else f.fade_to(img, 0.4, overlay=True)
    pl.close()
    # Cm polar with / without the slot + the story
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.12, 0.50, TOP - 0.17])
    q = "select alpha, cfd from cfd_runs where design_id=? and V=5 and beta=0 and aeroelastic=1 and status=? order by alpha"
    for lab, did, st, ls in (("with the slot (run 6)", 458, "slot", "--"), ("root closed", ids[458], "done", "-")):
        rows = db.q(q, (did, st))
        if rows:
            ax.plot([r["alpha"] for r in rows], [db.loads(r["cfd"])["Cm"] for r in rows], ls, color="#ff6b6b", lw=3,
                    marker="o", label=lab)
    ax.axhline(0, color="#8b9bab", lw=1)
    ax.set_xlabel("angle of attack α [°]"); ax.set_ylabel("RANS Cm about the CG")
    ax.legend(facecolor="#161d25", fontsize=15, loc="upper left")
    from PIL import Image
    im = Image.fromarray(fig_img(fig))
    n_slot = len(db.runs("slot"))
    ov.draw_text(im, "Two models agreed – and both were wrong", (int(0.63 * W), int(0.24 * H), int(0.96 * W), int(0.33 * H)),
                 34, ov.ACCENT, bold=True, shadow=False)
    ov.draw_text(im, "The fast model and RANS shared one surface, so they shared one error. Run 6's RANS-verified "
                     "champion (lock, 14.7 m) was stable only because of the slot: with the root closed its Cm rises "
                     "with α – no stable trim.\n\n"
                     f"Fixed: end strips follow the real root edge. {n_slot} RANS runs set aside, calibration, study "
                     "and acceptance re-run (run 7).",
                 (int(0.63 * W), int(0.35 * H), int(0.96 * W), int(0.90 * H)), 27, ov.FG, shadow=False)
    f.caption("Run-6 champion: falling Cm = stable, rising Cm = unstable",
              "same design, same CFD settings, only the root closed  ·  lesson: check that the mesh covers the "
              "geometry (an area ratio is a one-line test)")
    f.fade_to(np.asarray(im), 0.5, overlay=True)
    f.hold(9.0)


def flap_fix_frame(f: Film, S: StudyData):
    """Before / after the CFD geometry fix: the elevator flaps were flat in the RANS surface."""
    fp = S.folder / "report" / "flap_fix.json"
    if not fp.exists():
        return
    ff = json.loads(fp.read_text())
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.12, 0.50, TOP - 0.17])
    keys = ["CL", "CD", "Cm"]
    x = np.arange(3)
    old = [ff["coef"][k]["rms_flat"] for k in keys]
    new = [ff["coef"][k]["rms_flap"] for k in keys]
    ax.bar(x - 0.2, old, 0.38, color="#4a5562", label="CFD surface with flat elevator (bug)")
    ax.bar(x + 0.2, new, 0.38, color=ACC2, label="elevator deflected as folded")
    for i in x:
        ax.text(i + 0.2, new[i] * 1.04, f"{100 * (new[i] / old[i] - 1):+.0f} %", ha="center", fontsize=18,
                color="#4cd39b")
    ax.set_xticks(x); ax.set_xticklabels(["lift CL", "drag CD", "pitch Cm"], fontsize=18)
    ax.set_ylabel("RMS difference VLM − RANS")
    ax.set_ylim(0, max(old) * 1.3)
    ax.legend(facecolor="#161d25", fontsize=15, loc="upper left")
    from PIL import Image
    im = Image.fromarray(fig_img(fig))
    cm = ff["coef"]["Cm"]
    ov.draw_text(im, "Found during the acceptance stage", (int(0.63 * W), int(0.26 * H), int(0.96 * W), int(0.33 * H)),
                 34, ov.ACCENT, bold=True, shadow=False)
    ov.draw_text(im, "The CFD surface was exported from the vortex lattice, where elevator flaps lie flat in the wing "
                     "and only their normals are tilted. RANS never saw the elevator.\n\n"
                     f"Fixed: flaps rotated about their hinge. {ff['n_flatflap']} affected runs were set aside; "
                     f"{ff['pairs']} cases were re-run. Cm bias {cm['bias_flat']:+.3f} → {cm['bias_flap']:+.3f}.",
                 (int(0.63 * W), int(0.35 * H), int(0.96 * W), int(0.90 * H)), 27, ov.FG, shadow=False)
    f.caption("Same designs, same angles: before and after the elevator fix",
              f"{ff['pairs']} paired RANS cases of {ff['designs']} designs  ·  lesson: diff the high-fidelity "
              f"geometry against the low-fidelity one")
    f.fade_to(np.asarray(im), 0.5, overlay=True)
    f.hold(8.0)


# ----------------------------------------------------------------------------------------------- study stage map
def fx_last_d(S: StudyData) -> int:
    """Length of the tail of the evaluations holding the last stage-D batch (D may have run before stage R)."""
    r = max((i for i, e in enumerate(S.evals) if e.get("tag") == "R"), default=-1)
    return len(S.evals) - r - 1


def study_facts(S: StudyData) -> dict:
    """Numbers for the stage map, read from the study's evaluations and log."""
    import re
    tags = [str(e.get("tag", "")) for e in S.evals]
    fc = S.state.get("final_calib")
    R = [e for e in S.evals if e.get("tag") == "R"]
    fx = {"nA": sum(t == "A" for t in tags), "nB": sum(t.startswith("B_") for t in tags),
          "nB2": sum(t.startswith("B2_") for t in tags), "nR": len(R), "nR_valid": sum(1 for e in R if e.get("valid")),
          "nD": sum(1 for e in S.evals[len(S.evals) - fx_last_d(S):] if e.get("tag") == "D"),
          "hours": {}, "trained": [], "al_rounds": 0, "al_runs": 0, "c_runs": 0, "c_designs": 0, "calib": [],
          "final_calib": fc}
    lp = S.folder / "study.log"
    for ln in (lp.read_text(encoding="utf-8", errors="ignore").splitlines() if lp.exists() else []):
        m = re.search(r"stage (\w+) finished in ([\d.]+) h", ln)
        if m:
            fx["hours"][m.group(1)] = fx["hours"].get(m.group(1), 0.0) + float(m.group(2))
        m = re.search(r"retrained n=(\d+)", ln)
        if m:
            fx["trained"].append(int(m.group(1)))
        m = re.search(r"active learning round \d+: (\d+) runs", ln)
        if m:
            fx["al_rounds"] += 1
            fx["al_runs"] += int(m.group(1))
        m = re.search(r"stage C: queued (\d+) RANS runs for (\d+) designs", ln)
        if m:
            fx["c_runs"], fx["c_designs"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"calibration refit \((.+?)\): (\d+) designs, n=(\d+), LOO-design RMSE Cm ([\d.]+) vs ([\d.]+) "
                      r"\(gate (\w+)\), CL ([\d.]+) vs ([\d.]+) \(gate (\w+)\), version (\w+)", ln)
        if m:
            g = m.groups()
            fx["calib"].append({"why": g[0], "designs": int(g[1]), "n": int(g[2]), "cm": (float(g[3]), float(g[4])),
                                "gate_cm": g[5] == "True", "cl": (float(g[6]), float(g[7])), "gate_cl": g[8] == "True",
                                "version": g[9]})
    return fx


_SM_STAGES = ["A", "B", "C", "R", "D", "E", "F"]
_SM_COL = {"A": "#4fb3ff", "B": "#4fb3ff", "C": "#ff6b6b", "R": "#ffb547", "D": "#ffb547", "E": "#8b9bab",
           "F": "#4cd39b"}
_GREEN, _ORANGE, _CAL = "#4cd39b", "#ffb547", "#4fd1c5"
_SM_BX = {k: (0.03 + i * 0.138, 0.52, 0.115, 0.19) for i, k in enumerate(_SM_STAGES)}
_SM_CAL = (0.03, 0.28, 0.667, 0.12)         # RANS calibration band under A..D
_SM_GP = (0.25, 0.04, 0.23, 0.14)           # Gaussian process under C
# arrows: name -> (x, y_from, y_to, colour); calibration used in A, B, R(+B2), D; refit from C; GP trained / used in C
_SM_ARROWS = {
    "cal_A": (0.0875, _SM_CAL[1] + _SM_CAL[3], _SM_BX["A"][1], _ORANGE),
    "cal_B": (0.2255, _SM_CAL[1] + _SM_CAL[3], _SM_BX["B"][1], _ORANGE),
    "cal_refit": (0.322, _SM_BX["C"][1], _SM_CAL[1] + _SM_CAL[3], _GREEN),
    "gp_train": (0.363, _SM_BX["C"][1], _SM_GP[1] + _SM_GP[3], _GREEN),
    "gp_al": (0.405, _SM_GP[1] + _SM_GP[3], _SM_BX["C"][1], _ORANGE),
    "cal_R": (0.5015, _SM_CAL[1] + _SM_CAL[3], _SM_BX["R"][1], _ORANGE),
    "cal_D": (0.6395, _SM_CAL[1] + _SM_CAL[3], _SM_BX["D"][1], _ORANGE),
}
_SM_ORDER = ["cal_A", "cal_B", "cal_refit", "gp_train", "gp_al", "cal_R", "cal_D"]


def stage_map_frame(S: StudyData, fx: dict, lit: set, show: set):
    """One frame of the study-stage map. ``lit``: highlighted stages; ``show``: elements drawn ('cal', 'gp',
    'tagF' and the arrow names of _SM_ARROWS)."""
    from PIL import Image
    from matplotlib.patches import Ellipse
    h = fx["hours"]

    def hrs(*ks):
        t = sum(h.get(k, 0.0) for k in ks)
        return f"  ·  {t:.1f} h" if t else ""
    nR = fx["nR"]
    names = {"A": ("A  Explore", f"{fx['nA']:,} designs, Latin hypercube{hrs('A')}"),
             "B": ("B  Optimise", f"{fx['nB']:,} designs, evolution strategy{hrs('B')}"),
             "C": ("C  Verify", f"RANS of the top {fx['c_designs'] or ''} designs + active learning{hrs('C')}"),
             "R": ("R  Re-score", f"{nR} top designs with the final calibration, then {fx['nB2']} more in a "
                                  f"short re-optimisation{hrs('R', 'B2')}"),
             "D": ("D  Re-rank", f"top {fx['nD']} again, final calibration + gusts"),
             "E": ("E  Report", "hall of fame, charts, crease templates"),
             "F": ("F  RANS acceptance", "finalists flown on their own RANS polars")}
    fig = new_fig()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.patch.set_facecolor("#0f1419")
    for k in _SM_STAGES[:-1]:
        x, y, w, hh = _SM_BX[k]
        ax.annotate("", xy=(x + w + 0.021, y + hh / 2), xytext=(x + w, y + hh / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#56667a", lw=2.0, mutation_scale=16))
    for k in _SM_STAGES:
        x, y, w, hh = _SM_BX[k]
        on = not lit or k in lit
        ax.add_patch(plt.Rectangle((x, y), w, hh, facecolor=_SM_COL[k] + ("40" if on else "10"),
                                   edgecolor=_SM_COL[k] if on else "#3a4654", lw=4 if (lit and k in lit) else 2))
    if "cal" in show:
        x, y, w, hh = _SM_CAL
        ax.add_patch(plt.Rectangle((x, y), w, hh, facecolor=_CAL + "30", edgecolor=_CAL, lw=3.5, zorder=2))
    if "gp" in show:
        x, y, w, hh = _SM_GP
        ax.add_patch(plt.Rectangle((x, y), w, hh, facecolor="#c792ea40", edgecolor="#c792ea", lw=3.5, zorder=2))
    badges = []
    for name in [n for n in _SM_ORDER if n in show]:
        x, ya, yb, col = _SM_ARROWS[name]
        ax.annotate("", xy=(x, yb), xytext=(x, ya), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=4.0, mutation_scale=26))
        ym = 0.5 * (ya + yb)
        ax.add_patch(Ellipse((x, ym), 2 * 0.019 * H / W, 2 * 0.019, facecolor=col, edgecolor="#0f1419", lw=2,
                             zorder=6))
        badges.append((x, ym))
    img = Image.fromarray(fig_img(fig))
    for k, (x, ym) in enumerate(badges):
        r = 0.019 * H
        cx, cy = x * W, (1 - ym) * H
        ov.draw_text(img, str(k + 1), (int(cx - r), int(cy - r), int(cx + r), int(cy + r)), 26, (15, 20, 25),
                     bold=True, align="center", valign="middle", shadow=False, max_lines=1)

    def px(b):          # figure fractions (x, y, w, h; y up) -> pixel box (x0, y0, x1, y1; y down)
        x, y, w, hh = b
        return (int(x * W), int((1 - y - hh) * H), int((x + w) * W), int((1 - y) * H))
    for k in _SM_STAGES:
        x, y, w, hh = _SM_BX[k]
        on = not lit or k in lit
        c1 = ov.FG if on else (96, 108, 122)
        c2 = ov.MUTED if on else (80, 90, 102)
        ov.draw_text(img, names[k][0], px((x + 0.006, y + hh * 0.64, w - 0.012, hh * 0.32)), 27, c1, bold=True,
                     align="center", valign="middle", max_lines=1, shadow=False)
        ov.draw_text(img, names[k][1], px((x + 0.006, y + 0.008, w - 0.012, hh * 0.60)), 21, c2,
                     align="center", valign="top", shadow=False)
    cal = fx["calib"]
    if "cal" in show:
        x, y, w, hh = _SM_CAL
        c0 = cal[0] if cal else None
        ov.draw_text(img, "RANS calibration of the fast model", px((x + 0.008, y + hh * 0.52, 0.26, hh * 0.44)), 27,
                     ov.FG, bold=True, align="left", valign="middle", max_lines=1, shadow=False)
        ov.draw_text(img, "6 coefficients: pitching-moment offset + neutral-point shift and lift slope vs aspect "
                          "ratio  ·  built into every aero table",
                     px((x + 0.008, y + 0.006, 0.27, hh * 0.52)), 20, (190, 202, 214), align="left", valign="top",
                     shadow=False)
        if c0:
            ov.draw_text(img, f"first fit before stage A: {c0['n']} RANS points of {c0['designs']} designs",
                         px((0.43, y + hh * 0.52, 0.26, hh * 0.44)), 21, (190, 202, 214), align="left",
                         valign="middle", shadow=False)
        if "cal_refit" in show and len(cal) > 1:
            c1_ = cal[1]
            ov.draw_text(img, f"refit in C: {c1_['n']} points of {c1_['designs']} designs  ·  Cm kept, lift "
                              f"{'kept' if c1_['gate_cl'] else 'dropped (gate)'}",
                         px((0.43, y + 0.006, 0.26, hh * 0.52)), 21, (76, 211, 155), align="left", valign="top",
                         shadow=False)
    if "gp" in show:
        x, y, w, hh = _SM_GP
        tr = fx["trained"]
        ov.draw_text(img, "Gaussian-process surrogate", px((x + 0.006, y + hh * 0.55, w - 0.012, hh * 0.40)), 25,
                     ov.FG, bold=True, align="center", valign="middle", max_lines=1)
        ov.draw_text(img, "learns ΔC = RANS − VLM" + (f"  ·  trained {len(tr)}×, n = {tr[0]} → {tr[-1]}" if tr else "")
                     + "  ·  picks CFD runs only",
                     px((x + 0.006, y + 0.006, w - 0.012, hh * 0.52)), 20, (190, 202, 214), align="center",
                     valign="middle", shadow=False)
    if "gp_al" in show:
        ov.draw_text(img, f"USED: chooses the next RANS runs ({fx['al_rounds']} rounds × "
                          f"{fx['al_runs'] // max(fx['al_rounds'], 1)})",
                     px((0.49, 0.045, 0.22, 0.13)), 21, (255, 181, 71), align="left", valign="middle", shadow=False)
    if "cal_R" in show:
        ov.draw_text(img, "USED: every aero table the flights run on (orange arrows)  ·  "
                          "green: fitted / refitted from RANS",
                     px((0.72, 0.28, 0.255, 0.12)), 21, (255, 181, 71), align="left", valign="middle", shadow=False)
    if "tagF" in show:
        ov.draw_text(img, "RANS points directly  ·  no calibration, no surrogate between design and verdict",
                     px((0.72, 0.43, 0.255, 0.08)), 21, (76, 211, 155), align="center", valign="middle", shadow=False)
    return np.asarray(img)


def stage_map(f: Film, S: StudyData, compact: str | None = None):
    """Animated study-stage map: where RANS enters the low-fidelity model (calibration: fitted before A, refitted in
    C, used in every aero table of A, B, R, B2, D), where the GP surrogate is trained and used (C: active learning)
    and where neither is (F). ``compact='F'``: one recap frame."""
    fx = study_facts(S)
    every = {"cal", "gp", "tagF", *_SM_ARROWS}
    if compact == "F":
        f.caption("Where we are: stage F", "the calibration shaped the search (A–D)  ·  the acceptance verdict uses "
                                          "each finalist's own RANS points directly")
        f.fade_to(stage_map_frame(S, fx, {"F"}, every), 0.5, overlay=True)
        f.hold(5.0)
        return
    cal = fx["calib"]
    c0 = cal[0] if cal else None
    c1 = cal[1] if len(cal) > 1 else None
    tr = fx["trained"]
    lost = (1 - fx["nR_valid"] / fx["nR"]) * 100 if fx["nR"] else 0
    steps = [
        (set(), set(), "Where RANS enters the search",
         "seven stages, run unattended  ·  A–E by paperfold.study, F by scripts/rans_acceptance.py", 3.5),
        ({"A", "B"}, {"cal", "cal_A", "cal_B"}, "Stages A–B: fast physics, calibrated against RANS",
         f"{fx['nA'] + fx['nB']:,} designs folded, analysed and flown  ·  the aero tables carry a 6-coefficient RANS "
         + (f"calibration fitted on {c0['n']} existing RANS points" if c0 else "calibration"), 5.0),
        ({"C"}, {"cal", "cal_A", "cal_B", "cal_refit"}, "Stage C: CFD of the best designs, calibration refitted",
         f"{fx['c_runs']} RANS runs of the top {fx['c_designs']} designs"
         + (f"  ·  pitching moment: cross-validated error {c1['cm'][0]:.3f} vs {c1['cm'][1]:.3f} uncorrected (kept)  ·  "
            f"lift: {c1['cl'][0]:.3f} vs {c1['cl'][1]:.3f} ({'kept' if c1['gate_cl'] else 'not better enough - dropped'})"
            if c1 else ""), 6.0),
        ({"C"}, {"cal", "cal_A", "cal_B", "cal_refit", "gp", "gp_train", "gp_al"},
         "Still stage C: a Gaussian-process surrogate chooses the next CFD runs",
         f"active learning: {fx['al_rounds']} rounds where the GP is most uncertain near the best designs  ·  "
         f"retrained {len(tr)}×  ·  its own corrections never passed the quality gate, so it is not used in flight",
         6.0),
        ({"R"}, {"cal", "cal_A", "cal_B", "cal_refit", "gp", "gp_train", "gp_al", "cal_R"},
         "Stage R: everything that ranks is re-scored with the final calibration",
         f"{lost:.0f} % of the {fx['nR']} best designs lost their 3 % stability margin - the optimiser had parked them "
         f"on the edge of the first calibration  ·  then a short re-optimisation", 6.5),
        ({"D"}, every - {"tagF"}, "Stage D: re-rank with gusts",
         f"top {fx['nD']} designs, final calibration, three gust realisations", 4.0),
        ({"F"}, every, "Stage F: the verdict uses RANS directly",
         "each finalist gets its own RANS sweep and is flown on it  ·  only RANS-stable designs can win", 5.0),
        (set(), every, "RANS → calibration → every flight  ·  GP → where to run CFD",
         "A, B: calibrated fast physics  ·  C: RANS, refit, active learning  ·  R, D: re-scored  ·  F: RANS only",
         4.0),
    ]
    for lit, show, t1, t2, sec in steps:
        f.caption(t1, t2)
        f.fade_to(stage_map_frame(S, fx, lit, show), 0.45, overlay=True)
        f.hold(sec)


def calibration_chart(f: Film, S: StudyData):
    """The RANS calibration: Cm error vs lift (slope = neutral-point error) and its cross-validated quality."""
    from paperfold.surrogate import calib
    rec = calib.load_active()
    s = calib.samples()
    if rec is None or not s:
        return
    raw = json.loads(calib._path().read_text())
    cv = raw["cv"]
    fig = new_fig()
    ax = fig.add_axes([0.07, 0.11, 0.50, TOP - 0.15])
    AR = np.array([x["AR"] for x in s]); CL = np.array([x["CL_v"] for x in s])
    dcm = np.array([x["Cm_r"] - x["Cm_v"] for x in s])
    sc = ax.scatter(CL, dcm, c=AR, cmap="viridis", s=34, alpha=0.85, vmin=1.0, vmax=3.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("aspect ratio", fontsize=15)
    cl = np.linspace(min(0.0, CL.min()), CL.max(), 20)
    for a in (1.3, 2.0, 3.0):
        ax.plot(cl, calib.predict(rec, a, cl)[0], lw=3, color=plt.get_cmap("viridis")((a - 1.0) / 2.5))
    ax.axhline(0, color="#56667a", lw=1.5)
    ax.set_xlabel("lift coefficient (fast model)"); ax.set_ylabel("Cm error: RANS − fast model")
    ax2 = fig.add_axes([0.66, 0.11, 0.30, TOP - 0.15])
    x = np.arange(2)
    ax2.bar(x - 0.2, [cv["Cm_none"], cv["CL_none"]], 0.38, color="#8b9bab", label="no correction")
    ax2.bar(x + 0.2, [cv["Cm_corr"], cv["CL_corr"]], 0.38, color=_CAL, label="calibrated")
    for i, (g, a_, b_) in enumerate([(cv["gate_Cm"], cv["Cm_none"], cv["Cm_corr"]),
                                     (cv["gate_CL"], cv["CL_none"], cv["CL_corr"])]):
        ax2.text(i, max(a_, b_) * 1.06, "used" if g else "not used", ha="center", fontsize=17,
                 color="#4cd39b" if g else "#ff6b6b")
    ax2.set_xticks(x); ax2.set_xticklabels(["Cm", "CL"], fontsize=18)
    ax2.set_ylabel("leave-one-design-out RMS error")
    ax2.set_ylim(0, max(cv["Cm_none"], cv["CL_none"]) * 1.3)
    ax2.legend(facecolor="#161d25", fontsize=15, loc="upper left")
    dsm = calib.static_margin_shift(rec, 2.0) * 100
    if cv["gate_Cm"]:
        title = (f"5 · The RANS calibration: the fast model puts the neutral point {abs(dsm):.0f} % of the chord too far "
                 f"{'forward' if dsm > 0 else 'aft'}")
        sub = (f"slope of the Cm error vs lift = neutral-point error  ·  fitted on {raw['n']} RANS points of "
               f"{raw['designs']} designs  ·  used only where it beats 'no correction' for designs it has not seen")
    else:
        title = "5 · The RANS calibration: lift corrected, pitching moment needs no correction"
        sub = (f"{raw['n']} RANS points of {raw['designs']} designs, slot-free surfaces  ·  the Cm fit beats 'no "
               f"correction' by only {100 * (1 - cv['Cm_corr'] / cv['Cm_none']):.0f} % for unseen designs (gate: 15 %), "
               f"so it is switched off  ·  lift: {100 * (1 - cv['CL_corr'] / cv['CL_none']):.0f} % better, used")
    f.caption(title, sub)
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(7.0)


# ----------------------------------------------------------------------------------------------- 5 surrogate
def ch_surrogate(f: Film, S: StudyData):
    from paperfold.surrogate.models import TARGETS
    from paperfold.surrogate.pipeline import dataset, load_model, quality_gate
    f.chapter(5, "Multi-fidelity: RANS calibration + surrogate",
              "RANS corrects the fast model through a physics-structured calibration  ·  a Gaussian process picks "
              "the next CFD runs  ·  quality gates decide what may be used")
    stage_map(f, S)
    X, Y, info = dataset()
    allr = db.runs()
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.11, 0.86, TOP - 0.15])
    groups = {}
    for r in allr:
        b = r.get("batch") or ""
        if r.get("status") not in ("done", "flatflap", "torn", "slot"):
            continue
        g = ("superseded (no elevator in CFD)" if r.get("status") == "flatflap" else
             "superseded (torn 3D shape)" if r.get("status") == "torn" else
             "superseded (centre-line slot)" if r.get("status") == "slot" else
             "study hall of fame" if b == "study_verify" else "RANS acceptance" if b.startswith("rans_acceptance") else
             "active learning" if b.startswith("al") else
             "presets" if b == "presets" else "Latin hypercube" if b.startswith("lhs") else "other")
        groups.setdefault(g, []).append(r)
    cols = {"presets": "#c792ea", "Latin hypercube": "#4fb3ff", "study hall of fame": "#ffb547",
            "active learning": "#4cd39b", "RANS acceptance": "#ff6b6b", "other": "#8b9bab",
            "superseded (no elevator in CFD)": "#4a5562", "superseded (torn 3D shape)": "#6b5a4a",
            "superseded (centre-line slot)": "#5a4a6b"}
    for g, rr in groups.items():
        if g == "other":
            continue
        ax.scatter([r["alpha"] for r in rr], [r["V"] for r in rr], s=70, color=cols[g], alpha=0.8,
                   label=f"{g} ({len(rr)})")
    ax.set_xlabel("angle of attack α [°]"); ax.set_ylabel("airspeed V [m/s]")
    ax.legend(facecolor="#161d25", fontsize=16, loc="upper right")
    f.caption("5 · Where the CFD runs are: the training set",
              "active learning favours uncertain points near the gliding regime and around the best designs")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(5.0)
    calibration_chart(f, S)
    model, minfo = load_model("gp")
    if model is not None:
        cv = minfo["metrics"]["cv"]
        rms0 = np.sqrt((Y ** 2).mean(0))
        rmse = np.array([cv[t]["rmse"] for t in TARGETS])
        gate = np.array(getattr(model, "gate", np.zeros(len(TARGETS))))
        fig = new_fig()
        ax = fig.add_axes([0.08, 0.11, 0.86, TOP - 0.15])
        x = np.arange(len(TARGETS))
        ax.bar(x - 0.2, rms0, 0.38, color="#8b9bab", label="error with no correction (RMS of ΔC)")
        ax.bar(x + 0.2, rmse, 0.38, color=ACC2, label="GP cross-validated error")
        ax.scatter(x, rms0 * 0.85, marker="_", s=2200, color="#ff6b6b", lw=3, label="gate: must be 15 % better", zorder=5)
        for i in x:
            ax.text(i, max(rms0[i], rmse[i]) * 1.06, "open" if gate[i] else "closed", ha="center", fontsize=17,
                    color="#4cd39b" if gate[i] else "#ff6b6b")
        ax.set_xticks(x); ax.set_xticklabels(["ΔCX", "ΔCY", "ΔCZ", "ΔCl", "ΔCm", "ΔCn"], fontsize=18)
        ax.set_ylabel("RMS error")
        ax.set_ylim(0, max(rms0.max(), rmse.max()) * 1.25)
        ax.legend(facecolor="#161d25", fontsize=16, loc="upper right")
        n_open = int(np.sum(gate))
        n_ff = len(db.runs("flatflap"))
        f.caption(f"The Gaussian process: {n_open} of 6 corrections pass the quality gate  "
                  f"(n = {minfo['metrics']['n']} RANS runs)",
                  "20 inputs, a few hundred runs: too few for a general-purpose correction  ·  so it only chooses "
                  "where to run CFD, and the 6-coefficient calibration does the correcting")
        f.fade_to(fig_img(fig), 0.5, overlay=True)
        f.hold(7.0)


# ----------------------------------------------------------------------------------------------- 6 study
def ch_study(f: Film, S: StudyData):
    ev = S.evals
    nv = sum(1 for e in ev if e.get("valid"))
    f.chapter(6, "The search", f"{len(ev):,} designs  ·  3 families  ·  Latin-hypercube exploration, evolution "
                               f"strategy, RANS verification  ·  {S.score_text()}")
    # (a) exploration cloud
    A = [e for e in ev if e.get("valid")]
    order = sorted(range(len(A)), key=lambda i: A[i].get("t", i))
    xs = np.array([A[i]["distance"] for i in order]); ys = np.array([A[i].get("time", 0) for i in order])
    cs = [FAM_COL.get(A[i]["family"], "#888") for i in order]
    tags = [A[i].get("tag", "") for i in order]
    nfr = int(9 * f.fps / 3)
    xmax = max(2.0, np.percentile(xs, 99.8) * 1.08); ymax = max(1.0, np.percentile(ys, 99.8) * 1.1)
    for k in range(1, nfr + 1):
        m_ = int(len(xs) * (k / nfr) ** 1.3)
        fig = new_fig()
        ax = fig.add_axes([0.07, 0.11, 0.66, TOP - 0.15])
        ax.scatter(xs[:m_], ys[:m_], s=9, c=cs[:m_], alpha=0.55)
        ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
        ax.set_xlabel("mean distance of three throws [m]"); ax.set_ylabel("mean time aloft [s]")
        for fam in ("classic", "lock", "wide"):
            ax.scatter([], [], s=60, color=FAM_COL[fam], label=FAM_NAME[fam])
        ax.legend(facecolor="#161d25", fontsize=16, loc="lower right")
        img = fig_img(fig)
        from PIL import Image
        im = Image.fromarray(img)
        tg = tags[m_ - 1] if m_ else "A"
        stage = ("B2 · re-optimise" if tg.startswith("B2") else "B · evolve" if tg.startswith("B") else
                 "R · re-score" if tg == "R" else "D · re-rank" if tg == "D" else "A · explore")
        fc = S.state.get("final_calib")
        cal_now = "final" if (m_ and fc and A[order[m_ - 1]].get("calibration") == fc) else "first"
        best = max((A[order[i]]["score"] for i in range(m_)
                    if cal_now == "first" or A[order[i]].get("calibration") == fc), default=0)
        ov.draw_text(im, f"{m_:,}\nvalid evaluations\n\nstage {stage}\ncalibration: {cal_now}\n\nbest score so far\n"
                         f"{best:.2f} m",
                     (int(0.77 * W), int(0.25 * H), W - int(0.05 * W), int(0.85 * H)), 40, ov.FG, spacing=1.25)
        f.caption("6 · Every dot is a paper airplane that survived folding, structure and six flights",
                  "invalid designs (break the fold rules, unstable in pitch, diverge, tumble) score zero and are "
                  "not shown" if S.stability else
                  "invalid designs (tear the rules, tumble, diverge) score zero and are not shown")
        f.add(np.asarray(im), 3) if k > 1 else f.fade_to(np.asarray(im), 0.4, overlay=True)
    f.hold(2.0)
    # (b) progress per family
    fig = new_fig()
    ax = fig.add_axes([0.07, 0.11, 0.86, TOP - 0.15])
    fc = S.state.get("final_calib")
    r_start = min((i for i, e in enumerate(ev) if e.get("tag") == "R"), default=None)
    for fam in ("classic", "lock", "wide"):
        for phase in ("first", "final"):            # running best per calibration (scores are not comparable across)
            b, bs, idx = 0.0, [], []
            for i, e in enumerate(ev):
                if e.get("family") != fam or (r_start is not None and (i >= r_start) != (phase == "final")):
                    continue
                if phase == "final" and e.get("calibration") not in (fc, None):
                    continue
                b = max(b, e.get("score", 0) if e.get("valid") else 0)
                bs.append(b); idx.append(i)
            if idx:
                ax.plot(idx, bs, lw=4, color=FAM_COL[fam], label=FAM_NAME[fam] if phase == "first" else None,
                        alpha=0.55 if (phase == "first" and r_start is not None) else 1.0)
    a_end = max((i for i, e in enumerate(ev) if e.get("tag") == "A"), default=0)
    b_end = r_start if r_start is not None else len(ev)
    ax.axvline(a_end, color="#8b9bab", ls="--")
    ax.text(a_end * 0.5, ax.get_ylim()[1] * 0.06, "exploration", ha="center", color="#8b9bab", fontsize=17)
    ax.text(a_end + (b_end - a_end) * 0.5, ax.get_ylim()[1] * 0.06, "evolution strategy", ha="center",
            color="#8b9bab", fontsize=17)
    if r_start is not None:
        ax.axvline(r_start, color="#ffb547", lw=2.5)
        ax.text(r_start - len(ev) * 0.01, ax.get_ylim()[1] * 0.20,
                "C: RANS, calibration refitted\nR, B2, D: re-scored with it  →", ha="right", va="bottom",
                color="#ffb547", fontsize=16)
    ax.set_xlabel("evaluation"); ax.set_ylabel("best score so far [m]")
    ax.legend(facecolor="#161d25", fontsize=17, loc="center right")
    ch = S.champions()
    f.caption("Best score per family as the search runs" + (" - and after the calibration refit"
                                                             if r_start is not None else ""),
              ("faded: scores with the first calibration  ·  " if r_start is not None else "")
              + "   ·   ".join(f"{FAM_NAME[k]} {v['score']:.2f}" for k, v in ch.items()))
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(6.0)
    # (c) hall of fame line-up
    cols = ["#ffb547", "#4fb3ff", "#4cd39b", "#c792ea"]
    items = [("arrow (classic)", P("arrow"), "#ff6b6b")] + \
            [(f"#{k + 1} {FAM_NAME[e['family']]}", e["params"], cols[k]) for k, e in enumerate(S.hof[:4])]
    lineup(f, items, 9.0, "Low-fidelity hall of fame vs the classic arrow" if S.acc else "Hall of fame vs the classic arrow",
           "coloured sphere: centre of gravity = centre of pressure in the trimmed glide  ·  white: neutral point  ·  "
           "arrows: lift and drag, length ratio = L/D")
    # (d) robustness: calm vs gusts
    top = S.hof[:8]
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.15, 0.86, TOP - 0.2])
    x = np.arange(len(top))
    ax.bar(x - 0.2, [e["distance"] for e in top], 0.38, color=ACC, label="calm air: mean of three throws")
    ax.bar(x + 0.2, [e.get("gust_mean") or 0 for e in top], 0.38, color=ACC2, label="gusts σ = 0.4 m/s: mean of three")
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{k + 1}\n{FAM_NAME[e['family']]}" for k, e in enumerate(top)], fontsize=15)
    ax.set_ylabel("distance [m]")
    ax.legend(facecolor="#161d25", fontsize=16, loc="upper right")
    ax.set_ylim(0, max(e["distance"] for e in top) * 1.3)
    f.caption("Far and forgiving: distance in calm air and in gusts",
              "designs that win by climbing steeply and diving lose most of their range in turbulence")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(6.0)


# ----------------------------------------------------------------------------------------------- 7 flight
def flight_scene(f: Film, flights, views, title, launch, info_extra="", flex=1.0):
    n = len(flights)
    offs = [(k - (n - 1) / 2) * 0.7 for k in range(n)]
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#b5d6f0", top="#3a73b8")
    pl.add_mesh(pv.Plane(center=(10, 0, 0), direction=(0, 0, 1), i_size=36, j_size=14, i_resolution=36,
                         j_resolution=14), color="#6a9a55", show_edges=True, edge_color="#86b06f")
    for xm in range(0, 25, 2):         # distance markers: posts with a coloured cap (no text in the scene)
        pl.add_mesh(pv.Cylinder(center=(xm, offs[0] - 0.75, 0.15), direction=(0, 0, 1), radius=0.03, height=0.3),
                    color="white")
        pl.add_mesh(pv.Sphere(radius=0.06, center=(xm, offs[0] - 0.75, 0.32)),
                    color="#ff6b6b" if xm % 10 == 0 else "#ffffff")
    acts = []
    for (name, d, color), dy in zip(flights, offs):
        V0 = np.array(d["mesh"]["V"]); F = np.array(d["mesh"]["F"])
        m = pv.PolyData(V0.copy(), np.c_[np.full(len(F), 3), F].ravel())
        pl.add_mesh(m, color="#fbf8ef")
        acts.append((m, V0, np.array(d["Phi"]), np.array(d["eta"]), np.array(d["cg"])))
    tmax = max(d["traj"]["t"][-1] for _, d, _ in flights)
    first = True
    for pname, rate, ptxt in views:
        nfr = int((tmax / rate + 1.2) * f.fps) if pname != "close" else int(0.95 * tmax / rate * f.fps)
        trails = []
        zc = None
        for k in range(nfr):
            t = k / f.fps * rate
            for a in trails:
                pl.remove_actor(a)
            trails = []
            xs, hs, txt = [], [], []
            for (name, d, color), (m, V0, Phi, eta, cg), dy in zip(flights, acts, offs):
                T = d["traj"]
                tt = np.array(T["t"])
                i = int(np.clip(np.searchsorted(tt, min(t, tt[-1])) - 1, 0, len(tt) - 1))
                R = _quatR(T["qw"][i], T["qx"][i], T["qy"][i], T["qz"][i])
                U = flex * (Phi @ eta[i]) if len(eta) else 0
                Ve = (G2B @ ((V0 + U) - cg).T).T @ R.T + np.array([T["x"][i], T["y"][i] + dy, -T["h"][i]])
                m.points = np.c_[Ve[:, 0], Ve[:, 1], -Ve[:, 2]]
                if i > 1:
                    pts = np.c_[T["x"][:i + 1], np.array(T["y"][:i + 1]) + dy, T["h"][:i + 1]]
                    trails.append(pl.add_mesh(pv.lines_from_points(pts), color=color, line_width=5))
                xs.append(T["x"][i])
                hs.append(T["h"][i])
                txt.append(f"{name} {np.hypot(T['x'][i], T['y'][i]):4.1f} m")
            xc = float(np.mean(xs))
            hc = float(np.clip(np.mean(hs), 0.6, 3.0))
            zc = hc if zc is None else 0.9 * zc + 0.1 * hc
            if pname == "close":            # follow the first design closely
                T = flights[0][1]["traj"]
                tt = np.array(T["t"])
                i = int(np.clip(np.searchsorted(tt, min(t, tt[-1])) - 1, 0, len(tt) - 1))
                q = np.array([T["x"][i], T["y"][i] + offs[0], T["h"][i]])
                ang = 3.75 + 0.7 * k / nfr          # behind and to the side, swinging round
                pl.camera_position = [(q[0] + 0.7 * np.cos(ang), q[1] + 0.7 * np.sin(ang), max(q[2] + 0.22, 0.45)), tuple(q),
                                      (0, 0, 1)]
            elif pname == "side":
                pl.camera_position = [(xc - 0.2, -4.8, zc + 0.25), (xc + 0.6, 0.0, zc - 0.15), (0, 0, 1)]
            elif pname == "chase":          # follow between the mean and the leader: early landers drop behind
                xc = 0.5 * (xc + max(xs))
                pl.camera_position = [(xc - 3.2, 0.0, 2.3), (xc + 2.0, 0.0, 0.7), (0, 0, 1)]
            else:
                pl.camera_position = [(xc + 0.4, 0.0, 6.5), (xc + 0.4, 0.0, 0.0), (1, 0, 0)]
            pl.camera.clipping_range = (0.03, 80.0)     # auto near plane clipped the ground in the close-up
            f.caption(title, f"{ptxt}  ·  throw {launch['speed']} m/s at {launch['pitch']}° from {launch['height']} m"
                             + info_extra, "   ·   ".join(txt))
            img = shot(pl)
            if first:
                f.fade_to(img, 0.5, overlay=True)
                first = False
            else:
                f.add(img)
        for a in trails:
            pl.remove_actor(a)
    pl.close()


def flight_chart(f: Film, flights, launch, title, sub):
    nfr = int(4.0 * f.fps)
    for k in range(0, nfr, 3):
        fr = (k + 1) / nfr
        fig = new_fig()
        a1 = fig.add_axes([0.06, 0.11, 0.50, TOP - 0.15])
        a2 = fig.add_axes([0.60, 0.11, 0.37, TOP - 0.15])
        rows = []
        for name, d, color in flights:
            T = d["traj"]
            m = max(2, int(fr * len(T["t"])))
            a1.plot(T["x"][:m], T["h"][:m], color=color, lw=4, label=name)
            s = d["stats"]
            rows.append([name, f"{s['distance']:.1f}", f"{s['flight_time']:.2f}", f"{s['max_altitude']:.2f}"])
        a1.set_xlabel("distance [m]"); a1.set_ylabel("altitude [m]")
        a1.set_ylim(0, max(max(d["traj"]["h"]) for _, d, _ in flights) + 0.3)
        a1.set_xlim(0, max(d["stats"]["distance"] for _, d, _ in flights) * 1.05)
        a1.legend(facecolor="#161d25", fontsize=15, loc="upper right")
        a2.axis("off")
        tb = a2.table(cellText=rows, colLabels=["design", "dist. m", "time s", "max alt. m"], loc="center",
                      cellLoc="center", colWidths=[0.46, 0.17, 0.17, 0.20])
        tb.auto_set_font_size(False)
        tb.set_fontsize(17)
        tb.scale(1.0, 2.8)
        for (ri, ci), cell in tb.get_celld().items():
            cell.set_facecolor("#161d25"); cell.set_edgecolor("#2a3644"); cell.get_text().set_color("#dde6ee")
            if ci == 0 and ri > 0:
                cell.get_text().set_color(flights[ri - 1][2])
        f.caption(title, sub)
        img = fig_img(fig)
        if k == 0:
            f.fade_to(img, 0.4, overlay=True)
        else:
            f.add(img, 3)
    f.hold(4.0)


def _fly(name, params, color, launch, wind, anchor):
    return (name, sv.run_flight(params, launch, wind, True, save=False, design_name=name, anchor=anchor), color)


def ch_accept(f: Film, S: StudyData):
    """7: the low-fidelity winner is flown on its own RANS polar before it is crowned."""
    if not S.acc or not S.acc.get("screen"):
        return
    from paperfold.flight.anchor import anchor_points
    f.chapter(7, "RANS acceptance", "before a champion is crowned, the best designs of every family are flown on "
                                    "their own CFD polars  ·  only designs that stay statically stable in RANS pass")
    stage_map(f, S, compact="F")
    lw = S.lofi_winner
    lw_anchor = S.lofi_anchor or S.anchor(lw["params"], lw.get("trim_alpha_5"))
    ch_anchor = S.anc(S.winner["design_id"])
    ar_params, ar_anchor = S.arrow_ref()
    # (a) pitching moment: low fidelity vs RANS
    fig = new_fig()
    a1 = fig.add_axes([0.07, 0.12, 0.40, TOP - 0.16])
    a2 = fig.add_axes([0.57, 0.12, 0.38, TOP - 0.16])
    rows = [("low-fi winner (" + FAM_NAME[lw["family"]] + ")", lw["params"], lw_anchor, "#4cd39b"),
            ("champion (" + FAM_NAME[S.winner["family"]] + ")", S.winner["params"], ch_anchor, "#ffb547"),
            ("classic arrow", ar_params, ar_anchor, "#ff6b6b")]
    al = np.linspace(0, 16, 33)
    for name, prm, anc, col in rows:
        tab = sv.get_table(sv.full_params(prm), False)
        a1.plot(al, [tab.coeffs(x, 0.0, 5.0)[4] for x in al], "--", color=col, lw=2.5)
        if anc:
            pts = anchor_points(anc)
            xs = sorted(pts)
            a1.plot(xs, [pts[x]["Cm"] for x in xs], "o-", color=col, lw=3.5, ms=11, label=name)
    a1.axhline(0, color="#8b9bab", lw=1)
    a1.plot([], [], "--", color="#8b9bab", label="dashed: low fidelity")
    a1.set_xlabel("angle of attack α [°]"); a1.set_ylabel("pitching moment Cm about the CG")
    a1.legend(facecolor="#161d25", fontsize=14, loc="lower left")
    for r in S.acc["screen"]:
        if "score_v2" in r:
            a2.scatter(r["lofi_score"], rscore(r), s=140, color=FAM_COL[r["family"]], alpha=0.85,
                       edgecolor="white", lw=0.8)
    lim = max(max(r["lofi_score"] for r in S.acc["screen"]), 1) * 1.08
    a2.plot([0, lim], [0, lim], ":", color="#8b9bab")
    a2.set_xlim(0, lim); a2.set_ylim(0, lim)
    a2.set_xlabel("low-fidelity score [m]"); a2.set_ylabel("score on the RANS polar [m]")
    for fam in ("classic", "lock", "wide"):
        a2.scatter([], [], s=90, color=FAM_COL[fam], label=FAM_NAME[fam])
    a2.legend(facecolor="#161d25", fontsize=14, loc="upper left")
    f.caption("7 · Pitching moment: low fidelity vs RANS",
              "dashed: elastic VLM + stall model  ·  dots: RANS of the same design  ·  a stable glider needs Cm "
              "falling through zero  ·  right: every candidate re-scored on its RANS polar")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(8.0)
    # (b) flown on the RANS polars
    launch = dict(LAUNCH)
    fl = [_fly("classic arrow", ar_params, "#ff6b6b", launch, {}, ar_anchor),
          _fly("low-fi winner", lw["params"], "#4cd39b", launch, {}, lw_anchor),
          _fly("champion", S.winner["params"], "#ffb547", launch, {}, ch_anchor)]
    lw_t = (((lw.get("screen") or {}).get("anchored_trim") or {}).get("5.0"))
    ch_sm = (S.winner.get("rans_trim") or {}).get("sm")
    if lw_t and lw_t["sm"] < 0.03 and (lw.get("screen") or {}).get("distance", 0) > 5:
        sub = (f"the low-fidelity winner flies well, but keeps only a {100 * lw_t['sm']:.0f} % stability margin in RANS "
               f"(rule: 3 %)  ·  the champion: {100 * ch_sm:.0f} %  ·  every curve uses the design's own RANS sweep")
    else:
        sub = ("the low-fidelity winner stalls even with its elevator re-trimmed  ·  the champion glides  ·  "
               "every curve uses the design's own RANS sweep")
    flight_chart(f, fl, launch, "Flown on their RANS polars", sub)
    final_four(f, S)
    if S.lateral:
        lateral_urans(f, S)
        stage_g(f, S)


def _urans_track(d):
    fj = ROOT / "data" / "urans_flight" / d / "flight.json"
    if not fj.exists():
        return None
    R = json.loads(fj.read_text())["records"]
    return {q: np.array([0.0] + [r[q] for r in R]) for q in ("t", "x", "y")} | {
        "roll": np.array([0.0] + [r["roll"] for r in R]), "yaw": np.array([0.0] + [r["yaw"] for r in R])}


def lateral_urans(f: Film, S: StudyData):
    """Run 8: run 7's champion vs run 8's champion in the coupled URANS + aeroelastic + 6-DOF flight (plan view)."""
    nid = (S.study_champion or S.winner)["id" if S.study_champion else "design_id"]
    old, new = _urans_track("591_v1_throw0"), _urans_track(f"{nid}_v1_throw0")
    if old is None or new is None:
        return
    nfr = int(5.0 * f.fps)
    tend = max(old["t"][-1], new["t"][-1])
    for k in range(0, nfr, 3):
        t = (k + 1) / nfr * tend
        fig = new_fig()
        ax = fig.add_axes([0.07, 0.12, 0.60, TOP - 0.16])
        a2 = fig.add_axes([0.73, 0.12, 0.24, TOP - 0.16])
        for tr, col, lab in ((old, "#ff6b6b", "run 7 champion (591): RANS Cn_β < 0"),
                             (new, "#ffb547", f"run 8 finalist ({nid}): RANS Cn_β > 0")):
            m = tr["t"] <= t + 1e-9
            ax.plot(tr["x"][m], tr["y"][m], color=col, lw=5, label=lab)
            ax.plot(tr["x"][m][-1:], tr["y"][m][-1:], "o", color=col, ms=14)
            a2.plot(tr["t"][m], np.abs(tr["roll"][m]), color=col, lw=4)
        ax.set_xlim(-0.5, 13); ax.set_ylim(-5, 2.5)
        ax.set_aspect("equal")
        ax.set_xlabel("forward [m]"); ax.set_ylabel("sideways [m]")
        ax.legend(facecolor="#161d25", fontsize=15, loc="upper right")
        a2.set_xlim(0, tend); a2.set_ylim(0, 90)
        a2.set_xlabel("time [s]"); a2.set_ylabel("bank angle [°]")
        f.caption("7 · The lateral check: fully coupled URANS flight",
                  "unsteady RANS + elastic paper + 6-DOF, same throw  ·  run 7's champion was never tested sideways and "
                  "turns away  ·  run 8 adds lateral stability to the rules: its finalists are weathercock-stable "
                  "and fly straight")
        img = fig_img(fig)
        if k == 0:
            f.fade_to(img, 0.4, overlay=True)
        else:
            f.add(img, 3)
    f.hold(5.0)


def stage_g(f: Film, S: StudyData):
    """Run 8 stage G: finalists and arrow re-checked on CFD-consistent elastic shapes."""
    acc = S.acc or {}
    fin, ar = acc.get("final_fsi") or [], acc.get("arrow_fsi")
    ap_ = S.folder / "report" / "arrow_rans.json"
    if not fin or ar is None or not ap_.exists():
        return
    ar0 = json.loads(ap_.read_text())
    rows = [(f"{r['id']}\n{FAM_NAME[r['family']]}", (r.get("vlm_shape") or {}).get("score") or 0, rscore(r),
             FAM_COL[r["family"]]) for r in fin] + [("arrow\n(preset)", rscore(ar0), rscore(ar), "#c8d0d8")]
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.17, 0.86, TOP - 0.23])
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[1] for r in rows], 0.38, color=[r[3] for r in rows], alpha=0.45,
           label="study RANS (paper bent by the fast model's loads)")
    ax.bar(x + 0.2, [r[2] for r in rows], 0.38, color=[r[3] for r in rows],
           label="RANS on CFD-consistent elastic shapes (stage G)")
    for i, r in enumerate(rows):
        ax.text(i + 0.2, r[2] + 0.3, f"{r[2]:.1f}", ha="center", va="bottom", fontsize=15, color="#dde6ee")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=14)
    ax.set_ylabel("score [m]")
    ax.set_ylim(0, max(max(r[1], r[2]) for r in rows) * 1.3)
    ax.legend(facecolor="#161d25", fontsize=14, loc="upper right")
    c = acc.get("champion_fsi")
    gain = f"{100 * (rscore(c) / rscore(ar) - 1):+.0f} %" if c else "–"
    f.caption("Stage G: the paper bends less than the fast model said",
              "the study's RANS used shapes deformed by the vortex-lattice loads (2–4× too much)  ·  re-checked on shapes "
              f"consistent with the CFD pressure: the arrow loses {100 * (1 - rscore(ar) / rscore(ar0)):.0f} %, the locks "
              f"stay within a few percent of each other  ·  champion ({c['id'] if c else '–'}) vs arrow: {gain}")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(8.0)


def final_four(f: Film, S: StudyData):
    """Accepted finalists (own RANS sweep, no corrections) vs the classic arrow on its RANS polar."""
    fin = (S.acc or {}).get("final") or []
    if not fin:
        return
    ap_ = S.folder / "report" / "arrow_rans.json"
    arrow = json.loads(ap_.read_text()) if ap_.exists() else None
    rows = [(f"{FAM_NAME[r['family']]}\n{r['elevator_from']:.0f}° → {r['elevator']:.0f}° elevator", r, FAM_COL[r["family"]])
            for r in fin]
    if arrow:
        rows.append(("classic arrow\n(preset)", arrow, "#c8d0d8"))
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.17, 0.86, TOP - 0.23])
    x = np.arange(len(rows))
    ax.bar(x - 0.27, [r["distance"] for _, r, _ in rows], 0.26, color=[c for *_, c in rows], label="calm: mean of 3 throws")
    ax.bar(x, [r["gust_mean"] for _, r, _ in rows], 0.26, color=[c for *_, c in rows], alpha=0.55,
           label="gusts σ = 0.4 m/s")
    ax.bar(x + 0.27, [r["worst"] for _, r, _ in rows], 0.26, color="#4a5562", label="worst throw")
    for i, (_, r, _) in enumerate(rows):
        t = r.get("rans_trim")
        lab = (f"{'ACCEPTED' if r.get('accepted', True) else 'rejected'}\nα {t['alpha']:.1f}°, margin {100 * t['sm']:.0f} %"
               if t else "no RANS trim")
        ax.text(i, max(r["distance"], r["gust_mean"]) + 0.6, lab, ha="center", va="bottom", fontsize=14,
                color="#4cd39b" if t else "#ff6b6b")
    ax.set_xticks(x); ax.set_xticklabels([n for n, *_ in rows], fontsize=14)
    ax.set_ylabel("distance [m]")
    ax.set_ylim(0, max(max(r["distance"], r["gust_mean"]) for _, r, _ in rows) * 1.35)
    ax.legend(facecolor="#161d25", fontsize=14, loc="upper right", ncol=3)
    f.caption("The final four: real elevator angle, own RANS sweep, no corrections",
              "the re-trim found in the screen is folded into the elevator (slit limit 15°), swept again in RANS "
              "and flown on that sweep alone")
    f.fade_to(fig_img(fig), 0.5, overlay=True)
    f.hold(8.0)


def ch_flight(f: Film, S: StudyData):
    f.chapter(8, "Flight", "6-DOF rigid body + live elastic wing modes  ·  aero tables "
                           + ("anchored on RANS" if S.acc else "from the elastic VLM") + "  ·  same throw for every design")
    launch = dict(LAUNCH)
    cols = ["#ffb547", "#4fb3ff", "#4cd39b", "#c792ea"]
    if S.acc and S.winner.get("accepted"):
        designs = [("arrow", *S.arrow_ref()[:1], "#ff6b6b", S.arrow_ref()[1]),
                   ("#1 champion", S.winner["params"], cols[0], S.anc(S.winner["design_id"]))] + \
                  [(f"#{k + 2} {FAM_NAME[r['family']]}", r["params"], cols[k + 1], S.anc(r["id"]))
                   for k, r in enumerate(S.accepted_others(2))]
    else:
        designs = [("arrow", P("arrow"), "#ff6b6b", None)] + \
                  [(f"#{k + 1} {FAM_NAME[e['family']]}", e["params"], cols[k], None) for k, e in enumerate(S.hof[:4])]
    flights = [_fly(n, p, c, launch, {}, a) for n, p, c, a in designs]
    nw = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}.get(len(flights), str(len(flights)))
    flight_scene(f, flights, [("side", 0.5, "side view, half speed"), ("chase", 0.5, "from behind the thrower, half speed"),
                              ("top", 0.8, "from above")], f"8 · {nw} designs, one throw, calm air", launch)
    flight_chart(f, flights, launch, "Flight paths and results, calm air", "same launch for every design")
    champ = [x for x in flights if x[0].startswith("#1")]
    flight_scene(f, champ, [("close", 0.33, "close-up chase, one-third speed")],
                 "The champion up close: the paper wing flexes in flight", launch,
                 "  ·  elastic modes driven by the aero loads, shown ×4", flex=4.0)
    wind = dict(gust_sigma=0.4, gust_length=3.0, seed=2)
    gf = [_fly(n, p, c, launch, wind, a) for n, p, c, a in designs[:3]]
    flight_scene(f, gf, [("side", 0.5, "side view, half speed"), ("chase", 0.5, "from behind, half speed")],
                 "Now in turbulence: gusts σ = 0.4 m/s", launch, "  ·  identical gust field for all")
    flight_chart(f, gf, launch, "Flight paths in gusts", "identical gust field for every design")
    return flights, gf


# ----------------------------------------------------------------------------------------------- 8 results
def ch_results(f: Film, S: StudyData, flights=None):
    w = S.winner
    base = None
    if flights:
        st = {n: d["stats"] for n, d, _ in flights}
        base = st.get("arrow", {}).get("distance")
        wd = list(st.values())[1]["distance"]
    else:
        wd = w["distance"]
    p = w["params"]
    sheet = "landscape" if p.get("landscape", 0) >= 0.5 else "portrait"
    sub = (f"{FAM_NAME[w['family']]} family on a {sheet} A4 sheet  ·  {wd:.1f} m on the standard throw"
           + (f" vs {base:.1f} m for the classic arrow ({100 * (wd / base - 1):+.0f} %)" if base else "")
           + (f"  ·  {w['gust_mean']:.1f} m in gusts" if w.get("gust_mean") else ""))
    if w.get("accepted"):
        rt = w["rans_trim"]
        sub += f"  ·  stable in RANS: {100 * rt['sm']:.0f} % margin, glides at α ≈ {rt['alpha']:.0f}°"
        if S.lateral and w.get("rans_Cn_beta") is not None:
            sub += "  ·  weathercock-stable in RANS; run-8 finalists fly straight in coupled URANS flights"
        cf, af = (S.acc or {}).get("champion_fsi"), (S.acc or {}).get("arrow_fsi")
        if cf and af:
            sub += f"  ·  on CFD-consistent elastic shapes: score {100 * (rscore(cf) / rscore(af) - 1):+.0f} % vs the arrow"
    else:
        mk = aero_markers(p)
        if mk is not None and mk["trimmed"]:
            sub += f"  ·  statically stable: {100 * mk['sm']:.0f} % margin, glides at α = {mk['alpha']:.0f}°"
    rans = [r for r in _winner_runs(p) if r["cfd"]]
    ld = max((r["cfd"]["CL"] / max(r["cfd"]["CD"], 1e-4) for r in rans), default=None)
    foot = (f"RANS-verified: best L/D {ld:.1f}  ·  " if ld else "") + \
           f"{len(S.evals):,} designs evaluated  ·  {len(db.runs('done'))} RANS runs" + \
           (f" (+{n_sup} superseded)" if (n_sup := sum(len(db.runs(s_)) for s_ in ("flatflap", "torn", "slot"))) else "")
    f.chapters.append({"num": 9, "title": "Results", "t": round(f.t, 2)})
    f.fade_to(ov.card(W, H, "The champion", sub, None, foot), 0.6)
    f.hold(6.0)
    f.caption("Print it. Fold it. Throw it.", "the crease pattern of the champion: one A4 sheet, no glue")
    f.fade_to(template_frame(p), 0.6, overlay=True)
    f.hold(5.0)
    f.fade_to(ov.card(W, H, "paperFold", "fold kinematics · paper-shell aeroelasticity · vortex lattice · "
                                         "OpenFOAM RANS · RANS-calibrated VLM · Gaussian-process active learning · evolution strategy · 6-DOF flight",
                      foot="Python · PyVista · PyTorch · scikit-learn · OpenFOAM"), 0.6)
    f.hold(5.0)


# ----------------------------------------------------------------------------------------------- main
def main():
    global FILM
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/study_run5")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--chapters", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out-dir", default=None, help="exact output folder (review checks); default <out>/final")
    ap.add_argument("--name", default=None, help="file name without extension (default paperfold_final_<ts>)")
    a = ap.parse_args()
    S = StudyData(ROOT / a.study if not Path(a.study).is_absolute() else Path(a.study))
    out_dir = Path(a.out_dir) if a.out_dir else         Path(a.out or os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold")) / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    stem = a.name or f"paperfold_final_{ts}"
    path = out_dir / f"{stem}.mp4"
    FILM = Film(path, a.fps, (ROOT / "data" / "shots" / f"final_{ts}") if a.preview else None)
    f = FILM
    chs = [int(x) for x in a.chapters.split(",")]
    t0 = time.time()
    flights = None
    for c in chs:
        fn = {0: ch_opening, 1: ch_design, 2: ch_structure, 3: ch_aero, 4: ch_cfd, 5: ch_surrogate, 6: ch_study,
              7: ch_accept, 8: None, 9: None}[c]
        if c == 9:
            ch_results(f, S, flights)
        elif c == 8:
            flights, _ = ch_flight(f, S)
        else:
            fn(f, S)
        print(f"chapter {c} done at {f.t:.1f} s video, {time.time() - t0:.0f} s wall", flush=True)
    f.close()
    (out_dir / f"{stem}_chapters.json").write_text(json.dumps(
        {"video": str(path), "duration": round(f.t, 2), "study": str(S.folder), "chapters": f.chapters}, indent=1))
    print("saved", path, f"{f.t:.1f} s")


if __name__ == "__main__":
    main()

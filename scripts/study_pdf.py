"""PDF report of a paperFold study: problem, methods, meshes, CFD, validation, the search, results, conclusions.

    uv run python scripts/study_pdf.py --study data/study_run5 [--out report.pdf] [--fast]

Figures are generated into <study>/report/pdf_fig/ (light print style); the PDF goes to
<promo>/final/paperFold_study_report.pdf unless --out is given. Needs reportlab (optional dependency "report").
--fast skips the slow figures (fold sequence, flights) for layout checks.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_video as fv  # noqa: E402  (data helpers: StudyData, aero_markers, _winner_runs, _ensure_internal_vtk)

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pyvista as pv  # noqa: E402

from paperfold.aero.vlm import VLM, FlowCondition  # noqa: E402
from paperfold.geometry.designs import PARAM_SPACE, PRESETS, build, default_params  # noqa: E402
from paperfold.geometry.families import COMMON, SPECIFIC  # noqa: E402
from paperfold.model import PAPER_DEFAULTS, PaperPlane  # noqa: E402
from paperfold.surrogate import db  # noqa: E402
from paperfold.web import services as sv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 170, "savefig.bbox": "tight"})
FAM_COL = {"classic": "#1f77b4", "lock": "#d62728", "wide": "#2ca02c"}
FAM_NAME = fv.FAM_NAME
pv.OFF_SCREEN = True
LOG = []


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.append(msg)


def guarded(fn):
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # a failed figure must not stop the report
            import traceback
            log(f"figure {fn.__name__} failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            return None
    return w


def save_png(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path


def autocrop(img, margin=24, tol=12):
    """Trim the uniform background border of a render (top-left pixel colour)."""
    a = np.asarray(img)[..., :3].astype(int)
    bg = a[2, 2]
    mask = (np.abs(a - bg).sum(2) > tol)
    ys, xs = np.where(mask)
    if not len(xs):
        return np.asarray(img)[..., :3]
    y0, y1 = max(0, ys.min() - margin), min(a.shape[0], ys.max() + margin)
    x0, x1 = max(0, xs.min() - margin), min(a.shape[1], xs.max() + margin)
    return np.asarray(img)[y0:y1, x0:x1, :3]


def save_jpg(img, path, q=90, crop=True):
    from PIL import Image
    Image.fromarray(autocrop(img) if crop else np.asarray(img)[..., :3]).save(path, quality=q)
    return path


def fit_view(pl, direction, up=(0, 0, 1), zoom=1.0):
    """Look along -direction at everything in the scene, fitted to the window."""
    pl.camera_position = [tuple(np.asarray(direction, float)), (0, 0, 0), up]
    pl.reset_camera()
    pl.camera.zoom(zoom)


def shot(pl):
    pl.render()
    return pl.screenshot(return_img=True)


# =============================================================================================== figures
@guarded
def fig_pipeline(out):
    boxes = [(0.02, 0.55, 0.15, 0.2, "design\nparameters", "#9467bd"),
             (0.21, 0.55, 0.15, 0.2, "fold engine\n(rigid origami)", "#1f77b4"),
             (0.40, 0.55, 0.15, 0.2, "sheet mesh,\nmass, layers", "#1f77b4"),
             (0.59, 0.55, 0.17, 0.2, "shell FEM modes\n+ vortex lattice", "#2ca02c"),
             (0.80, 0.55, 0.18, 0.2, "elastic aero\ntables", "#2ca02c"),
             (0.80, 0.12, 0.18, 0.2, "6-DOF flights\ncalm + gusts", "#ff7f0e"),
             (0.59, 0.12, 0.17, 0.2, "rules, stability,\nscore", "#ff7f0e"),
             (0.30, 0.12, 0.2, 0.2, "LHS + evolution\nstrategy", "#9467bd"),
             (0.59, 0.86, 0.17, 0.12, "OpenFOAM RANS", "#d62728"),
             (0.80, 0.86, 0.18, 0.12, "RANS calibration\n(quality gate)", "#d62728")]
    arrows = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0), (3, 8), (8, 9), (9, 4)]
    fig = plt.figure(figsize=(10, 4.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x, y, w, h, lab, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=matplotlib.colors.to_rgba(c, 0.12), edgecolor=c, lw=2))
        ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=10)

    def edge(p, w_, h_, d_):
        s = min((w_ / 2) / (abs(d_[0]) + 1e-9), (h_ / 2) / (abs(d_[1]) + 1e-9))
        return p + d_ * s
    for a, b in arrows:
        xa, ya, wa, ha = boxes[a][:4]; xb, yb, wb, hb = boxes[b][:4]
        pa = np.array([xa + wa / 2, ya + ha / 2]); pb = np.array([xb + wb / 2, yb + hb / 2]); d = pb - pa
        ax.annotate("", xy=edge(pb, wb, hb, -d), xytext=edge(pa, wa, ha, d),
                    arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.5, mutation_scale=14))
    return save_png(fig, out / "pipeline.png")


@guarded
def fig_fold_sequence(params, out):
    from paperfold.viz.foldrender import fold_frames
    nf = fv.fold_count(params)
    frames = list(fold_frames(params, fps=2, sec_per_fold=1.0, turntable_sec=0.5, window=(1200, 800)))
    step_end = [(img, t) for k, (img, t) in enumerate(frames[:2 * (nf + 1)]) if k % 2 == 1]
    pick = np.linspace(0, len(step_end) - 1, 8).round().astype(int)
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.4))
    for ax, i in zip(axs.ravel(), pick):
        img, t = step_end[i]
        ax.imshow(autocrop(img, tol=60)); ax.axis("off")
        ax.set_title(re.sub(r"\s+", " ", t)[:52], fontsize=8)
    fig.tight_layout()
    return save_png(fig, out / "fold_sequence.png")


@guarded
def fig_template(params, out):
    d = sv.design_payload(params)
    sw, sh = d["sheet"]["w"] * 1e3, d["sheet"]["h"] * 1e3
    fig = plt.figure(figsize=(7, 7 * sh / sw if sw > sh else 7.5))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.add_patch(plt.Rectangle((0, 0), sw, sh, facecolor="white", edgecolor="#999", lw=1))
    for c in d["creases"]:
        if c["mv"] == "flat":
            continue
        col, ls = ("#1f77d0", (0, (6, 4))) if c["mv"] == "valley" else ("#d0342c", (0, (8, 3, 2, 3)))
        ax.plot([c["a"][0] * 1e3, c["b"][0] * 1e3], [c["a"][1] * 1e3, c["b"][1] * 1e3], color=col, ls=ls, lw=1.2)
    for c in d["cuts"]:
        ax.plot([c["a"][0] * 1e3, c["b"][0] * 1e3], [c["a"][1] * 1e3, c["b"][1] * 1e3], color="k", lw=2.2)
    ax.set_xlim(-3, sw + 3); ax.set_ylim(-3, sh + 3); ax.set_aspect("equal"); ax.axis("off")
    return save_png(fig, out / "template.png"), d


@guarded
def fig_mesh(params, out):
    plane = PaperPlane(build(sv.full_params(params)))
    mesh = plane.mesh
    eng = plane.engine
    fig = plt.figure(figsize=(12, 5.2))
    a1 = fig.add_axes([0.02, 0.05, 0.44, 0.9])
    cmap = plt.get_cmap("tab20")
    a1.tripcolor(mesh.V2[:, 0] * 1e3, mesh.V2[:, 1] * 1e3, mesh.F, facecolors=mesh.tri_facet % 20, cmap=cmap,
                 edgecolors="#333", linewidth=0.15, alpha=0.85)
    a1.set_aspect("equal"); a1.set_title(f"sheet mesh: {len(mesh.F):,} triangles, {len(mesh.V2):,} nodes, "
                                         f"{len(eng.facets)} facets (colours)", fontsize=10)
    a1.set_xlabel("x on the sheet [mm]"); a1.set_ylabel("y [mm]")
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    pl.set_background("white")
    m = pv.PolyData(mesh.V3, np.c_[np.full(len(mesh.F), 3), mesh.F].ravel())
    m.cell_data["facet"] = mesh.tri_facet % 20
    pl.add_mesh(m, scalars="facet", cmap="tab20", show_edges=True, edge_color="#333333", line_width=0.4,
                show_scalar_bar=False)
    pl.add_mesh(pv.Sphere(radius=0.004, center=plane.cg), color="red")
    fit_view(pl, (-0.22, -0.26, 0.16), zoom=1.15)
    img = autocrop(shot(pl)); pl.close()
    a2 = fig.add_axes([0.5, 0.02, 0.49, 0.96]); a2.imshow(img); a2.axis("off")
    a2.set_title("folded 3D mesh (same triangles), red: centre of gravity", fontsize=10)
    ext = plane.extents()
    info = {"triangles": len(mesh.F), "nodes": len(mesh.V2), "facets": len(eng.facets), "mass": plane.mass,
            "span": ext["span"], "length": ext["length"], "cg": plane.cg, "inertia": getattr(plane, "inertia", None)}
    return save_png(fig, out / "mesh.png"), info


@guarded
def fig_modes(params, out):
    plane = sv.get_plane(params)
    am, modal = sv.get_aero(params)
    V0, F = plane.mesh.V3, plane.mesh.F
    imgs = []
    c = V0.mean(0)
    for j in range(4):
        u = modal.Phi[:, j].reshape(-1, 3)
        u = u / (np.abs(u).max() + 1e-12) * 0.015
        pl = pv.Plotter(off_screen=True, window_size=(1000, 720))
        pl.set_background("white")
        m = pv.PolyData(V0 + u, np.c_[np.full(len(F), 3), F].ravel())
        m["|u|"] = np.linalg.norm(u, axis=1)
        pl.add_mesh(pv.PolyData(V0, np.c_[np.full(len(F), 3), F].ravel()), color="#cccccc", opacity=0.35)
        pl.add_mesh(m, scalars="|u|", cmap="viridis", show_scalar_bar=False, show_edges=True, edge_color="#555555",
                    line_width=0.2)
        fit_view(pl, (-0.2, -0.24, 0.13), zoom=1.2)
        imgs.append(autocrop(shot(pl))); pl.close()
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    for j, ax in enumerate(axs.ravel()):
        ax.imshow(imgs[j]); ax.axis("off")
        ax.set_title(f"mode {j + 1}: {modal.freq_hz[j]:.1f} Hz", fontsize=11)
    fig.tight_layout()
    return save_png(fig, out / "modes.png"), list(map(float, modal.freq_hz[:8]))


@guarded
def fig_deflection(params, S, out):
    am, modal = sv.get_aero(params)
    Vs = np.linspace(2, 15, 27)
    defl = [modal.solve(FlowCondition(V=float(v), alpha=8.0)).max_deflection * 1e3 for v in Vs]
    dv = np.array([e["divergence_speed"] if e.get("divergence_speed") is not None else 99.0
                   for e in S.evals if "divergence_speed" in e])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(Vs, defl, "o-", color="#ff7f0e"); a1.axvspan(5, 8, color="#1f77b4", alpha=0.12)
    a1.set_xlabel("airspeed [m/s]"); a1.set_ylabel("max. deflection at α = 8° [mm]"); a1.set_title("champion")
    a2.hist(np.clip(dv, 0, 41), bins=np.arange(0, 43, 1.5), color="#2ca02c", log=True)
    a2.axvline(12, color="#d62728", lw=2); a2.set_xlabel("static divergence speed [m/s] (≥ 40: none)")
    a2.set_ylabel("designs (log)"); a2.set_title("all evaluated designs")
    fig.tight_layout()
    vdiv = modal.divergence_speed()
    return save_png(fig, out / "deflection.png"), (float(vdiv) if np.isfinite(vdiv) else None)


@guarded
def fig_vlm(params, out):
    am, modal = sv.get_aero(params)
    plane = sv.get_plane(params)
    cond = FlowCondition(V=5, alpha=8)
    mr = modal.solve(cond)
    lat = am.displaced_lattice(mr.U)
    vl = VLM(lat, ref_point=plane.cg, **am.ref)
    res = vl.solve(cond)
    P_ = lat.P
    quads = pv.PolyData(P_.reshape(-1, 3), np.c_[np.full(len(P_), 4), np.arange(4 * len(P_)).reshape(-1, 4)].ravel())
    quads.cell_data["ΔCp"] = res.dCp
    b = vl.b
    seeds = np.array([[-0.06, y, plane.cg[2] + dz] for y in np.linspace(-0.55 * b, 0.55 * b, 11) for dz in (-0.01, 0.02)])
    lines = vl.streamlines(cond, res.gamma, seeds, length=0.5, ds=0.006)
    sl = pv.MultiBlock([pv.lines_from_points(l) for l in lines]).combine()
    pl = pv.Plotter(off_screen=True, window_size=(1600, 950))
    pl.set_background("white")
    pl.add_mesh(quads, scalars="ΔCp", cmap="coolwarm", clim=(-1, 1), show_edges=True, edge_color="#333333",
                line_width=0.3, scalar_bar_args={"title": "ΔCp", "color": "black", "vertical": True,
                                                 "position_x": 0.88, "position_y": 0.25, "height": 0.5})
    pl.add_mesh(sl, color="#2a9d8f", line_width=1.4)
    c = plane.mesh.V3.mean(0)
    pl.camera_position = [(c[0] - 0.3, c[1] - 0.34, c[2] + 0.2), tuple(c), (0, 0, 1)]
    img = shot(pl); pl.close()
    info = {"panels": int(len(P_)), "surfaces": len(am.surfaces), "CL": res.CL, "CD": res.CD, "Cm": res.Cm,
            "LD": res.LD, "CDi": res.CDi, "S": am.ref["S_ref"], "b": am.ref["b_ref"], "c": am.ref["c_ref"]}
    return save_jpg(img, out / "vlm.jpg"), info


@guarded
def fig_polars(params, out):
    sw = sv.aero_sweep(params, V=5.0, use_surrogate=False)
    a = np.array(sw["alpha"])
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for key, lab, col, ls in (("rigid", "rigid VLM", "#888", "--"), ("elastic", "elastic VLM", "#1f77b4", "-")):
        if key in sw:
            axs[0].plot(a, [x["CL"] for x in sw[key]], ls, color=col, label=lab)
            axs[1].plot(a, [x["CL"] / max(x["CD"], 1e-4) for x in sw[key]], ls, color=col, label=lab)
            axs[2].plot(a, [x["Cm"] for x in sw[key]], ls, color=col, label=lab)
    for p in sw.get("cfd", []):
        if abs(p.get("V", 5.0) - 5.0) < 0.5:
            axs[0].plot(p["alpha"], p["CL"], "o", color="#d62728")
            axs[1].plot(p["alpha"], p["CL"] / max(p["CD"], 1e-4), "o", color="#d62728")
            axs[2].plot(p["alpha"], p["Cm"], "o", color="#d62728")
    axs[0].plot([], [], "o", color="#d62728", label="RANS")
    axs[0].legend(fontsize=9)
    for ax, yl in zip(axs, ("CL", "L/D", "Cm about CG")):
        ax.set_xlabel("α [°]"); ax.set_ylabel(yl); ax.set_xlim(-3, 24)
    axs[1].set_ylim(0, 9)
    fig.tight_layout()
    return save_png(fig, out / "polars.png")


def _cfd_pick(win):
    runs = fv._winner_runs(win)
    pick = [r for r in runs if abs(r["V"] - 5) < 0.5 and abs(r["alpha"] - 12) < 0.6] or \
        sorted(runs, key=lambda r: abs(r["alpha"] - 12))[:1]
    return (pick[0] if pick else None), runs


@guarded
def fig_cfd(win, out):
    r, runs = _cfd_pick(win)
    if r is None:
        log("no CFD run of the champion")
        return None
    case = Path(r["case_dir"])
    vtk = fv._ensure_internal_vtk(case)
    meta = json.loads((case / "case.json").read_text())
    Vinf = meta["case"]["V"]
    paper = pv.read(str(sorted(case.glob("VTK/paper/*.vtk"))[-1])).cell_data_to_point_data()
    paper["Cp"] = paper["p"] / (0.5 * Vinf ** 2)
    m = pv.read(str(vtk)).clip_box([-0.15, 0.8, -0.25, 0.25, -0.15, 0.22], invert=False)
    mp = m.cell_data_to_point_data()
    ref = meta["case"]["ref"]
    span, L = ref["b"], ref.get("length", 0.2)
    sbar = {"title": "Cp", "color": "black", "vertical": True, "position_x": 0.88, "position_y": 0.22, "height": 0.5}
    files = {}
    # mesh slice
    pl = pv.Plotter(off_screen=True, window_size=(1600, 900)); pl.set_background("white")
    sl_mesh = m.slice(normal="y", origin=(0.1, 0.0, 0.0)).clip_box([-0.08, 0.45, -1, 1, -0.12, 0.16], invert=False)
    pl.add_mesh(sl_mesh, color="#e8eef4", show_edges=True, edge_color="#333344", line_width=0.5)
    pl.add_mesh(paper, scalars="Cp", cmap="coolwarm", clim=(-1.2, 0.6), scalar_bar_args=sbar)
    c = np.array([L * 0.55, 0.0, 0.01])
    pl.camera_position = [(c[0] + 0.33 * np.cos(-1.4), c[1] + 0.33 * np.sin(-1.4), c[2] + 0.06), tuple(c), (0, 0, 1)]
    files["mesh"] = save_jpg(shot(pl), out / "cfd_mesh.jpg"); pl.close()
    # streamlines
    pl = pv.Plotter(off_screen=True, window_size=(1600, 900)); pl.set_background("white")
    seeds = pv.Line((-0.05, -0.55 * span, -0.012), (-0.05, 0.55 * span, -0.012), resolution=44)
    tip = np.array([[L * 0.86 + 0.01 * np.cos(t), s * 0.5 * span + 0.012 * np.cos(t), 0.03 + 0.012 * np.sin(t)]
                    for s in (-1, 1) for t in np.linspace(0, 2 * np.pi, 16)])
    st1 = mp.streamlines_from_source(seeds, vectors="U", max_length=1.0, max_steps=5000)
    st2 = mp.streamlines_from_source(pv.PolyData(tip), vectors="U", max_length=0.7, max_steps=5000)
    pl.add_mesh(paper, scalars="Cp", cmap="coolwarm", clim=(-1.2, 0.6), scalar_bar_args=sbar)
    for s_, cm in ((st1, "viridis"), (st2, "plasma")):
        s_["|U|/V"] = np.linalg.norm(s_["U"], axis=1) / Vinf
        pl.add_mesh(s_.tube(radius=0.0007), scalars="|U|/V", cmap=cm, clim=(0.7, 1.3), show_scalar_bar=False)
    a = -2.0
    pl.camera_position = [(c[0] + 0.4 * np.cos(a), c[1] + 0.4 * np.sin(a), c[2] + 0.2), tuple(c + [0.06, 0, 0]), (0, 0, 1)]
    files["flow"] = save_jpg(shot(pl), out / "cfd_flow.jpg"); pl.close()
    # vorticity planes
    pl = pv.Plotter(off_screen=True, window_size=(1600, 900)); pl.set_background("white")
    mv_ = mp.compute_derivative(scalars="U", vorticity=True, gradient=False)
    pl.add_mesh(paper, color="#d9d4c7")
    for x in (L * 0.9, L * 1.6, L * 2.4):
        sl = mv_.slice(normal="x", origin=(x, 0, 0)).clip_box([-1, 1, -0.7 * span, 0.7 * span, -0.08, 0.14], invert=False)
        if sl.n_points:
            sl["ωx·L/V"] = sl["vorticity"][:, 0] * L / Vinf
            pl.add_mesh(sl, scalars="ωx·L/V", cmap="RdBu_r", clim=(-6, 6), opacity=0.85,
                        scalar_bar_args=dict(sbar, title="ωx·L/V"))
    pl.camera_position = [(-0.32, -0.36, 0.24), (0.3, 0.0, 0.02), (0, 0, 1)]
    files["vort"] = save_jpg(shot(pl), out / "cfd_vort.jpg"); pl.close()
    # convergence
    from paperfold.cfd.openfoam import read_forces
    res_f = sorted(case.glob("postProcessing/residuals*/*/residuals.dat"))
    fr = read_forces(case)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    if res_f:
        A = []
        for line in res_f[-1].read_text().splitlines():
            if line.startswith("#") or "N/A" in line or not line.strip():
                continue
            A.append([float(x) for x in line.split()])
        A = np.array(A)
        for k, lab in enumerate(["p", "Ux", "Uy", "Uz"]):
            a1.semilogy(A[:, 0], A[:, k + 1], label=lab)
        a1.legend(fontsize=9); a1.set_xlabel("iteration"); a1.set_ylabel("initial residual")
    if fr is not None:
        al = np.radians(r["alpha"])
        qS = 0.5 * 1.204 * Vinf ** 2 * ref["S"]
        CL = fr["F"] @ np.array([-np.sin(al), 0.0, np.cos(al)]) / qS
        CD = fr["F"] @ np.array([np.cos(al), 0.0, np.sin(al)]) / qS
        a2.plot(fr["it"], CL, label="CL"); a2.plot(fr["it"], CD * 5, label="CD × 5")
        a2.set_ylim(min(0, CL[50:].min() * 1.2), CL[50:].max() * 1.4); a2.legend(fontsize=9)
        a2.set_xlabel("iteration"); a2.set_ylabel("coefficient")
    fig.tight_layout()
    files["conv"] = save_png(fig, out / "cfd_conv.png")
    cells = r.get("cells")
    if not cells:
        mt = re.search(r"cells:\s+(\d+)", (case / "log.checkMesh").read_text(errors="ignore"))
        cells = int(mt.group(1)) if mt else None
    sk = re.search(r"Max skewness = ([\d.]+)", (case / "log.checkMesh").read_text(errors="ignore"))
    return files, {"run": r, "cells": cells, "settings": meta["case"]["settings"], "V": Vinf,
                   "skew": float(sk.group(1)) if sk else None, "runs": runs}


@guarded
def fig_parity(out):
    allr = [r for r in db.runs("done") if r["cfd"] and r["lofi"] and r["lofi"].get("max_deflection", 0) < 0.0199]
    keys = [("CL", "CL"), ("CD", "CD"), ("Cm", "Cm")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
    rms = {}
    for ax, (k, lab) in zip(axs, keys):
        xs = np.array([r["lofi"][k] for r in allr]); ys = np.array([r["cfd"][k] for r in allr])
        lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#888"); ax.scatter(xs, ys, s=10, color="#ff7f0e", alpha=0.7)
        rms[k] = float(np.sqrt(np.mean((xs - ys) ** 2)))
        ax.set_xlabel(f"VLM {lab}"); ax.set_ylabel(f"RANS {lab}"); ax.set_title(f"RMS difference {rms[k]:.3f}", fontsize=10)
    fig.tight_layout()
    # glide regime subset
    sub = [r for r in allr if 0 <= r["alpha"] <= 14 and abs(r["beta"]) < 1 and 3 <= r["V"] <= 9]
    rms_g = {k: float(np.sqrt(np.mean([(r["lofi"][k] - r["cfd"][k]) ** 2 for r in sub]))) for k, _ in keys} if sub else {}
    return save_png(fig, out / "parity.png"), {"n": len(allr), "rms": rms, "n_glide": len(sub), "rms_glide": rms_g}


def cm_story(acc):
    """Per family: how the RANS Cm about the CG (5 m/s, 0-16 deg) of the screened designs behaves."""
    out = {}
    for r in acc.get("screen", []):
        pts = {round(x[0]): x[3] for x in r.get("rans") or []}
        if not all(a in pts for a in (0, 4, 8, 16)):
            continue
        q = out.setdefault(r["family"], {"n": 0, "falls": 0, "pitchup": 0, "rising": 0, "best_d": 0.0,
                                         "sm_lo": 1.0, "sm_hi": -1.0})
        q["n"] += 1
        q["falls"] += pts[8] < pts[0]
        q["pitchup"] += pts[8] < pts[0] and pts[16] > pts[8] + 0.002
        q["rising"] += pts[4] > pts[0] and pts[8] > pts[4]
        q["best_d"] = max(q["best_d"], r.get("distance", 0))
        sm = (r.get("lofi") or {}).get("static_margin")
        if sm is not None:
            q["sm_lo"], q["sm_hi"] = min(q["sm_lo"], sm), max(q["sm_hi"], sm)
    return out


@guarded
def fig_calib(out):
    """RANS calibration: Cm error vs VLM lift by aspect ratio with the fitted lines, and its LOO-design CV."""
    from paperfold.surrogate import calib
    raw = json.loads(calib._path().read_text())
    rec = dict(raw["coef"])
    smp = calib.samples()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
    AR = np.array([x["AR"] for x in smp]); CL = np.array([x["CL_v"] for x in smp])
    dcm = np.array([x["Cm_r"] - x["Cm_v"] for x in smp])
    sc = a1.scatter(CL, dcm, c=AR, cmap="viridis", s=14, vmin=1.0, vmax=3.5)
    fig.colorbar(sc, ax=a1, label="aspect ratio")
    cl = np.linspace(min(0.0, CL.min()), CL.max(), 20)
    for a in (1.3, 2.0, 3.0):
        a1.plot(cl, calib.predict(rec, a, cl)[0], lw=2, color=plt.get_cmap("viridis")((a - 1.0) / 2.5), label=f"fit, AR {a:g}")
    a1.axhline(0, color="#888", lw=0.8)
    a1.set_xlabel("CL (elastic VLM)"); a1.set_ylabel("Cm RANS − Cm VLM"); a1.legend(fontsize=8)
    a1.set_title(f"{raw['n']} RANS points, {raw['designs']} designs (5 m/s, β = 0, α ≤ 16°)", fontsize=10)
    cv = raw["cv"]
    x = np.arange(2)
    a2.bar(x - 0.2, [cv["Cm_none"], cv["CL_none"]], 0.38, color="#999", label="no correction")
    a2.bar(x + 0.2, [cv["Cm_corr"], cv["CL_corr"]], 0.38, color="#17becf", label="calibrated")
    for i, g in enumerate((cv["gate_Cm"], cv["gate_CL"])):
        a2.text(i, max(cv["Cm_none"], cv["CL_none"]) * 1.05 if i else cv["Cm_none"] * 1.15, "used" if g else "not used",
                ha="center", color="#2ca02c" if g else "#d62728")
    a2.set_xticks(x); a2.set_xticklabels(["Cm", "CL"]); a2.set_ylabel("leave-one-design-out RMS error")
    a2.set_ylim(0, max(cv["Cm_none"], cv["CL_none"]) * 1.25); a2.legend(fontsize=8)
    fig.tight_layout()
    return save_png(fig, out / "calib.png"), dict(raw, np_shift=calib.static_margin_shift(rec, 2.0))


@guarded
def fig_layers(params, out):
    """Layers of paper of the champion (top view) and the CoM with all layers vs a one-layer airplane."""
    from matplotlib.colors import BoundaryNorm
    from paperfold.viz.layers import layer_data
    plane = sv.get_plane(params)
    ld = layer_data(plane)
    n = ld["max_layers"]
    cmap = plt.get_cmap("YlOrBr", n)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    im = ax.imshow(np.where(ld["count"] > 0, ld["count"], np.nan), origin="lower", cmap=cmap,
                   norm=BoundaryNorm(np.arange(0.5, n + 1.5), cmap.N), interpolation="nearest",
                   extent=(ld["gx"][0] * 1e3, ld["gx"][-1] * 1e3, ld["gy"][0] * 1e3, ld["gy"][-1] * 1e3))
    fig.colorbar(im, ax=ax, ticks=range(1, n + 1), label="layers of paper")
    ax.plot(ld["x_single"] * 1e3, 0, "o", ms=13, mfc="none", mec="#555", mew=2, label="CoM if one layer thick")
    ax.plot(ld["cg"][0] * 1e3, 0, "o", ms=11, color="#d62728", mec="k", label="CoM with every layer")
    ax.set_aspect("equal"); ax.set_xlabel("distance from the nose [mm]"); ax.set_ylabel("span [mm]")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return save_png(fig, out / "layers.png"), {"max_layers": n, "shift": float(ld["x_single"] - ld["cg"][0]),
                                               "mass": float(plane.mass), "x_cg": float(ld["cg"][0])}


@guarded
def fig_surrogate(out):
    from paperfold.surrogate.models import TARGETS
    from paperfold.surrogate.pipeline import dataset, load_model
    X, Y, info = dataset()
    model, minfo = load_model("gp")
    allr = db.runs()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    groups = {}
    for r in allr:
        b = r.get("batch") or ""
        if r.get("status") not in ("done", "flatflap", "torn"):
            continue
        g = ("superseded: CFD without elevator deflection" if r.get("status") == "flatflap" else
             "superseded: torn 3D shape" if r.get("status") == "torn" else
             "study hall of fame" if b == "study_verify" else "RANS acceptance" if b.startswith("rans_acceptance") else
             "active learning" if b.startswith("al") else
             "presets" if b == "presets" else "Latin hypercube" if b.startswith("lhs") else None)
        if g:
            groups.setdefault(g, []).append(r)
    for g, rr in groups.items():
        a1.scatter([r["alpha"] for r in rr], [r["V"] for r in rr], s=18, alpha=0.75, label=f"{g} ({len(rr)})")
    a1.set_xlabel("α [°]"); a1.set_ylabel("V [m/s]"); a1.legend(fontsize=8); a1.set_title("RANS runs", fontsize=10)
    out_info = {"n": len(X), "groups": {g: len(v) for g, v in groups.items()}}
    if model is not None:
        cv = minfo["metrics"]["cv"]
        rms0 = np.sqrt((Y ** 2).mean(0))
        rmse = np.array([cv[t]["rmse"] for t in TARGETS])
        gate = np.array(getattr(model, "gate", np.zeros(len(TARGETS))))
        x = np.arange(len(TARGETS))
        a2.bar(x - 0.2, rms0, 0.38, color="#999", label="no correction (RMS of ΔC)")
        a2.bar(x + 0.2, rmse, 0.38, color="#ff7f0e", label="GP, k-fold CV")
        a2.scatter(x, rms0 * 0.85, marker="_", s=600, color="#d62728", lw=2, label="gate (15 % better)", zorder=5)
        a2.set_xticks(x); a2.set_xticklabels(["ΔCX", "ΔCY", "ΔCZ", "ΔCl", "ΔCm", "ΔCn"])
        a2.legend(fontsize=8); a2.set_ylabel("RMS error"); a2.set_title(f"quality gate (n = {minfo['metrics']['n']})", fontsize=10)
        out_info.update(rms0=rms0.tolist(), rmse=rmse.tolist(), gate=gate.tolist(), n_model=minfo["metrics"]["n"],
                        r2={t: cv[t].get("r2") for t in TARGETS})
    fig.tight_layout()
    return save_png(fig, out / "surrogate.png"), out_info


def reason(e):
    w = str(e.get("why", ""))
    if e.get("valid"):
        return "valid"
    for key, lab in (("rule", "fold rule broken"), ("fold failed", "fold failed"), ("aeroelastic divergence", "aeroelastic divergence"),
                     ("statically unstable", "no stable trim"), ("static margin", "static margin < 3 %"),
                     ("energy gain", "energy audit"), ("Error", "numerical failure"), ("Exception", "numerical failure")):
        if key in w:
            return lab
    return "tumbled / landed badly"


@guarded
def fig_reasons(S, out):
    cats = {}
    for e in S.evals:
        cats.setdefault(e.get("family", "classic"), {}).setdefault(reason(e), 0)
        cats[e.get("family", "classic")][reason(e)] += 1
    labels = sorted({k for v in cats.values() for k in v}, key=lambda k: -sum(v.get(k, 0) for v in cats.values()))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for fam in ("classic", "lock", "wide"):
        vals = np.array([cats.get(fam, {}).get(l, 0) for l in labels])
        ax.barh(y, vals, left=left, color=FAM_COL[fam], label=FAM_NAME[fam]); left += vals
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlabel("evaluations"); ax.legend()
    fig.tight_layout()
    return save_png(fig, out / "reasons.png"), cats


def design_set(S):
    """[(label, params, colour, anchor)]: with a RANS acceptance the arrow, the champion, the low-fidelity winner
    and the other accepted designs, flown / marked on their RANS-anchored tables; otherwise the hall of fame."""
    cols = ["#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
    if S.acc and S.winner.get("accepted"):
        lw = S.lofi_winner
        ap_, aa_ = S.arrow_ref()
        out = [("arrow (classic)", ap_, "#d62728", aa_),
               ("#1 champion", S.winner["params"], cols[0], S.anc(S.winner["design_id"])),
               ("low-fi winner", lw["params"], cols[2],
                S.lofi_anchor or S.anchor(lw["params"], lw.get("trim_alpha_5")))]
        out += [(f"accepted {FAM_NAME[r['family']]}", r["params"], cols[1 if k == 0 else 3], S.anc(r["id"]))
                for k, r in enumerate(S.accepted_others(2))]
        return out
    return [("arrow (classic)", fv.P("arrow"), "#d62728", None)] + \
        [(f"#{k + 1} {FAM_NAME[e['family']]}", e["params"], c, None) for k, (e, c) in enumerate(zip(S.hof[:4], cols))]


@guarded
def fig_accept(S, out):
    """RANS acceptance: Cm low fidelity vs RANS (left), low-fi score vs score on the RANS polar (right)."""
    if not S.acc or not S.acc.get("screen"):
        return None
    from paperfold.flight.anchor import anchor_points
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    lw = S.lofi_winner
    rows = [("low-fi winner (" + FAM_NAME[lw["family"]] + ")", lw["params"], S.lofi_anchor or S.anchor(lw["params"]),
             "#2ca02c"),
            ("champion (" + FAM_NAME[S.winner["family"]] + ")", S.winner["params"],
             S.anc(S.winner.get("design_id")), "#ff7f0e"),
            ("classic arrow", *S.arrow_ref(), "#d62728")]
    al = np.linspace(0, 16, 33)
    for name, prm, anc, col in rows:
        tab = sv.get_table(sv.full_params(prm), False)
        a1.plot(al, [tab.coeffs(x, 0.0, 5.0)[4] for x in al], "--", color=col, lw=1.6)
        if anc and anc.get("design_id"):
            pts = anchor_points(anc)
            xs = sorted(pts)
            a1.plot(xs, [pts[x]["Cm"] for x in xs], "o-", color=col, lw=2.2, ms=6, label=name)
    a1.axhline(0, color="#888", lw=0.8)
    a1.plot([], [], "--", color="#888", label="dashed: elastic VLM + stall blend")
    a1.set_xlabel("α [°]"); a1.set_ylabel("Cm about the CG (5 m/s)"); a1.legend(fontsize=8)
    fam_col = {"classic": "#1f77b4", "lock": "#d62728", "wide": "#2ca02c"}
    for r in S.acc["screen"]:
        if "score_v2" in r:
            a2.scatter(r["lofi_score"], fv.rscore(r), s=45, color=fam_col[r["family"]], alpha=0.85, edgecolor="k", lw=0.4)
    for r in S.acc.get("final", []):
        if "score_v2" in r:
            a2.scatter(r["lofi"].get("score") or 0, fv.rscore(r), s=110, marker="*", color=fam_col[r["family"]],
                       edgecolor="k", lw=0.6)
    lim = max(max(r["lofi_score"] for r in S.acc["screen"]), 1) * 1.08
    a2.plot([0, lim], [0, lim], ":", color="#888")
    a2.set_xlim(0, lim); a2.set_ylim(0, lim)
    for fam in ("classic", "lock", "wide"):
        a2.scatter([], [], s=40, color=fam_col[fam], label=FAM_NAME[fam])
    a2.scatter([], [], s=90, marker="*", color="#999", edgecolor="k", label="re-trimmed final design")
    a2.set_xlabel("low-fidelity score [m]"); a2.set_ylabel("score flown on the RANS polar [m]"); a2.legend(fontsize=8)
    fig.tight_layout()
    return save_png(fig, out / "acceptance.png")


@guarded
def fig_lineup(S, out):
    items = design_set(S)
    pl = pv.Plotter(off_screen=True, window_size=(1800, 1000)); pl.set_background("white")
    n = len(items)
    marks = []
    for k, (label, params, color, anc) in enumerate(items):
        p = PaperPlane(build(params))
        off = np.array([0, (k - (n - 1) / 2) * 0.24, 0]); c0 = p.mesh.V3.mean(0); sh = -c0 + off
        pl.add_mesh(pv.PolyData(p.mesh.V3 + sh, np.c_[np.full(len(p.mesh.F), 3), p.mesh.F].ravel()), color="#e9e4d6",
                    show_edges=True, edge_color="#b8b0a0", line_width=0.3)
        mk = fv.aero_markers(params, anchor=anc)
        marks.append((label, mk))
        if mk:
            ztop = float(p.mesh.V3[:, 2].max() - c0[2]) + 0.014
            for pt, col, r in ((mk["cg"], color, 0.0068), (mk["np"], "black", 0.005)):
                base = pt + sh; head = np.array([base[0], base[1], ztop])
                pl.add_mesh(pv.Line(base, head), color=col, line_width=3); pl.add_mesh(pv.Sphere(radius=r, center=head), color=col)
            cph = np.array([mk["cp"][0] + sh[0], mk["cp"][1] + sh[1], ztop])
            pl.add_mesh(pv.Arrow(start=cph, direction=mk["L_dir"], scale=0.075, tip_length=0.25, tip_radius=0.08,
                                 shaft_radius=0.025), color="#2ca02c")
            pl.add_mesh(pv.Arrow(start=cph, direction=mk["D_dir"], scale=max(0.075 / mk["LD"], 0.012), tip_length=0.35,
                                 tip_radius=0.12, shaft_radius=0.04), color="#d62728")
        pl.add_point_labels([[0.0, off[1], 0.125]], [label], font_size=20, text_color=color, shape=None,
                            show_points=False, always_visible=True)
    fit_view(pl, (-np.cos(1.1), -np.sin(1.1), 0.36), zoom=1.1)
    return save_jpg(shot(pl), out / "lineup.jpg"), marks


@guarded
def fig_flights(S, out):
    from paperfold.optimize import LAUNCH
    launch = dict(LAUNCH)
    designs = design_set(S)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    stats = {}
    for ax, wind, title in ((axs[0], {}, "calm air"), (axs[1], dict(gust_sigma=0.4, gust_length=3.0, seed=2), "gusts σ = 0.4 m/s")):
        for n, p, c, anc in designs:
            d = sv.run_flight(p, launch, wind, True, save=False, anchor=anc)
            T = d["traj"]
            ax.plot(T["x"], T["h"], color=c, label=n)
            stats.setdefault(n, {})[title] = d["stats"]
        ax.set_xlabel("distance [m]"); ax.set_title(title, fontsize=10)
    axs[0].set_ylabel("altitude [m]"); axs[0].legend(fontsize=8)
    fig.tight_layout()
    return save_png(fig, out / "flights.png"), stats


@guarded
def fig_gusts(S, out):
    top = S.hof[:10]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = np.arange(len(top))
    ax.bar(x - 0.2, [e["distance"] for e in top], 0.38, color="#1f77b4", label="calm: mean of 3 throws")
    ax.bar(x + 0.2, [e.get("gust_mean") or 0 for e in top], 0.38, color="#ff7f0e", label="gusts: mean of 3 seeds")
    ax.set_xticks(x); ax.set_xticklabels([f"#{k + 1}\n{FAM_NAME[e['family']]}" for k, e in enumerate(top)], fontsize=8)
    ax.set_ylabel("distance [m]"); ax.legend(fontsize=9)
    fig.tight_layout()
    return save_png(fig, out / "gusts.png")


# =============================================================================================== document
def run8_extras(S):
    """Lateral acceptance, coupled URANS flights and stage G (CFD-consistent elastic shapes), when present.
    ``cid0`` = champion of the study-RANS acceptance (flown on the standard throw with URANS), ``cid`` = the report's
    champion (stage G winner when stage G ran, flown from the 10 m tower with URANS)."""
    acc = S.acc or {}
    x = {"lateral": S.lateral, "fsi": acc.get("final_fsi") or [], "champ_fsi": acc.get("champion_fsi"),
         "arrow_fsi": acc.get("arrow_fsi"), "study_champ": acc.get("champion")}
    uf = ROOT / "data" / "urans_flight"
    cid = S.winner.get("design_id")
    cid0 = (acc.get("champion") or {}).get("id", cid)
    x["cid"], x["cid0"] = cid, cid0

    def flight(d):
        f = uf / d / "flight.json"
        if not f.exists():
            return None
        R = json.loads(f.read_text())["records"]
        e = R[-1]
        out = {"distance": float(np.hypot(e["x"], e["y"])), "t": e["t"], "y": e["y"], "yaw": e["yaw"],
               "max_bank": max(abs(r["roll"]) for r in R), "max_yaw": max(abs(r["yaw"]) for r in R),
               "beta": float(np.mean([r["beta"] for r in R[len(R) // 2:]])), "landed": e["h"] <= 0}
        out["straight"] = abs(e["y"]) < 0.05 * out["distance"]
        # rolling-moment imbalance of the launch RANS (mesh not exactly mirror symmetric): what a steady turn needs
        st = uf / d / "steady"
        try:
            ff = st / "postProcessing" / "forces" / "0" / "forces.dat"
            last = [ln for ln in ff.read_text().splitlines() if ln.strip() and not ln.startswith("#")][-1]
            v = [float(t) for t in last.replace("(", " ").replace(")", " ").split()[1:]]
            meta = json.loads((st / "case.json").read_text())
            ref, U = meta["case"]["ref"], np.linalg.norm(meta["U"])
            out["Cl0"] = abs(v[6] + v[9]) / (0.6 * U ** 2 * ref["S"] * ref["b"])
        except (OSError, ValueError, KeyError, IndexError):
            out["Cl0"] = None
        return out
    x["urans_champ"] = flight(f"{cid0}_v1_throw0") if cid0 is not None else None
    x["urans_tower"] = flight(f"{cid}_v1_throw0_h10") if cid is not None else None
    x["urans_591"] = flight("591_v1_throw0")
    rf = uf / "591_v1_throw0" / "reference.json"
    x["ref_591"] = json.loads(rf.read_text())["anchored"]["distance"] if rf.exists() else None
    for k, d in (("tower_champ", f"{cid0}_h1.8"), ("tower_arrow", "463_h1.8"), ("tower10", f"{cid}_h10")):
        f = ROOT / "data" / "tower" / d / "tower.json"
        x[k] = {a: v["stats"]["distance"] for a, v in json.loads(f.read_text()).items()} if f.exists() else {}
    x["tower_png"] = ROOT / "data" / "tower" / f"{cid0}_h1.8" / f"tower_{cid0}_h1.8.png"
    x["tower10_png"] = ROOT / "data" / "tower" / f"{cid}_h10" / f"tower_{cid}_h10.png"
    return x


def build_pdf(S, figs, data, out_pdf):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)
    from reportlab.platypus.tableofcontents import TableOfContents
    from reportlab.lib.fonts import addMapping

    fdir = Path("C:/Windows/Fonts")
    fonts = {"Body": "segoeui.ttf", "Body-Bold": "segoeuib.ttf", "Body-Italic": "segoeuii.ttf",
             "Body-BoldItalic": "segoeuiz.ttf", "Mono": "consola.ttf"}
    base = "Helvetica"
    if all((fdir / f).exists() for f in fonts.values()):
        for n, f in fonts.items():
            pdfmetrics.registerFont(TTFont(n, str(fdir / f)))
        addMapping("Body", 0, 0, "Body"); addMapping("Body", 1, 0, "Body-Bold")
        addMapping("Body", 0, 1, "Body-Italic"); addMapping("Body", 1, 1, "Body-BoldItalic")
        base = "Body"
    ss = getSampleStyleSheet()
    P_ = ParagraphStyle("P", parent=ss["BodyText"], fontName=base, fontSize=9.6, leading=13.2, spaceAfter=5)
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName=base, fontSize=16, leading=20, spaceBefore=10,
                        spaceAfter=8, textColor=colors.HexColor("#1b3a5c"), keepWithNext=1)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName=base, fontSize=12, leading=15, spaceBefore=8,
                        spaceAfter=4, textColor=colors.HexColor("#1b3a5c"), keepWithNext=1)
    CAP = ParagraphStyle("CAP", parent=P_, fontSize=8.4, leading=11, textColor=colors.HexColor("#444"), spaceAfter=9)
    TB = ParagraphStyle("TB", parent=P_, fontSize=8.2, leading=10.2, spaceAfter=0)
    TITLE = ParagraphStyle("T", parent=P_, fontSize=26, leading=31, alignment=TA_CENTER, textColor=colors.HexColor("#1b3a5c"))
    SUB = ParagraphStyle("S", parent=P_, fontSize=12.5, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#555"))
    BUL = ParagraphStyle("B", parent=P_, leftIndent=12, bulletIndent=2)

    W = A4[0] - 4 * cm
    story = []
    fig_n = [0]
    tab_n = [0]

    class Doc(SimpleDocTemplate):
        def afterFlowable(self, fl):
            if isinstance(fl, Paragraph) and fl.style.name in ("H1", "H2"):
                lvl = 0 if fl.style.name == "H1" else 1
                key = f"h{id(fl)}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(re.sub("<[^>]+>", "", fl.getPlainText()), key, level=lvl)
                self.notify("TOCEntry", (lvl, fl.getPlainText(), self.page, key))

    def para(t, st=P_):
        story.append(Paragraph(t, st))

    def bullets(items):
        for t in items:
            story.append(Paragraph(t, BUL, bulletText="•"))

    def figure(path, caption, width=W, maxh=None):
        if not path or not Path(path).exists():
            return
        from PIL import Image as PImage
        w0, h0 = PImage.open(path).size
        h = width * h0 / w0
        if maxh and h > maxh:
            width, h = width * maxh / h, maxh
        fig_n[0] += 1
        story.append(KeepTogether([Image(str(path), width=width, height=h),
                                   Paragraph(f"<b>Figure {fig_n[0]}.</b> {caption}", CAP)]))

    def table(rows, widths=None, caption=None, header=True, size=None):
        tab_n[0] += 1
        st = TB if size is None else ParagraphStyle("TBs", parent=TB, fontSize=size, leading=size * 1.25)
        cells = [[Paragraph(str(c), st) for c in r] for r in rows]
        t = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
        sty = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b9c2cc")),
               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
               ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
        if header:
            sty += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3"))]
        t.setStyle(TableStyle(sty))
        items = [t]
        if caption:
            items.append(Paragraph(f"<b>Table {tab_n[0]}.</b> {caption}", CAP))
        else:
            items.append(Spacer(1, 6))
        story.append(KeepTogether(items))

    D = data
    w = S.winner
    wp = w["params"]
    ev = S.evals
    n_valid = sum(1 for e in ev if e.get("valid"))
    champs = S.champions()
    fam_n = {f: sum(1 for e in ev if e.get("family") == f) for f in ("classic", "lock", "wide")}
    fam_v = {f: sum(1 for e in ev if e.get("family") == f and e.get("valid")) for f in ("classic", "lock", "wide")}
    flights = D.get("flights") or {}
    arrow_d = (flights.get("arrow (classic)") or {}).get("calm air", {}).get("distance")
    champ_key = next((k for k in flights if k.startswith("#1")), None)
    acc = S.acc or {}
    accepted = bool(w.get("accepted"))
    lw = S.lofi_winner
    lw_scr = lw.get("screen") or next((r for r in acc.get("screen", []) if r["family"] == lw["family"] and "score_v2" in r),
                                       None)
    n_acc_runs = sum(1 for r in acc.get("candidates", []) if r.get("new_sweep")) * 5 + len(acc.get("final_designs", [])) * 5
    champ_d = (flights.get(champ_key) or {}).get("calm air", {}).get("distance") if champ_key else None
    champ_g = (flights.get(champ_key) or {}).get("gusts σ = 0.4 m/s", {}).get("distance") if champ_key else None
    mk = next((m for lab, m in (D.get("marks") or []) if lab.startswith("#1")), None) or fv.aero_markers(wp)
    if accepted:       # the champion's stability comes from its own RANS sweep
        rt = w["rans_trim"]
        mk = dict(mk or {}, sm=rt["sm"], alpha=rt["alpha"], trimmed=True)
    sheet = "landscape" if wp.get("landscape", 0) >= 0.5 else "portrait"
    pv_ = D.get("parity") or {}
    cfd = D.get("cfd") or {}
    sur = D.get("surrogate") or {}
    stage_h = {}
    for m in re.finditer(r"stage (\w+) finished in ([\d.]+) h", (S.folder / "study.log").read_text(encoding="utf-8")):
        stage_h[m.group(1)] = stage_h.get(m.group(1), 0.0) + float(m.group(2))
    total_h = (S.state.get("finished", time.time()) - S.state.get("started", time.time())) / 3600
    ffp = S.folder / "report" / "flap_fix.json"
    ff = json.loads(ffp.read_text()) if ffp.exists() else None
    n_done, n_ff, n_torn = len(db.runs("done")), len(db.runs("flatflap")), len(db.runs("torn"))
    n_slot = len(db.runs("slot"))
    n_sup = n_ff + n_torn + n_slot
    rfp = ROOT / "data" / "rootfix_check.json"
    rfc = json.loads(rfp.read_text()) if rfp.exists() else {}
    rip = ROOT / "data" / "rootfix_ids.json"
    rfi = json.loads(rip.read_text()) if rip.exists() else {}
    cal_g = bool(((D.get("calib") or {}).get("cv") or {}).get("gate_Cm", True))
    X = run8_extras(S)
    lat = X["lateral"]
    cz8, az8 = X["champ_fsi"], X["arrow_fsi"]
    uc, u591 = X["urans_champ"], X["urans_591"]

    # ---------------------------------------------------------------- title page
    story += [Spacer(1, 2.2 * cm), Paragraph("The search for the ultimate paper airplane", TITLE), Spacer(1, 0.4 * cm),
              Paragraph("paperFold study report: methods, meshes, CFD, results and conclusions", SUB), Spacer(1, 0.3 * cm),
              Paragraph(time.strftime("%d %B %Y"), SUB), Spacer(1, 1.2 * cm)]
    key = [["one A4 sheet · no glue · at most three cuts", ""],
           ["designs evaluated", f"{len(ev):,} ({n_valid:,} valid)"],
           ["RANS CFD runs (OpenFOAM)", f"{n_done}" + (f" (+{n_sup} superseded, Sections 4.1, 4.2, 7.1)"
                                                     if n_sup else "")],
           ["champion", f"{FAM_NAME[w['family']]} family, {sheet} sheet" + (", RANS-accepted" if accepted else "")],
           ["standard throw (6.5 m/s, 1.8 m)", f"{champ_d:.1f} m" + (f" vs {arrow_d:.1f} m for the classic arrow" if arrow_d else "")
            if champ_d else f"{w['distance']:.1f} m (mean of three throws)"],
           ["in gusts (σ = 0.4 m/s)", f"{w.get('gust_mean', float('nan')):.1f} m (mean of three gust fields)"],
           ["static margin / trim" + ((" (RANS, CFD-consistent shapes)" if S.fsi else " (RANS)") if accepted else ""),
            f"{100 * mk['sm']:.1f} % / α = {mk['alpha']:.1f}° at 5 m/s" if mk and mk.get("trimmed") else "-"]]
    ut = X["urans_tower"]
    if lat and w.get("rans_Cn_beta") is not None:
        key.append(["lateral stability (RANS)", f"C<sub>nβ</sub> = {w['rans_Cn_beta']:+.4f} (weathercock-stable)"
                    + ((f"; flies straight in a coupled URANS flight from a 10 m tower ({ut['distance']:.1f} m)"
                        if ut["straight"] else
                        f"; laterally stable in a coupled URANS flight from a 10 m tower ({ut['distance']:.1f} m in a "
                        f"gentle steady turn, bank {ut['max_bank']:.1f}°)") if ut and ut["landed"] else "")])
    if cz8 and az8:
        key.append(["on CFD-consistent elastic shapes (Section 6.5)",
                    f"score {fv.rscore(cz8):.2f} vs {fv.rscore(az8):.2f} for the arrow "
                    f"({100 * (fv.rscore(cz8) / fv.rscore(az8) - 1):+.0f} %)"])
    t = Table([[Paragraph(a, P_), Paragraph(f"<b>{b}</b>", P_)] for a, b in key], colWidths=[7.5 * cm, 8.5 * cm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#c8d0d8")),
                           ("SPAN", (0, 0), (1, 0)), ("ALIGN", (0, 0), (-1, 0), "CENTER")]))
    story += [t, Spacer(1, 0.8 * cm)]
    figure(figs.get("lineup"), ("Champion, low-fidelity winner and the other RANS-accepted designs next to the classic "
                                "arrow, markers from their RANS-anchored aero tables. " if accepted else
                                "Hall of fame of the study next to the classic arrow. ") + "Coloured pin: centre of gravity; "
                               "black pin: neutral point; green / red arrows: lift and drag through the centre of pressure "
                               "in the trimmed glide (drag drawn at lift length / (L/D)).", maxh=9 * cm)
    story.append(PageBreak())
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t1", fontName=base, fontSize=10.5, leading=15, leftIndent=0),
                       ParagraphStyle("t2", fontName=base, fontSize=9.2, leading=12.5, leftIndent=14)]
    story += [Paragraph("Contents", H1), toc, PageBreak()]

    # ---------------------------------------------------------------- 1 summary
    para("1 Summary", H1)
    para(f"This report documents a computational search for the best paper airplane that can be folded from a single "
         f"A4 sheet of 80 g/m² paper without glue and with at most three cuts. Every candidate is folded from the flat "
         f"sheet by a fold engine, meshed, analysed as an elastic shell coupled to a vortex-lattice aerodynamic model, "
         f"tabulated over angle of attack, sideslip and speed, and flown in a six-degree-of-freedom simulator, in calm air "
         f"and in gusts. RANS CFD (OpenFOAM, k-ω SST) on the same deformed shapes calibrates the low-fidelity aerodynamics; "
         f"every correction is used only where cross-validation shows that it helps, and the finalists are flown on their "
         f"own RANS polars before a champion is named.")
    para(f"The study evaluated <b>{len(ev):,}</b> designs from three families ({', '.join(f'{FAM_NAME[f]}: {fam_n[f]:,}' for f in fam_n)}), "
         f"of which <b>{n_valid:,}</b> were valid, i.e. foldable under the rules, aeroelastically sound, statically stable in "
         f"pitch and able to complete all flights. The champion is a <b>{FAM_NAME[w['family']]}</b> design on a {sheet} sheet"
         + (f", flying <b>{champ_d:.1f} m</b> from the standard throw compared with {arrow_d:.1f} m for the classic arrow "
            f"({100 * (champ_d / arrow_d - 1):+.0f} %)" if champ_d and arrow_d else "")
         + (f", and {champ_g:.1f} m in a gust field" if champ_g else "") + ".")
    if accepted:
        lw_t = (lw_scr or {}).get("anchored_trim", {}).get("5.0") if lw_scr else None
        lw_why = ("" if not lw_scr else
                  f" flies {lw_scr['distance']:.1f} m on its own RANS polar, but its RANS static margin is only "
                  f"{100 * lw_t['sm']:.0f} %, below the 3 % rule" if lw_t and lw_t["sm"] < 0.03 else
                  f" has no stable trim on its own RANS polar" if not lw_t else
                  f" is stable on its own RANS polar ({100 * lw_t['sm']:.0f} % margin) but flies only "
                  f"{lw_scr['distance']:.1f} m there, less than the {FAM_NAME[w['family']]} designs on theirs"
                  if lw_t and lw["family"] != w["family"] else
                  f" flies {lw_scr['distance']:.1f} m on its own RANS polar")
        para(f"The champion was named only after a RANS acceptance stage (Section 6.3): the low-fidelity winner, "
             f"{'an' if FAM_NAME[lw['family']][0] in 'aeiou' else 'a'} {FAM_NAME[lw['family']]} design that scored {lw.get('final', lw['score']):.2f},{lw_why}. The champion is "
             f"the best design that passes: its elevator angle was corrected from {w['elevator_from']:.1f}° to "
             f"{w['elevator']:.1f}° using its RANS polar, and with its own RANS sweep it glides in a stable trim at "
             f"α ≈ {mk['alpha']:.0f}° with a static margin of {100 * mk['sm']:.0f} % of the reference chord."
             if w.get("elevator_from") is not None else
             f"The champion was named only after a RANS acceptance stage (Section 6.3); it glides in a RANS-stable trim at "
             f"α ≈ {mk['alpha']:.0f}° with a static margin of {100 * mk['sm']:.0f} % of the reference chord.")
        if w["family"] == "lock":
            para("This family exists in its final form because of the review loop between the author and the AI agent "
                 "(Section 7.1). The author saw paper passing through paper in the Nakamura-lock fold of a promo video; the "
                 "cause was a lock crease that the real tip could not fold over, so the previous run's lock champions "
                 "could not be folded as described. The author's next question — why every centre of mass sat behind the "
                 "centre of lift — led to the RANS calibration of the fast model that the whole final search runs on.")
    if n_slot:
        ch6 = rfc.get(str(rfi.get("458", "")), {})
        para(("<b>Earlier versions of this report.</b> In the final video of run 6 the author noticed " if lat else
              "<b>This is the second version of this report.</b> In the final video of the previous run the author noticed ")
             + 
             "a thin slot along the centre line of the airplane, in the vortex-lattice view and in the CFD view. The panel "
             "mesher had left a wedge-shaped gap at the wing root (7–9 % of the wing area of the lock and wide finalists), "
             "and because the CFD surface is exported from the same mesh, RANS saw the same gap: the two models agreed "
             "with each other and were both wrong. The previous champion (a Nakamura lock, 14.7 m, 4.3 % RANS margin) was "
             "stable only because of the slot"
             + (f"; with the root closed it has no stable trim and flies {ch6['distance']:.1f} m on its RANS polar"
                if ch6.get("distance") else "")
             + f". The mesher was fixed, {n_slot} RANS runs were set aside, and the calibration, the search and the "
               "acceptance were re-run (run 7, Section 4.2)."
             + ("" if lat else " Every number in this report is from that re-run."))
    sc = X["study_champ"]
    if lat:
        para("<b>This is the third version of this report (run 8).</b> Run 7's champion was then flown in a coupled "
             "simulation, unsteady RANS with the elastic paper and the six-degree-of-freedom motion solved together "
             "(Section 6.4)"
             + (f". It turned left through {u591['max_yaw']:.0f}° and landed {u591['distance']:.1f} m away, against "
                f"{X['ref_591']:.1f} m straight ahead on its quasi-steady RANS table" if u591 and X["ref_591"] else "")
             + ": it is directionally unstable (RANS C<sub>nβ</sub> < 0). The search had never tested lateral "
               "stability, because its flights and aero tables are symmetric by construction. Run 8 adds a "
               "RANS-calibrated dihedral term, linearised lateral modes in the validity rules, disturbed throws in the "
               "score and a RANS sideslip check (C<sub>nβ</sub> > 0) in the acceptance"
             + (f". The design the acceptance named on the study's RANS data ({sc['id']}) flies straight in the same "
                f"coupled flight (bank below {max(uc['max_bank'], 0.5):.1f}°, {100 * abs(uc['y']):.0f} cm sideways after "
                f"{uc['distance']:.1f} m)." if uc and sc else "."))
    if cz8 and az8 and sc:
        tc, ta = X["tower_champ"], X["tower_arrow"]
        sc_fsi = next((r for r in X["fsi"] if r["id"] == sc["id"]), None)
        spread = 100 * (1 - min(fv.rscore(r) for r in X["fsi"]) / max(fv.rscore(r) for r in X["fsi"]))
        para("The coupled flights also exposed a bias of the study's RANS data: every case deforms the paper with the "
             "loads of the fast vortex-lattice model, which bend it two to four times more than the RANS pressure does. "
             f"Design {sc['id']} flew {uc['distance']:.1f} m in its coupled flight, against {tc.get('rans', 0):.1f} m on its "
             f"study RANS table and {tc.get('rans_fsi', 0):.1f} m on a table built from RANS of the shape the CFD loads "
             "actually produce. Stage G of the acceptance therefore re-checks the finalists and the arrow on such "
             "CFD-consistent shapes (Section 6.5)." if uc and tc.get("rans_fsi") else "")
        para(f"On consistent shapes all {len(X['fsi'])} finalists remain accepted and lie within {spread:.0f} % of each "
             f"other; the ranking changes, and <b>design {cz8['id']}</b>"
             + (f" (study-RANS rank {1 + [r['id'] for r in acc['final']].index(cz8['id'])})"
                if cz8["id"] in [r["id"] for r in acc.get("final", [])] else "")
             + f" is the champion of this report: score <b>{fv.rscore(cz8):.2f}</b> against {fv.rscore(az8):.2f} for the "
               f"arrow (<b>{100 * (fv.rscore(cz8) / fv.rscore(az8) - 1):+.0f} %</b>), trimmed at "
               f"α = {cz8['rans_trim']['alpha']:.1f}° with a {100 * cz8['rans_trim']['sm']:.0f} % margin"
             + (f"; design {sc['id']} scores {fv.rscore(sc_fsi):.2f}" if sc_fsi and sc_fsi['id'] != cz8['id'] else "")
             + ((f". Flown from a 10 m tower in the coupled URANS simulation, it glides straight for "
                 f"{ut['distance']:.1f} m (bank below {max(ut['max_bank'], 0.5):.1f}°)" if ut["straight"] else
                 f". Flown from a 10 m tower in the coupled URANS simulation, it glides {ut['distance']:.1f} m in a "
                 f"gentle steady turn (bank {ut['max_bank']:.1f}°, heading {abs(ut['yaw']):.0f}°): laterally stable, "
                 f"the bank does not grow") if ut and ut["landed"] else "")
             + ". The advantage of the lock family over the arrow is robust; the study's absolute distances are "
               "optimistic by roughly a quarter, plus 15–20 % from the wall-function mesh.")
    if n_ff or n_torn:
        para("Earlier runs had exposed two errors in the geometry chain: the RANS surface lacked the elevator deflection"
             + (f" ({n_ff} runs set aside, Section 4.1)" if n_ff else "")
             + " and the 3D pose solver left creases open in many shaped airplanes"
             + (f" ({n_torn} runs set aside)" if n_torn else "")
             + ". Both are fixed, and an open crease is now a validity rule.")
    if not accepted and mk and mk.get("trimmed"):
        para(f"It glides in a statically stable trim at α = {mk['alpha']:.1f}° with a static margin of "
             f"{100 * mk['sm']:.1f} % of the reference chord and a trimmed L/D of {mk['LD']:.1f} (5 m/s).")
    para("Main conclusions are given in Section 9. The most important methodological lesson is that an optimiser finds "
         f"every weakness of the models and of the objective: {'six' if n_slot else 'five'} study runs were stopped or corrected because the best "
         "designs exploited a model bug or an incomplete objective, or because a reviewer found an error"
         + ("; in run 5 the optimiser exploited a pitching-moment bias of the low-fidelity stall model that only RANS "
            f"revealed, and in {'run 6' if n_slot else 'this run'} it parked its best designs on the stability margin of "
            "the first calibration, so every score is recomputed when the calibration is refitted" if accepted else "")
         + (". The RANS cases themselves had to be audited too, because their surface lacked the elevator deflection"
            if n_ff else "")
         + (", and later a gap at the wing root that the fast model and the CFD shared" if n_slot else "") + " (Section 8).")

    # ---------------------------------------------------------------- 2 problem
    para("2 Problem definition", H1)
    para("2.1 Rules", H2)
    bullets(["One A4 sheet (210 × 297 mm, 80 g/m², 0.1 mm), portrait or landscape orientation.",
             "Folds only: valley and mountain folds, flips; no glue, tape or added weight.",
             "At most three straight cuts (elevator slits use two).",
             "A design is invalid if its fold sequence breaks a rule (e.g. a region fold that would tear the paper, an "
             "empty fold), if the folded state cannot be reached kinematically, if the wing diverges aeroelastically "
             "below 12 m/s, if it has no statically stable trim with ≥ 3 % static margin at 5 and 6.5 m/s, or if any flight "
             "tumbles, diverges numerically, drifts more than 5 m sideways or gains mechanical energy."]
            + (["Run 8 adds a lateral rule: no lateral-directional mode of the trimmed glide (roll, spiral, Dutch roll) "
                "may double its amplitude in less than 2 s, and the RANS acceptance requires a positive RANS yaw "
                "stiffness C<sub>nβ</sub> at the trim (weathercock stability)."] if lat else []))
    para("2.2 Objective", H2)
    para("Three standard throws from a launch height of 1.8 m (6.5 m/s at 3° pitch, 5 m/s at 0°, 8 m/s at 6°) and three "
         "gust realisations of the 6.5 m/s throw (von Kármán-like turbulence, σ = 0.4 m/s, length scale 3 m)"
         + (", plus two disturbed throws (10° bank; 5° sideslip with 20°/s yaw rate), scored by forward distance:"
            if lat else ":"))
    para(f"<b>{escape(S.score_text())}</b>")
    para("The worst-throw term rewards forgiving designs, the gust term robustness; together they reward far <i>and</i> "
         "forgiving flight rather than a single optimal throw.")
    para("2.3 Design families and parameters", H2)
    para("Three parametric families share common parameters (keel depth at nose and tail, dihedral, winglets, elevator "
         "slits and deflection, sheet orientation). Table 1 lists the ranges explored.")
    rows = [["family", "parameter", "range", "unit / note"]]
    sp_c = {k: v for k, v in PARAM_SPACE.items() if k != "gsm"}
    for k, v in sp_c.items():
        if k in COMMON:
            continue
        rows.append(["classic", k, f"{v[0]:g} – {v[1]:g}", escape((str(v[3]) + ": " + str(v[4])) if len(v) > 4 else "")])
    for fam in ("lock", "wide"):
        for k, v in SPECIFIC[fam].items():
            rows.append([fam, k, f"{v[0]:g} – {v[1]:g}", escape((str(v[3]) + ": " + str(v[4])) if len(v) > 4 else "")])
    for k, v in COMMON.items():
        if k == "gsm":
            continue
        rows.append(["all", k, f"{v[0]:g} – {v[1]:g}", escape((str(v[3]) + ": " + str(v[4])) if len(v) > 4 else "")])
    table(rows, [2 * cm, 3.6 * cm, 3.2 * cm, 8.2 * cm], "Design space (lengths in m, angles in degrees).", size=7.6)

    # ---------------------------------------------------------------- 3 methods
    story.append(PageBreak())
    para("3 Methods", H1)
    figure(figs.get("pipeline"), "Evaluation pipeline. Every design passes the left-to-right chain; CFD and the surrogate "
                                 "form a separate verification loop around the low-fidelity aerodynamics.")
    para("3.1 Fold engine and kinematics", H2)
    para("The sheet is represented as a set of planar facets, each with its polygon on the flat sheet, an isometry to its "
         "flat-folded position and a layer index. A fold splits every facet crossed by the fold line, reflects the moving "
         "part and re-stacks the layers; creases are recorded with their side and fold angle, cuts split facets without a "
         "crease. Folding is reproduced in 3D by rigid-origami kinematics: a breadth-first traversal of the facet adjacency "
         "graph composes the hinge rotations T<sub>left</sub> = T<sub>right</sub> · Rot(a→b, s·θ), so partial folds and the "
         "final shaping (opening the wings, dihedral, winglets, elevators) are exact rigid motions.")
    figure(figs.get("fold"), "Fold sequence of the champion (end of selected steps), rendered with front (cream) and back "
                             "(blue) of the sheet and layer offsets for visibility.")
    figure(figs.get("template"), "Printable crease pattern of the champion. Blue dashed: valley fold; red dash-dot: "
                                 "mountain fold; black: cut.", maxh=11 * cm)
    para("3.2 Sheet mesh and mass properties", H2)
    mi = D.get("mesh_info") or {}
    para(f"A conforming triangle mesh of the flat sheet (Triangle library, target edge length 8 mm) is constrained to all "
         f"crease and cut lines; vertices closer than 0.2 mm are snapped together because folding round-off otherwise "
         f"creates sliver triangles that make the shell stiffness singular. The same triangles are carried to the folded "
         f"3D state, so mass, centre of gravity and inertia include every paper layer exactly. "
         + (f"The champion's mesh has {mi.get('triangles', 0):,} triangles on {mi.get('facets', 0)} facets; it weighs "
            f"{mi.get('mass', 0) * 1e3:.2f} g with a span of {mi.get('span', 0) * 1e3:.0f} mm and a length of "
            f"{mi.get('length', 0) * 1e3:.0f} mm." if mi else ""))
    figure(figs.get("mesh"), "Structural / mass mesh of the champion: flat sheet coloured by facet (left) and the same "
                             "triangles in the folded state (right).")
    lay = D.get("layers") or {}
    if lay:
        para(f"Every facet is one layer of the sheet, so where folds stack n layers the paper weighs n times as much. For the "
             f"champion up to {lay['max_layers']} layers lie on top of each other at the nose; the centre of mass is "
             f"{lay['shift'] * 1e3:.0f} mm further forward than it would be for an airplane of the same outline made of a "
             f"single layer. This forward shift is what makes an unweighted paper airplane statically stable at all.")
        figure(figs.get("layers"), "Number of stacked paper layers of the champion (top view of the near-horizontal parts) "
                                   "and its centre of mass with every layer (red) versus a one-layer airplane of the same "
                                   "outline (grey ring).", maxh=7.5 * cm)
    para("3.3 Structural model and aeroelasticity", H2)
    para(f"The folded paper is a discrete elastic shell: membrane (constant-strain triangles) and bending (hinge-angle "
         f"energy per interior edge, stiffness D|e|²/(A<sub>1</sub>+A<sub>2</sub>)) with E = {PAPER_DEFAULTS['E'] / 1e9:.0f} GPa, "
         f"ν = {PAPER_DEFAULTS['nu']}, thickness 0.1 mm; creases are softer hinges (length scale "
         f"{PAPER_DEFAULTS['crease_length'] * 1e3:.0f} mm), stacked layers are tied with their rest offsets, the keel is "
         f"clamped and inertia relief is applied. Gradients and Hessians come from automatic differentiation (PyTorch). "
         f"An effective bending factor of {PAPER_DEFAULTS.get('bending_factor', 10)} for pressed creases and friction-locked "
         f"layer stacks is a calibration against published flight data of the classic dart (Ng et al., AIAA 2009-3958): "
         f"with independent 0.1 mm layers the dart would be statically unstable, contrary to flight tests. It is the largest "
         f"structural uncertainty of the study.")
    para("Static aeroelasticity uses the lowest structural modes: (Ω² − q·A) η = q·Q<sub>0</sub>(α, β), where A is the "
         "aerodynamic stiffness of the modes from the vortex lattice and Q<sub>0</sub> the generalised rigid load. The smallest "
         "q at which (Ω² − q·A) becomes singular gives the static divergence speed. Deflections are capped at 20 mm "
         "(the linear model is not valid beyond), and designs that diverge below 12 m/s are rejected. A partitioned "
         "non-linear iteration was tried first and oscillated for paper; the modal formulation is robust.")
    if D.get("freqs"):
        para("Natural frequencies of the champion (clamped keel): " +
             ", ".join(f"{x:.1f}" for x in D["freqs"][:6]) + " Hz"
             + (f"; static divergence speed {D['vdiv']:.1f} m/s." if D.get("vdiv") else "; no static divergence."))
    figure(figs.get("modes"), "First four vibration modes of the champion (exaggerated; grey: undeformed).")
    figure(figs.get("deflection"), "Left: maximum static deflection of the champion at α = 8° versus airspeed (blue band: "
                                   "throw speeds). Right: static divergence speed of all evaluated designs (red: 12 m/s "
                                   "rejection limit).")
    para("3.4 Aerodynamics: vortex lattice", H2)
    vi = D.get("vlm") or {}
    para("The folded geometry is reduced to envelope surfaces: coplanar facets (within 1°) are merged, overlapping "
         "near-coplanar surfaces are split at their bisector, and small elevator flaps at a wing's trailing edge are merged "
         "into the parent as AVL-style control surfaces (normal rotation) — separate flap lattices behind a hinge made the "
         "solve nearly singular. A vortex-lattice method with Polhamus leading-edge-suction analogy (suction rotated into "
         "vortex lift on free edges and removed elsewhere, so no unphysical thrust) gives forces and moments. Induced drag "
         "is computed in the Trefftz plane plus a sharp-edge suction-loss term; a skin-friction estimate is added. "
         + (f"For the champion the lattice has {vi.get('panels', 0)} panels on {vi.get('surfaces', 0)} surfaces; at α = 8°, "
            f"5 m/s: CL = {vi.get('CL', 0):.3f}, CD = {vi.get('CD', 0):.4f}, L/D = {vi.get('LD', 0):.2f}, Cm = {vi.get('Cm', 0):+.4f}." if vi else ""))
    figure(figs.get("vlm"), "Vortex lattice of the champion at α = 8°, 5 m/s, on the aeroelastically deformed shape: pressure "
                            "jump ΔCp and streamlines of the induced flow.", maxh=9 * cm)
    para("Aero tables (α −30…50°, β −10/0/10°, five speeds) combine the elastic VLM, corrected by the RANS calibration "
         "of Section 3.6, with a stall blend toward an all-quadrant flat-plate model, which the flight simulator also uses "
         "outside the tabulated range. The stall onset depends on the aspect ratio (34° at AR 0.6 to 22° at AR 3.5, "
         "logistic width 2.5°): RANS lift is linear up to 16° for every planform of the study, and the earlier, lower onset "
         "gave aspect-ratio-3 wings a fake nose-down moment (Section 6.3). Rate derivatives come from the lattice with body "
         "rates.")
    para("3.5 RANS CFD", H2)
    st = cfd.get("settings") or {}
    para("Each CFD case uses the <i>same</i> aeroelastically deformed lattice as the low-fidelity model, so the difference "
         "between the two is purely aerodynamic. The sheet is a zero-thickness baffle in a snappyHexMesh mesh "
         "(OpenFOAM Foundation v14 in WSL, 12 MPI ranks); isolated cell regions trapped between baffles are removed "
         "(splitMeshRegions) because they made the pressure solver fail. Steady incompressible RANS with k-ω SST; "
         "coefficients are averaged over the last 50 iterations.")
    if st:
        table([["setting", "value"],
               ["background cell size", f"{st.get('base_cell', 0) * 1e3:.0f} mm"],
               ["surface refinement levels", f"{st.get('surface_level')} → {st.get('base_cell', 0) / 2 ** max(st.get('surface_level', [0])) * 1e3:.1f} mm at the paper"],
               ["near-field / wake refinement", f"level {st.get('near_level')} / level {st.get('wake_level')}"],
               ["domain margins (up / down / side)", f"{st.get('margin_up')} / {st.get('margin_down')} / {st.get('margin_side')} m"],
               ["turbulence model", f"{st.get('turbulence')}, inlet intensity {100 * st.get('turb_intensity', 0):.1f} %, νt/ν = {st.get('nut_ratio')}"],
               ["iterations", f"{st.get('n_iter')} (SIMPLE), {st.get('n_procs')} processes"],
               ["champion case (Figures below)", f"run {cfd['run']['id']}: α = {cfd['run']['alpha']:.0f}°, V = {cfd['V']:.0f} m/s, "
                                                 f"{cfd.get('cells') or 0:,} cells, max skewness {cfd.get('skew') or 0:.1f}"]],
              [6 * cm, 11 * cm], "RANS set-up.")
    cf = cfd.get("files") or {}
    figure(cf.get("mesh"), "CFD mesh of the champion: cut through the symmetry plane with the refinement around the sheet "
                           "(coloured by surface Cp).", maxh=8.5 * cm)
    figure(cf.get("flow"), "RANS solution: surface pressure coefficient and streamlines coloured by local speed; the tip "
                           "vortices roll up behind the wing tips.", maxh=8.5 * cm)
    figure(cf.get("vort"), "Streamwise vorticity in three cross-flow planes behind the champion.", maxh=8.5 * cm)
    figure(cf.get("conv"), "Convergence: initial residuals (left) and lift / drag history (right).")
    para("3.6 Multi-fidelity: RANS calibration and active learning", H2)
    cal = D.get("calib") or {}
    para("<b>RANS calibration.</b> Comparing the elastic VLM with RANS on identical shapes shows a <i>structured</i> error "
         "rather than noise: a pitching-moment offset and a neutral-point error that depend on the planform aspect ratio "
         "AR = b²/S, and a lift-slope error (vortex lift at low AR, low-Reynolds-number slope loss at high AR). Six "
         "coefficients capture it, fitted by least squares on all elastic RANS points at 5 m/s, β = 0, α ≤ 16°:")
    para("<font face='Mono' size='8.5'>ΔCm = a0 + a1·AR + (b0 + b1·AR)·CL<sub>VLM</sub>      ΔCL = (k0 + k1·AR)·CL<sub>VLM</sub></font>")
    para("The CL-proportional Cm term is a neutral-point shift of −(b0 + b1·AR) chord lengths. The calibration is built into "
         "every aero table (before the stall blend, tapered out between 16° and 24° where no RANS data exist), so the "
         "whole search — not only a final re-ranking — runs on RANS-calibrated aerodynamics. Each part passes the same "
         "quality gate as the surrogate (leave-one-<i>design</i>-out cross-validation, ≥ 15 % better than no correction); "
         "a part that fails is switched off. The study fits it at the start on the existing RANS data and refits it after "
         "its own RANS runs (stage C)."
         + (f" Final fit: {cal['n']} points of {cal['designs']} designs; Cm error {cal['cv']['Cm_corr']:.4f} vs "
            f"{cal['cv']['Cm_none']:.4f} uncorrected ({'used' if cal['cv']['gate_Cm'] else 'not used'}), CL "
            f"{cal['cv']['CL_corr']:.4f} vs {cal['cv']['CL_none']:.4f} ({'used' if cal['cv']['gate_CL'] else 'not used'}); "
            + (f"the VLM's neutral point lies {100 * cal['np_shift']:.1f} % of the chord too far forward at AR = 2."
               if cal['cv']['gate_Cm'] else
               "the Cm part is switched off. On the slot-free surfaces of run 7 the structured neutral-point error found "
               "in run 6 (3–8 % of the chord) is no longer significant: what remains of the VLM–RANS pitching-moment "
               "difference is design-specific scatter that six coefficients cannot predict for unseen designs. Part of "
               "the earlier 'neutral-point error' was the two models treating the root slot differently.")
            if cal else ""))
    figure(figs.get("calib"), "RANS calibration. Left: Cm error (RANS − VLM) against the VLM lift coefficient, coloured by "
                              "aspect ratio, with the fitted lines; the slope is the neutral-point error. Right: "
                              "leave-one-design-out error with and without the calibration.")
    para("A rigid-versus-elastic RANS check (designs 4 and 317) showed that the elastic deformation costs about 4 % static "
         "margin in RANS and in the VLM alike, so that part of the low-fidelity model is physical and is not calibrated away.")
    para("<b>Gaussian-process surrogate.</b> Following Keane &amp; Voutchkov and the AIAA surrogate-modelling benchmarks (Bekemeyer et al. 2025), the expensive "
         "model is used only to learn the <i>difference</i> ΔC = C<sub>RANS</sub> − C<sub>VLM</sub> for the six body-axis "
         "coefficients. Inputs are all family parameters plus a family one-hot code and α, |β|, V (odd coefficients are "
         "mirrored in β). A Gaussian process per output (constant × ARD Matérn-5/2 + white noise) and an ensemble of eight "
         "bootstrapped MLPs are available; uncertainty comes from the GP variance or ensemble spread. Active learning "
         "proposes the next CFD cases by predictive uncertainty × flight relevance (gliding regime) × expected correction "
         "size, with a diversity penalty; candidates whose wings diverge below 12 m/s are screened out first. Every new "
         "batch is first a blind validation of the previous model. With 20 inputs and a few hundred runs its corrections "
         "did not pass the quality gate, so in the final study it only chooses where to run CFD; correcting the aerodynamics "
         "is left to the six-coefficient calibration (applying both would count the same error twice).")
    para("<b>Quality gate:</b> a correction is applied to a coefficient only if its k-fold cross-validated error is at least "
         "15 % below the error of applying no correction (the RMS of ΔC). R² is the wrong test here: a pure bias correction "
         "has R² ≈ 0 yet helps. An immature GP trained on ~30 runs made flights much worse before the gate existed.")
    para("3.7 Flight simulation", H2)
    para("Rigid-body 6-DOF equations with quaternions and RK4, added mass of the sheet, the elastic aero tables (with "
         "rate derivatives) and live modal amplitudes for visualisation. Wind is a mean vector plus gust turbulence with "
         "σ and length scale. Each flight is audited: without wind it must not gain mechanical energy (more than 6 % of the "
         "initial energy plus 0.5 J/kg), which caught an unphysical leading-edge thrust during development.")
    para("3.8 Search strategy", H2)
    st_rows = [["stage", "what", "duration"],
               ["A explore", "presets, the best designs of the previous study and Latin-hypercube samples per family "
                             "(classic 1,200, lock 1,200, wide 900), 4 worker processes", f"{stage_h.get('A', 0):.1f} h"],
               ["B optimise", "(1+λ)-evolution strategy per family from the 5 best seeds, λ = 6, 20 generations, "
                              "1/5th-success step-size adaptation", f"{stage_h.get('B', 0):.1f} h"],
               ["C verify", "RANS α-sweeps (0–16° at 5 m/s, 6° at 8 m/s) of the 15 best designs (every family represented), "
                            "6 active-learning rounds of 16 runs, GP retraining", f"{stage_h.get('C', 0):.1f} h"],
               ["R re-score", "the 200 best designs per family re-scored with the final calibration (scores of A/B used "
                              "the first one), then a short evolution strategy (2 starts per family, 12 generations)",
                f"{stage_h.get('R', 0) + stage_h.get('B2', 0):.1f} h"],
               ["D re-rank", "top 24 re-flown with the final calibration and gusts", f"{stage_h.get('D', 0):.2f} h"],
               ["E report", "charts, hall of fame, templates, video", f"{stage_h.get('E', 0):.2f} h"]]
    if acc:
        st_rows.append(["F accept", "RANS acceptance (scripts/rans_acceptance.py): RANS α-sweeps of the best distinct "
                                    "designs per family, flights on the RANS-anchored tables, elevator re-trim converted "
                                    "into a real elevator angle, final RANS sweep of the re-trimmed designs", "~2 h"])
    table(st_rows, [2.4 * cm, 12.2 * cm, 2.4 * cm], f"Study stages (total wall time {total_h:.1f} h on one workstation: "
                                                   f"14-core CPU, RTX 4060).")

    # ---------------------------------------------------------------- 4 validation
    story.append(PageBreak())
    para("4 Validation of the low-fidelity aerodynamics", H1)
    if pv_:
        para(f"Across {pv_['n']} valid RANS runs (designs without elevator flaps from the presets, Latin hypercube and active "
             f"learning, plus the flap-correct acceptance sweeps; including high angles of attack and sideslip) the RMS differences between VLM and RANS are CL {pv_['rms']['CL']:.3f}, "
             f"CD {pv_['rms']['CD']:.3f} and Cm {pv_['rms']['Cm']:.3f}. In the gliding regime (α 0–14°, β = 0, 3–9 m/s; "
             f"{pv_['n_glide']} runs) they are CL {pv_['rms_glide'].get('CL', float('nan')):.3f}, "
             f"CD {pv_['rms_glide'].get('CD', float('nan')):.3f} and Cm {pv_['rms_glide'].get('Cm', float('nan')):.3f}.")
    figure(figs.get("parity"), "VLM versus RANS on identical deformed shapes, all valid runs.")
    if ff:
        para("4.1 CFD geometry error: flat elevators", H2)
        para("The vortex-lattice model merges small elevator flaps into their parent wing as AVL-style control surfaces: "
             "the lattice points stay in the wing plane and only the panel normals are rotated, which is the standard "
             "thin-airfoil treatment. The CFD surface, however, was written from the same lattice points, so every RANS "
             "case of a design with elevator slits simulated an <i>undeflected</i> elevator. It was found in the "
             "acceptance stage, when raising the elevator from 10° to 15° changed the RANS pitching moment by less than "
             "0.003 and the two STL surfaces differed by only 0.5 mm. Fix: flap panel corners aft of the hinge are rotated "
             "about the hinge line (axis n<sub>wing</sub> × n<sub>flap</sub>) with the rotation the VLM applies to the "
             f"normals; the slits open as gaps. {n_ff} runs of {len({r['design_id'] for r in db.runs('flatflap')})} designs were relabelled "
             f"'flatflap' and excluded; {n_done} valid runs remain (designs without flaps plus the repeated acceptance "
             "sweeps). The surface resolution (level 5, 1.6 mm) resolves the 16 mm flap with about ten cells.")
        rows = [["coefficient", "RMS VLM − RANS, flat elevator", "RMS, deflected elevator", "bias flat → deflected"]]
        for k in ("CL", "CD", "Cm"):
            c_ = ff["coef"][k]
            rows.append([k, f"{c_['rms_flat']:.4f}", f"{c_['rms_flap']:.4f}",
                         f"{c_['bias_flat']:+.4f} → {c_['bias_flap']:+.4f}"])
        table(rows, [3 * cm, 4.8 * cm, 4.2 * cm, 4.4 * cm],
              f"Same {ff['pairs']} cases ({ff['designs']} designs, α 0–16°, 5 m/s) before and after the fix.")
    if n_slot:
        para("4.2 Mesh error: the centre-line slot", H2)
        para("The vortex lattice places chordwise strips between span stations. The end stations of every surface were "
             "placed at a constant span coordinate in the surface's own (ξ, η) frame. A wing root lies on the centre "
             "plane, but dihedral and incidence tilt it by up to about 1 mm in that frame, so the root station cut the "
             "root edge along a short piece only and the root strip became a wedge: a slot along the centre line, open "
             "towards the trailing edge (and the same at the winglet folds of wide designs). The CFD surface is written "
             "from the lattice, so every RANS case saw the slot too. Lock and wide finalists lost 7–9 % of their wing "
             "area, the arrow about 7 %, some older lock designs up to 45 %; only the best classic designs of run 6 were "
             "almost unaffected. The author found it in the final video of run 6 (vortex-lattice chapter and RANS "
             "streamline view). Fix: the end strips follow the real root and tip edges (the boundary chain from the "
             "extreme vertex); a regression test checks that the meshed area equals the area of every surface and that "
             "the solution does not depend on the vortex-core size (a first fix let the two wings overlap by 0.9 mm and "
             f"the solution changed sign with the core size). {n_slot} RANS runs of designs whose old mesh covered less "
             "than 99.5 % of a surface were relabelled 'slot' and excluded; 27 calibration designs were re-swept.")
        ch_, ar_ = rfc.get(str(rfi.get("458", "")), {}), rfc.get(str(rfi.get("4", "")), {})
        q_ = ("select alpha, cfd from cfd_runs where design_id=? and V=5 and beta=0 and aeroelastic=1 and status=? "
              "order by alpha")
        rows = [["α", "run-6 champion: Cm with slot", "Cm root closed", "arrow: Cm with slot", "Cm root closed"]]
        old_c = {r["alpha"]: db.loads(r["cfd"])["Cm"] for r in db.q(q_, (458, "slot"))}
        new_c = {r["alpha"]: db.loads(r["cfd"])["Cm"] for r in db.q(q_, (rfi.get("458", -1), "done"))}
        old_a = {r["alpha"]: db.loads(r["cfd"])["Cm"] for r in db.q(q_, (4, "slot"))}
        new_a = {r["alpha"]: db.loads(r["cfd"])["Cm"] for r in db.q(q_, (rfi.get("4", -1), "done"))}
        fm = lambda d_, k: f"{d_[k]:+.4f}" if k in d_ else "-"
        for al in sorted(set(new_c) | set(new_a)):
            rows.append([f"{al:.0f}°", fm(old_c, al), fm(new_c, al), fm(old_a, al), fm(new_a, al)])
        if len(rows) > 1:
            table(rows, [1.4 * cm, 4.2 * cm, 3.2 * cm, 3.8 * cm, 3.2 * cm],
                  "RANS pitching moment about the CG at 5 m/s with and without the slot. Falling Cm = statically stable.")
        para("With the slot the run-6 champion's Cm fell with α (trim at 9°, 4.3 % margin); with the root closed it is "
             "flat to 8° and rises above, so it has no stable trim"
             + (f" and flies {ch_['distance']:.1f} m on its RANS polar instead of 14.7 m" if ch_.get("distance") else "")
             + ". The arrow stays stable (Section 6.3)"
             + ". The fast model and RANS had agreed on the champion because they were computed on the same flawed "
               "surface; agreement between models validates the physics they implement, not the geometry they share.")
    figure(figs.get("polars"), "Champion at 5 m/s: rigid and elastic VLM polars with the RANS α-sweep (red). A negative "
                               "Cm slope means static stability.")
    para("5 Surrogate training", H1)
    if sur.get("rmse"):
        g = sur.get("gate") or []
        para(f"The GP was trained on {sur.get('n_model')} runs. Cross-validated errors versus the no-correction error: "
             + ", ".join(f"{t} {e:.3f} vs {r0:.3f}" for t, e, r0 in zip(["ΔCX", "ΔCY", "ΔCZ", "ΔCl", "ΔCm", "ΔCn"],
                                                                      sur["rmse"], sur["rms0"]))
             + f". {int(sum(g))} of 6 coefficients pass the quality gate"
             + ("." if sum(g) == 0 and D.get("calib") else
                "; the corrected VLM is already within the scatter the GP can explain, so flights use the low-fidelity "
                "tables. This is a result, not a failure: the CFD budget was spent on demonstrating that the cheap model "
                "is adequate for ranking designs." if sum(g) == 0 else
                f" ({', '.join(t for t, g1 in zip(['ΔCX', 'ΔCY', 'ΔCZ', 'ΔCl', 'ΔCm', 'ΔCn'], g) if g1)}); only "
                "those corrections would be applied.")
             + " In this run the GP only chose where to run CFD (six active-learning rounds of 16 runs); the "
               "aerodynamic correction used in the tables is the six-coefficient calibration of Section 3.6. The GP's "
               "target is RANS minus the <i>uncalibrated</i> VLM, so applying both would count the same error twice. In "
               "run 5 a GP correction was applied in stage D; it was trained mostly on RANS runs without the elevator "
               "deflection and added without the attached-flow weighting (1 − w<sub>stall</sub>), and is not used any more.")
    figure(figs.get("surrogate"), "Left: where the RANS runs are (α, V), by origin. Right: quality gate per coefficient.")

    # ---------------------------------------------------------------- 6 results
    story.append(PageBreak())
    para("6 Results of the search", H1)
    rr = D.get("reasons") or {}
    rows = [["family", "evaluated", "valid", "best score", "best mean distance"]]
    for f in ("classic", "lock", "wide"):
        b = champs.get(f)
        rows.append([FAM_NAME[f], f"{fam_n[f]:,}", f"{fam_v[f]:,} ({100 * fam_v[f] / max(1, fam_n[f]):.0f} %)",
                     f"{b['score']:.2f}" if b else "–", f"{b['distance']:.2f} m" if b else "–"])
    table(rows, [3.5 * cm, 2.6 * cm, 3.4 * cm, 3 * cm, 4.5 * cm], "Evaluations and best results per family.")
    figure(figs.get("reasons"), "Outcome of every evaluation. 'No stable trim' and 'static margin' are the stability rule; "
                                "'tumbled / landed badly' covers flights that did not land properly or drifted sideways.")
    for f, cap in (("score_hist.png", "Score distribution per family."),
                   ("progress.png", "Best score so far over the evaluations (exploration, then evolution strategy)."),
                   ("distance_time.png", "Mean distance versus mean time aloft of all valid designs.")):
        figure(S.folder / "report" / f, cap, maxh=8 * cm)
    para("6.1 Hall of fame", H2)
    rows = [["#", "family", "score", "mean", "worst", "gusts", "margin", "trim α", "span", "sheet"]]
    for k, e in enumerate(S.hof[:10]):
        rows.append([k + 1, FAM_NAME[e["family"]], f"{e.get('final', e['score']):.2f}", f"{e['distance']:.2f}",
                     f"{e['worst']:.2f}", f"{e.get('gust_mean') or float('nan'):.2f}",
                     f"{100 * e['static_margin']:.1f} %" if e.get("static_margin") is not None else "–",
                     f"{e['trim_alpha_5']:.1f}°" if e.get("trim_alpha_5") is not None else "–",
                     f"{e['span'] * 1e3:.0f} mm", "landscape" if e["params"].get("landscape", 0) >= 0.5 else "portrait"])
    table(rows, [0.7 * cm, 2.6 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.6 * cm, 1.5 * cm, 1.6 * cm, 2.0 * cm],
          "Top ten designs (distances in m; margin = static margin at the trimmed glide).", size=7.6)
    figure(figs.get("gusts"), "Calm-air and gust distances of the hall of fame.")
    para("6.2 The champion", H2)
    rows = [["parameter", "value"]] + [[k, f"{v:.4g}" if isinstance(v, float) else str(v)] for k, v in wp.items()]
    table(rows, [6 * cm, 6 * cm], "Champion parameters.", size=7.8)
    figure(figs.get("flights"), "Flight paths from the standard throw in calm air (left) and in one gust field (right): "
                                "classic arrow and the four best designs.")
    if flights:
        rows = [["design", "calm: distance", "time aloft", "max. altitude", "gusts: distance"]]
        for n, d in flights.items():
            c_, g_ = d.get("calm air", {}), d.get("gusts σ = 0.4 m/s", {})
            rows.append([n, f"{c_.get('distance', 0):.2f} m", f"{c_.get('flight_time', 0):.2f} s",
                         f"{c_.get('max_altitude', 0):.2f} m", f"{g_.get('distance', 0):.2f} m"])
        table(rows, [4.6 * cm, 3 * cm, 2.6 * cm, 3 * cm, 3.2 * cm], "Flights of Figure above.")
    figure(S.folder / "report" / "rans_verify.png", "RANS verification of the hall of fame (study report chart, stage E)"
           + (": made with the flat-elevator RANS runs, superseded by stage F (Section 4.1)."
              if db.runs("flatflap") and not S.state.get("final_calib") else ".")
           , maxh=8 * cm)
    if acc.get("screen"):
        para("6.3 RANS acceptance", H2)
        cal_ = D.get("calib") or {}
        para("In run 5 the hall of fame was dominated by straight wings whose low-fidelity stability came from a stall "
             "blend that began too early for aspect ratio ≈ 3; in RANS their lift was still linear at 16° and they were "
             "neutral or unstable. This run uses the recalibrated stall onset and the RANS calibration (Section 3.6), but "
             "the remaining pitching-moment error"
             + (f" ({cal_['cv']['Cm_corr']:.3f} RMS)" if cal_ else "")
             + " is still comparable with the static margins being designed for, so the RANS acceptance stage remains "
               "the arbiter.")
        para("Before naming a champion, every family's best distinct designs were therefore flown on their own RANS "
             "polar. The aero table is shifted onto the design's RANS points (CX, CZ, Cm at 0–16°, 5 m/s; linear taper "
             "over 10° outside), then a constant Cm shift puts the trim back at the low-fidelity angle — a thrower "
             "bending the elevator: VLM and RANS Cm differ by a near-constant offset (" + (f"{min(r.get('cm_shift', 0) for r in acc['screen']):+.3f} … {max(r.get('cm_shift', 0) for r in acc['screen']):+.3f} "
              "in this run" if acc.get("screen") else "") + "), and the slope is what decides stability. The best re-trimmed designs were rebuilt with the "
             "elevator angle that produces this shift (dCm/dδ from the low-fidelity table, limited by the 15° the slits "
             "allow), given their own RANS sweep and flown without any shift. Accepted = "
             "stable trim in the RANS points alone (Cm = 0 with negative slope, CL > 0) with ≥ 3 % margin, and valid "
             "flights.")
        figure(figs.get("accept"), "Left: pitching moment about the CG at 5 m/s, low fidelity (dashed) and RANS (dots). "
                                   "Right: low-fidelity score versus the score flown on the design's RANS polar "
                                   "(elevator re-trimmed); stars: final re-trimmed designs with their own RANS sweep.")
        rows = [["design", "family", "low-fi score", "RANS-polar score", "mean", "worst", "gusts", "trim / margin"]]
        for r in sorted(acc["screen"], key=lambda r: -fv.rscore(r)):
            t = (r.get("anchored_trim") or {}).get("5.0")
            rows.append([r["id"], FAM_NAME[r["family"]], f"{r['lofi_score']:.2f}", f"{fv.rscore(r):.2f}",
                         f"{r.get('distance', 0):.1f}", f"{r.get('worst', 0):.1f}", f"{r.get('gust_mean', 0):.1f}",
                         f"{t['alpha']:.1f}° / {100 * t['sm']:.1f} %" if t else "none"])
        table(rows, [1.4 * cm, 2.8 * cm, 2 * cm, 2.4 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 3.6 * cm],
              "Screen: candidates flown on their RANS polar with the elevator re-trimmed (distances in m).", size=7.4)
        if acc.get("final"):
            rows = [["design", "family", "elevator", "RANS trim / margin"] + (["RANS C<sub>nβ</sub>"] if lat else [])
                    + ["score", "mean", "worst", "gusts"] + (["disturbed"] if lat else []) + ["accepted"]]
            for r in acc["final"]:
                t = r.get("rans_trim")
                rows.append([r["id"], FAM_NAME[r["family"]], f"{r['elevator_from']:.1f}° → {r['elevator']:.1f}°",
                             f"{t['alpha']:.1f}° / {100 * t['sm']:.1f} %" if t else "none"]
                            + ([f"{r['rans_Cn_beta']:+.4f}" if r.get("rans_Cn_beta") is not None else "–"] if lat else [])
                            + [f"{fv.rscore(r):.2f}",
                               f"{r.get('distance', 0):.1f}", f"{r.get('worst', 0):.1f}", f"{r.get('gust_mean', 0):.1f}"]
                            + ([f"{r.get('disturbed') or 0:.1f}"] if lat else []) + ["yes" if r.get("accepted") else "no"])
            table(rows, ([1.2 * cm, 1.9 * cm, 2.3 * cm, 2.5 * cm, 1.7 * cm, 1.2 * cm, 1.1 * cm, 1.1 * cm, 1.1 * cm, 1.5 * cm,
                          1.4 * cm] if lat else
                         [1.3 * cm, 2.6 * cm, 2.4 * cm, 2.8 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm]),
                  "Final: re-trimmed, foldable designs with their own RANS sweep, flown on the RANS-anchored table "
                  "without any shift.", size=7.4)
            arp = S.folder / "report" / "arrow_rans.json"
            if arp.exists():
                ar = json.loads(arp.read_text())
                t = ar.get("rans_trim") or {}
                para(f"{sum(1 for r in acc['final'] if r.get('accepted'))} of {len(acc['final'])} finalists pass. For "
                     f"reference, the classic arrow flown on its own RANS sweep in the same way scores {fv.rscore(ar):.2f} "
                     f"(mean {ar['distance']:.1f} m, worst {ar['worst']:.1f} m, gusts {ar['gust_mean']:.1f} m)"
                     + (f", trimmed at α = {t['alpha']:.1f}° with a {100 * t['sm']:.0f} % margin" if t else "") + ".")
            lim = [r for r in acc["final"] if r.get("elevator", 0) >= 14.95]
            if lim:
                para(f"{len(lim)} of {len(acc['final'])} finalists reached the 15° elevator limit of the design space: "
                     "the re-trim asked for more up-elevator than the slits allow, so these designs trim at a lower angle "
                     "than the low-fidelity model aimed for "
                     + ", ".join(f"({r['id']}: {r['rans_trim']['alpha']:.1f}°)" for r in lim if r.get("rans_trim"))
                     + ". Their results are genuine (own RANS sweep, no shift), but a larger elevator range might fly "
                       "a little further; 15° is already a strong deflection for a paper flap, so the limit was kept.")
            fs = cm_story(acc)
            txt = []
            for f, q in fs.items():
                t_ = (f"<b>{FAM_NAME[f]}</b>: Cm about the CG falls with α from 0° to 8° in {q['falls']} of {q['n']}"
                      + (f", rises again above 8° (pitch-up) in {q['pitchup']}" if q["pitchup"] else "")
                      + (f", rises from 0° on (unstable) in {q['rising']}" if q["rising"] else "")
                      + f"; low-fidelity margin {100 * q['sm_lo']:.0f}–{100 * q['sm_hi']:.0f} %, best mean distance on the "
                        f"RANS polar {q['best_d']:.1f} m")
                txt.append(t_)
            para("The RANS pitching moment tells a different story for each family (Figure above, left). " + "; ".join(txt)
                 + (". The lock designs are stable up to at least 12° and only needed a little less up-elevator. The "
                   "arrow-type designs pitch up at higher angles, which leaves them small margins at the trimmed glide. The "
                   "straight wide wings are statically unstable in RANS although the calibrated fast model gives them a few "
                   "percent of margin: the calibration, linear in aspect ratio, does not capture the straight "
                   "aspect-ratio-3 wing, the planform on which the fast model is least accurate."
                 if fs.get("wide", {}).get("rising") == fs.get("wide", {}).get("n", -1) else "."))

    if lat:
        para("6.4 Lateral stability and the coupled URANS flight", H2)
        para("The final check flies a design with time-accurate CFD instead of aero tables: unsteady RANS on a "
             "body-fixed mesh (relative wind and rotation imposed on the far field, frame-acceleration source), the paper "
             "deformed every 10 ms by the CFD surface pressure through the modal structure, and the rigid-body equations "
             "integrated with the CFD forces. The paper's added mass is about its own mass, so the coupling uses an "
             "added-mass matrix identified with the CFD itself. A 3-s flight takes 2–3 hours on 12 cores.")
        if u591 and uc and sc:
            rows = [["", "run 7 champion (591)", f"run 8, study-RANS champion ({sc['id']})"],
                    ["RANS C<sub>nβ</sub> at the trim", "−0.009 (unstable)", f"{sc['rans_Cn_beta']:+.4f} (stable)"],
                    ["coupled URANS, standard throw", f"turned {u591['max_yaw']:.0f}° left, landed at "
                     f"{u591['distance']:.1f} m", f"straight (bank ≤ {max(uc['max_bank'], 0.5):.1f}°), landed at "
                     f"{uc['distance']:.2f} m"],
                    ["quasi-steady, study RANS table", f"{X['ref_591']:.1f} m" if X["ref_591"] else "–",
                     f"{X['tower_champ'].get('rans', 0):.1f} m"]]
            table(rows, [5 * cm, 5.6 * cm, 6.4 * cm], "Coupled URANS + aeroelastic + 6-DOF flights "
                  "(6.5 m/s, 3° pitch, 1.8 m).", size=8)
        para("The run-7 champion was weathercock-unstable, and its over-predicted dihedral effect had hidden that in the "
             "fast model; the run-8 acceptance rejects such designs. The fast model still ranked classic designs first in "
             "run 8, but their RANS sideslip runs gave C<sub>nβ</sub> < 0, and the four finalists are all Nakamura locks "
             "with real winglets. The coupled flight of the study-RANS champion is straight: the lateral criteria work. "
             "It is also 28 % shorter than its study RANS table predicts, which led to stage G.")
        if X["tower_png"].exists():
            figure(X["tower_png"], f"Design {X['cid0']}, standard throw: quasi-steady flights on every aero table of the "
                                   "project against the coupled URANS flight (orange). Only the table built on "
                                   "CFD-consistent elastic shapes (red) reproduces it.", maxh=10 * cm)
    if X["fsi"]:
        para("6.5 Stage G: CFD-consistent elastic shapes", H2)
        para("Every RANS case of the study deforms the paper with the vortex-lattice loads and freezes that shape. The "
             "lattice loads bend the paper two to four times more than the RANS pressure (its edge-vortex lift is about four "
             "times too strong on the bending modes), which shifts the RANS trim to higher angles. Stage G repeats the "
             "acceptance of the finalists and the arrow on steady RANS of the shape the RANS pressure itself produces "
             "(static fluid-structure iteration, 4–5 RANS runs per angle at 0–16°); the sideslip derivatives are kept.")
        ar0p = S.folder / "report" / "arrow_rans.json"
        ar0 = json.loads(ar0p.read_text()) if ar0p.exists() else None
        rows = [["design", "trim / margin", "C<sub>nβ</sub>", "score", "mean", "worst", "gusts", "disturbed",
                 "score (study RANS)", "accepted"]]
        for r in X["fsi"] + ([az8] if az8 else []):
            t = r.get("rans_trim")
            v = r.get("vlm_shape") or {}
            vs = v.get("score") if v else (fv.rscore(ar0) if ar0 else None)
            rows.append([f"{r['id']}" + (" (arrow)" if r.get("name") == "arrow" else ""),
                         f"{t['alpha']:.1f}° / {100 * t['sm']:.0f} %" if t else "none",
                         f"{r['rans_Cn_beta']:+.4f}" if r.get("rans_Cn_beta") is not None else "–", f"{fv.rscore(r):.2f}",
                         f"{r.get('distance', 0):.1f}", f"{r.get('worst', 0):.1f}", f"{r.get('gust_mean', 0):.1f}",
                         f"{r.get('disturbed') or 0:.1f}", f"{vs:.2f}" if vs is not None else "–",
                         "yes" if r.get("accepted") else ("no (C<sub>nβ</sub> < 0)" if r.get("name") == "arrow" else "no")])
        table(rows, [2.1 * cm, 2.1 * cm, 1.5 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm, 1.8 * cm, 2.1 * cm, 2.4 * cm],
              "Stage G: finalists and arrow anchored on CFD-consistent shapes (distances in m).", size=7.4)
        if cz8 and az8 and ar0 and sc:
            fin0 = {r["id"]: r for r in acc.get("final", [])}
            pr = [(fin0[r["id"]], r) for r in X["fsi"] if r["id"] in fin0 and r.get("rans_trim") and fin0[r["id"]].get("rans_trim")]
            da = [a["rans_trim"]["alpha"] - b["rans_trim"]["alpha"] for a, b in pr]
            dsc = [100 * (fv.rscore(b) / fv.rscore(a) - 1) for a, b in pr]
            sm0 = [100 * a["rans_trim"]["sm"] for a, _ in pr]
            sm1 = [100 * b["rans_trim"]["sm"] for _, b in pr]
            para(f"On consistent shapes the finalists trim {min(da):.1f}–{max(da):.1f}° lower and gain static margin "
                 f"({min(sm1):.0f}–{max(sm1):.0f} % instead of {min(sm0):.0f}–{max(sm0):.0f} %). Their scores change by "
                 f"{min(dsc):+.0f} % to {max(dsc):+.0f} %, the arrow's by {100 * (fv.rscore(az8) / fv.rscore(ar0) - 1):+.0f} %: "
                 f"the champion's advantage over the arrow goes from {100 * (fv.rscore(sc) / fv.rscore(ar0) - 1):+.0f} % "
                 f"(design {sc['id']}, study RANS) to {100 * (fv.rscore(cz8) / fv.rscore(az8) - 1):+.0f} % (design "
                 f"{cz8['id']}). The finalists lie within a few percent of each other, less than the remaining model "
                 "uncertainty (wall functions, structural stiffness), so their order is not significant; the gap to the "
                 "arrow is.")
        tw = X["tower10"]
        if ut and ut["landed"] and tw:
            para(f"Tower throw: design {X['cid']} released at 6.5 m/s from 10 m. The coupled URANS flight lands at "
                 f"{ut['distance']:.1f} m from the tower after {ut['t']:.1f} s, {abs(ut['y']):.1f} m to the side, with a "
                 f"bank angle of at most {max(ut['max_bank'], 0.5):.1f}°. Quasi-steady predictions of the same release: GP "
                 f"surrogate {tw.get('gp', 0):.1f} m, study RANS table {tw.get('rans', 0):.1f} m, CFD-consistent RANS "
                 f"table {tw.get('rans_fsi', 0):.1f} m"
                 + (f" ({100 * (tw['rans_fsi'] / ut['distance'] - 1):+.0f} % against the URANS; trim angle of attack "
                    "and airspeed agree within a few percent over the whole glide)" if tw.get("rans_fsi") else "")
                 + ".")
            if not ut["straight"]:
                para(f"The URANS flight is not straight: it settles into a nearly constant bank (at most "
                     f"{ut['max_bank']:.1f}°) and turns {abs(ut['yaw']):.0f}° in a wide, steady curve. The bank does not "
                     "grow (the spiral mode is stable), so a small constant rolling moment holds it: the CFD mesh "
                     "(snappyHexMesh) is not exactly mirror symmetric"
                     + (f" and the launch RANS has a rolling-moment imbalance of C<sub>l</sub> ≈ "
                        f"{ut['Cl0'] * 1e5:.0f}·10<super>-5</super>" if ut.get("Cl0") else "")
                     + f", which a sideslip of {abs(ut['beta']):.2f}° balances. A folded sheet is far less symmetric "
                     "than that; real paper airplanes are trimmed straight by bending one trailing edge. A quasi-steady "
                     "flight on symmetric tables cannot show this, which is why the plan view differs.")
            if X["tower10_png"].exists():
                figure(X["tower10_png"], f"Design {X['cid']} from a 10 m tower: quasi-steady flights against the coupled "
                                         "URANS flight (orange).", maxh=10 * cm)

    # ---------------------------------------------------------------- 7 history / 8 lessons / 9 conclusions
    para("7 Study history", H1)
    table([["run", "outcome"],
           ["1", "aborted: fold-rule bugs let invalid folds through"],
           ["2", "aborted: leading-edge suction produced thrust on attached edges; the optimiser found 33 m flights from 1.8 m"],
           ["3", "stopped: RANS exposed VLM failures on optimised shapes (near-field drag, overlapping surfaces, flaps behind "
                 "hinges); L/D 27 predicted vs 4.5 RANS"],
           ["4", "completed (5,131 evaluations): champion statically unstable — its 16 m came from a 4-s pitch-up transient; "
                 "score did not test stability or gusts during the search"],
           ["5a", "restarted after 2,360 evaluations to add the stability rule"],
           ["5", "completed: gust term in the score, static-stability rule, divergence pre-screen for active learning; "
                 "the low-fidelity winner (wide family) failed the RANS acceptance stage; the RANS surfaces lacked the "
                 f"elevator deflection ({n_ff} runs superseded); torn 3D shapes fixed ({n_torn} runs superseded). Its "
                 "champions turned out not to be foldable as described (lock tip too small) → run 6"],
           ["6", "physically foldable Nakamura lock, torn-crease rule, RANS calibration of the low-fidelity model built "
                 "into every aero table, recalibrated stall onset, layer-weighted mass; after the calibration refit in "
                 "stage C every ranking score was recomputed (stages R, B2). Its RANS-accepted champion (lock, 14.7 m) was "
                 "void: the author spotted a slot at the wing root in the final video, shared by the VLM and the CFD "
                 "surface → run 7"],
           ["7", (f"same method on the corrected mesh; {n_slot} RANS runs set aside, calibration designs re-swept, "
                  "study and acceptance re-run. Its champion (lock, 16.2 m on its RANS table) turned left and landed at "
                  "7.6 m in the coupled URANS flight: directionally unstable, never tested → run 8") if lat else
                 (f"this report ({len(ev):,} evaluations): same method on the corrected mesh; {n_slot} RANS runs set "
                  "aside, calibration designs re-swept, study and acceptance re-run")]]
          + ([["8", f"this report ({len(ev):,} evaluations): lateral calibration, lateral-mode rule, disturbed throws "
                    "(score v3), RANS sideslip acceptance; the acceptance champion flies straight in the coupled URANS "
                    "flight; stage G re-checks the finalists on CFD-consistent elastic shapes and crowns "
                    f"design {X['cid']}"]] if lat else []),
          [1.2 * cm, 15.8 * cm], "Study runs.")
    para("7.1 Review loop: human and AI", H2)
    para("The study was run by an AI coding agent and reviewed by the author. Several of the most consequential "
         "corrections started from a human looking at the outputs (videos, figures), others from the agent questioning a "
         "result that looked plausible. The table below lists the review findings of the final two days.")
    rev = [["finding", "found by", "root cause → consequence"],
           ["text running out of the video frame", "author (video review)",
            "titles drawn without measuring → all on-screen text now fitted into boxes"],
           ["the folded plane looks “disintegrated” (video 0:39)", "author (screenshot)",
            "flat-fold stacking offsets (30+ levels) applied to the opened 3D shape → per-plane offsets"],
           ["centre of gravity missing on some designs; add centre of pressure", "author (screenshot)",
            "markers hidden inside the paper → CG, neutral point, lift and drag markers for every design"],
           ["run-4 champion flies 16 m from a pitch-up transient", "agent (trim / margin check)",
            "score did not test stability → author decided to restart run 5 with a stability rule"],
           ["low-fidelity winner neutral / unstable in RANS", "agent (acceptance stage)",
            "stall blend of the aero table created stability → RANS acceptance (stage F) before crowning"],
           ["surrogate correction counted separation twice", "agent", "increment weighted by attached-flow fraction"]]
    if n_ff:
        rev.append(["raising the elevator 10° → 15° does not change RANS Cm", "agent (questioning a “physical” result)",
                    f"CFD surface had flat elevators → {n_ff} runs superseded, stage F repeated"])
    rev.append(["paper passes through other layers during folds", "author (video review)",
                "animation offsets + folds selecting paper by sheet position → fold engine and renderer fixed"])
    if n_torn:
        rev.append(["torn creases in the 3D shape of most lock designs", "agent (invariant check while fixing the above)",
                    f"selections by sheet position, point-contact hinges → {n_torn} runs superseded, 6 designs re-swept"])
    rev += [["a layer still passes through paper in the lock fold (video 1:04)", "author (screenshot)",
             "the lock crease lay above the flap points, so the tip had to pass through them → lock crease at the flap "
             "points; designs with < 4 mm of tip are not foldable (run 5's champions) → run 6"],
            ["the elevator looks detached from the wing", "author (screenshot)",
             "creases turned while flat-stack offsets were still applied → offsets settle first, crease strips drawn"],
            ["every centre of mass behind the centre of lift: “they should not glide”", "author (video review)",
             "markers were right, but the VLM puts the neutral point a few percent of the chord too far forward (first "
             "fit 2–8 % depending on aspect ratio, final fit 3 %) → RANS calibration in every aero table, stall onset "
             "recalibrated, run 6"],
            ["include the weight of stacked layers", "author",
             "already in the mass model (every facet is one layer); made visible: layer map, CoM vs a one-layer airplane"],
            ["19 of the top 24 designs unstable after the calibration refit", "agent (stage D output)",
             "stages A/B had been scored with the first calibration → every ranking score recomputed (stages R, B2)"]]
    if n_slot:
        rev.append(["a cut along the centre line of the airplane, in the VLM and the CFD view (final video)",
                    "author (screenshots)",
                    "root strips of the lattice at constant span coordinate, but the root edge is tilted in the wing frame → "
                    "wedge-shaped slot, shared by the CFD surface; run 6's champion unstable without it → mesher fixed, "
                    f"{n_slot} runs superseded, run 7"])
    if lat:
        rev += [["structural model too soft (membrane ×0.01) and stiffened ×10 by calibration", "colleague (review)",
                 "physical layer model v2 / v2b built; with measured stiffness the champion seemed to lose its trim → "
                 "traced to the VLM-load shapes (below); v1 kept until bench tests"],
                ["the champion turns left in the coupled URANS flight", "agent (URANS flight)",
                 "symmetric flights and tables never tested lateral stability; RANS C<sub>nβ</sub> < 0 → lateral calibration, "
                 "mode rule, disturbed throws, sideslip acceptance → run 8"],
                ["a soft structure trims in the URANS but not in steady RANS", "agent (URANS vs RANS)",
                 "every RANS case used the VLM-load shape, 2–4× too deformed → static FSI, stage G"]]
    table(rev, [5.2 * cm, 3.6 * cm, 8.2 * cm], "Review findings and their consequences.", size=7.6)
    para("8 Lessons", H1)
    bullets(["<b>Optimisers find model bugs.</b> Unphysical thrust, missing induced drag on non-planar shapes, near-singular "
             "flap lattices and an incomplete objective were each discovered because the optimiser exploited them. Energy "
             "audits of flights and RANS checks of the best designs are essential, not optional.",
             "<b>Distance over a short flight does not imply a good glider.</b> Without a stability requirement the search "
             "converged on neutral or unstable designs that convert a pitch-up transient into distance.",
             "<b>Gusts separate designs.</b> In run 4, designs that won by climbing steeply lost 50–65 % of their range in "
             "light turbulence; scoring gusts directly changes what the search finds.",
             "<b>Multi-fidelity is worth it even when the correction is switched off.</b> The RANS data validated the cheap "
             "model, revealed its bugs and quantified its error; the quality gate prevented a premature correction from "
             "degrading the flights.",
             "<b>Aeroelastic screening saves CFD.</b> About a third of run 4's active-learning runs went to designs that "
             "diverged; screening the candidates first avoids this."]
            + (["<b>Stability needs the expensive model too.</b> Static margins of a few percent are smaller than the "
                "VLM–RANS Cm error (≈ 0.02–0.03), and the post-stall blend begins too early for aspect-ratio-3 wings. The "
                "search converged on designs that were stable only through that blend. Acceptance on the RANS polar "
                "before crowning a design — and calibrating the stall onset against RANS — is required.",
                "<b>Know what a correction was trained against.</b> The surrogate learns RANS − VLM without the stall "
                "blend; adding it to the blended table counted separation twice."] if accepted else [])
            + (["<b>Audit the high-fidelity geometry, not only the low-fidelity model.</b> The CFD surface was derived "
                "from the vortex lattice and silently inherited its flat control surfaces. A one-line diff of two STL files "
                "(elevator 10° vs 15°) found it. Two models that share geometry code share its bugs; comparing them "
                "validates the physics, not the geometry."] if n_ff else [])
            + (["<b>Two models agreeing is not validation if they share an input.</b> The fast model and RANS were both "
                "built on one panel mesh with a slot at the wing root. They agreed with each other, the RANS acceptance "
                "passed, and the champion was stable only because of the slot. The author saw it in a video frame; the "
                "test that would have caught it is one line: the meshed area must equal the geometric area of every "
                "surface (now a regression test)."] if n_slot else [])
            + (["<b>Test the invariants of your own geometry.</b> Every crease must join two pieces of paper in the "
                "shaped airplane. A check of exactly that showed torn 3D shapes in most lock and a third of classic designs: "
                "folds that selected paper by its position on the flat sheet instead of its place in the folded stack, and "
                "hinges between pieces that only touched at a point. Flights, CFD and the search had all run on them without "
                "complaint — physical invariants catch what plausible-looking results hide."] if n_torn else [])
            + ["<b>Calibrate with structure, not with capacity.</b> A 20-input Gaussian process never beat 'no correction' "
               "with a few hundred RANS runs; six coefficients chosen from the physics (Cm offset, neutral-point shift and "
               "lift slope against aspect ratio) did, and they are interpretable"
               + (": the fast model's neutral point is a few percent of the chord too far forward." if cal_g else
                  ". Interpretable also means checkable: after the root-slot fix the neutral-point term lost its "
                  "significance and the gate switched it off, which pointed at the slot as part of its cause."),
               "<b>When a model changes, re-score everything that ranks.</b> The optimiser had parked its best designs on "
               "the 3 % stability margin of the first calibration; after the refit most of them failed the rule. Scores "
               "from different model versions must never be ranked together.",
               "<b>Keep a human in the loop.</b> Automated checks only test what someone thought of. A reviewer noticing "
               "paper passing through paper in a promo video led to a fold-engine error that affected most designs of one "
               "family; the agent questioning a CFD result that looked like physics led to 499 runs without elevators"
               + ("; the author noticing a thin cut along the centre line of a video frame overturned a champion that "
                  "had passed every automated check" if n_slot else "")
               + ". Neither side would have found all of them (Section 7.1)."]
            + (["<b>A symmetric test cannot find an asymmetric failure.</b> Every throw of the search was symmetric, so "
                "a weathercock-unstable champion flew dead straight in all of them; one coupled flight showed it turning "
                "away. Requirements that the test set cannot violate are not tested.",
                "<b>A high-fidelity model inherits the inputs it is given.</b> The RANS cases took their elastic shape "
                "from the fast model and so inherited its over-predicted bending; a fully coupled flight exposed it. "
                "Check what the expensive model takes from the cheap one."] if lat else []))
    para("9 Conclusions", H1)
    concl = [f"A complete design–analysis–optimisation–flight-test chain for folded paper airplanes was built and run on one "
             f"workstation: {len(ev):,} one-sheet designs were folded, analysed and flown, and {n_done} valid RANS "
             f"simulations checked the aerodynamics"
             + (f" ({n_sup} more were superseded by the elevator, torn-geometry and root-slot fixes)." if n_sup
                else ".")]
    if champ_d and arrow_d:
        concl.append(f"The champion ({FAM_NAME[w['family']]} family, {sheet} sheet) flies {champ_d:.1f} m from the standard "
                     f"throw versus {arrow_d:.1f} m for the classic arrow ({100 * (champ_d / arrow_d - 1):+.0f} %)"
                     + (" on their RANS-anchored aerodynamics" if accepted else "") + " and is statically stable"
                     + (" in RANS" if accepted else "")
                     + (f" ({100 * mk['sm']:.0f} % margin)" if mk and mk.get('trimmed') else "")
                     + (f"; in gusts it flies {champ_g:.1f} m" + (f" (arrow {flights.get('arrow (classic)', {}).get('gusts σ = 0.4 m/s', {}).get('distance', 0):.1f} m)" if arrow_d else "")
                        if champ_g else "") + ".")
    if lat and uc and sc:
        concl.append(f"Lateral stability decides as much as distance: run 7's champion was directionally unstable and "
                     f"turned away in a coupled URANS flight; with lateral rules the run-8 finalists are weathercock-stable "
                     f"in RANS, and design {sc['id']} flies straight in the same coupled flight"
                     + ((f", design {X['cid']} from a 10 m tower" if ut["straight"] else
                         f"; design {X['cid']}, thrown from a 10 m tower, stays laterally stable (a gentle steady turn "
                         "from a tiny mesh asymmetry, no divergence)") if ut and ut["landed"] and X["cid"] != sc["id"]
                        else "")
                     + ".")
    if cz8 and az8:
        concl.append(f"On CFD-consistent elastic shapes the champion (design {cz8['id']}) scores {fv.rscore(cz8):.2f} "
                     f"against {fv.rscore(az8):.2f} for the arrow ({100 * (fv.rscore(cz8) / fv.rscore(az8) - 1):+.0f} %). The "
                     "four lock finalists are within a few percent of each other, so their order is not significant; the "
                     "advantage over the arrow is. The study's absolute distances are optimistic by roughly a quarter "
                     "(elastic shapes) plus 15–20 % (wall functions): quote ratios, not metres.")
    wide_best = champs.get("wide")
    if accepted and lw["family"] != w["family"]:
        lw_t = ((lw_scr or {}).get("anchored_trim") or {}).get("5.0")
        n_fam_ok = sum(1 for r in acc.get("final", []) if r["family"] == lw["family"] and r.get("accepted"))
        concl.append(f"The low-fidelity winner ({FAM_NAME[lw['family']]}) "
                     + (f"flies well on its RANS polar ({lw_scr['distance']:.1f} m) but with a {100 * lw_t['sm']:.0f} % RANS "
                        f"margin misses the stability rule" if lw_scr and lw_t and lw_t["sm"] < 0.03 else
                        f"is stable in RANS ({100 * lw_t['sm']:.0f} % margin) and flies {lw_scr['distance']:.1f} m on its "
                        f"RANS polar, but the {FAM_NAME[w['family']]} designs fly further on theirs"
                        if lw_scr and lw_t else "fails the RANS acceptance")
                     + ("; no design of its family passed" if not n_fam_ok and not (lw_t and lw_t["sm"] >= 0.03) else "")
                     + f". The calibrated low-fidelity model ranked the {FAM_NAME[lw['family']]} and "
                       f"{FAM_NAME[w['family']]} families close together and RANS decided between them"
                     + (": the low-fidelity search alone would have crowned a marginally stable airplane."
                        if lw_t is None or lw_t["sm"] < 0.03 else
                        f": the fast model underrates the {FAM_NAME[w['family']]} family, whose RANS polars fly better than "
                        "its low-fidelity tables."))
    wq = cm_story(acc).get("wide") if accepted else None
    if wq and wq["rising"] == wq["n"]:
        concl.append(f"Straight wide wings do not work as unweighted paper gliders: in RANS all {wq['n']} checked designs "
                     f"are statically unstable (Cm rises with α from 0°) although the calibrated fast model gives them "
                     f"{100 * wq['sm_lo']:.0f}–{100 * wq['sm_hi']:.0f} % margin, and the best flies {wq['best_d']:.1f} m on "
                     f"its RANS polar. The fast model is least accurate for this planform, and only RANS showed it.")
    if not wide_best:
        concl.append("No statically stable straight-wing (wide) glider exists in the explored design space: without added "
                     "nose weight the centre of gravity of an unweighted sheet lies too far aft for a straight wing.")
    g_ = (sur.get("gate") or [])
    open_ = [t for t, g1 in zip(["ΔCX", "ΔCY", "ΔCZ", "ΔCl", "ΔCm", "ΔCn"], g_) if g1]
    cal_ = D.get("calib") or {}
    concl += [("The vortex-lattice model with modal aeroelasticity predicts lift and drag well (VLM drag is conservative). "
               "On the corrected (slot-free) surfaces its pitching moment needs no systematic correction: the calibrated "
               f"Cm beats the uncorrected one by only {100 * (1 - cal_['cv']['Cm_corr'] / cal_['cv']['Cm_none']):.0f} % "
               f"for unseen designs (RMS {cal_['cv']['Cm_corr']:.4f}), so only the lift part of the calibration is used. "
               "The remaining Cm scatter is comparable with the static margins designed for, so RANS acceptance stays "
               "necessary." if cal_ and not cal_["cv"]["gate_Cm"] else
               "The vortex-lattice model with modal aeroelasticity predicts lift and drag well (VLM drag is conservative). "
               "Its pitching-moment error is structured: the neutral point lies "
               + (f"{100 * cal_['np_shift']:.0f} % " if cal_ else "a few percent ")
               + "of the chord too far forward, and a six-coefficient calibration removes part of it"
               + (f" (leave-one-design-out Cm RMS {cal_['cv']['Cm_none']:.4f} → {cal_['cv']['Cm_corr']:.4f})" if cal_ else "")
               + ", while a 20-input Gaussian-process correction never passed the quality gate"
               + (f" (it does now for {', '.join(open_)} on the clean data, but is not used)" if open_ else "")
               + ". What remains is still comparable with the static margins designed for, so RANS acceptance stays "
                 "necessary."),
              "The largest remaining uncertainty is structural (effective crease and layer-stack stiffness). The next step is "
              "a real-world calibration: fold the hall of fame, measure mass, CG and tip deflection under load, and fly "
              "repeated throws with a launcher.",
              "The same methodology — parametric manufacturable geometry, cheap physics everywhere, expensive physics "
              "where it matters, an honest gate between them, and an optimiser audited for exploits — transfers directly "
              "to engineering products such as appliances or light aircraft components."]
    bullets(concl)

    # ---------------------------------------------------------------- appendix
    para("Appendix A – Software and reproducibility", H1)
    para("Python 3.12 managed with uv; NumPy, SciPy, Shapely and Triangle (fold geometry and meshing), PyTorch (shell FEM "
         "with automatic differentiation, MLP surrogate, GPU), scikit-learn (Gaussian processes), OpenFOAM Foundation v14 "
         "(RANS, WSL Ubuntu 22.04), PyVista and Matplotlib (visualisation), SQLite (CFD database), Flask (GUI), FFmpeg "
         "(video), ReportLab (this report). Source: github.com/mkusbeci/paperFold.")
    sf = str(S.state.get("seed_from") or "data/study_run4").replace(chr(92), "/").split("paperFold/")[-1]
    sd = escape(str(S.folder.relative_to(ROOT)).replace(chr(92), '/'))
    para(f"<font face='Mono' size='8'>uv run python -m paperfold.study --hours 20 --workers 4 --out {sd} "
         f"--score v2 --seed-from {escape(sf)}<br/>uv run python scripts/rans_acceptance.py --study {sd}<br/>"
         f"uv run python scripts/study_pdf.py --study {sd}</font>")
    para("Appendix B – References", H1)
    for r in ["Ng, B. et al., <i>On the Aerodynamics of Paper Airplanes</i>, AIAA 2009-3958, 2009.",
              "Ismail, N. I. et al., <i>Aerodynamic Performances of Paper Planes</i>, J. Adv. Res. Fluid Mech. Therm. Sci. 77(1), 2021.",
              "Su, X., <i>Aerodynamics of Paper Airplanes: From Basic Physics to Biomimicry Research</i>, Highlights in Science, "
              "Engineering and Technology 119, 2024.",
              "Keane, A. J., Voutchkov, I. I., <i>Surrogate Approaches for Aerodynamic Section Performance Modelling</i>, AIAA Journal.",
              "Bekemeyer, P. et al., <i>Introduction of Applied Aerodynamics Surrogate Modeling Benchmark Cases</i>, AIAA, 2025.",
              "Francés-Belda, V. et al., <i>Towards Aerodynamic Surrogate Modeling Based on β-Variational Autoencoders</i>, "
              "arXiv:2408.04969.",
              "Silva, W., <i>Aeroelasticity</i>, AIAA Aviation 2021 state-of-the-art lecture, NASA Langley.",
              "<i>Introduction: Learning Aeroelasticity</i>, textbook chapter 1 (aeroelasticity fundamentals).",
              "Drela, M., Youngren, H., <i>AVL</i> (control-surface modelling by normal rotation), MIT.",
              "Polhamus, E. C., <i>A Concept of the Vortex Lift of Sharp-Edge Delta Wings Based on a Leading-Edge-Suction "
              "Analogy</i>, NASA TN D-3767, 1966."]:
        story.append(Paragraph(r, BUL, bulletText="–"))

    def on_page(canv, doc):
        canv.saveState()
        canv.setFont(base, 7.5)
        canv.setFillColor(colors.HexColor("#777"))
        if doc.page > 1:
            canv.drawString(2 * cm, 1.2 * cm, "paperFold · the search for the ultimate paper airplane")
            canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
        canv.restoreState()

    doc = Doc(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
              title="The search for the ultimate paper airplane – study report", author="paperFold", subject="paperFold study")
    doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
    return out_pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/study_run5")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    folder = Path(a.study) if Path(a.study).is_absolute() else ROOT / a.study
    S = fv.StudyData(folder)
    out = folder / "report" / "pdf_fig"
    out.mkdir(parents=True, exist_ok=True)
    wp = S.winner["params"]
    t0 = time.time()
    figs, data = {}, {}
    figs["pipeline"] = fig_pipeline(out)
    if not a.fast:
        figs["fold"] = fig_fold_sequence(wp, out)
    r = fig_template(wp, out)
    if r:
        figs["template"] = r[0]
    r = fig_mesh(wp, out)
    if r:
        figs["mesh"], data["mesh_info"] = r
    r = fig_modes(wp, out)
    if r:
        figs["modes"], data["freqs"] = r
    r = fig_deflection(wp, S, out)
    if r:
        figs["deflection"], data["vdiv"] = r
    r = fig_vlm(wp, out)
    if r:
        figs["vlm"], data["vlm"] = r
    figs["polars"] = fig_polars(wp, out)
    r = fig_cfd(wp, out)
    if r:
        files, info = r
        data["cfd"] = dict(info, files=files)
    r = fig_parity(out)
    if r:
        figs["parity"], data["parity"] = r
    r = fig_calib(out)
    if r:
        figs["calib"], data["calib"] = r
    r = fig_layers(wp, out)
    if r:
        figs["layers"], data["layers"] = r
    r = fig_surrogate(out)
    if r:
        figs["surrogate"], data["surrogate"] = r
    r = fig_reasons(S, out)
    if r:
        figs["reasons"], data["reasons"] = r
    r = fig_lineup(S, out)
    if r:
        figs["lineup"], data["marks"] = r
    figs["accept"] = fig_accept(S, out)
    if not a.fast:
        r = fig_flights(S, out)
        if r:
            figs["flights"], data["flights"] = r
    figs["gusts"] = fig_gusts(S, out)
    log(f"figures done in {time.time() - t0:.0f} s")
    promo = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold")) / "final"
    promo.mkdir(parents=True, exist_ok=True)
    pdf = Path(a.out) if a.out else promo / "paperFold_study_report.pdf"
    build_pdf(S, figs, data, pdf)
    (folder / "report" / "pdf_build.log").write_text("\n".join(LOG), encoding="utf-8")
    log("written", pdf, f"{pdf.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

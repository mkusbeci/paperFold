"""Centre of mass / centre of pressure / neutral point review: a side + top view chart per design and a rotating
3D line-up video (same markers as the final video).

    uv run python scripts/render_com_cop.py [--study data/study_run6] [--out <promo>/com_cop_review]

CoM from the folded paper (every facet one layer of 80 g/m^2 paper). Neutral point and centre of pressure from the
RANS-calibrated low-fidelity aero table at 5 m/s (the table the study and the flight simulator use); for designs
with a RANS alpha sweep the RANS neutral point is drawn too. CoP(alpha) = x_cg - Cm c / CL: ahead of the CoM below
the trim angle, on it at trim, behind it above trim when the design is statically stable.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from paperfold.geometry.designs import PRESETS, build, default_params  # noqa: E402
from paperfold.geometry.families import FAMILY_PRESETS  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.web import services as sv  # noqa: E402


def rans_np(design_id, cg_x, c):
    from paperfold.flight.anchor import rans_points
    pts = rans_points(design_id)
    al = [a for a in sorted(pts) if a <= 8.1]
    if len(al) < 3:
        return None
    k = np.polyfit([pts[a]["CL"] for a in al], [pts[a]["Cm"] for a in al], 1)[0]
    return cg_x - k * c


def chart(name, params, out, design_id=None):
    p = sv.full_params(params)
    plane = PaperPlane(build(p))
    tab = sv.get_table(p, True)
    c, cg = float(tab.c), np.asarray(plane.cg, float)
    V3, F = plane.mesh.V3, plane.mesh.F
    L = float(V3[:, 0].max() - V3[:, 0].min())
    tr = tab.trim(5.0, 2.0, 16.0)
    a0 = tr["alpha"] if tr else 8.0
    sm = tr["sm"] if tr else tab.static_margin(a0, 5.0)
    x_np = cg[0] + sm * c
    cops = []
    for a in (a0 - 4.0, a0 - 2.0, a0, a0 + 2.0, a0 + 4.0):
        CL = tab.wind_coeffs(a, 0.0, 5.0)["CL"]
        if CL > 0.02:
            cops.append((cg[0] - tab.coeffs(a, 0.0, 5.0)[4] * c / CL, a))
    x_rans = rans_np(design_id, cg[0], c) if design_id else None
    # layers of paper: every facet is one layer of the sheet in its folded 3D position (mass = area x 80 g/m^2,
    # so a spot with n stacked layers weighs n times a single layer). Layer-count map of the near-horizontal parts
    # and the CoM a single-thickness airplane of the same outline would have.
    from matplotlib.path import Path as MPath
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    eng = plane.engine
    hor, ver = [], []
    for i, f in enumerate(eng.facets):
        if i not in plane.pose.T:
            continue
        M = plane.align @ plane.pose.T[i]
        xy = np.asarray(f.poly.exterior.coords)[:-1]
        P = (np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ M.T)[:, :3]
        nrm = np.cross(P[1] - P[0], P[2] - P[0])
        (hor if abs(nrm[2]) > 0.7 * np.linalg.norm(nrm) else ver).append(P)
    gx = np.linspace(V3[:, 0].min(), V3[:, 0].max(), 360)
    gy = np.linspace(V3[:, 1].min(), V3[:, 1].max(), 300)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.c_[GX.ravel(), GY.ravel()]
    count = np.zeros(len(pts))
    for P in hor:
        count += MPath(P[:, :2]).contains_points(pts)
    count = count.reshape(GX.shape)
    uh = unary_union([Polygon(P[:, :2]).buffer(0) for P in hor])
    uv = unary_union([Polygon(P[:, [0, 2]]).buffer(0) for P in ver]) if ver else None
    a_u = uh.area + (uv.area if uv is not None else 0.0)
    x_single = (uh.centroid.x * uh.area + (uv.centroid.x * uv.area if uv is not None else 0.0)) / a_u
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.6), gridspec_kw={"height_ratios": [1, 1.5]})
    for ax, (i, j), ttl in ((a1, (0, 2), "side view (x aft, z up)"), (a2, (0, 1), "top view (x aft, y right)")):
        if j == 1:      # top view: number of stacked paper layers
            cm_ = plt.get_cmap("YlOrBr", int(count.max()) + 1)
            im = ax.imshow(np.where(count > 0, count, np.nan), extent=(gx[0] * 1e3, gx[-1] * 1e3, gy[0] * 1e3, gy[-1] * 1e3),
                           origin="lower", cmap=cm_, vmin=-0.5, vmax=count.max() + 0.5, interpolation="nearest", zorder=1)
            cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=range(1, int(count.max()) + 1))
            cb.set_label("layers of paper (mass ∝ layers)", fontsize=8)
            ax.add_collection(PolyCollection(V3[F][:, :, [i, j]] * 1e3, facecolor="none", edgecolor="#9b927e", lw=0.15,
                                             zorder=2))
        else:
            ax.add_collection(PolyCollection(V3[F][:, :, [i, j]] * 1e3, facecolor="#e9e2cf", edgecolor="#b9b09a", lw=0.2))
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(ttl, fontsize=10, loc="left")
        y0 = cg[j] * 1e3
        for x, _a in cops:
            ax.plot(x * 1e3, y0, marker="v", ms=9, color="#2ca02c", alpha=0.35 + 0.65 * (abs(_a - a0) < 1e-6), zorder=5)
        ax.plot(x_single * 1e3, y0, "o", ms=12, mfc="none", mec="#777", mew=2, zorder=6,
                label="CoM if the airplane were one layer thick")
        ax.plot(cg[0] * 1e3, y0, "o", ms=13, color="#d62728", mec="k", zorder=6, label="CoM (all folded layers)")
        ax.plot(x_np * 1e3, y0, "o", ms=10, color="white", mec="k", mew=1.5, zorder=6, label="NP (calibrated model)")
        if x_rans is not None:
            ax.plot(x_rans * 1e3, y0, "s", ms=8, color="#1f77b4", mec="k", zorder=6, label="NP (RANS)")
        ax.plot([], [], "v", ms=9, color="#2ca02c", label="CoP at α = trim −4…+4° (solid: trim)")
        ax.set_xlabel("x from the nose [mm]")
    for k, (x, _a) in enumerate(cops):
        if abs(_a - a0) < 1e-6 or k in (0, len(cops) - 1):        # label trim and the extremes only
            a1.annotate(f"{_a:.0f}°", (x * 1e3, cg[2] * 1e3), xytext=(0, -16 - 10 * (k % 2)),
                        textcoords="offset points", ha="center", fontsize=8, color="#2ca02c")
    h, lab = a2.get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, loc="lower center", ncol=4, frameon=False)
    st = "statically STABLE" if sm > 0 else "statically UNSTABLE"
    txt = (f"{name}  ·  {plane.mass * 1e3:.2f} g = one A4 sheet; folds stack up to {int(count.max())} layers, moving the CoM "
           f"{(cg[0] - x_single) * 1e3:+.0f} mm vs a one-layer airplane\nCoM {cg[0] * 1e3:.1f} mm ({100 * (cg[0] - V3[:, 0].min()) / L:.0f} % of length)   "
           f"NP {x_np * 1e3:.1f} mm   margin {100 * sm:+.1f} % of c ({c * 1e3:.0f} mm)   {st}"
           + (f"\ntrim α = {a0:.1f}° at 5 m/s, L/D {tr['LD']:.1f}" if tr else "\nno stable trim at 2–16° (markers at 8°)")
           + (f"   ·   RANS neutral point {x_rans * 1e3:.1f} mm (margin {100 * (x_rans - cg[0]) / c:+.1f} %)" if x_rans else ""))
    fig.suptitle(txt, fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return {"name": name, "cg": cg[0], "np": x_np, "sm": sm, "trim": a0 if tr else None, "rans_np": x_rans}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/study_run6")
    ap.add_argument("--out", default=str(Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold"))
                                         / "com_cop_review"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    acc = json.load(open("data/study_run5/report/acceptance.json"))
    items = [("Nakamura lock (preset)", dict(default_params(), **FAMILY_PRESETS["nakamura"]), None, "#d62728"),
             ("classic arrow (preset)", dict(default_params(), **PRESETS["arrow"]), None, "#1f77b4"),
             ("wide glider (preset)", dict(default_params(), **FAMILY_PRESETS["wide_glider"]), None, "#2ca02c"),
             ("classic 317 (run 5, RANS-swept)", [r for r in acc["final"] if r["id"] == 317][0]["params"], 317, "#9467bd")]
    ev_path = Path(a.study) / "evals.jsonl"
    if ev_path.exists():
        ev = [json.loads(x) for x in ev_path.read_text().splitlines() if x.strip()]
        ok = [e for e in ev if e.get("valid")]
        if ok:
            b = max(ok, key=lambda e: e["score"])
            items.append((f"run-6 best so far ({b['family']}, score {b['score']:.2f})", b["params"], None, "#ff7f0e"))
    for k, (name, prm, did, _) in enumerate(items):
        r = chart(name, prm, out / f"com_cop_{k + 1}_{name.split(' (')[0].replace(' ', '_')}.png", did)
        print(f"{name}: CoM {r['cg'] * 1e3:.1f} mm, NP {r['np'] * 1e3:.1f} mm, margin {100 * r['sm']:+.1f} %"
              + (f", RANS NP {r['rans_np'] * 1e3:.1f} mm" if r["rans_np"] else ""), flush=True)
    # rotating 3D line-up with the final video's markers
    import final_video as fv
    path = out / "com_cop_lineup.mp4"
    fv.FILM = fv.Film(path, 30)
    fv.lineup(fv.FILM, [(n.split(" (")[0], p, col) for n, p, _, col in items], 12.0,
              "Centre of mass and neutral point",
              "coloured sphere: centre of mass = centre of pressure in the trimmed glide · white: neutral point "
              "(RANS-calibrated) · stable when the white point is behind the coloured one")
    fv.FILM.close()
    print("video", path)

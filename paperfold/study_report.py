"""Report for the ultimate-paper-airplane study (stage E): markdown + charts + templates + video."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

FAM_COL = {"classic": "#4fb3ff", "lock": "#ff6b6b", "wide": "#4cd39b"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "font.size": 12, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def _score_text(study) -> str:
    from .study import SCORE
    sc = study.state.get("score", SCORE)
    if sc == "v1":
        return "0.6 mean distance + 0.4 worst distance"
    if sc == "v2":
        return "0.45 mean + 0.25 worst + 0.30 gust distance"
    return ("0.40 mean + 0.20 worst + 0.25 gust + 0.15 disturbed-throw distance; valid designs are also "
            "laterally stable (no lateral mode doubling in < 2 s)")


def charts(study, out: Path):
    import matplotlib.pyplot as _p
    saved = dict(_p.rcParams)
    try:
        return _charts(study, out)
    finally:                      # do not leak the white report style into other renderers
        _p.rcParams.update(saved)


def _charts(study, out: Path):
    plt = _plt()
    ev = [e for e in study.evals if "score" in e]
    files = {}
    # 1 score distribution per family
    fig, ax = plt.subplots(figsize=(9, 5))
    for fam, col in FAM_COL.items():
        s = [e["score"] for e in ev if e.get("family") == fam and e.get("valid")]
        if s:
            ax.hist(s, bins=30, alpha=0.55, color=col, label=f"{fam} (n={len(s)} valid)")
    ax.set_xlabel(_score_text(study) + " [m]")
    ax.set_ylabel("designs")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "score_hist.png", dpi=130); plt.close(fig)
    files["hist"] = "score_hist.png"
    # 2 distance vs time aloft
    fig, ax = plt.subplots(figsize=(9, 6))
    for fam, col in FAM_COL.items():
        sel = [e for e in ev if e.get("family") == fam and e.get("valid")]
        ax.scatter([e["distance"] for e in sel], [e["time"] for e in sel], s=12, color=col, alpha=0.6, label=fam)
    hof = study.best(10)
    ax.scatter([e["distance"] for e in hof], [e["time"] for e in hof], s=90, facecolor="none", edgecolor="k", label="hall of fame")
    ax.set_xlabel("mean distance of 3 throws [m]"); ax.set_ylabel("mean time aloft [s]"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "distance_time.png", dpi=130); plt.close(fig)
    files["scatter"] = "distance_time.png"
    # 3 progress
    fig, ax = plt.subplots(figsize=(9, 4.5))
    best = -1
    xs, ys = [], []
    for i, e in enumerate(ev):
        best = max(best, e["score"])
        xs.append(i); ys.append(best)
    ax.plot(xs, ys, lw=2.5, color="#ff8c00")
    stage_starts = {}
    for i, e in enumerate(ev):
        stage_starts.setdefault(e.get("tag", "?")[0], i)
    for st, i in stage_starts.items():
        ax.axvline(i, color="gray", ls="--", lw=0.8); ax.text(i, ys[-1] * 0.05, f" {st}", color="gray")
    ax.set_xlabel("evaluation"); ax.set_ylabel("best score so far [m]")
    fig.tight_layout(); fig.savefig(out / "progress.png", dpi=130); plt.close(fig)
    files["progress"] = "progress.png"
    # 4 RANS verification
    from .surrogate import db
    runs = [r for r in db.runs("done") if r.get("batch") == "study_verify" and r["cfd"] and r["lofi"]]
    if runs:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5))
        a1.scatter([r["lofi"]["CL"] for r in runs], [r["cfd"]["CL"] for r in runs], s=25)
        lim = [min(r["lofi"]["CL"] for r in runs) - 0.05, max(r["lofi"]["CL"] for r in runs) + 0.05]
        a1.plot(lim, lim, "k--", lw=1); a1.set_xlabel("CL elastic VLM"); a1.set_ylabel("CL RANS"); a1.set_title("lift")
        a2.scatter([r["lofi"]["Cm"] for r in runs], [r["cfd"]["Cm"] for r in runs], s=25, color="#ff6b6b")
        lim = [min(r["lofi"]["Cm"] for r in runs) - 0.01, max(r["lofi"]["Cm"] for r in runs) + 0.01]
        a2.plot(lim, lim, "k--", lw=1); a2.set_xlabel("Cm elastic VLM"); a2.set_ylabel("Cm RANS"); a2.set_title("pitching moment")
        fig.suptitle(f"RANS verification of the hall of fame ({len(runs)} runs)")
        fig.tight_layout(); fig.savefig(out / "rans_verify.png", dpi=130); plt.close(fig)
        files["rans"] = "rans_verify.png"
    return files


def write_report(study, make_video: bool = True) -> Path:
    out = Path(study.state_path).parent / "report"
    out.mkdir(parents=True, exist_ok=True)
    files = charts(study, out)
    ev = study.evals
    # final ranking: stage D (surrogate + gusts) where available, else best score
    D = {json.dumps(e["params"], sort_keys=True): e for e in ev if e.get("tag") == "D" and e.get("valid")}
    hof = study.best(10)
    for e in hof:
        d = D.get(json.dumps(e["params"], sort_keys=True))
        e["final"] = d["score"] if d else e["score"]
        e["gust_mean"] = d.get("gust_mean") if d else None
    hof.sort(key=lambda e: -e["final"])
    # templates + 3D renders
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        import workflow_video_v2 as w2
        import imageio.v2 as imageio
        for k, e in enumerate(hof[:5]):
            img = w2.crease_figure(e["params"], f"#{k + 1} ({e['family']})")
            imageio.imwrite(out / f"template_{k + 1}.png", img)
    except Exception as ex:
        print("template rendering failed:", ex)
    fc = study.state.get("final_calib")
    lines = ["# The search for the ultimate paper airplane", "",
             f"Study finished {time.strftime('%Y-%m-%d %H:%M')} · {len(ev)} evaluations · "
             f"{sum(1 for e in ev if e.get('valid'))} valid designs.", "",
             f"Score = {_score_text(study)}; three standard throws from 1.8 m "
             "(6.5 m/s at 3°, 5 m/s at 0°, 8 m/s at 6°), gusts: σ = 0.4 m/s, 3 realisations. Low-fidelity physics (elastic VLM + 6-DOF); "
             + ("no RANS verification in this study (--no-cfd); " if getattr(study, "no_cfd", False) else
                "hall-of-fame designs verified with RANS; ")
             + "final ranking with gust robustness (σ = 0.4 m/s)." + (
                 f" Scores ranked with the final RANS calibration {fc} (stages R/B2/D re-scored the designs found "
                 "with earlier calibrations)." if fc else ""), "", "## Families", "",
             "| family | evaluated | valid | best score | best distance |", "|---|---|---|---|---|"]
    for fam in ("classic", "lock", "wide"):
        f = [e for e in ev if e.get("family") == fam]
        v = [e for e in f if e.get("valid")]
        vf = [e for e in v if fc is None or e.get("calibration") == fc]
        b = max(vf, key=lambda e: e["score"]) if vf else None
        lines.append(f"| {fam} | {len(f)} | {len(v)} ({100 * len(v) / max(1, len(f)):.0f} %) | "
                     f"{b['score']:.2f} | {b['distance']:.2f} m |" if b else f"| {fam} | {len(f)} | 0 | - | - |")
    lines += ["", "## Hall of fame", "",
              "| # | family | final score | mean dist | worst | time aloft | gusts | trim α | span | length | sheet |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in enumerate(hof):
        lines.append(f"| {k + 1} | {e['family']} | {e['final']:.2f} | {e['distance']:.2f} m | {e['worst']:.2f} m | "
                     f"{e['time']:.2f} s | {e['gust_mean'] or float('nan'):.2f} m | {e.get('trim_alpha') or float('nan'):.1f}° | "
                     f"{e['span'] * 1e3:.0f} mm | {e['length'] * 1e3:.0f} mm | "
                     f"{'landscape' if e['params'].get('landscape', 0) >= 0.5 else 'portrait'} |")
    lines += ["", "### Winner parameters", "", "```json", json.dumps(hof[0]["params"], indent=1), "```", ""]
    for key, title in (("progress", "Progress"), ("hist", "Score distribution"), ("scatter", "Distance vs time aloft"),
                       ("rans", "RANS verification")):
        if key in files:
            lines += [f"## {title}", "", f"![{title}]({files[key]})", ""]
    lines += ["## Templates", ""] + [f"![template {k + 1}](template_{k + 1}.png)" for k in range(min(5, len(hof)))]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "hall_of_fame.json").write_text(json.dumps(hof, indent=1, default=float))
    # promo copy + video
    sub = Path(study.state_path).parent.name
    promo = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold")) / sub
    promo.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        shutil.copy(f, promo / f.name)
    if make_video:
        try:
            from .geometry.designs import PRESETS, default_params
            import workflow_video_v2 as w2
            from make_workflow_video import Video, card
            from .optimize import LAUNCH
            cols = ["#ffb547", "#4fb3ff", "#4cd39b", "#c792ea"]
            designs = [("arrow (preset)", dict(default_params(), **PRESETS["arrow"]), "#ff6b6b")] + \
                      [(f"#{k + 1} {e['family']}", e["params"], cols[k]) for k, e in enumerate(hof[:4])]
            v = Video(promo / f"paperfold_ultimate_study_{int(time.time())}.mp4", 30)
            v.add(card("The ultimate paper airplane", f"{len(ev)} designs explored · 3 families"
                       + ("" if getattr(study, "no_cfd", False) else " · RANS-verified")), 90)
            w2.lineup(v, [(n, p, c) for n, p, c in designs], 7.0, "Hall of fame vs the arrow preset", "dots: centre of gravity")
            w2.chapter_flight(v, designs, LAUNCH, slow=0.5)
            v.close()
        except Exception as ex:
            print("video failed:", ex)
    return out / "report.md"

"""Promo material from the (running or finished) ultimate-airplane study.

Outputs to <promo>/study_promo_<timestamp>/:
  paperfold_ultimate_<ts>.mp4          16:9 1080p (~75 s)
  paperfold_ultimate_<ts>_square.mp4   1080x1080 LinkedIn cut
  infographic.png                      1080x1350 portrait
  hall_of_fame_lineup.png              3D line-up still
  template_<family>.png                printable crease templates of the champions
  score_hist.png, distance_time.png, progress.png
  champions.json                       parameters + scores

    uv run python scripts/promo_study.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_workflow_video as mv  # noqa: E402
import workflow_video_v2 as w2  # noqa: E402
from make_workflow_video import ACC2, H, W, Video, card, fig_img, plt, pv  # noqa: E402

from paperfold.geometry.designs import PRESETS, default_params
from paperfold.optimize import LAUNCH

ROOT = Path(__file__).resolve().parents[1]
FAM_COL = {"classic": "#4fb3ff", "lock": "#ff6b6b", "wide": "#4cd39b"}
FAM_NAME = {"classic": "Arrow-type", "lock": "Nakamura lock", "wide": "Wide glider"}


def load_evals():
    ev = []
    for line in (ROOT / "data" / "study_run4" / "evals.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ev.append(json.loads(line))
    return ev


def champions(ev):
    out = {}
    for fam in ("classic", "lock", "wide"):
        ok = [e for e in ev if e.get("family") == fam and e.get("valid")]
        if ok:
            out[fam] = max(ok, key=lambda e: e["score"])
    return out


def infographic(ev, champs, base_score, out):
    plt.rcParams.update({"font.size": 16})
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100)
    fig.text(0.5, 0.955, "The search for the ultimate", ha="center", fontsize=40, weight="bold", color="#dde6ee")
    fig.text(0.5, 0.915, "paper airplane", ha="center", fontsize=40, weight="bold", color=ACC2)
    n = len(ev)
    nv = sum(1 for e in ev if e.get("valid"))
    stats = [(f"{n:,}", "designs folded &\nflown in simulation"), (f"{nv:,}", "valid one-sheet\nairplanes"),
             ("3", "airplane families"), ("1", "sheet of A4, no glue,\n<= 3 cuts")]
    for k, (big, small) in enumerate(stats):
        x = 0.14 + k * 0.24
        fig.text(x, 0.84, big, ha="center", fontsize=34, weight="bold", color=ACC2)
        fig.text(x, 0.80, small, ha="center", va="top", fontsize=13, color="#8b9bab")
    ax = fig.add_axes([0.10, 0.47, 0.82, 0.25])
    for fam, col in FAM_COL.items():
        s = [e["score"] for e in ev if e.get("family") == fam and e.get("valid")]
        if s:
            ax.hist(s, bins=40, alpha=0.6, color=col, label=FAM_NAME[fam])
    ax.axvline(base_score, color="white", ls="--", lw=1.5)
    ax.text(base_score, ax.get_ylim()[1] * 0.92, " classic arrow", color="white", fontsize=12)
    ax.set_xlabel("score: 0.6 × mean + 0.4 × worst distance of 3 throws [m]")
    ax.set_ylabel("designs")
    ax.legend(facecolor="#161d25", edgecolor="#2a3644")
    ax2 = fig.add_axes([0.27, 0.12, 0.65, 0.25])
    names = ["classic arrow"] + [FAM_NAME[f] for f in champs]
    vals = [base_score] + [champs[f]["score"] for f in champs]
    cols = ["#8b9bab"] + [FAM_COL[f] for f in champs]
    bars = ax2.barh(names[::-1], vals[::-1], color=cols[::-1])
    for b, v in zip(bars, vals[::-1]):
        ax2.text(v + 0.1, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=15, color="#dde6ee")
    ax2.set_xlabel("best score per family [m]")
    ax2.set_xlim(0, max(vals) * 1.15)
    fig.text(0.5, 0.05, "fold engine · vortex lattice + paper-shell aeroelasticity · 6-DOF flight · OpenFOAM RANS checks",
             ha="center", fontsize=12, color="#8b9bab")
    fig.text(0.5, 0.025, "simulation results, pre-RANS-verification · paperFold", ha="center", fontsize=11, color="#5d6b78")
    img = fig_img(fig)
    import imageio.v2 as imageio
    imageio.imwrite(out / "infographic.png", img)


def lineup_still(items, path):
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#1a2028", top="#45566a")
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    n = len(items)
    for k, (label, params, color) in enumerate(items):
        p = PaperPlane(build(params))
        off = np.array([0, (k - (n - 1) / 2) * 0.24, 0])
        c0 = p.mesh.V3.mean(0)
        m = pv.PolyData(p.mesh.V3 - c0 + off, np.c_[np.full(len(p.mesh.F), 3), p.mesh.F].ravel())
        pl.add_mesh(m, color="#fbf8ef", specular=0.25, show_edges=True, edge_color="#d8d2c4", line_width=0.3)
        pl.add_mesh(pv.Sphere(radius=0.004, center=p.cg - c0 + off), color=color)
        pl.add_point_labels([[0.0, off[1], 0.075]], [label], font_size=24, text_color=color, shape=None,
                            show_points=False, always_visible=True)
    R = 0.35 + 0.22 * n
    pl.camera_position = [(-R * np.cos(0.95), -R * np.sin(0.95), 0.38 * R), (0, 0, 0), (0, 0, 1)]
    pl.add_text("paperFold · hall of fame (dots: centre of gravity)", position="upper_left", font_size=16, color="white")
    pl.screenshot(str(path))
    pl.close()


def main():
    ev = load_evals()
    champs = champions(ev)
    base = dict(default_params(), **PRESETS["arrow"])
    from paperfold.study import evaluate
    base_eval = evaluate(base)
    ts = int(time.time())
    out = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold")) / f"study_promo_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "champions.json").write_text(json.dumps({"arrow": base_eval, **champs}, indent=1, default=float))
    print("champions:", {f: round(e["score"], 2) for f, e in champs.items()}, "arrow", round(base_eval["score"], 2), flush=True)

    # stills
    infographic(ev, champs, base_eval["score"], out)
    import imageio.v2 as imageio
    for fam, e in champs.items():
        imageio.imwrite(out / f"template_{fam}.png", w2.crease_figure(e["params"], f"{FAM_NAME[fam]} champion"))
    items = [("classic arrow", base, "#8b9bab")] + [(FAM_NAME[f], e["params"], FAM_COL[f]) for f, e in champs.items()]
    lineup_still(items, out / "hall_of_fame_lineup.png")
    try:
        from paperfold.study import Study
        from paperfold.study_report import charts

        class _S:  # minimal stand-in for chart generation
            pass
        s = _S()
        s.evals = ev
        s.best = lambda n=10, family=None, tag_prefix=None: sorted(
            [e for e in ev if e.get("valid") and (family is None or e.get("family") == family)], key=lambda e: -e["score"])[:n]
        charts(s, out)
    except Exception as ex:
        print("charts failed:", ex)
    print("stills done", flush=True)

    # video
    path = out / f"paperfold_ultimate_{ts}.mp4"
    v = Video(path, 30)
    n, nv = len(ev), sum(1 for e in ev if e.get("valid"))
    v.add(card("The ultimate paper airplane?", "one sheet of A4 · no glue · at most 3 cuts"), 45)
    v.fade_from(card(f"{n:,} designs folded and flown", f"{nv:,} valid airplanes · 3 families · vortex lattice + paper "
                                                         f"aeroelasticity + 6-DOF flight"), 0.6)
    v.hold(2.5)
    v.fade_from(card("Three families", "arrow-type darts  ·  Nakamura locks  ·  wide gliders"), 0.5)
    v.hold(1.2)
    w2.lineup(v, items, 7.0, "Hall of fame", "best of each family vs the classic arrow (dots: centre of gravity)")
    best_fam = max(champs, key=lambda f: champs[f]["score"])
    v.fade_from(card(f"Folding the champion: {FAM_NAME[best_fam]}", f"score {champs[best_fam]['score']:.1f} m vs "
                                                                     f"{base_eval['score']:.1f} m for the classic arrow"), 0.5)
    v.hold(1.5)
    mv.chapter_fold(v, champs[best_fam]["params"], f"{FAM_NAME[best_fam]} champion", title="Folding the champion")
    v.fade_from(w2.crease_figure(champs[best_fam]["params"], f"{FAM_NAME[best_fam]} champion"), 0.6)
    v.hold(3.0)
    v.fade_from(card("Same throw for everyone", f"{LAUNCH['speed']} m/s at {LAUNCH['pitch']:.0f} deg from "
                                                f"{LAUNCH['height']} m · half speed"), 0.5)
    v.hold(1.5)
    flights = w2.chapter_flight(v, items, LAUNCH, slow=0.5, prefix="")
    st = {nme: d["stats"] for nme, d, _ in flights}
    gain = st[FAM_NAME[best_fam]]["distance"] / max(st["classic arrow"]["distance"], 1e-6) - 1
    v.fade_from(card(f"{FAM_NAME[best_fam]}: {st[FAM_NAME[best_fam]]['distance']:.1f} m",
                     f"{100 * gain:+.0f} % vs the classic arrow ({st['classic arrow']['distance']:.1f} m) on the same throw · "
                     "next: OpenFOAM RANS verification"), 0.6)
    v.hold(4.0)
    v.fade_from(card("paperFold", "github.com/mkusbeci/paperFold"), 0.6)
    v.hold(2.5)
    v.close()
    sq = out / f"paperfold_ultimate_{ts}_square.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-vf",
                    "scale=1080:-2,pad=1080:1080:0:(1080-ih)/2:color=0x0f1419", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", str(sq)], check=False)
    print("saved", out, v.n, "frames", flush=True)


if __name__ == "__main__":
    main()

"""Short review videos ("checks") rendered while a long study runs, for the author to comment on.

    .venv/Scripts/python scripts/check_videos.py slot                       # the centre-line slot fix (old vs new)
    .venv/Scripts/python scripts/check_videos.py calib                      # RANS calibration on the corrected surface
    .venv/Scripts/python scripts/check_videos.py watch --study data/study_run7   # render milestones as they happen

``watch`` renders, once each: ``calib`` when the run-7 calibration sweeps are done; a progress video (fold of the
current leader of every family + the search charts, ``final_video.py`` chapters) after stage B and after stage D;
the RANS-acceptance chapter when acceptance.json exists; then the complete draft video. Output:
``<promo>/checks/NN_<name>.mp4`` with a ``.txt`` note of what to look at.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PROMO = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold"))
CHECKS = PROMO / "checks"
ARCHIVE = PROMO / "archive" / "human_in_the_loop" / "06_run7_review_checks"   # checks are kept for later posts
PY = sys.executable


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def note(name, text):
    """Write the review note and archive the check (video + note) for later use."""
    import shutil
    CHECKS.mkdir(parents=True, exist_ok=True)
    (CHECKS / f"{name}.txt").write_text(text.strip() + "\n", encoding="utf-8")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for ext in (".mp4", ".txt"):
        if (CHECKS / f"{name}{ext}").exists():
            shutil.copy2(CHECKS / f"{name}{ext}", ARCHIVE / f"{name}{ext}")


# ------------------------------------------------------------------------------------------------ slot
def _lattices(params):
    import paperfold.aero.panels as pn
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    from paperfold.web.services import full_params
    plane = PaperPlane(build(full_params(params)))
    S = pn.envelope_surfaces(plane)
    fix = pn._edge_line
    pn._edge_line = lambda *a, **k: None
    old = pn.lattice(S)
    pn._edge_line = fix
    return plane, old, pn.lattice(S)


def _quads(P):
    import pyvista as pv
    return pv.PolyData(P.reshape(-1, 3), np.c_[np.full(len(P), 4), np.arange(4 * len(P)).reshape(-1, 4)].ravel())


def render_slot(name="01_slot_fix"):
    import final_video as fv
    import pyvista as pv
    from paperfold.flight.anchor import rans_points
    from paperfold.surrogate import db
    W, H = fv.W, fv.H
    ids = {int(k): v for k, v in json.loads((ROOT / "data" / "rootfix_ids.json").read_text()).items()}
    CHECKS.mkdir(parents=True, exist_ok=True)
    f = fv.Film(CHECKS / f"{name}.mp4", 30)
    fv.FILM = f
    f.raw(fv.ov.card(W, H, "Check 1 · the centre-line slot", "found by the author in the final video  ·  "
                     "a meshing error shared by the vortex lattice and the CFD surface", 0,
                     foot="left: before the fix (run 6)  ·  right: fixed"), 1)
    f.hold(3.0)
    # (a) lattice old vs new
    for did, label in ((458, "run-6 champion (Nakamura lock 458)"), (4, "classic arrow")):
        plane, old, new = _lattices(db.get_design(did)["params"])
        pl = pv.Plotter(off_screen=True, window_size=(W, H), shape=(1, 2), border=False)
        for k, lat in enumerate((old, new)):
            pl.subplot(0, k)
            pl.set_background("#0a0e12", top="#1c2530")
            hz = np.abs(lat.n[:, 2]) > 0.5
            pl.add_mesh(_quads(lat.P[hz]), color="#f3efe3", show_edges=True, edge_color="#203040", line_width=0.6)
            if (~hz).any():
                pl.add_mesh(_quads(lat.P[~hz]), color="#9fb3c8", show_edges=True, edge_color="#203040", line_width=0.6)
        A = [sum(lat.area[np.abs(lat.n[:, 2]) > 0.5]) for lat in (old, new)]
        c = plane.mesh.V3.mean(0)
        nfr = 8 * 30
        for i in range(nfr):
            a = -2.4 + 1.6 * i / nfr
            cam = [(c[0] + 0.34 * np.cos(a), c[1] + 0.34 * np.sin(a), c[2] + 0.30), tuple(c), (0, 0, 1)]
            for k in range(2):
                pl.subplot(0, k)
                pl.camera_position = cam
            f.caption(f"Vortex lattice = CFD surface · {label}",
                      f"left: before, wing panels cover {100 * A[0] / A[1]:.0f} % of the wing  ·  right: fixed, 100 %",
                      "the root strip was cut along a short piece only: a wedge-shaped slot along the centre line")
            img = fv.shot(pl)
            f.add(img) if i else f.fade_to(img, 0.4, overlay=True)
        pl.close()
    # (b) CFD surfaces at 12 deg: old run vs new run
    old_r = db.q("select * from cfd_runs where design_id=458 and alpha=12 and V=5 and beta=0", one=True)
    new_r = db.q("select * from cfd_runs where design_id=? and alpha=12 and V=5 and beta=0 and status='done'",
                 (ids[458],), one=True)
    if old_r and new_r:
        pl = pv.Plotter(off_screen=True, window_size=(W, H), shape=(1, 2), border=False)
        cps = []
        for k, r in enumerate((old_r, new_r)):
            case = Path(r["case_dir"])
            V = json.loads((case / "case.json").read_text())["case"]["V"]
            paper = pv.read(str(sorted(case.glob("VTK/paper/*.vtk"))[-1])).cell_data_to_point_data()
            paper["Cp"] = paper["p"] / (0.5 * V ** 2)
            pl.subplot(0, k)
            pl.set_background("#070b10", top="#1c2836")
            pl.add_mesh(paper, scalars="Cp", cmap="coolwarm", clim=(-1.2, 0.6), show_scalar_bar=False)
            cps.append(db.loads(r["cfd"]))
        c = np.array([0.09, 0.0, 0.01])
        nfr = 8 * 30
        for i in range(nfr):
            a = -2.2 + 1.4 * i / nfr
            cam = [(c[0] + 0.32 * np.cos(a), c[1] + 0.32 * np.sin(a), c[2] + 0.24), tuple(c), (0, 0, 1)]
            for k in range(2):
                pl.subplot(0, k)
                pl.camera_position = cam
            f.caption("RANS surface pressure at α = 12°, 5 m/s (champion 458)",
                      f"left: with the slot, Cm {cps[0]['Cm']:+.4f} (nose-down)  ·  right: closed root, "
                      f"Cm {cps[1]['Cm']:+.4f} (nose-up)",
                      "colour: pressure coefficient Cp  ·  same design, same mesh settings, only the root closed")
            img = fv.shot(pl)
            f.add(img) if i else f.fade_to(img, 0.4, overlay=True)
        pl.close()
    # (c) RANS polars old vs new
    fig = fv.new_fig()
    axs = [fig.add_axes([0.07 + 0.48 * i, 0.21, 0.40, fv.TOP - 0.25]) for i in range(2)]
    for did, lab, col in ((458, "champion 458 (lock)", "#ff6b6b"), (4, "arrow", "#4fb3ff")):
        for st, ls, d_ in (("with slot", "--", did), ("closed root", "-", ids[did])):
            q = "select alpha, cfd from cfd_runs where design_id=? and V=5 and beta=0 and aeroelastic=1 and status=? order by alpha"
            rows = db.q(q, (d_, "slot" if st == "with slot" else "done"))
            if not rows:
                continue
            al = [r["alpha"] for r in rows]
            cf = [db.loads(r["cfd"]) for r in rows]
            axs[0].plot(al, [x["CL"] for x in cf], ls, color=col, lw=3, marker="o", label=f"{lab}, {st}")
            axs[1].plot(al, [x["Cm"] for x in cf], ls, color=col, lw=3, marker="o", label=f"{lab}, {st}")
    for ax_, yl in zip(axs, ("lift coefficient CL", "Cm about the CG")):
        ax_.set_xlabel("angle of attack α [°]")
        ax_.set_ylabel(yl)
    axs[1].axhline(0, color="#8b9bab", lw=1)
    axs[0].legend(facecolor="#161d25", fontsize=14, loc="upper left")
    rc = json.loads((ROOT / "data" / "rootfix_check.json").read_text()) if (ROOT / "data" / "rootfix_check.json").exists() else {}
    ch = rc.get(str(ids[458]), {})
    ar = rc.get(str(ids[4]), {})
    f.caption("RANS polars at 5 m/s: with the slot vs closed root",
              "falling Cm = statically stable  ·  champion 458 with the root closed: Cm rises from 4° to 16°, no stable "
              "trim" + (f"  ·  flies {ch['distance']:.1f} m on its RANS polar (was 14.7 m)" if ch.get("distance") else ""),
              (f"arrow: {ar['distance']:.1f} m on its corrected polar (was 9.1 m)  ·  " if ar.get("distance") else "")
              + "404 of 471 RANS runs set aside  ·  run 7 re-runs calibration, study and acceptance")
    f.fade_to(fv.fig_img(fig), 0.5, overlay=True)
    f.hold(9.0)
    # (d) how many designs had the slot
    cov = json.loads((ROOT / "data" / "slot_coverage.json").read_text()) if (ROOT / "data" / "slot_coverage.json").exists() else {}
    if cov:
        fig = fv.new_fig()
        ax = fig.add_axes([0.08, 0.21, 0.86, fv.TOP - 0.25])
        fam = {}
        for k, v in cov.items():
            d = db.get_design(int(k))
            fam.setdefault((d["params"].get("family") or "classic"), []).append(100 * v)
        bins = np.linspace(50, 101, 52)
        for fm, vs in fam.items():
            ax.hist(vs, bins=bins, alpha=0.75, color=fv.FAM_COL[fm], label=f"{fv.FAM_NAME[fm]} ({len(vs)} designs)")
        ax.axvline(99.5, color="white", ls="--", lw=1.5)
        ax.set_xlabel("old lattice: share of the wing covered by panels [%]")
        ax.set_ylabel("designs with RANS runs")
        ax.legend(facecolor="#161d25", loc="upper left")
        f.caption("Which RANS runs had the slot", "every design with RANS runs, meshed the old way  ·  runs of designs "
                  "below 99.5 % (dashed) were set aside", "run 6's best classic designs were barely affected, but most designs with "
                  "RANS runs were: classic ~93 %, wide 92–97 %, lock down to 55 %")
        f.fade_to(fv.fig_img(fig), 0.5, overlay=True)
        f.hold(7.0)
    f.close()
    note(name, """
Check 1: the centre-line slot (found by you in the final video).
1. Lattice before / after for the run-6 champion and the arrow: is the root closed, any new gaps or overlaps?
2. RANS surface pressure of champion 458 at 12 deg with the slot (left) and with the closed root (right).
3. RANS CL / Cm polars with and without the slot: 458 loses its stability, the arrow barely changes.
4. Old-lattice coverage of every design with RANS runs (runs below 99.5 % were set aside).
""")
    log(f"saved {CHECKS / (name + '.mp4')} ({f.t:.0f} s)")


# ------------------------------------------------------------------------------------------------ calib
def render_calib(name="02_calibration"):
    import final_video as fv
    from paperfold.surrogate import calib
    W, H = fv.W, fv.H
    s = calib.samples()
    rec = json.loads(calib._path().read_text())
    CHECKS.mkdir(parents=True, exist_ok=True)
    f = fv.Film(CHECKS / f"{name}.mp4", 30)
    fv.FILM = f
    cv = rec["cv"]
    f.raw(fv.ov.card(W, H, "Check 2 · RANS calibration on the corrected surface",
                     f"{rec['designs']} designs, {rec['n']} RANS points at 5 m/s, 0–16°  ·  version {rec['version']}", 0,
                     foot=f"leave-one-design-out RMSE  Cm {cv['Cm_corr']:.4f} vs {cv['Cm_none']:.4f} uncorrected "
                          f"(gate {'passed' if cv['gate_Cm'] else 'closed'})  ·  CL {cv['CL_corr']:.3f} vs "
                          f"{cv['CL_none']:.3f} (gate {'passed' if cv['gate_CL'] else 'closed'})"), 1)
    f.hold(4.0)
    fig = fv.new_fig()
    axs = [fig.add_axes([0.07 + 0.48 * i, 0.21, 0.40, fv.TOP - 0.25]) for i in range(2)]
    c = rec["coef"]
    AR = np.array([x["AR"] for x in s])
    dcm, dcl = calib.predict(c, AR, np.array([x["CL_v"] for x in s]))
    fams = {}
    from paperfold.surrogate import db
    for x in s:
        fams.setdefault(x["design"], (db.get_design(x["design"])["params"].get("family") or "classic"))
    for fm in ("classic", "lock", "wide"):
        m = np.array([fams[x["design"]] == fm for x in s])
        if not m.any():
            continue
        cmv = np.array([x["Cm_v"] for x in s])[m]
        cmr = np.array([x["Cm_r"] for x in s])[m]
        axs[0].scatter(cmr, cmv, s=40, color=fv.FAM_COL[fm], alpha=0.8, label=f"{fv.FAM_NAME[fm]}")
        axs[1].scatter(cmr, cmv + dcm[m], s=40, color=fv.FAM_COL[fm], alpha=0.8)
    for ax_, t in zip(axs, ("VLM, uncorrected", "VLM + calibration")):
        lim = [-0.08, 0.08]
        ax_.plot(lim, lim, color="#8b9bab", lw=1)
        ax_.set_xlim(lim)
        ax_.set_ylim(lim)
        ax_.set_xlabel("RANS Cm about the CG")
        ax_.set_ylabel(f"{t}: Cm")
    axs[0].legend(facecolor="#161d25", loc="upper left")
    np_shift = [100 * calib.static_margin_shift(c, a) for a in (1.5, 2.0, 3.0)]
    f.caption("Pitching moment: VLM vs RANS, every calibration point",
              "dCm = a0 + a1·AR + (b0 + b1·AR)·CL  ·  implied VLM neutral-point error at AR 1.5 / 2 / 3: "
              + " / ".join(f"{v:+.1f} %" for v in np_shift) + " of the chord",
              "run 6 (with the slot): Cm 0.0143 vs 0.0190, NP 3.1 % c too far forward at AR 2")
    f.fade_to(fv.fig_img(fig), 0.5, overlay=True)
    f.hold(9.0)
    # Cm(alpha) per family of the re-swept designs
    fig = fv.new_fig()
    axs = [fig.add_axes([0.06 + 0.32 * i, 0.21, 0.26, fv.TOP - 0.25]) for i in range(3)]
    by = {}
    for x in s:
        by.setdefault(x["design"], []).append(x)
    for d, xs in by.items():
        fm = fams[d]
        xs.sort(key=lambda x: x["alpha"])
        k = ("classic", "lock", "wide").index(fm)
        axs[k].plot([x["alpha"] for x in xs], [x["Cm_r"] for x in xs], "-o", color=fv.FAM_COL[fm], lw=1.5, ms=4, alpha=0.8)
    for k, fm in enumerate(("classic", "lock", "wide")):
        axs[k].axhline(0, color="#8b9bab", lw=1)
        axs[k].set_xlabel("α [°]")
        axs[k].set_ylabel(f"{fv.FAM_NAME[fm]}: RANS Cm" if k == 0 else fv.FAM_NAME[fm] + ": RANS Cm")
    f.caption("RANS Cm about the CG per family, corrected surfaces",
              "falling with α = statically stable  ·  the starting point of run 7's search",
              "one line per calibration design (5 m/s, β = 0)")
    f.fade_to(fv.fig_img(fig), 0.5, overlay=True)
    f.hold(9.0)
    f.close()
    note(name, f"""
Check 2: the RANS calibration of the VLM, refitted on corrected (slot-free) CFD surfaces.
{rec['designs']} designs, {rec['n']} points. Cm LOO RMSE {cv['Cm_corr']:.4f} vs {cv['Cm_none']:.4f} uncorrected,
CL {cv['CL_corr']:.3f} vs {cv['CL_none']:.3f}. Look at: does the correction pull the points onto the diagonal for all
three families, and how stable are the lock / wide designs in RANS now that the root is closed?
""")
    log(f"saved {CHECKS / (name + '.mp4')} ({f.t:.0f} s)")


# ------------------------------------------------------------------------------------------------ watch
def final_video(study, chapters, name, text):
    CHECKS.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "final_video.py"), "--study", study, "--chapters", chapters,
           "--out-dir", str(CHECKS), "--name", name]
    log("render " + " ".join(cmd[2:]))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        log(f"{name} failed: {r.stderr[-1500:]}")
        raise SystemExit(f"check {name} failed - fix and restart the watcher")
    note(name, text)
    log(f"saved {name}")
    return True


def watch(study):
    sd = ROOT / study
    done = set(p.stem for p in CHECKS.glob("*.mp4")) if CHECKS.exists() else set()

    def stage():
        try:
            return json.loads((sd / "state.json").read_text()).get("stage")
        except Exception:  # noqa: BLE001
            return None
    order = ["A", "B", "C", "R", "B2", "D", "E", "done"]
    while True:
        st = stage()
        if "02_calibration" not in done and (sd / ".done_prep").exists():
            try:
                render_calib()
            except Exception as e:  # noqa: BLE001
                log(f"calib check failed: {e}")
                raise SystemExit("calibration check failed - fix and restart the watcher")
            done.add("02_calibration")
        if "03_progress_after_B" not in done and st in order and order.index(st) >= order.index("C"):
            final_video(study, "1,6", "03_progress_after_B", """
Check 3: the search after stages A and B (low fidelity, calibration from the start of run 7).
Chapter 1 folds the current leader step by step - please check paper integrity and every fold.
Chapter 6 shows the search: scores per family, convergence, the leaders.""")
            done.add("03_progress_after_B")
        if "04_progress_final_lofi" not in done and st in ("E", "done"):
            final_video(study, "1,5,6", "04_progress_final_lofi", """
Check 4: the low-fidelity result with the final calibration (after stages C, R, B2, D).
Chapter 1: fold of the low-fidelity leader (paper integrity). Chapter 5: calibration / surrogate. Chapter 6: search.""")
            done.add("04_progress_final_lofi")
        if "05_acceptance" not in done and (sd / ".done_accept").exists():
            final_video(study, "7,8", "05_acceptance", """
Check 5: RANS acceptance - finalists flown on their own RANS polars on the corrected surface, the champion's flights.""")
            done.add("05_acceptance")
        if "06_draft_full" not in done and (sd / ".done_arrow").exists():
            final_video(study, "0,1,2,3,4,5,6,7,8,9", "06_draft_full", """
Check 6: complete draft of the final video (silent) with run-7 results. Music is added after your review.""")
            done.add("06_draft_full")
            log("all checks rendered")
            return
        time.sleep(120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("slot", "calib", "watch"))
    ap.add_argument("--study", default="data/study_run7")
    a = ap.parse_args()
    if a.what == "slot":
        render_slot()
    elif a.what == "calib":
        render_calib()
    else:
        watch(a.study)


if __name__ == "__main__":
    main()

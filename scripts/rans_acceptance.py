"""RANS acceptance stage for a finished study (run after stage E).

Run 5 showed that the low-fidelity pitching moment (elastic VLM + post-stall blend) can make wide, high-aspect-ratio
designs look statically stable when RANS says they are neutral / unstable (Cm still nose-up at 16 deg).  This stage
checks the best *distinct* designs of every family against RANS before a champion is named:

1. candidates: the best distinct valid designs per family (normalised parameter distance >= --min-dist)
2. RANS alpha sweep at 5 m/s (0, 4, 8, 12, 16 deg) for every candidate without one
3. RANS-anchored flight (``rans_anchor_check.check``): the aero table is shifted onto the design's RANS points, the
   elevator is re-trimmed (constant Cm shift back to the low-fi trim angle - VLM and RANS Cm differ by 0.01-0.03)
4. the Cm shift is converted into a real elevator change (dCm/d elevator from the low-fi table), giving a foldable
   re-trimmed design; the best --final re-trimmed designs get their own RANS sweep and are flown on the RANS-anchored
   table *without* any shift.  Accepted = RANS-only stable trim (Cm = 0, dCm/dalpha < 0, CL > 0) with margin >= 3 %
   and valid flights.  The champion is the accepted design with the best score (v3 from run 8).
5. lateral (run 8+): every candidate gets a RANS sideslip run at 8 deg (beta 5 deg), the final designs also at 4 and
   12 deg; the anchored tables carry the RANS sideslip derivatives. Accepted additionally needs RANS Cn_beta > 0 at the
   RANS trim (weathercock stable) and no lateral mode of the anchored glide doubling faster than study.LAT_T2_MIN.
6. ``--fsi`` (stage G, from run 8): the study RANS deforms the paper with the VLM loads, which bend it 2-4x too much
   (STRUCTURE_REVIEW.md section 8; the coupled URANS flights follow the corrected shapes). The final designs and the
   arrow get static RANS <-> structure iterations at every sweep angle (scripts/rans_static_fsi.py) and are checked
   again on those CFD-consistent points with the same criteria. The champion is then the best design accepted on
   CFD-consistent shapes (``state['champion_fsi']``, ``state['arrow_fsi']``).

    .venv/Scripts/python scripts/rans_acceptance.py --study data/study_run5 [--per-family 6] [--final 4] [--fsi]

Writes <study>/report/acceptance.json and acceptance.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ALPHAS = (0.0, 4.0, 8.0, 12.0, 16.0)
MIN_MARGIN = 0.03
LAT_ALPHAS_SCREEN = (8.0,)
LAT_ALPHAS_FINAL = (4.0, 8.0, 12.0)
LAT_BETA = 5.0


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def norm_vec(p):
    from paperfold.geometry.families import family_space
    sp = family_space(p.get("family", "classic"))
    return np.array([(float(p.get(k, v[2])) - v[0]) / (v[1] - v[0]) for k, v in sorted(sp.items())])


def candidates(study_dir: Path, per_family: int, min_dist: float):
    ev = [json.loads(x) for x in (study_dir / "evals.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    st = json.loads((study_dir / "state.json").read_text()) if (study_dir / "state.json").exists() else {}
    fc = st.get("final_calib")     # only scores computed with the study's final calibration (stage R onwards)
    ev = [e for e in ev if e.get("valid") and e.get("tag") != "D" and (fc is None or e.get("calibration") == fc)]
    ev.sort(key=lambda e: -e["score"])
    out = []
    for fam in ("classic", "lock", "wide"):
        acc = []
        for e in ev:
            if e["family"] != fam:
                continue
            v = norm_vec(e["params"])
            if all(np.linalg.norm(v - w) / np.sqrt(len(v)) >= min_dist for _, w in acc):
                acc.append((e, v))
            if len(acc) >= per_family:
                break
        out += [e for e, _ in acc]
    return out


def find_design(params):
    from paperfold.surrogate import db
    from paperfold.web.services import full_params
    fam = params.get("family", "classic")
    for d in db.list_designs():
        dp = d.get("params")
        if not isinstance(dp, dict) or dp.get("family", "classic") != fam:
            continue
        dp = full_params(dp)          # preset designs are stored without family / default parameters
        if all((abs(float(dp.get(k, 1e9)) - v) < 1e-9) if isinstance(v, float) else dp.get(k, v) == v
               for k, v in params.items() if k != "family"):
            n = db.q("select count(*) n from cfd_runs where design_id=? and V=5.0 and beta=0 and aeroelastic=1 and status in "
                     "('done','queued','running')", (d["id"],), one=True)["n"]
            if n >= 4:
                return d["id"]
    return None


def ensure_sweep(params, name, notes):
    from paperfold.surrogate import db
    did = find_design(params)
    if did is not None:
        return did, False
    did = db.add_design(name, params, notes=notes)
    for a in ALPHAS:
        db.add_run(did, a, 0.0, 5.0, True, "acceptance", "rans_acceptance")
    return did, True


def run_cfd():
    from paperfold.surrogate import db
    from paperfold.surrogate import pipeline as pl
    n = len(db.runs("queued"))
    if n:
        log(f"RANS: {n} queued runs")
        pl.run_queue(None, parallel=2, procs=12, n_iter=600,
                     progress=lambda f, m: log(f"RANS {f * 100:.0f}% {m}"))


def elevator_for_shift(params, cm_shift, alpha):
    """Elevator change that shifts Cm at (alpha, 5 m/s) by cm_shift, from the low-fi table (linear)."""
    from paperfold.flight.aerotable import build_table
    from paperfold.geometry.designs import build
    from paperfold.geometry.families import family_space
    from paperfold.model import PaperPlane
    lo, hi = family_space(params.get("family", "classic"))["elevator"][:2]
    e0 = float(params["elevator"])

    def cm(e):
        p = dict(params, elevator=e)
        tab, _ = build_table(PaperPlane(build(p)), alphas=np.arange(-5, 25.01, 2.5), betas=np.array([-5.0, 0.0, 5.0]),
                             speeds=np.array([4.0, 6.5]), n_modes=8)
        return float(tab.coeffs(alpha, 0.0, 5.0)[4])

    de = 3.0 if e0 + 3.0 <= hi else -3.0
    slope = (cm(e0 + de) - cm(e0)) / de
    if not np.isfinite(slope) or abs(slope) < 1e-5:
        return e0, slope
    e1 = float(np.clip(e0 + cm_shift / slope, lo, hi))
    return e1, slope


def ensure_lateral(did, alphas):
    """Queue RANS sideslip runs (beta = LAT_BETA, 5 m/s) at the given angles if missing; returns the number queued."""
    from paperfold.surrogate import db
    n = 0
    for a in alphas:
        have = db.q("select count(*) n from cfd_runs where design_id=? and abs(alpha-?)<1e-6 and abs(beta-?)<1e-6 and "
                    "V=5.0 and aeroelastic=1 and status in ('done','queued','running')", (did, a, LAT_BETA), one=True)["n"]
        if not have:
            db.add_run(did, a, LAT_BETA, 5.0, True, "acceptance", "rans_acceptance_lateral")
            n += 1
    return n


def ensure_fsi(ids, alphas=ALPHAS, parallel=2, procs=12, iters=3):
    """Static RANS <-> structure iterations (scripts/rans_static_fsi.py, structure v1, 5 m/s) for every missing
    (design, alpha), ``parallel`` at a time (2 x 12 MPI ranks fit the 28 hardware threads; never more)."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from paperfold.flight.anchor import fsi_points
    todo = [(d, a) for d in ids for a in alphas if a not in fsi_points(d)]
    logs = ROOT / "data" / "urans_dev" / "static_fsi" / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def run(job):
        d, a = job
        with open(logs / f"{d}_a{a:g}.log", "w") as fh:
            rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "rans_static_fsi.py"), "--design", str(d),
                                  "--structure", "v1", "--alpha", f"{a:g}", "--V", "5", "--iters", str(iters),
                                  "--procs", str(procs)], stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
        log(f"static FSI design {d} alpha {a:g}: rc {rc}")
        return rc
    log(f"{len(todo)} static FSI points to run")
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(run, todo))


def accepted(r, lateral=True):
    t = r.get("rans_trim")
    ok = bool(r.get("valid")) and t is not None and t["sm"] >= MIN_MARGIN and 2.0 <= t["alpha"] <= 16.0
    if lateral:
        ok = ok and r.get("rans_Cn_beta") is not None and r["rans_Cn_beta"] > 0 and bool((r.get("lateral") or {}).get("ok"))
    return ok


def score_key(r):
    return r.get("score", r.get("score_v2", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default=str(ROOT / "data" / "study_run5"))
    ap.add_argument("--per-family", type=int, default=6)
    ap.add_argument("--min-dist", type=float, default=0.05)
    ap.add_argument("--final", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-lateral", dest="lateral", action="store_false",
                    help="runs 1-7: no sideslip runs, no lateral acceptance criteria")
    ap.add_argument("--fsi", action="store_true", help="stage G: re-check the final designs and the arrow on "
                    "CFD-consistent elastic shapes (static FSI)")
    ap.add_argument("--arrow", type=int, default=None, help="baseline design id for stage G (default: the arrow "
                    "preset on the slot-free surface, data/rootfix_ids.json)")
    a = ap.parse_args()
    study_dir = Path(a.study)
    os.environ["PAPERFOLD_STUDY_OUT"] = str(study_dir)
    import multiprocessing as mp
    from rans_anchor_check import check
    from paperfold import study

    out_json = study_dir / "report" / "acceptance.json"
    state = json.loads(out_json.read_text()) if out_json.exists() else {}

    # 1-2 candidates + sweeps
    if "candidates" not in state:
        cands = candidates(study_dir, a.per_family, a.min_dist)
        rows = []
        for k, e in enumerate(cands):
            did, new = ensure_sweep(e["params"], f"accept_{e['family']}_{k:02d}",
                                    f"RANS acceptance candidate, lofi score {e['score']:.2f}")
            rows.append({"id": did, "family": e["family"], "lofi_score": e["score"], "params": e["params"],
                         "lofi": {k2: e.get(k2) for k2 in ("distance", "worst", "gust_mean", "static_margin",
                                                           "trim_alpha_5", "dists")}, "new_sweep": new})
        state["candidates"] = rows
        out_json.write_text(json.dumps(state, indent=1))
        log(f"{len(rows)} candidates, {sum(r['new_sweep'] for r in rows)} new RANS sweeps")
    if a.lateral and not state.get("lateral_queued"):
        n = sum(ensure_lateral(r["id"], LAT_ALPHAS_SCREEN) for r in state["candidates"])
        state["lateral_queued"] = True
        out_json.write_text(json.dumps(state, indent=1))
        log(f"{n} RANS sideslip runs queued for the candidates")
    run_cfd()

    # 3 RANS-anchored, re-trimmed flights
    if "screen" not in state:
        ids = [r["id"] for r in state["candidates"]]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = pool.starmap(check, [(i, True) for i in ids])
        for r, c in zip(res, state["candidates"]):
            r.update(family=c["family"], lofi_score=c["lofi_score"], params=c["params"], lofi=c["lofi"])
        state["screen"] = res
        out_json.write_text(json.dumps(state, indent=1))
        for r in sorted(res, key=lambda r: -score_key(r)):
            t = (r.get("anchored_trim") or {}).get("5.0")
            la = r.get("lateral") or {}
            log("screen %4d %-7s lofi %.2f -> retrimmed %.2f (dist %.1f worst %.1f gust %.1f dist. %.1f) trim %s cm_shift "
                "%+.3f | RANS Cn_beta %s, lateral T2 %s" % (
                    r["id"], r["family"], r["lofi_score"], score_key(r), r.get("distance", 0), r.get("worst", 0),
                    r.get("gust_mean", 0), r.get("disturbed") or 0, "%.1f/%.0f%%" % (t["alpha"], 100 * t["sm"]) if t else "none",
                    r.get("cm_shift", 0), "%+.4f" % r["rans_Cn_beta"] if r.get("rans_Cn_beta") is not None else "-",
                    "%.2f s" % la["t2"] if la.get("t2") is not None else "-"))

    # 4 foldable re-trimmed designs, own RANS sweep, flown without any shift
    if "final" not in state:
        ok = [r for r in state["screen"] if r.get("valid") and (r.get("anchored_trim") or {}).get("5.0")
              and r["anchored_trim"]["5.0"]["sm"] >= MIN_MARGIN]
        if a.lateral:      # screen on weathercock stability (RANS) and lateral modes; the final check repeats both
            ok = [r for r in ok if (r.get("rans_Cn_beta") or -1) > 0 and (r.get("lateral") or {}).get("ok")] or ok
        ok.sort(key=lambda r: -score_key(r))
        fins = []
        for r in ok[:a.final]:
            alpha = r["raw_trim"]["5.0"]["alpha"]
            e1, slope = elevator_for_shift(r["params"], r["cm_shift"], alpha)
            p = dict(r["params"], elevator=e1)
            lofi = study.evaluate(p)
            did, _ = ensure_sweep(p, f"accept_retrim_{r['family']}_{r['id']}",
                                  f"re-trimmed acceptance design (from design {r['id']}), elevator {e1:.2f}")
            fins.append({"id": did, "from": r["id"], "family": r["family"], "params": p, "elevator_from": r["params"]["elevator"],
                         "elevator": e1, "dCm_de": slope, "lofi": {k: lofi.get(k) for k in (
                             "valid", "why", "score", "distance", "worst", "gust_mean", "static_margin", "trim_alpha_5", "dists")}})
            log(f"final candidate {did} from {r['id']} ({r['family']}): elevator {r['params']['elevator']:.2f} -> {e1:.2f}, "
                f"lofi score {lofi.get('score', 0):.2f} ({lofi.get('why')})")
        state["final_designs"] = fins
        out_json.write_text(json.dumps(state, indent=1))
        if a.lateral:
            n = sum(ensure_lateral(f["id"], LAT_ALPHAS_FINAL) for f in fins)
            log(f"{n} RANS sideslip runs queued for the final designs")
        run_cfd()
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = pool.starmap(check, [(f["id"], False) for f in fins])
        for r, f in zip(res, fins):
            r.update(f)
            r["accepted"] = accepted(r, a.lateral)
        res.sort(key=lambda r: (not r["accepted"], -score_key(r)))
        state["final"] = res
        state["champion"] = res[0] if res and res[0]["accepted"] else None
        out_json.write_text(json.dumps(state, indent=1))

    # G final designs and arrow on CFD-consistent elastic shapes
    if a.fsi and "final_fsi" not in state:
        arrow = a.arrow
        rf = ROOT / "data" / "rootfix_ids.json"
        if arrow is None and rf.exists():
            arrow = int(json.loads(rf.read_text())["4"])
        ids = [r["id"] for r in state["final"]] + ([arrow] if arrow is not None else [])
        if a.lateral and arrow is not None:
            ensure_lateral(arrow, LAT_ALPHAS_FINAL)
            run_cfd()
        ensure_fsi(ids)
        with mp.get_context("spawn").Pool(min(a.workers, len(ids))) as pool:
            res = pool.starmap(check, [(i, False, True) for i in ids])
        keep = ("from", "family", "params", "elevator_from", "elevator", "dCm_de", "lofi")
        fin = []
        for r in res:
            f = next((f for f in state["final"] if f["id"] == r["id"]), None)
            if f is None:
                r.update(name="arrow", family="classic")
                r["accepted"] = accepted(r, a.lateral)
                state["arrow_fsi"] = r
                continue
            r.update({k: f[k] for k in keep if k in f})
            r["accepted"] = accepted(r, a.lateral)
            r["vlm_shape"] = {k: f.get(k) for k in ("score", "distance", "worst", "gust_mean", "disturbed", "rans_trim",
                                                    "rans_Cn_beta", "accepted")}
            fin.append(r)
        fin.sort(key=lambda r: (not r["accepted"], -score_key(r)))
        state["final_fsi"] = fin
        state["champion_fsi"] = fin[0] if fin and fin[0]["accepted"] else None
        out_json.write_text(json.dumps(state, indent=1, default=float))
        for r in fin + ([state["arrow_fsi"]] if "arrow_fsi" in state else []):
            t = r.get("rans_trim")
            log("FSI %4d %-7s score %.2f mean %.1f m, trim %s, Cn_beta %s, accepted %s" % (
                r["id"], r.get("family"), score_key(r), r.get("distance", 0),
                "%.1f/%.0f%%" % (t["alpha"], 100 * t["sm"]) if t else "none",
                "%+.4f" % r["rans_Cn_beta"] if r.get("rans_Cn_beta") is not None else "-", r["accepted"]))
    write_md(study_dir, state)


def write_md(study_dir, state):
    L = ["# RANS acceptance", "",
         "Low-fidelity winners flown on their own RANS polar (5 m/s, alpha 0-16 deg). *Re-trimmed*: constant Cm shift "
         "back to the low-fi trim angle (an elevator tweak). *Final*: the shift converted into a real elevator angle, "
         "new RANS sweep, flown without any shift. Accepted = RANS-only stable trim, margin >= 3 %, valid flights; "
         "with lateral criteria also RANS Cn_beta > 0 at the trim and no lateral mode of the RANS-anchored glide "
         "doubling in less than 2 s.", "",
         "## Screen (re-trimmed)", "",
         "| id | family | low-fi score | re-trimmed score | mean | worst | gusts | disturbed | trim / margin | Cm shift "
         "| RANS Cn_β | lateral T2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(state.get("screen", []), key=lambda r: -score_key(r)):
        t = (r.get("anchored_trim") or {}).get("5.0")
        la = r.get("lateral") or {}
        L.append("| %d | %s | %.2f | %.2f | %.1f m | %.1f m | %.1f m | %.1f m | %s | %+.3f | %s | %s |" % (
            r["id"], r["family"], r["lofi_score"], score_key(r), r.get("distance", 0), r.get("worst", 0),
            r.get("gust_mean", 0), r.get("disturbed") or 0, "%.1f° / %.0f %%" % (t["alpha"], 100 * t["sm"]) if t else "none",
            r.get("cm_shift", 0), "%+.4f" % r["rans_Cn_beta"] if r.get("rans_Cn_beta") is not None else "-",
            ("%.1f s" % la["t2"] if np.isfinite(la["t2"]) else "stable") if la.get("t2") is not None else "-"))
    L += ["", "## Final (foldable re-trimmed designs, own RANS sweep, no shift)", "",
          "| id | from | family | elevator | RANS trim / margin | RANS Cn_β | lateral T2 | score | mean | worst | gusts "
          "| disturbed | accepted |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in state.get("final", []):
        t = r.get("rans_trim")
        la = r.get("lateral") or {}
        L.append("| %d | %d | %s | %.1f° → %.1f° | %s | %s | %s | %.2f | %.1f m | %.1f m | %.1f m | %.1f m | %s |" % (
            r["id"], r["from"], r["family"], r["elevator_from"], r["elevator"],
            "%.1f° / %.0f %%" % (t["alpha"], 100 * t["sm"]) if t else "none",
            "%+.4f" % r["rans_Cn_beta"] if r.get("rans_Cn_beta") is not None else "-",
            ("%.1f s" % la["t2"] if np.isfinite(la["t2"]) else "stable") if la.get("t2") is not None else "-",
            score_key(r), r.get("distance", 0), r.get("worst", 0), r.get("gust_mean", 0), r.get("disturbed") or 0,
            "yes" if r["accepted"] else "no"))
    c = state.get("champion")
    L += ["", "**Champion (study RANS, VLM-load shapes):** " + (
        f"design {c['id']} ({c['family']}), score {score_key(c):.2f}, mean {c['distance']:.1f} m" if c else "none accepted")]
    if "final_fsi" in state:
        L += ["", "## Stage G: CFD-consistent elastic shapes (static FSI)", "",
              "The same final designs, anchored on steady RANS of the shape the RANS pressure itself produces "
              "(static RANS <-> structure iteration at 0-16 deg) instead of the VLM-load shape. Sideslip derivatives "
              "from the study runs.", "",
              "| id | family | trim / margin | RANS Cn_β | lateral T2 | score | mean | worst | gusts | disturbed "
              "| score on VLM-load shapes | accepted |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = state["final_fsi"] + ([state["arrow_fsi"]] if "arrow_fsi" in state else [])
        for r in rows:
            t = r.get("rans_trim")
            la = r.get("lateral") or {}
            v = r.get("vlm_shape") or {}
            L.append("| %s | %s | %s | %s | %s | %.2f | %.1f m | %.1f m | %.1f m | %.1f m | %s | %s |" % (
                r["id"] if r.get("name") != "arrow" else f"{r['id']} (arrow)", r.get("family"),
                "%.1f° / %.0f %%" % (t["alpha"], 100 * t["sm"]) if t else "none",
                "%+.4f" % r["rans_Cn_beta"] if r.get("rans_Cn_beta") is not None else "-",
                ("%.1f s" % la["t2"] if np.isfinite(la["t2"]) else "stable") if la.get("t2") is not None else "-",
                score_key(r), r.get("distance", 0), r.get("worst", 0), r.get("gust_mean", 0), r.get("disturbed") or 0,
                "%.2f" % v["score"] if v.get("score") is not None else "-", "yes" if r["accepted"] else "no"))
        c = state.get("champion_fsi")
        L += ["", "**Champion (CFD-consistent shapes):** " + (
            f"design {c['id']} ({c['family']}), score {score_key(c):.2f}, mean {c['distance']:.1f} m" if c else "none accepted")]
    (study_dir / "report" / "acceptance.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

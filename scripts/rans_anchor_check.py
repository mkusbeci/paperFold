"""Fly designs on their own RANS polar: an independent check of trim, static margin and distance.

For every design with a RANS alpha sweep at 5 m/s (0..16 deg), the low-fidelity aero table is shifted so that its
longitudinal coefficients (CX, CZ, Cm) match the RANS points at beta = 0, V = 5 m/s (linear interpolation, taper to
the unmodified table over 10 deg outside the RANS range, the same shift applied at every speed and sideslip).  Then
trim / static margin are recomputed and the study's standard throws + gust throws are flown.

``--retrim``: like a thrower bending the elevator, a constant Cm shift puts the anchored trim back at the
low-fidelity trim angle (RANS slope kept, absolute Cm offset removed - VLM and RANS Cm differ by ~0.01-0.03).

    .venv/Scripts/python scripts/rans_anchor_check.py [--ids 174 175 ...] [--out data/study_run5/report/rans_anchor.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from paperfold.flight.anchor import anchor_table, rans_points, rans_trim  # noqa: E402


def check(did, retrim=False):
    import torch
    torch.set_num_threads(1)
    from paperfold import study
    from paperfold.flight.aerotable import build_table
    from paperfold.flight.sim import FlightSim, Launch, Wind
    from paperfold.geometry.designs import build, default_params
    from paperfold.model import PaperPlane
    from paperfold.surrogate import db
    d = db.get_design(did)
    p = dict(d["params"])
    if "family" not in p:
        p = dict(default_params(), **p, family="classic")
    out = {"id": did, "name": d["name"], "family": p.get("family", "classic")}
    pts = rans_points(did)
    if len(pts) < 4:
        out["why"] = "no RANS sweep"
        return out
    try:
        plane = PaperPlane(build(p))
        tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                             speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
        raw = {V: tab.trim(V, 2.0, 16.0) for V in (5.0, 6.5)}
        cm_shift = anchor_table(tab, pts, retrim_alpha=raw[5.0]["alpha"] if retrim and raw[5.0] is not None else None)
        out["cm_shift"] = cm_shift
        anch = {V: tab.trim(V, 2.0, 20.0) for V in (5.0, 6.5)}
        sim = FlightSim(tab)
        dists, ok_all = [], True
        for th in study.THROWS:
            st = sim.run(Launch(**th))["stats"]
            ok = st["landed"] and not st.get("diverged") and abs(st["lateral_drift"]) < 5 and st.get("energy_ok", True)
            ok_all &= bool(ok)
            dists.append(float(st["distance"]) if ok else 0.0)
        gd = []
        for seed in study.GUST_SEEDS:
            st = sim.run(Launch(**study.THROWS[0]), Wind(gust_sigma=0.4, gust_length=3.0, seed=seed))["stats"]
            ok = st["landed"] and not st.get("diverged") and abs(st["lateral_drift"]) < 8
            gd.append(float(st["distance"]) if ok else 0.0)
        res = {"distance": float(np.mean(dists)), "worst": float(np.min(dists)), "gust_mean": float(np.mean(gd))}
        out.update(
            rans=[(float(a), pts[a]["CL"], pts[a]["CD"], pts[a]["Cm"]) for a in sorted(pts)],
            rans_trim=rans_trim(pts),
            raw_trim={str(V): (t and {"alpha": t["alpha"], "sm": t["sm"], "LD": t["LD"]}) for V, t in raw.items()},
            anchored_trim={str(V): (t and {"alpha": t["alpha"], "sm": t["sm"], "LD": t["LD"]}) for V, t in anch.items()},
            dists=dists, valid=bool(ok_all), score_v2=study.score_of(dict(res, valid=ok_all), "v2"), **res)
    except Exception as e:
        out["why"] = f"{type(e).__name__}: {e}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--out", default=str(ROOT / "data" / "study_run5" / "report" / "rans_anchor.json"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retrim", action="store_true")
    a = ap.parse_args()
    from paperfold.surrogate import db
    ids = a.ids or [r["id"] for r in db.q("select design_id id, count(*) n from cfd_runs where status='done' and "
                                          "V=5.0 group by design_id having n>=4 order by design_id")]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.starmap(check, [(i, a.retrim) for i in ids])
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res:
        if "why" in r:
            print(r["id"], r["name"], r["why"])
            continue
        rt = r["rans_trim"]
        t5 = r["anchored_trim"]["5.0"]
        print("%4d %-18s %-7s raw trim %s | RANS-only trim %s | anchored trim %s | dist %.1f worst %.1f gust %.1f score %.2f"
              % (r["id"], r["name"], r["family"],
                 "%.1f/%.0f%%" % (r["raw_trim"]["5.0"]["alpha"], 100 * r["raw_trim"]["5.0"]["sm"]) if r["raw_trim"]["5.0"] else "none",
                 "%.1f/%.0f%%" % (rt["alpha"], 100 * rt["sm"]) if rt else "none",
                 "%.1f/%.0f%%" % (t5["alpha"], 100 * t5["sm"]) if t5 else "none",
                 r["distance"], r["worst"], r["gust_mean"], r["score_v2"]))


if __name__ == "__main__":
    main()

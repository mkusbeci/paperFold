"""Fly designs on their own RANS polar: an independent check of trim, static margin and distance.

For every design with a RANS alpha sweep at 5 m/s (0..16 deg), the low-fidelity aero table is shifted so that its
longitudinal coefficients (CX, CZ, Cm) match the RANS points at beta = 0, V = 5 m/s (linear interpolation, taper to
the unmodified table over 10 deg outside the RANS range, the same shift applied at every speed and sideslip).  Then
trim / static margin are recomputed and the study's standard throws + gust throws are flown.

Lateral (run 8+): if the design has RANS sideslip runs, the table's sideslip derivatives are shifted onto them
(``anchor.anchor_lateral``) and the lateral modes of the anchored glide are reported (``study.lateral_check``); the
RANS Cn_beta at the RANS trim angle is reported as ``rans_Cn_beta`` (weathercock stability, must be > 0).

``fsi=True`` (``--fsi``): anchor on the static-FSI points instead (``anchor.fsi_points``: RANS on the CFD-consistent
elastic shape; the sideslip derivatives still come from the study runs on VLM-load shapes).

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


from paperfold.flight.anchor import anchor_lateral, anchor_table, fsi_points, rans_lateral, rans_points, rans_trim  # noqa: E402


def check(did, retrim=False, fsi=False):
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
    pts = fsi_points(did) if fsi else rans_points(did)
    out["shapes"] = "CFD-consistent (static FSI)" if fsi else "VLM-load"
    if len(pts) < 4:
        out["why"] = "no RANS sweep" + (" on CFD-consistent shapes" if fsi else "")
        return out
    try:
        plane = PaperPlane(build(p))
        tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                             speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
        raw = {V: tab.trim(V, 2.0, 16.0) for V in (5.0, 6.5)}
        cm_shift = anchor_table(tab, pts, retrim_alpha=raw[5.0]["alpha"] if retrim and raw[5.0] is not None else None)
        out["cm_shift"] = cm_shift
        lat = rans_lateral(did)
        rt = rans_trim(pts)
        if lat:
            out["rans_lateral"] = {str(k): v for k, v in lat.items()}
            out["lateral_anchor"] = anchor_lateral(tab, lat)
            if rt is not None:
                al = np.array(sorted(lat))
                out["rans_Cn_beta"] = float(np.interp(rt["alpha"], al, [lat[a]["Cn_beta"] for a in al]))
                out["rans_Cl_beta"] = float(np.interp(rt["alpha"], al, [lat[a]["Cl_beta"] for a in al]))
        lc = study.lateral_check(tab)
        out["lateral"] = {k: v for k, v in lc.items() if k != "modes"}
        anch = {V: tab.trim(V, 2.0, 20.0) for V in (5.0, 6.5)}
        fl = study.fly_scores(tab)
        ok_all = fl.pop("valid")
        dists = fl["dists"]
        res = {k: fl[k] for k in ("distance", "worst", "gust_mean", "disturbed", "disturbed_dists", "disturbed_info")
               if k in fl}
        out.update(
            rans=[(float(a), pts[a]["CL"], pts[a]["CD"], pts[a]["Cm"]) for a in sorted(pts)],
            rans_trim=rans_trim(pts),
            raw_trim={str(V): (t and {"alpha": t["alpha"], "sm": t["sm"], "LD": t["LD"]}) for V, t in raw.items()},
            anchored_trim={str(V): (t and {"alpha": t["alpha"], "sm": t["sm"], "LD": t["LD"]}) for V, t in anch.items()},
            dists=dists, valid=bool(ok_all), score_v2=study.score_of(dict(res, valid=ok_all), "v2"),
            score=study.score_of(dict(res, valid=ok_all)), score_version=study.SCORE, **res)
    except Exception as e:
        out["why"] = f"{type(e).__name__}: {e}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--out", default=str(ROOT / "data" / "study_run5" / "report" / "rans_anchor.json"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retrim", action="store_true")
    ap.add_argument("--fsi", action="store_true", help="anchor on the CFD-consistent-shape (static FSI) points")
    a = ap.parse_args()
    from paperfold.surrogate import db
    ids = a.ids or [r["id"] for r in db.q("select design_id id, count(*) n from cfd_runs where status='done' and "
                                          "V=5.0 group by design_id having n>=4 order by design_id")]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.starmap(check, [(i, a.retrim, a.fsi) for i in ids])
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

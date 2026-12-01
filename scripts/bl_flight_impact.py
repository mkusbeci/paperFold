"""Effect of the near-wall resolution on the flights: tables anchored on the study-mesh RANS (wall functions) vs on the
near-wall refined RANS (scripts/bl_mesh_study.py), same angles (4, 8, 12 deg), same design and throws.

    uv run python scripts/bl_flight_impact.py [--designs 591 463] [--variant bl_lm]

Writes data/cfd_bl/flight_impact.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", type=int, nargs="+", default=[591, 463])
    ap.add_argument("--variant", default="bl_lm")
    a = ap.parse_args()
    from paperfold import study
    from paperfold.flight.aerotable import build_table
    from paperfold.flight.anchor import anchor_table, rans_trim
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    from paperfold.surrogate import db
    from paperfold.web.services import full_params
    out = {}
    for did in a.designs:
        res = json.loads((ROOT / "data" / "cfd_bl" / str(did) / "results.json").read_text())
        p = full_params(db.get_design(did)["params"])
        plane = PaperPlane(build(p))
        bl = {float(k): e for k, e in res[a.variant].items() if e.get("CL") is not None}
        wf = {float(k): e for k, e in res["wf_sst"].items() if float(k) in bl}
        out[did] = {}
        for name, pts in (("study_mesh", wf), ("refined", bl)):
            tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                                 speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
            anchor_table(tab, pts)
            fl = study.fly_scores(tab)
            tr = tab.trim(5.0, 2.0, 20.0)
            out[did][name] = {"distance": fl["distance"], "worst": fl["worst"], "gust_mean": fl["gust_mean"],
                              "disturbed": fl.get("disturbed"), "dists": fl["dists"], "valid": fl["valid"],
                              "score_v2": study.score_of(dict(fl), "v2"), "score_v3": study.score_of(dict(fl), "v3"),
                              "trim": tr and {k: tr[k] for k in ("alpha", "sm", "LD")},
                              "rans_trim": rans_trim({k: dict(v) for k, v in pts.items()}),
                              "LD_8": pts[8.0]["CL"] / pts[8.0]["CD"] if 8.0 in pts else None}
            r = out[did][name]
            print(f"{did} {name:10s} mean {r['distance']:5.2f} m (throws {np.round(r['dists'], 1).tolist()}), gusts "
                  f"{r['gust_mean']:5.2f}, score v2 {r['score_v2']:5.2f}, trim {r['trim']}, L/D(8) {r['LD_8']:.2f}",
                  flush=True)
    if len(a.designs) == 2:
        d0, d1 = a.designs
        for name in ("study_mesh", "refined"):
            print(f"{name}: design {d0} / design {d1} mean distance ratio "
                  f"{out[d0][name]['distance'] / out[d1][name]['distance']:.2f}, score v2 ratio "
                  f"{out[d0][name]['score_v2'] / out[d1][name]['score_v2']:.2f}")
    (ROOT / "data" / "cfd_bl" / "flight_impact.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

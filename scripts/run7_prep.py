"""Run 7 preparation (after the centre-line slot fix): refresh the low-fidelity values of the kept RANS runs and
re-sweep a balanced set of calibration designs on the corrected CFD surface (V = 5 m/s, beta = 0, 0-16 deg), so the
RANS calibration of the VLM (surrogate/calib.py) is refitted on correct geometry at the start of the study.

    .venv/Scripts/python scripts/run7_prep.py [--per-family 9]
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
ALPHAS = (0.0, 4.0, 8.0, 12.0, 16.0)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def main():
    from paperfold.surrogate import db
    from paperfold.surrogate import pipeline as pl
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=9)
    a = ap.parse_args()
    n = pl.recompute_lofi()
    log(f"low-fidelity values of {n} kept RANS runs recomputed with the fixed lattice")
    have = collections.Counter(r["design_id"] for r in db.runs("done") if r["beta"] == 0 and abs(r["V"] - 5) < 1
                               and r["aeroelastic"] and r["alpha"] <= 16.5)
    slot = collections.Counter(r["design_id"] for r in db.runs("slot") if r["beta"] == 0 and abs(r["V"] - 5) < 1
                               and r["aeroelastic"] and r["alpha"] <= 16.5)
    seen_params = set()
    for d in [d for d, k in have.items() if k >= 4]:
        seen_params.add(repr(sorted(db.get_design(d)["params"].items())))
    pick = collections.defaultdict(list)
    for did in sorted((d for d, k in slot.items() if k >= 4 and have[d] < 4), reverse=True):   # newest first
        p = db.get_design(did)["params"]
        key = repr(sorted(p.items()))
        fam = p.get("family", "classic")
        if key in seen_params or len(pick[fam]) >= a.per_family:
            continue
        seen_params.add(key)
        pick[fam].append(did)
    q = 0
    for fam, ds in pick.items():
        for did in ds:
            for al in ALPHAS:
                db.add_run(did, al, 0.0, 5.0, True, "run7_calib", "run7_calib")
                q += 1
    log(f"queued {q} RANS runs for {sum(map(len, pick.values()))} calibration designs: "
        + ", ".join(f"{f} {ds}" for f, ds in pick.items()))
    pl.run_queue(None, parallel=2, procs=12, n_iter=600, progress=lambda f, m: log(f"RANS {f * 100:.0f}% {m}"))
    from paperfold.surrogate import calib
    rec = calib.refit()
    log(f"calibration on corrected geometry: {rec.get('designs')} designs, n={rec.get('n')}, cv {rec.get('cv')}")


if __name__ == "__main__":
    main()

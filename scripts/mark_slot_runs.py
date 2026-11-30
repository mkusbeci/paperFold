"""Set aside RANS runs whose CFD surface had the centre-line slot ("cut bug", found 2026-11-29).

Before the fix the vortex lattice - which is also the CFD surface - left a wedge-shaped slot at wing roots (and
winglet folds) whose edge is tilted in the surface's (xi, eta) frame: 7-9 % of the wing area of lock and wide
designs, ~7 % for the arrow, < 0.5 % for most classic designs.  A run is kept when the old lattice covered >= 99.5 %
of every horizontal surface of its design (the CFD surface was then practically the same); otherwise it is
relabelled status='slot' (kept on disk, excluded from all 'done' queries).  Runs prepared after the fix carry
extra.root_edges = 1 and are never touched.

    .venv/Scripts/python scripts/mark_slot_runs.py [--dry]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

KEEP = 0.995


def old_coverage(params) -> float:
    import paperfold.aero.panels as pn
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    from paperfold.web.services import full_params
    S = pn.envelope_surfaces(PaperPlane(build(full_params(params))))
    fix = pn._edge_line
    try:
        pn._edge_line = lambda *a, **k: None          # the lattice as it was before the fix
        lat = pn.lattice(S)
    finally:
        pn._edge_line = fix
    cov = [lat.area[lat.surf == i].sum() / s.poly.area for i, s in enumerate(S) if abs(s.normal[2]) > 0.5]
    return float(min(cov)) if cov else 1.0


def main():
    from paperfold.surrogate import db
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = [r for r in db.runs("done") if not (r["extra"] or {}).get("root_edges")]
    designs = sorted({r["design_id"] for r in rows})
    cov = {}
    for k, did in enumerate(designs):
        try:
            cov[did] = old_coverage(db.get_design(did)["params"])
        except Exception as e:  # noqa: BLE001
            print("design", did, "failed:", e)
            cov[did] = 0.0
    bad = [r for r in rows if cov[r["design_id"]] < KEEP]
    nd = len({r["design_id"] for r in bad})
    print(f"{len(rows)} runs of {len(designs)} designs checked; {len(bad)} runs of {nd} designs had the slot "
          f"(old lattice coverage < {KEEP})")
    json.dump({str(k): v for k, v in cov.items()}, open(ROOT / "data" / "slot_coverage.json", "w"), indent=0)
    if a.dry:
        return
    for r in bad:
        extra = r["extra"] or {}
        extra["slot_coverage"] = cov[r["design_id"]]
        db.update_run(r["id"], status="slot", extra=extra)
    print("relabelled", len(bad))


if __name__ == "__main__":
    main()

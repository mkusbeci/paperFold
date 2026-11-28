"""Relabel RANS runs whose CFD surface lacked the elevator deflection (status 'done' -> 'flatflap').

Until 2026-11-28 the CFD STL was the VLM lattice, in which elevator flaps are merged flat into the wing (only
the VLM normals are rotated) - the RANS cases never saw the elevator. Runs of designs without deflected flaps
are unaffected and stay 'done'. Runs prepared after the fix carry extra.flap_geometry = 1.

    uv run python scripts/mark_flatflap_runs.py [--dry]
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def has_flaps(item):
    did, params = item
    from paperfold.aero.panels import deflect_flaps, envelope_surfaces, lattice
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    from paperfold.web.services import full_params
    try:
        lat = lattice(envelope_surfaces(PaperPlane(build(full_params(params)))), panel=0.008)
        return did, float(np.abs(deflect_flaps(lat) - lat.P).max())
    except Exception as e:  # noqa: BLE001
        return did, f"error: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    from paperfold.surrogate import db
    rows = db.q("select id, design_id, extra from cfd_runs where status='done'")
    old = [r for r in rows if not (db.loads(r["extra"]) or {}).get("flap_geometry")]
    dids = sorted({r["design_id"] for r in old})
    items = [(d, db.get_design(d)["params"]) for d in dids]
    with mp.get_context("spawn").Pool(8) as pool:
        res = dict(pool.map(has_flaps, items))
    flap = {d for d, v in res.items() if not isinstance(v, str) and v > 2e-4}
    errs = {d: v for d, v in res.items() if isinstance(v, str)}
    ids = [r["id"] for r in old if r["design_id"] in flap]
    print(f"{len(old)} old done runs of {len(dids)} designs; {len(flap)} designs with deflected flaps -> "
          f"{len(ids)} runs relabelled; errors: {errs}")
    if not a.dry and ids:
        db.q(f"update cfd_runs set status='flatflap' where id in ({','.join(map(str, ids))})")


if __name__ == "__main__":
    main()

"""Boundary-layer mesh + transition model study (CFD upgrade, 2026-12-01).

    uv run python scripts/bl_mesh_study.py --design 463 --alphas 4 8 12 [--variants bl_sst bl_lm] [--procs 8]

The study's RANS uses the snappyHexMesh baffle mesh with ~1.6 mm cells on the paper and wall functions (y+ ~ 10,
fully turbulent k-omega SST). At Re ~ 1e5 the boundary layers of a paper plane are largely laminar with separation
bubbles behind the sharp leading edges, so a transition model (Langtry-Menter gamma-ReTheta, ``kOmegaSSTLM``) is the
physically appropriate closure - and it needs y+ ~ 1, i.e. prism layers on both faces of the zero-thickness sheet.

Variants (same elastically deformed lattice, V = 5 m/s, beta = 0):
  wf_sst   the study mesh and model (taken from the database run if there is one)
  bl_sst   + wall-normal refinement (``CFDSettings.layers``), SST with automatic wall treatment at y+ ~ 1
  bl_lm    + wall-normal refinement, k-omega SST-LM transition model (Tu 0.5 % held to the plane by ambient sources)
  bl_lam   + wall-normal refinement, laminar (bounding case)
Mesh: refineWallLayer passes on the hexahedral wall cells (snappyHexMesh cannot add prism layers to a baffle).
Writes data/cfd_bl/<design>/results.json: coefficients, y+ statistics and area fractions, cells, run time.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VARIANTS = {
    "bl_sst": dict(layers=4, turbulence="kOmegaSST"),
    "bl_lm": dict(layers=4, turbulence="kOmegaSSTLM"),
    "bl_lam": dict(layers=4, turbulence="laminar"),
    # grid checks: one more wall pass (first cell 0.05 mm) / surface cells halved (0.78 mm) with the same wall grading
    "bl5_sst": dict(layers=5, turbulence="kOmegaSST"),
    "blfine_sst": dict(layers=4, turbulence="kOmegaSST", surface_level=(5, 6)),
}


def yplus(case: Path) -> dict:
    f = sorted((case / "postProcessing").glob("yPlus/*/yPlus.dat"))
    if not f:
        return {}
    out = {}
    for line in f[-1].read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) >= 5 and p[1].startswith("paper"):
            out[p[1]] = {"min": float(p[2]), "max": float(p[3]), "avg": float(p[4])}
    return out


def yplus_area(case: Path) -> dict:
    """Area fractions of the paper (both faces) with y+ < 1 / 2 / 5 from the VTK surface (layers cases)."""
    import pyvista as pv
    A, Y = [], []
    for f in (case / "VTK").glob("paper*/*.vtk"):
        m = pv.read(f)
        if "yPlus" not in m.cell_data:
            return {}
        m = m.compute_cell_sizes(length=False, volume=False)
        A.append(np.abs(m.cell_data["Area"]))
        Y.append(m.cell_data["yPlus"])
    if not A:
        return {}
    A, Y = np.concatenate(A), np.concatenate(Y)
    ok = np.isfinite(A) & np.isfinite(Y)
    A, Y = A[ok], Y[ok]
    return {f"lt{k}": float(A[Y < k].sum() / A.sum()) for k in (1, 2, 5)} | {"mean": float((A * Y).sum() / A.sum())}


def cells(case: Path) -> int | None:
    t = (case / "log.checkMesh").read_text(errors="ignore") if (case / "log.checkMesh").exists() else ""
    m = re.search(r"cells:\s+(\d+)", t)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=463)
    ap.add_argument("--alphas", type=float, nargs="+", default=[4.0, 8.0, 12.0])
    ap.add_argument("--variants", nargs="+", default=["bl_sst", "bl_lm"])
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--layers", type=int, default=None, help="override the variants' refineWallLayer passes")
    ap.add_argument("--iters", type=int, default=1200)
    a = ap.parse_args()
    from paperfold.aero.panels import deflect_flaps
    from paperfold.cfd import openfoam as of
    from paperfold.surrogate import db
    from paperfold.surrogate import pipeline as pl
    from paperfold.web.services import full_params
    params = full_params(db.get_design(a.design)["params"])
    out_dir = ROOT / "data" / "cfd_bl" / str(a.design)
    out_dir.mkdir(parents=True, exist_ok=True)
    rf = out_dir / "results.json"
    res = json.loads(rf.read_text()) if rf.exists() else {}
    # the study's own runs (wall functions) for the same design / angles
    for r in db.q("select alpha, cfd, seconds, case_dir from cfd_runs where design_id=? and status='done' and beta=0 and "
                  "abs(V-?)<0.01 and aeroelastic=1", (a.design, a.V)):
        c = db.loads(r["cfd"])
        res.setdefault("wf_sst", {})[f"{r['alpha']:g}"] = {k: c.get(k) for k in ("CL", "CD", "Cm", "CX", "CZ", "CDv")} | {
            "seconds": r["seconds"], "cells": cells(Path(r["case_dir"])) if r["case_dir"] else None}
    for var in a.variants:
        for al in a.alphas:
            key = f"{al:g}"
            if key in res.get(var, {}) and res[var][key].get("CL") is not None:
                continue
            lofi, lat, ref = pl.lofi_eval(params, al, 0.0, a.V, True)
            P = deflect_flaps(pl.lofi_model(params)[1].lat0, lat.P)
            kw = dict(VARIANTS[var])
            if a.layers is not None and kw.get("layers"):
                kw["layers"] = a.layers
            st = of.CFDSettings(n_procs=a.procs, n_iter=a.iters, **kw)
            case = of.CFDCase(f"{var}_a{key}", V=a.V, alpha=al, beta=0.0, ref=ref, settings=st,
                              meta={"design": a.design, "purpose": "bl_mesh_study", "variant": var})
            d = out_dir / var / f"a{key}"
            of.write_case(d, of.lattice_triangles(P), case)
            print(f"{var} alpha {al:g}: running ...", flush=True)
            r = of.run_case(d)
            entry = {"ok": r["ok"], "seconds": r["seconds"], "status": r["status"][-200:], "cells": cells(d),
                     "yplus": yplus(d), "yplus_area": yplus_area(d)}
            fo = of.read_forces(d)
            if r["ok"] and fo is not None:
                c = of.coefficients(case, fo)
                entry.update({k: c.get(k) for k in ("CL", "CD", "Cm", "CX", "CZ", "CDv", "unsteadiness")})
            res.setdefault(var, {})[key] = entry
            rf.write_text(json.dumps(res, indent=1, default=float))
            print(var, key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()
                             if k in ("ok", "CL", "CD", "Cm", "CDv", "cells", "seconds")},
                  "y+", {k: round(v["avg"], 2) for k, v in entry["yplus"].items()}, "y+ area", entry["yplus_area"],
                  flush=True)
    rf.write_text(json.dumps(res, indent=1, default=float))
    print("\nalpha | " + " | ".join(f"{v}: CL CD L/D Cm" for v in res))
    for al in sorted({float(k) for v in res.values() for k in v}):
        row = []
        for v in res:
            e = res[v].get(f"{al:g}", {})
            row.append("%.3f %.4f %.1f %+.4f" % (e["CL"], e["CD"], e["CL"] / e["CD"], e["Cm"]) if e.get("CL") else "-")
        print(f"{al:5g} | " + " | ".join(row))


if __name__ == "__main__":
    main()

"""Static aeroelastic consistency of the RANS shapes: iterate steady RANS <-> structure with the CFD surface pressure.

    uv run python scripts/rans_static_fsi.py --design 591 --structure v2b --alpha 6 --V 5 [--iters 4]

Every RANS of the study (and of the structural review) deforms the paper with the *VLM* loads (modal aeroelastic
solution) and then runs the CFD on that frozen shape. The coupled URANS flight deforms it with the CFD pressure
instead - and for the soft v2b structure it trimmed at Cm ~ 0 where the steady v2b sweep says Cm ~ +0.02 at every
angle (no trim). This script runs the static fluid-structure iteration with steady RANS:
    shape_0 = VLM-load shape (as in the study) -> RANS -> CFD paper pressure -> modal loads (inertia relief)
    -> eta = Q / omega^2 -> relaxed shape -> RANS -> ...
Writes data/urans_dev/static_fsi/<design>_<structure>_a<alpha>_V<V>/fsi.json (CL, CD, Cm, deflection per iteration).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RHO = 1.204


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=591)
    ap.add_argument("--structure", default="v2b")
    ap.add_argument("--alpha", type=float, default=6.0)
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--relax", type=float, default=0.7)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.environ["PAPERFOLD_STRUCTURE"] = a.structure
    import pyvista as pv
    from scipy.spatial import cKDTree
    from paperfold.aero.panels import deflect_flaps
    from paperfold.cfd import openfoam as of
    from paperfold.surrogate import db
    from paperfold.surrogate import pipeline as pl
    params = db.get_design(a.design)["params"]
    plane, am, mm = pl.lofi_model(params)
    lofi, lat, ref = pl.lofi_eval(params, a.alpha, 0.0, a.V, True)
    out = ROOT / "data" / "urans_dev" / "static_fsi" / f"{a.design}_{a.structure}_a{a.alpha:g}_V{a.V:g}"
    out.mkdir(parents=True, exist_ok=True)
    fj = out / "fsi.json"
    hist = json.loads(fj.read_text()) if fj.exists() else []
    # VLM-load shape (what the study / review RANS used): modal amplitudes of the low-fidelity solution
    from paperfold.aero.vlm import FlowCondition
    eta = mm.solve(FlowCondition(V=a.V, alpha=a.alpha)).eta.copy()
    if hist:
        eta = np.array(hist[-1]["eta_next"])
    for it in range(len(hist), a.iters + 1):
        U = (mm.Phi @ eta).reshape(-1, 3)
        dmax = float(np.linalg.norm(U, axis=1).max())
        P = deflect_flaps(am.lat0, am.displaced_lattice(U).P)
        d = out / f"it{it}"
        if not (d / "status.txt").exists() or "done" not in (d / "status.txt").read_text():
            case = of.CFDCase(f"it{it}", V=a.V, alpha=a.alpha, beta=0.0, ref=ref,
                              settings=of.CFDSettings(n_procs=a.procs, n_iter=600),
                              meta={"design": a.design, "structure": a.structure, "purpose": "static FSI", "it": it})
            of.write_case(d, of.lattice_triangles(P), case)
            print(f"iteration {it}: RANS on the {'VLM-load' if it == 0 else 'CFD-load'} shape (max deflection "
                  f"{dmax * 1e3:.2f} mm) ...", flush=True)
            r = of.run_case(d)
            if not r["ok"]:
                raise SystemExit(f"RANS failed: {d}")
            case_ = case
        else:
            m = json.loads((d / "case.json").read_text())["case"]
            m["settings"] = of.CFDSettings(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in m["settings"].items()})
            case_ = of.CFDCase(**m)
        c = of.coefficients(case_, of.read_forces(d))
        # CFD paper pressure -> lattice panels -> nodal loads (inertia relief) -> static modal response
        tree = cKDTree(P.mean(1))
        pf = np.zeros((len(P), 3))
        for f in (d / "VTK").glob("paper*/*.vtk"):
            s = pv.read(str(f)).compute_cell_sizes(length=False, volume=False)
            n = s.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False,
                                  consistent_normals=False, split_vertices=False)["Normals"]
            Fc = RHO * np.asarray(s.cell_data["p"])[:, None] * np.asarray(s.cell_data["Area"])[:, None] * n
            _, idx = tree.query(s.cell_centers().points)
            np.add.at(pf, idx, Fc)
        fn = am.nodal_loads(pf)
        fn = fn - am.shell.mass[:, None] * (fn.sum(0) / am.shell.mass.sum())[None, :]
        Q = mm.Phi.T @ fn.ravel()
        eta_cfd = Q / mm.w2
        Uc = (mm.Phi @ eta_cfd).reshape(-1, 3)
        dc = float(np.linalg.norm(Uc, axis=1).max())
        if dc > 0.02:
            eta_cfd *= 0.02 / dc
        eta_next = eta + a.relax * (eta_cfd - eta)
        rec = {"it": it, "CL": float(c["CL"]), "CD": float(c["CD"]), "Cm": float(c["Cm"]), "CX": float(c["CX"]),
               "CZ": float(c["CZ"]), "defl_mm": dmax * 1e3,
               "defl_cfd_mm": dc * 1e3, "shape_change": float(np.linalg.norm(eta_cfd - eta) / max(np.linalg.norm(eta), 1e-12)),
               "eta": eta.tolist(), "eta_next": eta_next.tolist(),
               "vlm": {k: lofi[k] for k in ("CL", "Cm")} if it == 0 else None}
        hist.append(rec)
        fj.write_text(json.dumps(hist, indent=0))
        print(f"  it {it}: CL {c['CL']:.4f} CD {c['CD']:.4f} Cm {c['Cm']:+.4f}  deflection {dmax * 1e3:.2f} mm -> CFD-load "
              f"shape {dc * 1e3:.2f} mm (relative change {rec['shape_change']:.2f})", flush=True)
        eta = eta_next
    print("Cm: VLM-load shape %+.4f -> CFD-consistent %+.4f" % (hist[0]["Cm"], hist[-1]["Cm"]))


if __name__ == "__main__":
    main()

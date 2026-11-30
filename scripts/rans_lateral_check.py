"""Lateral-directional check with RANS: sideslip derivatives of a design vs the vortex lattice (same shapes).

    uv run python scripts/rans_lateral_check.py --design 591 [--alpha 6 --V 5 --beta 5] [--structure v1]

The study's RANS acceptance only anchored the longitudinal coefficients (CX, CZ, Cm); the lateral derivatives of the
flight tables come from the VLM. The coupled URANS flight turned and spiralled, so this checks Cy_beta, Cl_beta,
Cn_beta with two steady RANS cases at +-beta (isolated: data/urans_dev/lateral, not in the database).
Body axes (x fwd, y right, z down); beta > 0 = wind from the right; Cn_beta > 0 is weathercock-stable, Cl_beta < 0 is
the stabilising dihedral effect.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--design", type=int, default=591)
ap.add_argument("--alpha", type=float, default=6.0)
ap.add_argument("--V", type=float, default=5.0)
ap.add_argument("--beta", type=float, default=5.0)
ap.add_argument("--structure", default="v1")
ap.add_argument("--procs", type=int, default=12)
a = ap.parse_args()
os.environ["PAPERFOLD_STRUCTURE"] = a.structure

from paperfold.aero.panels import deflect_flaps  # noqa: E402
from paperfold.cfd import openfoam as of  # noqa: E402
from paperfold.surrogate import db  # noqa: E402
from paperfold.surrogate import pipeline as pl  # noqa: E402

params = db.get_design(a.design)["params"]
out = ROOT / "data" / "urans_dev" / "lateral" / f"{a.design}_{a.structure}"
res = {}
for b in (a.beta, -a.beta):
    lofi, lat, ref = pl.lofi_eval(params, a.alpha, b, a.V, True)
    d = out / f"a{a.alpha:g}_b{b:g}"
    if not (d / "status.txt").exists() or "done" not in (d / "status.txt").read_text():
        P = deflect_flaps(pl.lofi_model(params)[1].lat0, lat.P)
        case = of.CFDCase(d.name, V=a.V, alpha=a.alpha, beta=b, ref=ref,
                          settings=of.CFDSettings(n_procs=a.procs, n_iter=600), meta={"purpose": "lateral check"})
        of.write_case(d, of.lattice_triangles(P), case)
        print("RANS", d.name, flush=True)
        r = of.run_case(d)
        if not r["ok"]:
            raise SystemExit(f"case {d} failed")
    meta = json.loads((d / "case.json").read_text())["case"]
    meta["settings"] = of.CFDSettings(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["settings"].items()})
    cf = of.coefficients(of.CFDCase(**meta), of.read_forces(d))
    res[b] = {"rans": {k: cf[k] for k in ("CY", "Cl", "Cn", "CL", "Cm")}, "vlm": {k: lofi[k] for k in ("CY", "Cl", "Cn", "CL", "Cm")}}
db_ = np.radians(2 * a.beta)
out_d = {"alpha": a.alpha, "V": a.V, "beta": a.beta, "points": {str(k): v for k, v in res.items()}}
for src in ("rans", "vlm"):
    der = {k: (res[a.beta][src][k] - res[-a.beta][src][k]) / db_ for k in ("CY", "Cl", "Cn")}
    out_d[f"{src}_derivatives_per_rad"] = der
    print(f"{src.upper():4s}: CY_beta {der['CY']:+.4f}  Cl_beta {der['Cl']:+.4f}  Cn_beta {der['Cn']:+.4f}  (per rad)")
(out / "lateral.json").write_text(json.dumps(out_d, indent=1))

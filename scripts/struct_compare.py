"""Structural model v1 vs v2 on real designs: modes, divergence, deflection and elastic aero coefficients.

    uv run python scripts/struct_compare.py [--designs 591,463] [--out data/struct_dev]

Configurations (see paperfold.model.STRUCTURE_MODELS):
  A v1 (current)          membrane x0.01, ties, bending_factor 10
  B v1, bf 1              calibration removed only
  C full membrane, ties   bf 1
  D v2                    full membrane, physical offsets, frictionless contact, bf 1
  E v2 bonded             laminate upper bound
  F v2, 5 mm mesh         mesh convergence
Elastic coefficients from the linear modal model (uncalibrated VLM; the comparison is between structural models).
Contacts: with the static aeroelastic solution at alpha 8, 9 m/s, every contact whose layers would move apart is
counted ("tensile": the penalty is holding layers together that would open in reality).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic  # noqa: E402
from paperfold.aero.vlm import FlowCondition  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.surrogate import db  # noqa: E402

CONFIGS = {
    "A v1 (current)": (dict(model="v1"), 0.008),
    "B v1, bf 1": (dict(model="v1", bending_factor=1.0), 0.008),
    "C full membrane, ties, bf 1": (dict(model="v1", bending_factor=1.0, membrane_factor=1.0), 0.008),
    "D v2": (dict(model="v2"), 0.008),
    "E v2 bonded": (dict(model="v2", layers="bonded", contact_factor=1e3), 0.008),
    "F v2, 5 mm mesh": (dict(model="v2"), 0.005),
    "G v2b (bonded layers)": (dict(model="v2b"), 0.008),
}


def tensile_contacts(sh, U):
    """Fraction of contacts that open under U (layers moving apart) and the summed adhesive force [N]."""
    if sh.G is None or sh.layers != "contact":
        return None
    g = sh.contact_gaps(U)
    c = sh.contacts
    sgn = np.sign((c["d0"] * c["n"]).sum(1))          # rest offset direction: target layer -> vertex
    opening = g * sgn
    ten = (opening > 1e-9) & (sgn != 0)
    return {"n": int(len(g)), "tensile_frac": float(ten.mean()), "adhesive_N": float((sh.k_contact * opening[ten]).sum()),
            "max_open_um": float(opening.max() * 1e6) if len(g) else 0.0}


def evaluate(params, cfg, mesh_h, n_modes=12):
    t0 = time.time()
    plane = PaperPlane.from_params(params, mesh_h=mesh_h)
    am = AeroelasticModel(plane, shell_kwargs=cfg)
    sh = am.shell
    mm = ModalAeroelastic(am, n_modes=n_modes)
    out = {"nodes": int(sh.n), "build_s": round(time.time() - t0, 1),
           "couplings": int(len(sh.ties)) if sh.layers == "ties" else int(sh.G.shape[0]),
           "freq_hz": [round(float(f), 2) for f in mm.freq_hz[:6]],
           "divergence_mps": round(mm.divergence_speed(), 1)}
    for V in (5.0, 9.0):
        r = {}
        for a in (7.0, 8.0, 9.0):
            res = mm.solve(FlowCondition(V=V, alpha=a))
            r[a] = res
        m8 = r[8.0]
        rig = m8.aero_rigid
        sm = -(r[9.0].coeffs["Cm"] - r[7.0].coeffs["Cm"]) / (r[9.0].coeffs["CL"] - r[7.0].coeffs["CL"])
        sm_r = -(r[9.0].aero_rigid.Cm - r[7.0].aero_rigid.Cm) / (r[9.0].aero_rigid.CL - r[7.0].aero_rigid.CL)
        out[f"V{V:.0f}"] = {"max_defl_mm": round(m8.max_deflection * 1e3, 3),
                            "dCL": round(m8.coeffs["CL"] - rig.CL, 4), "dCm": round(m8.coeffs["Cm"] - rig.Cm, 4),
                            "SM_elastic_pct": round(100 * sm, 2), "SM_rigid_pct": round(100 * sm_r, 2)}
        if V == 9.0:
            out["contacts_a8_V9"] = tensile_contacts(sh, m8.U)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", default="591,463")
    ap.add_argument("--configs", default="")
    ap.add_argument("--out", default=str(ROOT / "data" / "struct_dev"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "compare_designs.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    names = [c for c in CONFIGS if not a.configs or any(c.startswith(k) for k in a.configs.split(","))]
    for did in (int(x) for x in a.designs.split(",")):
        d = db.get_design(did)
        params = d["params"]
        rd = res.setdefault(str(did), {"name": d["name"]})
        for name in names:
            cfg, mh = CONFIGS[name]
            rd[name] = evaluate(params, cfg, mh)
            print(did, name, json.dumps(rd[name]), flush=True)
            path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

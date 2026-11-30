"""Compact, physics-structured RANS calibration of the low-fidelity aero tables.

The 20-input GP surrogate never beat "no correction" in cross-validation (too many inputs for ~160 runs).
RANS shows a *structured* low-fidelity error instead, driven by the planform aspect ratio AR = b^2 / S:

* neutral point: the elastic VLM puts it too far forward on low-AR swept planforms (lock / dart: static margin
  +6..8 % of c_ref too low), about right for AR ~ 3 (straight wide wings);
* lift slope: RANS above the VLM at low AR (leading-edge vortex lift), below it at AR >= 2.5 (low-Re slope loss).

Model (per design, alpha <= 16 deg, from the run's VLM coefficients):
    dCm = a0 + a1 AR + (b0 + b1 AR) CL_vlm          (Cm offset + AR-dependent neutral-point shift)
    dCL = (k0 + k1 AR) CL_vlm                       (AR-dependent lift-slope factor)
dCL is applied as a normal-force change (dCZ = -dCL cos a). Fitted by least squares; ``crossval`` gives the
leave-one-design-out RMSE against no correction (the quality gate of ``pipeline.quality_gate`` applies).
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

ALPHA_MAX = 16.5


def samples(V: float = 5.0) -> list[dict]:
    """Valid elastic RANS runs (beta = 0) with their VLM values and the design's aspect ratio."""
    from . import db
    rows = [r for r in db.runs("done") if r["aeroelastic"] and r["beta"] == 0 and r["cfd"] and r["lofi"]
            and r["alpha"] <= ALPHA_MAX and abs(r["V"] - V) < 1.0]
    out = []
    for r in rows:
        try:
            ref = json.loads((Path(r["case_dir"]) / "case.json").read_text())["case"]["ref"]
        except Exception:  # noqa: BLE001
            continue
        out.append({"design": r["design_id"], "AR": ref["b"] ** 2 / ref["S"], "alpha": r["alpha"],
                    "CL_v": r["lofi"]["CL"], "Cm_v": r["lofi"]["Cm"], "CL_r": r["cfd"]["CL"], "Cm_r": r["cfd"]["Cm"]})
    return out


def _X(s, which):
    AR, CL = np.array([x["AR"] for x in s]), np.array([x["CL_v"] for x in s])
    if which == "Cm":
        return np.c_[np.ones_like(AR), AR, CL, AR * CL]
    return np.c_[CL, AR * CL]


def fit(s: list[dict]) -> dict:
    Xm, Xl = _X(s, "Cm"), _X(s, "CL")
    ym = np.array([x["Cm_r"] - x["Cm_v"] for x in s])
    yl = np.array([x["CL_r"] - x["CL_v"] for x in s])
    return {"Cm": np.linalg.lstsq(Xm, ym, rcond=None)[0].tolist(), "CL": np.linalg.lstsq(Xl, yl, rcond=None)[0].tolist(),
            "n": len(s), "designs": len({x["design"] for x in s})}


def predict(coef: dict, AR: float, CL_v):
    CL_v = np.asarray(CL_v, float)
    a0, a1, b0, b1 = coef["Cm"]
    k0, k1 = coef["CL"]
    return a0 + a1 * AR + (b0 + b1 * AR) * CL_v, (k0 + k1 * AR) * CL_v


def crossval(s: list[dict]) -> dict:
    """Leave-one-design-out RMSE of the corrected VLM vs no correction, for CL and Cm."""
    des = sorted({x["design"] for x in s})
    err = collections.defaultdict(list)
    for d in des:
        tr = [x for x in s if x["design"] != d]
        te = [x for x in s if x["design"] == d]
        if len({x["design"] for x in tr}) < 5:
            continue
        c = fit(tr)
        for x in te:
            dcm, dcl = predict(c, x["AR"], x["CL_v"])
            err["Cm_corr"].append(x["Cm_v"] + dcm - x["Cm_r"])
            err["Cm_none"].append(x["Cm_v"] - x["Cm_r"])
            err["CL_corr"].append(x["CL_v"] + dcl - x["CL_r"])
            err["CL_none"].append(x["CL_v"] - x["CL_r"])
    r = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in err.items()}
    r["gate_Cm"] = r["Cm_corr"] < 0.85 * r["Cm_none"]
    r["gate_CL"] = r["CL_corr"] < 0.85 * r["CL_none"]
    return r


def static_margin_shift(coef: dict, AR: float) -> float:
    """Neutral-point shift implied by the calibration: d(SM) = -(b0 + b1 AR) (fraction of c_ref)."""
    return -(coef["Cm"][2] + coef["Cm"][3] * AR)


# ------------------------------------------------------------------ persistence (active calibration)
def _path():
    from . import db
    return Path(db.DATA) / "models" / "calib.json"


def refit(save: bool = True) -> dict:
    """Fit on all valid RANS runs, cross-validate (leave one design out) and store; returns the record."""
    import hashlib
    import time
    s = samples()
    if len({x["design"] for x in s}) < 6:
        return {}
    c, cv = fit(s), crossval(s)
    rec = {"coef": c, "cv": cv, "time": time.time(), "n": c["n"], "designs": c["designs"]}
    rec["version"] = hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]
    if save:
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1))
    return rec


DEFAULT = Path(__file__).with_name("calib_default.json")   # fit of the published study (run 7, 54 designs)


def load_active() -> dict | None:
    """Calibration to apply (coefficients of failed gates zeroed) or None.

    Uses data/models/calib.json (written by ``refit`` from this machine's RANS runs); without it - e.g. a fresh
    clone without the data folder - the calibration shipped with the package (``calib_default.json``, the fit of
    the published study) is used, so the aero tables match the study report."""
    p = _path()
    if not p.exists():
        p = DEFAULT
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    c = dict(rec["coef"])
    if not rec["cv"].get("gate_Cm"):
        c["Cm"] = [0.0, 0.0, 0.0, 0.0]
    if not rec["cv"].get("gate_CL"):
        c["CL"] = [0.0, 0.0]
    if not any(c["Cm"]) and not any(c["CL"]):
        return None
    c["version"] = rec["version"]
    return c


def apply(C: np.ndarray, alphas, AR: float, coef: dict, a_full: float = 16.0, a_zero: float = 24.0) -> np.ndarray:
    """Calibrated attached-flow coefficients C (6, na, nb, nv) [CX, CY, CZ, Cl, Cm, Cn] (body axes, before the
    stall blend). Full strength for |alpha| <= a_full, tapered to 0 at a_zero (no RANS data beyond)."""
    out = C.copy()
    al = np.radians(np.asarray(alphas, float))
    taper = np.clip((a_zero - np.abs(np.degrees(al))) / (a_zero - a_full), 0.0, 1.0)
    for i, a in enumerate(al):
        if taper[i] <= 0:
            continue
        CL_v = C[0, i] * np.sin(a) - C[2, i] * np.cos(a)
        dcm, dcl = predict(coef, AR, CL_v)
        out[0, i] += taper[i] * dcl * np.sin(a)          # lift change normal to the freestream: drag unchanged
        out[2, i] -= taper[i] * dcl * np.cos(a)
        out[4, i] += taper[i] * dcm
    return out

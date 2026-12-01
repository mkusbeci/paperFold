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

Lateral (added 2026-12-01 after the coupled URANS flight turned): the RANS sideslip runs (one beta per design, odd
coefficients -> derivative = C / beta) show the VLM over-predicting the dihedral effect Cl_beta, most of all on
designs with sharp free wing tips (no winglet; RANS 0.25-0.5 of the VLM for winglet-less locks, within 0.02 with
winglets >= 3 mm):
    dCl_beta = (m + n f_tip) CL_vlm,   f_tip = exp(-winglet / 3 mm)      (per rad)
Cn_beta: no tested form beats "no correction" by the gate margin (LOO 0.021 vs 0.024), so it is left as the VLM's.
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


TIP_SCALE = 0.003          # m, winglet height at which the wing tip stops behaving like a free sharp edge


def lateral_samples() -> list[dict]:
    """Valid elastic RANS sideslip runs (attached range) with their VLM values and the free-tip feature."""
    from . import db
    rows = [r for r in db.runs("done") if r["aeroelastic"] and abs(r["beta"]) > 0.5 and r["cfd"] and r["lofi"]
            and -5.0 <= r["alpha"] <= ALPHA_MAX]
    out = []
    for r in rows:
        try:
            p = db.get_design(r["design_id"])["params"]
        except Exception:  # noqa: BLE001
            continue
        b = np.radians(r["beta"])
        # outlier guard: paper-plane lateral derivatives are |Cl_beta| < 0.6, |Cn_beta| < 0.3 per rad; one early
        # active-learning run (design 167, V 10 m/s) has VLM Cn_beta -0.82 and RANS -1.09 (broken geometry)
        if max(abs(r["lofi"]["Cn"]), abs(r["cfd"]["Cn"])) / b > 0.3 or max(abs(r["lofi"]["Cl"]), abs(r["cfd"]["Cl"])) / b > 0.6:
            continue
        out.append({"design": r["design_id"], "alpha": r["alpha"], "CL_v": r["lofi"]["CL"],
                    "f_tip": float(np.exp(-float(p.get("winglet", 0.0)) / TIP_SCALE)),
                    "Clb_v": r["lofi"]["Cl"] / b, "Clb_r": r["cfd"]["Cl"] / b,
                    "Cnb_v": r["lofi"]["Cn"] / b, "Cnb_r": r["cfd"]["Cn"] / b})
    return out


def _Xlat(s):
    CL, ft = np.array([x["CL_v"] for x in s]), np.array([x["f_tip"] for x in s])
    return np.c_[CL, ft * CL]


def fit_lateral(s: list[dict]) -> list:
    y = np.array([x["Clb_r"] - x["Clb_v"] for x in s])
    return np.linalg.lstsq(_Xlat(s), y, rcond=None)[0].tolist()


def crossval_lateral(s: list[dict]) -> dict:
    des = sorted({x["design"] for x in s})
    e, e0, n0 = [], [], []
    for d in des:
        tr = [x for x in s if x["design"] != d]
        te = [x for x in s if x["design"] == d]
        if len(tr) < 8:
            continue
        c = np.array(fit_lateral(tr))
        e += list(np.array([x["Clb_r"] - x["Clb_v"] for x in te]) - _Xlat(te) @ c)
        e0 += [x["Clb_r"] - x["Clb_v"] for x in te]
        n0 += [x["Cnb_r"] - x["Cnb_v"] for x in te]
    if not e:
        return {"gate_lat": False}
    r = {"Clb_corr": float(np.sqrt(np.mean(np.square(e)))), "Clb_none": float(np.sqrt(np.mean(np.square(e0)))),
         "Cnb_none": float(np.sqrt(np.mean(np.square(n0)))), "n_lat": len(e0), "designs_lat": len(des)}
    r["gate_lat"] = r["Clb_corr"] < 0.85 * r["Clb_none"]
    return r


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
    sl = lateral_samples()
    if len({x["design"] for x in sl}) >= 8:
        c["lat"] = fit_lateral(sl)
        cv.update(crossval_lateral(sl))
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
    if not rec["cv"].get("gate_lat") or "lat" not in c:
        c["lat"] = [0.0, 0.0]
    if not any(c["Cm"]) and not any(c["CL"]) and not any(c["lat"]):
        return None
    c["version"] = rec["version"]
    return c


def lateral_shift(coef: dict, CL_v, winglet: float):
    """Cl_beta increment (per rad) of the lateral calibration."""
    m, n = (coef.get("lat") or [0.0, 0.0])[:2]
    return (m + n * np.exp(-float(winglet) / TIP_SCALE)) * np.asarray(CL_v, float)


def apply(C: np.ndarray, alphas, AR: float, coef: dict, a_full: float = 16.0, a_zero: float = 24.0,
          betas=None, winglet: float | None = None) -> np.ndarray:
    """Calibrated attached-flow coefficients C (6, na, nb, nv) [CX, CY, CZ, Cl, Cm, Cn] (body axes, before the
    stall blend). Full strength for |alpha| <= a_full, tapered to 0 at a_zero (no RANS data beyond).
    The lateral (Cl_beta) term needs the table's sideslip grid ``betas`` (deg) and the design's ``winglet`` height."""
    out = C.copy()
    lat = betas is not None and winglet is not None and any(coef.get("lat") or [])
    bet = np.radians(np.asarray(betas, float)) if lat else None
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
        if lat:
            # CL at beta = 0 (nearest beta), the correction is odd in beta
            j0 = int(np.argmin(np.abs(bet)))
            dclb = lateral_shift(coef, CL_v[j0], winglet)          # (nv,)
            out[3, i] += taper[i] * dclb[None, :] * bet[:, None]
    return out

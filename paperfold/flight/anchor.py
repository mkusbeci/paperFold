"""RANS-anchored aero tables: shift a low-fidelity table onto a design's own RANS alpha sweep.

Used by the RANS acceptance stage (``scripts/rans_acceptance.py``) and for flights "on the RANS polar" (video,
reports).  The longitudinal coefficients (CX, CZ, Cm) at beta = 0, V = 5 m/s are matched to the RANS points by a
shift that is linear in alpha inside the RANS range and tapers to zero over ``TAPER`` deg outside it; the same
shift is applied at every speed and sideslip.  ``retrim_alpha`` adds a constant Cm shift that puts the trim back at
that angle (= an elevator tweak by the thrower: VLM and RANS Cm differ by 0.01-0.03, the slope is what matters).
"""
from __future__ import annotations

import numpy as np

TAPER = 10.0
LAT = (("CY", 1), ("Cl", 3), ("Cn", 5))


def rans_points(design_id: int, V: float = 5.0) -> dict:
    """{alpha: RANS coefficient dict} of the finished beta = 0 runs of a design at speed V."""
    from ..surrogate import db
    rows = db.q("select alpha, cfd from cfd_runs where design_id=? and status='done' and V=? and beta=0 and aeroelastic=1 "
                "order by alpha", (design_id, V))
    pts = {}
    for r in rows:
        c = db.loads(r["cfd"])
        if c and all(k in c for k in ("CX", "CZ", "Cm")):
            pts[float(r["alpha"])] = c
    return pts


def fsi_points(design_id: int, V: float = 5.0, structure: str = "v1", min_iterations: int = 4) -> dict:
    """{alpha: RANS coefficients on the CFD-consistent elastic shape} from the static fluid-structure iterations
    (``scripts/rans_static_fsi.py``, last iteration of data/urans_dev/static_fsi/<id>_<structure>_a<alpha>_V<V>).

    The study's RANS cases deform the paper with the VLM loads, which bend it 2-4x too much (STRUCTURE_REVIEW.md
    section 8); these points use the shape the RANS pressure itself produces."""
    import json
    from pathlib import Path
    base = Path(__file__).resolve().parents[2] / "data" / "urans_dev" / "static_fsi"
    pts = {}
    for f in base.glob(f"{design_id}_{structure}_a*_V{V:g}/fsi.json"):
        try:
            h = json.loads(f.read_text())
            a = float(f.parent.name.split("_a")[1].split("_V")[0])
        except (ValueError, OSError, IndexError):
            continue
        if len(h) >= min_iterations and all(k in h[-1] for k in ("CX", "CZ", "Cm")):   # unfinished runs don't count
            pts[a] = {k: h[-1][k] for k in ("CX", "CZ", "Cm", "CL", "CD")}
            pts[a]["fsi_iterations"] = len(h)
    return dict(sorted(pts.items()))


def anchor_points(anchor: dict) -> dict:
    """The RANS points an anchor dict refers to: ``{"design_id", "shapes": "fsi"}`` -> ``fsi_points`` (CFD-consistent
    elastic shapes, acceptance stage G), otherwise the study sweep (``rans_points``, VLM-load shapes)."""
    did = int(anchor["design_id"])
    return fsi_points(did) if anchor.get("shapes") == "fsi" else rans_points(did)


def rans_trim(pts: dict):
    """Stable trim from the RANS points alone: Cm = 0 with dCm/dalpha < 0 and CL > 0 (linear interpolation)."""
    a = np.array(sorted(pts))
    cm = np.array([pts[x]["Cm"] for x in a])
    cl = np.array([pts[x]["CL"] for x in a])
    for i in range(len(a) - 1):
        if cm[i] >= 0 > cm[i + 1] or (cm[i] > 0 and cm[i + 1] == 0):
            t = cm[i] / (cm[i] - cm[i + 1])
            clt = cl[i] + t * (cl[i + 1] - cl[i])
            if clt > 0:
                return {"alpha": float(a[i] + t * (a[i + 1] - a[i])), "CL": float(clt),
                        "sm": float(-(cm[i + 1] - cm[i]) / (cl[i + 1] - cl[i]))}
    return None


def anchor_table(tab, pts: dict, V: float = 5.0, retrim_alpha: float | None = None) -> float:
    """Shift ``tab`` (in place) onto the RANS points; returns the constant Cm shift used for re-trimming."""
    ar = np.array(sorted(pts))
    dl = {idx: np.array([pts[a][k] - tab.coeffs(a, 0.0, V)[idx] for a in ar])
          for k, idx in (("CX", 0), ("CZ", 2), ("Cm", 4))}
    lo, hi = ar[0], ar[-1]
    for i, a in enumerate(tab.alpha):
        if a < lo - TAPER or a > hi + TAPER:
            continue
        w = 1.0 if lo <= a <= hi else 1.0 - (lo - a) / TAPER if a < lo else 1.0 - (a - hi) / TAPER
        for idx, v in dl.items():
            tab.C[idx, i] += w * np.interp(a, ar, v)
    shift = 0.0
    if retrim_alpha is not None:
        shift = -float(tab.coeffs(retrim_alpha, 0.0, V)[4])
        tab.C[4] += shift
    tab.meta.setdefault("corrections", []).append("rans_anchor" + ("+retrim" if retrim_alpha is not None else ""))
    return shift


def rans_lateral(design_id: int, V: float = 5.0) -> dict:
    """{alpha: {CY_beta, Cl_beta, Cn_beta} per rad} from a design's finished RANS sideslip runs at speed V.
    Odd coefficients: derivative = (C(beta) - C(0)) / beta, with C(0) from a beta = 0 run at the same alpha if there
    is one (removes the small asymmetry of the baffle mesh), else C(0) = 0; pairs at +-beta are averaged."""
    from ..surrogate import db
    rows = db.q("select alpha, beta, cfd from cfd_runs where design_id=? and status='done' and abs(V-?)<0.01 and "
                "aeroelastic=1 order by alpha", (design_id, V))
    zero = {round(float(r["alpha"]), 3): db.loads(r["cfd"]) for r in rows if r["beta"] == 0}
    acc: dict = {}
    for r in rows:
        if abs(r["beta"]) < 0.5:
            continue
        c = db.loads(r["cfd"])
        a = round(float(r["alpha"]), 3)
        c0 = zero.get(a, {})
        b = np.radians(r["beta"])
        acc.setdefault(a, []).append({f"{k}_beta": (c[k] - c0.get(k, 0.0)) / b for k, _ in LAT})
    return {a: {k: float(np.mean([d[k] for d in v])) for k in v[0]} for a, v in acc.items()}


def anchor_lateral(tab, derivs: dict, V: float = 5.0, a_full: float = 16.0) -> dict:
    """Shift the table's sideslip derivatives (CY, Cl, Cn per rad) onto RANS values at the RANS angles (in place).

    The increment is odd in beta (linear), interpolated in alpha between the RANS angles, constant outside them up to
    ``a_full`` and tapered to zero over ``TAPER`` deg beyond (no RANS data there). Returns the increments applied."""
    al = np.array(sorted(derivs))
    if not len(al):
        return {}
    db_ = np.radians(5.0)
    inc = {}
    for k, idx in LAT:
        tv = np.array([(tab.coeffs(a, 5.0, V)[idx] - tab.coeffs(a, -5.0, V)[idx]) / (2 * db_) for a in al])
        inc[k] = np.array([derivs[a][f"{k}_beta"] for a in al]) - tv
    bet = np.radians(tab.beta)
    for i, a in enumerate(tab.alpha):
        w = 1.0 if abs(a) <= a_full else max(0.0, 1.0 - (abs(a) - a_full) / TAPER)
        if w <= 0:
            continue
        for k, idx in LAT:
            tab.C[idx, i] += w * np.interp(a, al, inc[k])[None] * bet[:, None]
    tab.meta.setdefault("corrections", []).append("rans_lateral")
    return {k: v.tolist() for k, v in inc.items()} | {"alpha": al.tolist()}

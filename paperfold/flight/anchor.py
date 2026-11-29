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

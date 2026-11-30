"""Parametric paper airplane designs built with the fold engine.

All designs start from one A4 sheet (portrait, nose at the top) and use at
most 3 cuts, no glue.  The ``classic`` family covers the schoolyard dart, the
"arrow"/glider and blunt-nose gliders with optional winglets and elevator
flaps.  Its continuous parameters form the design space used for surrogate
training (see ``PARAM_SPACE``).

Fold sequence of the classic family
-----------------------------------
1. right top corner folded to the centre line (angle ``nose_angle1`` from the
   centre line; 45 deg = corner exactly onto the centre line)
2. same on the left
3. (optional, ``nose_angle2`` > 0) second fold of the new edges to the centre
4. (optional, ``nose_drop`` > 0) tip folded down -> blunt, heavier nose
5. fold in half along the centre line (flaps outside)
6. (optional, ``winglet`` > 0) wing tips folded through the whole stack
7. (optional, ``elevator`` != 0) two slits through the stack at the trailing
   edge (2 cuts) and the flap between them folded -> elevators on both wings
8. right wing fold (keel depth ``keel_nose`` .. ``keel_tail``)
9. left wing fold
3D angles: wings at 90 - dihedral, winglets at ``winglet_angle``, elevators
at ``elevator`` (deg, positive = trailing edge up).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from shapely.geometry import Polygon, box

from .fold import A4_H, A4_W, FoldEngine

# name: (min, max, default, unit, description)
PARAM_SPACE = {
    "nose_angle1": (30.0, 45.0, 45.0, "deg", "first corner fold, angle from centre line"),
    "nose_angle2": (0.0, 28.0, 22.5, "deg", "second edge fold angle from centre line (0 = none)"),
    "nose_drop": (0.0, 0.07, 0.0, "m", "tip folded down by this distance (blunt nose)"),
    "keel_nose": (0.008, 0.035, 0.015, "m", "keel depth at the nose"),
    "keel_tail": (0.012, 0.050, 0.030, "m", "keel depth at the tail"),
    "dihedral": (-5.0, 15.0, 5.0, "deg", "wing dihedral"),
    "winglet": (0.0, 0.03, 0.0, "m", "winglet height (0 = none)"),
    "winglet_angle": (60.0, 100.0, 90.0, "deg", "winglet fold angle"),
    "elevator": (-10.0, 25.0, 0.0, "deg", "elevator deflection, + = trailing edge up"),
    "elevator_span": (0.015, 0.04, 0.025, "m", "elevator flap width (between the two slits)"),
    "elevator_chord": (0.01, 0.025, 0.015, "m", "elevator slit length"),
    "gsm": (70.0, 120.0, 80.0, "g/m2", "paper grammage"),
    "landscape": (0.0, 1.0, 0.0, "-", ">= 0.5: landscape sheet (nose on the long edge)"),
}

PRESETS = {
    # classic schoolyard dart, flat (needs up-elevator to glide: trims at CL~0 without it)
    "dart": dict(nose_angle1=45.0, nose_angle2=22.5, nose_drop=0.0, keel_nose=0.012, keel_tail=0.028,
                 dihedral=5.0, winglet=0.0, elevator=0.0),
    # dart with elevator slits, trimmed for a ~5 m/s glide (calibrated tables, scripts/tune_presets_calibrated.py;
    # 1 deg: valid in the study (margin 3.8 %, 9.2 m mean); >= 2 deg the margin drops below 3 %)
    "dart_elevator": dict(nose_angle1=45.0, nose_angle2=22.5, nose_drop=0.0, keel_nose=0.012, keel_tail=0.028,
                          dihedral=5.0, winglet=0.0, elevator=1.0),
    # blunt tip; on the run-7 calibrated tables it trims at alpha ~6 deg with a 4.6 % margin at 5 m/s (glide
    # ~5.4 m/s), but its margin at 6.5 m/s stays below 3 % for every elevator angle, so the study's stability rule
    # rejects it (the report's arrow reference is flown on its own RANS polar instead)
    "arrow": dict(nose_angle1=45.0, nose_angle2=22.5, nose_drop=0.035, keel_nose=0.015, keel_tail=0.025,
                  dihedral=6.0, winglet=0.0, elevator=4.0),
    "winglet_dart": dict(nose_angle1=40.0, nose_angle2=20.0, nose_drop=0.02, keel_nose=0.012, keel_tail=0.03,
                         dihedral=3.0, winglet=0.015, elevator=4.0),
    # wide blunt glider: CG behind the neutral point -> statically UNSTABLE (teaching example;
    # real blunt gliders hide more paper in the nose than this fold family allows)
    "glider": dict(nose_angle1=45.0, nose_angle2=22.5, nose_drop=0.07, keel_nose=0.010, keel_tail=0.015,
                   dihedral=4.0, winglet=0.0, elevator=6.0),
}


def default_params() -> dict:
    return {k: v[2] for k, v in PARAM_SPACE.items()}


@dataclass
class Design:
    name: str
    family: str
    params: dict
    engine: FoldEngine
    root_pt: tuple            # sheet point on the keel (kinematics root)
    nose_pt: tuple            # sheet points used for alignment
    tail_pt: tuple
    right_pt: tuple
    left_pt: tuple
    gsm: float = 80.0
    notes: list = field(default_factory=list)


def half_selectors(l_split: int):
    """Facet selectors for the two halves of the stack after the centre (mountain) fold.

    The centre fold puts every moving facet below all existing layers (layer < ``l_split``, the lowest layer before
    the fold) and leaves the other half at layer >= ``l_split``; later right-side folds are valleys (moved paper goes
    on top) and left-side folds mountains (underneath), so the split stays valid. Selecting by the facet's position
    on the *flat sheet* (sheet x > centre) was wrong: corner flaps that reach across the centre line are creased by
    the centre fold and their tips end up in the other half's stack, so a wing fold pulled a layer out from inside
    the opposite half and left the other half's tip behind: impossible layer order (paper through paper in the fold
    animation). The 3D surface set is unchanged (the two tips coincide when folded); elastic results move ~0.1 %."""
    return (lambda f: f.layer >= l_split), (lambda f: f.layer < l_split)


def _line_exit(engine: FoldEngine, p, d, ymin=-1.0):
    """Far point along p + t d (long enough to cross the whole stack)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    return np.asarray(p) + d * 0.6


def build_classic(params: dict | None = None, name: str = "classic") -> Design:
    P = default_params()
    if params:
        P.update({k: v for k, v in params.items() if k in P})
    W, H = (A4_H, A4_W) if P.get("landscape", 0.0) >= 0.5 else (A4_W, A4_H)
    c = W / 2
    e = FoldEngine(W, H)
    notes = []

    # 1-2: corner folds ---------------------------------------------------------------
    t1 = math.radians(P["nose_angle1"])
    apex = np.array([c, H])
    dr = np.array([math.sin(t1), -math.cos(t1)])
    dl = np.array([-math.sin(t1), -math.cos(t1)])
    e.fold(apex, apex + dr * 0.5, moving_point=(W - 1e-3, H - 1e-3), kind="valley", role="nose",
           name="Right corner to centre", description="Fold the top-right corner down to the centre line.")
    e.fold(apex, apex + dl * 0.5, moving_point=(1e-3, H - 1e-3), kind="valley", role="nose",
           name="Left corner to centre", description="Fold the top-left corner down to the centre line.")

    # 3: second edge folds --------------------------------------------------------------
    if P["nose_angle2"] >= 3.0:
        # a second edge fold only makes sense between ~1/3 and the full first-fold angle; tiny angles
        # would fold (almost) the whole half sheet over
        t2 = math.radians(float(np.clip(P["nose_angle2"], 0.35 * P["nose_angle1"], P["nose_angle1"] - 2.0)))
        dr2 = np.array([math.sin(t2), -math.cos(t2)])
        dl2 = np.array([-math.sin(t2), -math.cos(t2)])
        e.fold(apex, apex + dr2 * 0.6, moving_point=(W - 1e-3, H * 0.5), kind="valley", role="nose",
               name="Right edge to centre", description="Fold the new right edge to the centre line.")
        e.fold(apex, apex + dl2 * 0.6, moving_point=(1e-3, H * 0.5), kind="valley", role="nose",
               name="Left edge to centre", description="Fold the new left edge to the centre line.")

    # 4: blunt nose -------------------------------------------------------------------
    if P["nose_drop"] > 1e-3:
        y = H - P["nose_drop"]
        e.fold((0.0, y), (W, y), moving_point=(c, H - 1e-4), kind="valley", role="nose",
               name="Fold the tip down", description=f"Fold the nose tip down by {P['nose_drop']*1000:.0f} mm.")

    # 5: centre fold (left half tucked underneath -> flaps outside) -------------------
    l_split = min(f.layer for f in e.facets)
    e.fold((c, -0.1), (c, H + 0.1), moving_point=(c - 0.02, H * 0.4), kind="mountain", role="centre",
           name="Fold in half", description="Fold the plane in half along the centre line, flaps outside.")
    right_sel, left_sel = half_selectors(l_split)

    # stack now spans X in [c, W]; X - c = distance from keel bottom
    x0, y0, x1, y1 = e.bounds()
    span_half = x1 - c

    # 6: winglets (each side separately so that both winglets point the same way) ------
    if P["winglet"] > 1e-3:
        xw = x1 - P["winglet"]
        e.fold((xw, -0.1), (xw, H + 0.1), moving_point=(x1 - 1e-4, 0.05), kind="valley", select=right_sel,
               role="winglet_r", angle=-P["winglet_angle"], name="Right winglet",
               description=f"Fold the right wing tip over by {P['winglet']*1000:.0f} mm.")
        e.fold((xw, -0.1), (xw, H + 0.1), moving_point=(x1 - 1e-4, 0.05), kind="mountain", select=left_sel,
               role="winglet_l", angle=-P["winglet_angle"], name="Left winglet",
               description="Fold the left wing tip the same way (behind).")

    # 7: elevators ---------------------------------------------------------------------
    keel_line = lambda yy: c + P["keel_nose"] + (P["keel_tail"] - P["keel_nose"]) * (1 - yy / H)
    if abs(P["elevator"]) > 0.5:
        x0, y0, x1, y1 = e.bounds()
        span_e = P["elevator_span"]
        ch = P["elevator_chord"]
        xa = x1 - (P["winglet"] if P["winglet"] > 1e-3 else 0.0) - 0.006 - span_e
        xa = max(xa, keel_line(0.0) + 0.012)
        xb = xa + span_e
    if abs(P["elevator"]) > 0.5 and xb < x1 - 0.002:
        e.cut((xa, -0.15), (xa, ch), name="Elevator slit 1",
              description=f"Cut a {ch*1000:.0f} mm slit through all layers at the trailing edge.")
        e.cut((xb, -0.15), (xb, ch), name="Elevator slit 2",
              description=f"Cut a second slit {span_e*1000:.0f} mm further out.")
        region = box(xa, -0.2, xb, ch)
        hinge = ((xa - 0.01, ch), (xb + 0.01, ch))
        mp = (0.5 * (xa + xb), ch * 0.3)
        e.fold(*hinge, moving_point=mp, kind="valley", region=region, select=right_sel, role="elevator_r",
               angle=-P["elevator"], name="Right elevator",
               description="Bend the right flap between the slits (deflection set when trimming).")
        e.fold(*hinge, moving_point=mp, kind="mountain", region=region, select=left_sel, role="elevator_l",
               angle=-P["elevator"], name="Left elevator", description="Bend the left flap the same way.")

    # 8-9: wing folds ------------------------------------------------------------------
    pn = np.array([keel_line(H + 0.05), H + 0.05])
    pt = np.array([keel_line(-0.05), -0.05])
    wing_angle = 90.0 - P["dihedral"]
    e.fold(pn, pt, moving_point=(x1 - 1e-3, 0.02), kind="valley", select=right_sel, role="wing_r",
           angle=wing_angle, name="Right wing", description="Fold the top wing down along the keel line.")
    e.fold(pn, pt, moving_point=(x1 - 1e-3, 0.02), kind="mountain", select=left_sel, role="wing_l",
           angle=wing_angle, name="Left wing", description="Turn over and fold the other wing to match.")

    d = Design(name=name, family="classic", params=P, engine=e,
               root_pt=(c + 0.004, 0.02), nose_pt=(c + 1e-4, 0.5 * H), tail_pt=(c + 1e-4, 0.0),
               right_pt=(c + P["keel_tail"] + 0.02, 0.03), left_pt=(c - P["keel_tail"] - 0.02, 0.03), gsm=P["gsm"], notes=notes)
    return d


def build(name_or_params, **overrides) -> Design:
    """Build a design from a preset name or a parameter dict (``family`` selects the fold family)."""
    from . import families as fam
    if isinstance(name_or_params, str):
        if name_or_params in fam.FAMILY_PRESETS:
            p = dict(fam.FAMILY_PRESETS[name_or_params])
            p.update(overrides)
            return build(p, name=name_or_params)
        p = dict(PRESETS[name_or_params])
        p.update(overrides)
        return build_classic(p, name=name_or_params)
    p = dict(name_or_params)
    name = overrides.pop("name", None) or p.get("name", "custom")
    p.update(overrides)
    family = p.get("family", "classic")
    if family == "classic":
        return build_classic(p, name=name)
    P = fam.family_defaults(family)
    P.update({k: float(v) for k, v in p.items() if k in P and k != "family"})
    P["keel_tail"] = max(P["keel_tail"], P["keel_nose"])
    builder = {"lock": fam.build_lock, "wide": fam.build_wide}[family]
    return builder(P, name=name)

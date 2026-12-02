"""Additional airplane families for the design-space study (all: one A4 sheet, <= 3 cuts, no glue).

Every family shares the "finishing" steps of the classic family (centre fold, winglets, elevator
slits, wing folds along the keel line) and differs in how the nose / leading edge is made:

* ``classic`` – dart / arrow (see designs.build_classic), optionally from a landscape sheet
* ``lock``    – Nakamura-lock style: corners to the centre, nose triangle folded down, second corner
                folds over it and the tip folded back up as a lock -> lots of paper in the nose,
                wide wings, short and stable
* ``wide``    – straight-wing glider: the leading edge is rolled down 1-3 times into a heavy spar,
                optional corner chamfers; best from a landscape sheet (span up to ~0.29 m)

``landscape`` >= 0.5 rotates the sheet (297 x 210 mm, nose on a long edge).
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from .fold import A4_H, A4_W, FoldEngine

COMMON = {
    "keel_nose": (0.008, 0.035, 0.015, "m", "keel depth at the nose"),
    "keel_tail": (0.010, 0.050, 0.025, "m", "keel depth at the tail"),
    "dihedral": (-5.0, 15.0, 5.0, "deg", "wing dihedral"),
    "winglet": (0.0, 0.03, 0.0, "m", "winglet height (0 = none)"),
    "winglet_angle": (60.0, 100.0, 90.0, "deg", "winglet fold angle"),
    "elevator": (-5.0, 15.0, 3.0, "deg", "elevator deflection, + = trailing edge up"),
    "elevator_span": (0.015, 0.04, 0.025, "m", "elevator flap width"),
    "elevator_chord": (0.01, 0.025, 0.015, "m", "elevator slit length"),
    "landscape": (0.0, 1.0, 0.0, "-", ">= 0.5: landscape sheet (nose on the long edge)"),
    "gsm": (70.0, 120.0, 80.0, "g/m2", "paper grammage"),
}
SPECIFIC = {
    "classic": {
        "nose_angle1": (30.0, 45.0, 45.0, "deg", "first corner fold, angle from centre line"),
        "nose_angle2": (0.0, 28.0, 22.5, "deg", "second edge fold angle (0 = none)"),
        "nose_drop": (0.0, 0.07, 0.0, "m", "tip folded down by this distance"),
    },
    "lock": {
        "lock_drop": (-0.02, 0.03, 0.0, "m", "nose fold line below the corner flaps"),
        "lock_angle": (30.0, 48.0, 40.0, "deg", "second corner fold angle from the centre line"),
        "lock_gap": (0.0, 0.02, 0.008, "m", "second corner fold starts this far from the centre"),
        "lock_frac": (0.12, 0.45, 0.28, "-", "lock fold position (fraction of the nose triangle)"),
    },
    "wide": {
        "strip": (0.010, 0.040, 0.022, "m", "leading-edge strip width"),
        "n_strips": (1.0, 3.0, 2.0, "-", "number of leading-edge roll folds"),
        "chamfer": (0.0, 0.05, 0.02, "m", "corner chamfer size (0 = none)"),
    },
}
FAMILIES = list(SPECIFIC)


def family_space(family: str) -> dict:
    return {**SPECIFIC[family], **COMMON}


def all_param_keys() -> list:
    keys = []
    for f in FAMILIES:
        for k in SPECIFIC[f]:
            if k not in keys:
                keys.append(k)
    return keys + [k for k in COMMON if k not in keys]


def family_defaults(family: str) -> dict:
    return {k: v[2] for k, v in family_space(family).items()} | {"family": family}


FAMILY_PRESETS = {
    "nakamura": dict(family="lock", lock_drop=0.0, lock_angle=40.0, lock_gap=0.008, lock_frac=0.28,
                     keel_nose=0.015, keel_tail=0.022, dihedral=4.0, elevator=2.0),
    # champion of run 8 (design 727, acceptance stage G: best on CFD-consistent elastic shapes): weathercock-stable
    # (RANS Cn_beta > 0), +97 % score over the arrow. Design 730 (best on the study RANS data) flew straight in URANS.
    "champion_run8": dict(family="lock", lock_drop=0.01761289835189148, lock_angle=30.83340054644455,
                          lock_gap=0.011024670084231945, lock_frac=0.12, keel_nose=0.008748938580149256,
                          keel_tail=0.01, dihedral=-4.52268497559911, winglet=0.0104619392488733,
                          winglet_angle=75.39672173055038, elevator=6.969434060887136,
                          elevator_span=0.03173148655764869, elevator_chord=0.011091392396195813,
                          landscape=0.04182580289148833),
    # champion of run 7 (design 591): RANS-accepted, 16.2 m mean vs 9.9 m for the arrow, but directionally unstable
    # (RANS Cn_beta < 0: it turns away in the coupled URANS flight); kept as 'champion' for the tutorials.
    # Exact parameters of design 591, so the GUI finds its RANS sweep in the database (polars, "fly on RANS data").
    "champion": dict(family="lock", lock_drop=0.020188282329373454, lock_angle=36.73858138223841,
                     lock_gap=0.00966871188370106, lock_frac=0.2792997577918923, keel_nose=0.012723912054156962,
                     keel_tail=0.015261631898812085, dihedral=-4.180547819559813, winglet=0.000881654264862227,
                     winglet_angle=81.05944762729462, elevator=15.0, elevator_span=0.017530545711207348,
                     elevator_chord=0.024755461490155024, landscape=0.07149039865308561),
    "wide_glider": dict(family="wide", landscape=1.0, strip=0.022, n_strips=2, chamfer=0.02,
                        keel_nose=0.015, keel_tail=0.02, dihedral=5.0, winglet=0.012, elevator=3.0),
}


def _sheet(P):
    return (A4_H, A4_W) if P.get("landscape", 0.0) >= 0.5 else (A4_W, A4_H)


def finish(e: FoldEngine, P: dict, W: float, H: float, name: str, family: str):
    """Centre fold, winglets, elevators, wing folds; returns a Design."""
    from .designs import Design, half_selectors
    c = W / 2
    l_split = min(f.layer for f in e.facets)
    e.fold((c, -0.1), (c, H + 0.1), moving_point=(c - 0.02, H * 0.4), kind="mountain", role="centre",
           name="Fold in half", description="Fold the plane in half along the centre line, flaps outside.")
    right_sel, left_sel = half_selectors(l_split)
    x0, y0, x1, y1 = e.bounds()
    if P["winglet"] > 1e-3:
        xw = x1 - P["winglet"]
        e.fold((xw, -0.1), (xw, H + 0.1), moving_point=(x1 - 1e-4, 0.05), kind="valley", select=right_sel,
               role="winglet_r", angle=-P["winglet_angle"], name="Right winglet",
               description=f"Fold the right wing tip over by {P['winglet']*1000:.0f} mm.")
        e.fold((xw, -0.1), (xw, H + 0.1), moving_point=(x1 - 1e-4, 0.05), kind="mountain", select=left_sel,
               role="winglet_l", angle=-P["winglet_angle"], name="Left winglet",
               description="Fold the left wing tip the same way (behind).")
    keel_line = lambda yy: c + P["keel_nose"] + (P["keel_tail"] - P["keel_nose"]) * (1 - yy / H)
    if abs(P["elevator"]) > 0.5:
        x0, y0, x1, y1 = e.bounds()
        span_e, ch = P["elevator_span"], P["elevator_chord"]
        xa = x1 - (P["winglet"] if P["winglet"] > 1e-3 else 0.0) - 0.006 - span_e
        xa = max(xa, keel_line(0.0) + 0.012)
        xb = xa + span_e
        if xb < x1 - 0.002:
            e.cut((xa, -0.15), (xa, ch), name="Elevator slit 1", description=f"Cut a {ch*1000:.0f} mm slit through all layers.")
            e.cut((xb, -0.15), (xb, ch), name="Elevator slit 2", description=f"Cut a second slit {span_e*1000:.0f} mm further out.")
            region = box(xa, -0.2, xb, ch)
            hinge = ((xa - 0.01, ch), (xb + 0.01, ch))
            mp = (0.5 * (xa + xb), ch * 0.3)
            e.fold(*hinge, moving_point=mp, kind="valley", region=region, select=right_sel, role="elevator_r",
                   angle=-P["elevator"], name="Right elevator", description="Bend the right flap between the slits.")
            e.fold(*hinge, moving_point=mp, kind="mountain", region=region, select=left_sel, role="elevator_l",
                   angle=-P["elevator"], name="Left elevator", description="Bend the left flap the same way.")
    pn = np.array([keel_line(H + 0.05), H + 0.05])
    pt = np.array([keel_line(-0.05), -0.05])
    wing_angle = 90.0 - P["dihedral"]
    e.fold(pn, pt, moving_point=(x1 - 1e-3, 0.02), kind="valley", select=right_sel, role="wing_r",
           angle=wing_angle, name="Right wing", description="Fold the top wing down along the keel line.")
    e.fold(pn, pt, moving_point=(x1 - 1e-3, 0.02), kind="mountain", select=left_sel, role="wing_l",
           angle=wing_angle, name="Left wing", description="Turn over and fold the other wing to match.")
    return Design(name=name, family=family, params=P, engine=e,
                  root_pt=(c + 0.004, 0.02), nose_pt=(c + 1e-4, 0.5 * H), tail_pt=(c + 1e-4, 0.0),
                  right_pt=(c + P["keel_tail"] + 0.02, 0.03), left_pt=(c - P["keel_tail"] - 0.02, 0.03), gsm=P["gsm"])


def build_lock(P: dict, name: str = "lock"):
    W, H = _sheet(P)
    c = W / 2
    e = FoldEngine(W, H)
    apex = np.array([c, H])
    for sgn, side in ((1, "right"), (-1, "left")):
        d = np.array([sgn * math.sin(math.radians(45)), -math.cos(math.radians(45))])
        e.fold(apex, apex + d * 0.5, moving_point=(c + sgn * (c - 1e-3), H - 1e-3), kind="valley", role="nose",
               name=f"{side.title()} corner to centre", description=f"Fold the top-{side} corner to the centre line.")
    y2 = H - c - P["lock_drop"]
    e.fold((-0.1, y2), (W + 0.1, y2), moving_point=(c, H - 1e-3), kind="valley", role="nose",
           name="Fold the nose down", description="Fold the nose triangle down along the bottom of the flaps.")
    # layers of the nose triangle right after it is folded down; the corner folds below carry parts of it into the
    # corner flaps (new layers) - those belong to the flaps and must not move with the lock tip
    tri_layers = {f.layer for f in e.facets if f.rep_point()[1] > y2 - 1e-6}
    tip_y = 2 * y2 - H
    t3 = math.radians(P["lock_angle"])
    for sgn, side in ((1, "right"), (-1, "left")):
        a = np.array([c + sgn * P["lock_gap"], y2 + 1e-4])
        d = np.array([sgn * math.sin(t3), -math.cos(t3)])
        e.fold(a - d * 0.3, a + d * 0.6, moving_point=(c + sgn * (c - 1e-3), y2 - 1e-3), kind="valley", role="nose",
               name=f"{side.title()} corner to centre again", description="Fold the new corner towards the centre over the triangle.")
    y4 = tip_y + P["lock_frac"] * (y2 - tip_y)
    # The lock tip is the part of the triangle showing BELOW the points of the corner flaps; its crease runs at (or
    # below) the lowest flap point lying on the triangle. With the crease higher up, the flap points would cover the
    # tip and it could only be folded by tucking flexible paper (a rigid tip passes through the flap points).
    tri_poly = unary_union([f.folded_poly().buffer(1e-7) for f in e.facets if f.layer in tri_layers])
    flap_poly = unary_union([f.folded_poly().buffer(1e-7) for f in e.facets if f.layer > max(tri_layers)])
    over = flap_poly.intersection(tri_poly.buffer(-2e-4))
    if not over.is_empty and over.area > 1e-8:
        y4 = min(y4, over.bounds[1] - 5e-4)
    if y4 - tip_y < 4e-3:
        e.warnings.append(f"lock tip too small ({(y4 - tip_y) * 1e3:.1f} mm below the flap points)")
        y4 = tip_y + 4e-3
    # facets of the nose triangle still lying in its own layers (selecting by sheet position alone also took the
    # triangle parts already folded into the corner flaps and tore them off along the nose crease)
    tri = lambda f: f.rep_point()[1] > y2 - 1e-6 and f.layer in tri_layers
    e.fold((-0.1, y4), (W + 0.1, y4), moving_point=(c, tip_y + 1e-3), kind="valley", select=tri, role="nose",
           name="Lock fold", description="Fold the small triangle tip up over the flap points to lock them.")
    return finish(e, P, W, H, name, "lock")


def build_wide(P: dict, name: str = "wide"):
    W, H = _sheet(P)
    c = W / 2
    e = FoldEngine(W, H)
    top = H
    for k in range(int(round(P["n_strips"]))):
        y = top - P["strip"]
        e.fold((-0.1, y), (W + 0.1, y), moving_point=(c, top - 1e-4), kind="valley", role="nose",
               name=f"Leading-edge roll {k + 1}", description=f"Fold the leading edge down by {P['strip']*1000:.0f} mm.")
        top = y
    if P["chamfer"] > 2e-3:
        a = P["chamfer"]
        for sgn, side in ((1, "right"), (-1, "left")):
            cx = c + sgn * c
            p = np.array([cx - sgn * a, top])
            q = np.array([cx, top - a])
            e.fold(p + (p - q) * 0.2, q + (q - p) * 0.2, moving_point=(cx - sgn * 1e-3, top - 1e-3), kind="valley",
                   role="nose", name=f"{side.title()} chamfer", description="Fold the corner in.")
    return finish(e, P, W, H, name, "wide")

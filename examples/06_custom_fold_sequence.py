"""Tutorial 6 – write your own fold sequence with the fold engine (a new kind of airplane).

    uv run python examples/06_custom_fold_sequence.py

The parametric families (classic / lock / wide) are Python functions that drive ``FoldEngine``. This example
writes a new one from scratch: a "square-nose dart" – corners and edges to the centre, the tip folded down and back up
into a blunt square nose, folded in half, wings down. It then checks the design, flies it and writes a template.

Coordinates: sheet (u, v) in metres with the origin at the bottom-left corner of the unfolded A4 sheet, the nose
at the top. Fold lines are given in *folded* coordinates (where the paper currently lies on the table); before the
first fold they are the same as sheet coordinates.
"""
import math
from pathlib import Path

import numpy as np

from paperfold.flight.aerotable import build_table
from paperfold.flight.sim import FlightSim, Launch
from paperfold.geometry.designs import Design, half_selectors
from paperfold.geometry.fold import A4_H, A4_W, FoldEngine
from paperfold.geometry.kinematics import crease_gaps
from paperfold.model import PaperPlane

OUT = Path(__file__).with_name("output")


def build_square_nose(tip_fold: float = 0.03, keel: float = 0.014, dihedral: float = 4.0,
                      elevator: float = 4.0, name: str = "square_nose") -> Design:
    W, H = A4_W, A4_H
    c = W / 2                                       # centre line u = c
    e = FoldEngine(W, H)                           # the sheet; max 3 cuts by default
    apex = np.array([c, H])
    # 1-2: top corners to the centre line (45 deg). moving_point = any point on the side that moves.
    for side, mp in ((1, (W - 1e-3, H - 1e-3)), (-1, (1e-3, H - 1e-3))):
        d = np.array([side * math.sin(math.radians(45)), -math.cos(math.radians(45))])
        e.fold(apex, apex + 0.5 * d, moving_point=mp, kind="valley", role="nose",
               name=f"{'Right' if side > 0 else 'Left'} corner to centre",
               description="Fold the top corner down to the centre line.")
    # 3-4: the new edges to the centre again (22.5 deg) -> a delta wing. Without this step the wing stays a
    # rectangle whose neutral point lies far ahead of the centre of gravity: it cannot glide stably.
    for side, mp in ((1, (W - 1e-3, H * 0.5)), (-1, (1e-3, H * 0.5))):
        d = np.array([side * math.sin(math.radians(22.5)), -math.cos(math.radians(22.5))])
        e.fold(apex, apex + 0.6 * d, moving_point=mp, kind="valley", role="nose",
               name=f"{'Right' if side > 0 else 'Left'} edge to centre",
               description="Fold the new edge to the centre line.")
    # 5: tip down by `tip_fold`, 6: back up by half of it -> a blunt, layered square nose
    y = H - tip_fold
    e.fold((0, y), (W, y), moving_point=(c, H - 1e-4), kind="valley", role="nose",
           name="Tip down", description=f"Fold the tip down by {tip_fold * 1e3:.0f} mm.")
    y2 = y - tip_fold / 2
    e.fold((0, y2), (W, y2), moving_point=(c, y2 - 1e-3), kind="mountain", role="nose",
           select=lambda f: f.layer == max(g.layer for g in e.facets),   # only the top layer (the folded tip)
           name="Tip back up", description="Fold the tip back up by half, under itself.")
    # 5: in half along the centre line; remember which facets end up on which side
    l_split = min(f.layer for f in e.facets)
    e.fold((c, -0.1), (c, H + 0.1), moving_point=(c - 0.02, H * 0.4), kind="mountain", role="centre",
           name="Fold in half", description="Fold in half along the centre line, flaps outside.")
    right, left = half_selectors(l_split)
    # 6 (optional): elevator = two slits (2 of the 3 allowed cuts) and the flap between them bent up
    if abs(elevator) > 0.5:
        x1 = e.bounds()[2]
        xa, xb, ch = x1 - 0.032, x1 - 0.008, 0.015
        e.cut((xa, -0.15), (xa, ch), name="Elevator slit 1", description="Cut a 15 mm slit at the trailing edge.")
        e.cut((xb, -0.15), (xb, ch), name="Elevator slit 2", description="Cut a second slit 24 mm further out.")
        from shapely.geometry import box
        region, hinge, mp = box(xa, -0.2, xb, ch), ((xa - 0.01, ch), (xb + 0.01, ch)), (0.5 * (xa + xb), ch * 0.3)
        e.fold(*hinge, moving_point=mp, kind="valley", region=region, select=right, role="elevator_r",
               angle=-elevator, name="Right elevator", description="Bend the right flap up.")
        e.fold(*hinge, moving_point=mp, kind="mountain", region=region, select=left, role="elevator_l",
               angle=-elevator, name="Left elevator", description="Bend the left flap the same way.")
    # 7-8: wings along the keel line; `angle` is the final 3D angle (90 - dihedral between wing and keel)
    pn, pt = (c + keel, H + 0.05), (c + keel, -0.05)
    e.fold(pn, pt, moving_point=(e.bounds()[2] - 1e-3, 0.02), kind="valley", select=right, role="wing_r",
           angle=90 - dihedral, name="Right wing", description="Fold the wing down along the keel line.")
    e.fold(pn, pt, moving_point=(e.bounds()[2] - 1e-3, 0.02), kind="mountain", select=left, role="wing_l",
           angle=90 - dihedral, name="Left wing", description="Turn over and fold the other wing to match.")
    # Design: the engine plus sheet points used to place it in 3D (a point on the keel = kinematic root, nose
    # and tail points on the centre line, one point on each wing)
    return Design(name=name, family="custom", params={"tip_fold": tip_fold, "keel": keel, "dihedral": dihedral,
                                                      "elevator": elevator}, engine=e,
                  root_pt=(c + 0.004, 0.02), nose_pt=(c + 1e-4, 0.5 * H), tail_pt=(c + 1e-4, 0.0),
                  right_pt=(c + keel + 0.02, 0.03), left_pt=(c - keel - 0.02, 0.03))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for elev in (0.0, 4.0):
        d = build_square_nose(elevator=elev)
        plane = PaperPlane(d)
        torn = crease_gaps(d.engine, plane.pose)
        print(f"\nelevator {elev}: {len(d.engine.steps)} steps, {d.engine.n_cuts} cuts, warnings {d.engine.warnings}, "
              f"open creases {torn}, mass {plane.mass * 1e3:.2f} g, span {plane.extents()['span'] * 1e3:.0f} mm")
        tab, modal = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                                 speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
        t = tab.trim(5.0, 2.0, 16.0)
        print("  trim at 5 m/s:", f"alpha {t['alpha']:.1f} deg, margin {100 * t['sm']:.1f} %" if t else "none (unstable)")
        st = FlightSim(tab).run(Launch(speed=6.5, pitch=3.0, height=1.8))["stats"]
        print(f"  standard throw: {st['distance']:.2f} m in {st['flight_time']:.2f} s")
    # without elevator the plane is neutral (no stable trim); 4 deg of up-elevator gives a stable glide
    # (~5 deg trim, ~3 % static margin). Print it: export_template also takes a Design object.
    from paperfold.export import export_template
    print("template:", export_template(build_square_nose(), OUT / "square_nose.pdf", title="square-nose dart"))

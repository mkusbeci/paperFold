# Tutorial 6 – Write your own fold sequence

Script: [`examples/06_custom_fold_sequence.py`](../../examples/06_custom_fold_sequence.py) · time: 20 minutes

The three families are just Python functions that drive the **fold engine**. You can write your own airplane the
same way – any sequence of valley/mountain folds, flips and up to three cuts – and use every analysis of
tutorials 2–4 on it. This tutorial builds a "square-nose dart" from scratch.

## The fold engine in five ideas

1. **Sheet coordinates** (u, v) in metres: origin at the bottom-left corner of the unfolded sheet, u to the right,
   v up; A4 portrait is 0.210 × 0.297 m. The nose is at the top (large v).
2. **Folded coordinates**: where the paper lies on the table *now*. Fold lines are given in folded coordinates;
   before the first fold they equal sheet coordinates.
3. **`e.fold(p, q, moving_point, kind, select=None, region=None, angle=180, ...)`** folds along the line p → q.
   `moving_point` is any folded-coordinates point on the side that moves. `kind="valley"` puts the moving paper on
   top, `"mountain"` tucks it underneath. `select` restricts the fold to some layers (a function of the facet, e.g.
   `lambda f: f.layer == top`), `region` limits the moving part to a polygon (for flaps between slits).
   `angle` is the final **3D** angle: the engine always folds flat (180°), the 3D shape is then opened by rigid
   origami kinematics – wings at `90 − dihedral`, elevators at `−elevator`.
4. **`e.cut(a, b, ...)`** cuts a straight slit through the selected layers (max. 3 per airplane).
5. Every operation is recorded in `e.steps` with a name and a description – they become the folding instructions
   and the template.

## The square-nose dart

```python
import math
import numpy as np
from paperfold.geometry.designs import Design, half_selectors
from paperfold.geometry.fold import A4_H, A4_W, FoldEngine

def build_square_nose(tip_fold=0.03, keel=0.014, dihedral=4.0, elevator=4.0):
    W, H = A4_W, A4_H
    c = W / 2
    e = FoldEngine(W, H)
    apex = np.array([c, H])
    # 1-2: top corners to the centre line
    for side, mp in ((1, (W - 1e-3, H - 1e-3)), (-1, (1e-3, H - 1e-3))):
        d = np.array([side * math.sin(math.radians(45)), -math.cos(math.radians(45))])
        e.fold(apex, apex + 0.5 * d, moving_point=mp, kind="valley", role="nose", name="Corner to centre",
               description="Fold the top corner down to the centre line.")
    # 3-4: the new edges to the centre again -> a delta wing
    for side, mp in ((1, (W - 1e-3, H * 0.5)), (-1, (1e-3, H * 0.5))):
        d = np.array([side * math.sin(math.radians(22.5)), -math.cos(math.radians(22.5))])
        e.fold(apex, apex + 0.6 * d, moving_point=mp, kind="valley", role="nose", name="Edge to centre",
               description="Fold the new edge to the centre line.")
    # 5-6: tip down, then back up by half (only the top layer) -> a blunt square nose
    y = H - tip_fold
    e.fold((0, y), (W, y), moving_point=(c, H - 1e-4), kind="valley", role="nose", name="Tip down",
           description="Fold the tip down.")
    y2 = y - tip_fold / 2
    e.fold((0, y2), (W, y2), moving_point=(c, y2 - 1e-3), kind="mountain", role="nose",
           select=lambda f: f.layer == max(g.layer for g in e.facets), name="Tip back up",
           description="Fold the tip back up by half, under itself.")
    # 7: in half; remember which layers belong to which wing
    l_split = min(f.layer for f in e.facets)
    e.fold((c, -0.1), (c, H + 0.1), moving_point=(c - 0.02, H * 0.4), kind="mountain", role="centre",
           name="Fold in half", description="Fold in half along the centre line, flaps outside.")
    right, left = half_selectors(l_split)
    # (elevator slits + flaps: see the script)
    # 8-9: wings along the keel line, opened to 90 - dihedral in 3D
    pn, pt = (c + keel, H + 0.05), (c + keel, -0.05)
    e.fold(pn, pt, moving_point=(e.bounds()[2] - 1e-3, 0.02), kind="valley", select=right, role="wing_r",
           angle=90 - dihedral, name="Right wing", description="Fold the wing down along the keel line.")
    e.fold(pn, pt, moving_point=(e.bounds()[2] - 1e-3, 0.02), kind="mountain", select=left, role="wing_l",
           angle=90 - dihedral, name="Left wing", description="Turn over and fold the other wing to match.")
    return Design(name="square_nose", family="custom", params={...}, engine=e,
                  root_pt=(c + 0.004, 0.02), nose_pt=(c + 1e-4, 0.5 * H), tail_pt=(c + 1e-4, 0.0),
                  right_pt=(c + keel + 0.02, 0.03), left_pt=(c - keel - 0.02, 0.03))
```

The `Design` tells the 3D kinematics how to place the folded sheet: `root_pt` is a sheet point on the keel (the
facet that stays fixed), `nose_pt` / `tail_pt` lie on the centre line and define the x axis, `right_pt` / `left_pt`
lie on the two wings.

Things to know:

* **Select by layer, not by position on the sheet**, once flaps cross each other: after the centre fold use
  `half_selectors(l_split)`. Selecting by sheet position once pulled a layer out from inside the other half –
  paper through paper.
* **Check the result**: `e.warnings`, `PaperPlane(design).pose.unreached` and
  `crease_gaps(e, plane.pose)` (every crease must join its two facets in 3D) – as in tutorial 1.
* **Mountain/valley pairs** keep left and right mirror symmetric: a right-side valley fold is a left-side mountain
  fold after the centre fold.

## Analyse, fly and print it

```python
from paperfold.export import export_template
from paperfold.flight.aerotable import build_table
from paperfold.flight.sim import FlightSim, Launch
from paperfold.model import PaperPlane

d = build_square_nose(elevator=4.0)
plane = PaperPlane(d)
tab, _ = build_table(plane, ...)                       # as in tutorial 2
print(tab.trim(5.0, 2.0, 16.0))
print(FlightSim(tab).run(Launch(speed=6.5, pitch=3.0, height=1.8))["stats"]["distance"])
export_template(d, "square_nose.pdf")                   # templates work for custom designs too
```

```
elevator 0.0: 9 steps, 0 cuts, warnings [], open creases [], mass 4.99 g, span 182 mm
  trim at 5 m/s: none (unstable)
  standard throw: 10.38 m in 1.83 s
elevator 4.0: 13 steps, 2 cuts, warnings [], open creases [], mass 4.99 g, span 182 mm
  trim at 5 m/s: alpha 4.8 deg, margin 3.2 %
  standard throw: 13.32 m in 3.13 s
```

Without the edge folds (steps 3–4) the wing stays a rectangle: its neutral point lies far ahead of the centre of
gravity and no elevator setting can trim it – try it. Without elevator the square-nose delta is neutral (it flies
10 m, but a disturbance would not be corrected); 4° of up-elevator makes it a stable glider.

## Make it a family

To let the study and the GUI optimise your airplane, turn its arguments into a parameter space and register it:

1. In `paperfold/geometry/families.py` add the specific parameters to `SPECIFIC` (`"name": (min, max, default,
   unit, description)`), and a builder `build_<family>(P, name)` that folds the nose and then calls
   `finish(e, P, W, H, name, family)` – the shared centre fold, winglets, elevator slits and wing folds, which
   returns the `Design` (copy the structure of `build_lock`).
2. Add it to the dispatch in `paperfold.geometry.designs.build`.
3. Add a test in `tests/test_core.py`: it folds, `crease_gaps` is empty, and the lattice covers the lifting surfaces
   (`test_lattice_covers_surfaces`).
4. The study samples all families in `FAMILIES`; give it a share in `Study.stage_A(per_family=...)`.

**Next:** [Tutorial 7 – RANS CFD and calibration](07_cfd_and_calibration.md).

# Tutorial 1 – Create a design and print it

Script: [`examples/01_build_and_print.py`](../../examples/01_build_and_print.py) · time: 10 minutes

You will pick a starting point, describe a design as parameters, fold it, check it against the rules, look at its
mass properties and print a template you can fold by hand.

## In the GUI

1. `uv run paperfold-gui`, open http://127.0.0.1:5000/design.
2. Choose a **preset** (e.g. `arrow`) or a **family** (`classic`, `lock`, `wide`) in the left panel.
3. Drag a slider and release it: the sheet is refolded (a few seconds). Hover over a slider label for its meaning.
4. Switch to **Fold sequence** and press ▶ to watch the folding; check that no layer passes through another.
5. Read the properties on the right (mass, CG, wing area, aspect ratio, divergence speed), then **print A4 template**.
6. **Save design** stores it in the database, *Analyse →* and *Fly →* take it to the next pages.

## In Python

### Starting points

```python
from paperfold.geometry.designs import PRESETS
from paperfold.geometry.families import FAMILY_PRESETS, family_space

print(sorted(PRESETS))          # ['arrow', 'dart', 'dart_elevator', 'glider', 'winglet_dart']   (classic family)
print(sorted(FAMILY_PRESETS))   # ['champion', 'nakamura', 'wide_glider']                        (lock / wide)
for k, (lo, hi, default, unit, what) in family_space("lock").items():
    print(k, lo, hi, default, unit, what)
```

Every family shares the "finishing" parameters – keel depth at nose and tail, dihedral, winglets, elevators,
sheet orientation (`landscape` ≥ 0.5) and paper weight (`gsm`) – and adds its own nose parameters:

| family | own parameters |
|---|---|
| classic | `nose_angle1` (first corner fold, 30–45° from the centre line), `nose_angle2` (second edge fold, 0 = none), `nose_drop` (tip folded down, m) |
| lock | `lock_drop` (nose fold below the corner flaps), `lock_angle` (second corner fold), `lock_gap`, `lock_frac` (lock fold position) |
| wide | `strip` (leading-edge strip width), `n_strips` (1–3 roll folds), `chamfer` (corner cut-offs) |

Common parameters: `keel_nose`, `keel_tail` (m), `dihedral` (°), `winglet` (height, m; 0 = none),
`winglet_angle` (°), `elevator` (°, + = trailing edge up), `elevator_span`, `elevator_chord` (m; the two slits use
2 of the 3 allowed cuts), `landscape`, `gsm`.

### A design is a dictionary

```python
my_dart = {
    "family": "classic",
    "nose_angle1": 42.0, "nose_angle2": 20.0,
    "nose_drop": 0.025,                      # blunt, heavier nose
    "keel_nose": 0.012, "keel_tail": 0.020,
    "dihedral": 4.0,
    "elevator": 8.0,
}
```

Parameters you leave out take the family defaults; values outside the ranges are allowed by `build` but the
optimisers clip to the ranges (`paperfold.study.clip(family, params)`).

### Fold it and check the rules

```python
from paperfold.geometry.designs import build
from paperfold.geometry.kinematics import crease_gaps
from paperfold.model import PaperPlane

design = build(my_dart, name="my_dart")         # runs the flat-folding engine step by step
eng = design.engine
for i, st in enumerate(eng.steps, 1):
    print(i, st.name, st.kind, st.fold_type, st.description)
print(eng.summary())                            # facets, creases, cuts, max. layers, warnings

plane = PaperPlane(design)                      # 3D pose (rigid origami), sheet mesh, mass properties
ok = (not eng.warnings and not plane.pose.unreached
      and not crease_gaps(eng, plane.pose) and eng.n_cuts <= 3)
```

* `eng.warnings` – rule violations found while folding (e.g. a fold that would tear the paper, a lock tip too
  small to fold over the flaps).
* `plane.pose.unreached` – facets the 3D kinematics could not place.
* `crease_gaps(...)` – creases whose two sides do not meet in the folded 3D shape ("torn" paper). An empty list is
  required.

Output for `my_dart`:

```
 1. Right corner to centre       fold valley   Fold the top-right corner down to the centre line.
 2. Left corner to centre        fold valley   ...
 3. Right edge to centre / 4. Left edge to centre
 5. Fold the tip down            fold valley   Fold the nose tip down by 25 mm.
 6. Fold in half                 fold mountain Fold the plane in half along the centre line, flaps outside.
 7./8. Elevator slit 1 / 2       cut           Cut a 15 mm slit through all layers at the trailing edge.
 9./10. Right / Left elevator    fold          Bend the flap between the slits.
11./12. Right / Left wing        fold          Fold the wing down along the keel line.
mass 4.99 g, span 170 mm, length 274 mm, centre of gravity 136 mm behind the nose
```

### Mass properties

`plane.mass` (kg), `plane.cg` (m, geometry frame: x aft from the nose, y right, z up), `plane.inertia` (kg m² about
the CG), `plane.extents()` (length, span, height). Every facet of the folded sheet counts as one layer of paper, so
a nose with 20 stacked layers really is heavy – that is how folded airplanes get their CG forward.

### Print a template

```python
from paperfold.export import export_template
export_template(my_dart, "my_dart.pdf", title="my dart")      # also writes my_dart.json
```

or from the command line:

```
uv run python -m paperfold.export --preset champion -o champion.pdf
uv run python -m paperfold.export --family classic --set nose_drop=0.025 elevator=8 -o my_dart.pdf
```

Page 1 is the sheet at **true scale** – print it at 100 % ("actual size", not "fit to page") on A4 and fold the
printed sheet itself, printed side up. Blue dashed lines are valley folds (the paper comes towards you), red
dash-dot lines mountain folds, thick black lines cuts; the circled numbers are the steps on page 2. Page 2 lists the
steps with the final angles (dihedral, elevator, winglets), the key numbers and all parameters.

| page 1: crease pattern (1:1) | page 2: instructions |
|---|---|
| ![template page 1](../img/tut_template-1.png) | ![template page 2](../img/tut_template-2.png) |

**Next:** [Tutorial 2 – analyse the design](02_analyse_a_design.md).

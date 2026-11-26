# Folding simulator

Inspired by computational origami (flat-foldable crease patterns, rigid origami kinematics) rather
than sheet-metal bending: paper creases are sharp hinges and the sheet is inextensible.

## Flat-fold engine (`geometry/fold.py`)

State = list of **facets**: polygon in sheet coords + isometry `M` (sheet → folded table coords, may
be a reflection) + integer `layer`.

* `fold(p, q, moving_point, kind, select, region, angle, role)` – line p→q in *folded* coordinates.
  Selected facets on the moving side are split and reflected; `valley` puts the moving stack on top
  (layer order reversed above the global top), `mountain` tucks it underneath. `select` limits the
  fold to some layers (e.g. one wing after the centre fold), `region` limits it to a polygon (flaps
  between slits). `angle` is the final 3D angle (180 = flat; negative = folded the other way).
* Every split records **crease segments** in sheet coordinates with the convention "moving part on the
  left of a→b" and `s` = side (in the staying facet's local frame) towards which the left facet rotates.
  Fold lines running along existing facet edges create no crease, except a *re-fold* of an existing
  crease.
* `cut(p, q, select, discard_point)` – straight cut through layers; partial cuts are slits, full cuts can
  discard a piece. Max 3 cuts (FoldError otherwise).
* `flip()`, `rotate()` – turn / rotate the stack.
* `steps` stores everything needed for instructions (outline before the step, line, arrow).

## 3D kinematics (`geometry/kinematics.py`)

`find_links` detects facet pairs sharing a boundary on a crease (latest crease record on that line wins;
relation `M_r⁻¹ M_l = I` ⇒ crease flat-open). `solve_pose` does a BFS from the root (keel) facet:
`T_left = T_right · Rot(a→b, s·angle)`. `progress=` animates the sequence (earlier folds flat, current
partially, later open). `alignment` maps to the geometry frame using nose/tail (keel line) and
left/right wing reference points; the keel must hang below the wings.

The same kinematics runs in the browser (`web/static/js/fold.js`) for the fold animation.

## Sheet mesh (`geometry/sheetmesh.py`)

Facets meshed separately with `triangle` (`pYq28a…`); boundary edges pre-subdivided after inserting all
global vertices on them so neighbours share nodes; nodes merged only along creases (slits stay open).
**Vertex snapping** (0.2 mm) removes fold-engine round-off duplicates that otherwise produce slivers.
Degenerate triangles are dropped. Result: one connected multi-layer mesh (`V2`, `V3`, `F`, `tri_facet`,
`crease_edges`) used for mass properties and the structure.

## Design family (`geometry/designs.py`)

`build_classic(params)`: corner folds (`nose_angle1`), optional second edge folds (`nose_angle2`),
optional blunt nose (`nose_drop`), centre fold (mountain, flaps outside), optional winglets (each side
separately so both point up), optional elevators (2 slits through the stack = 2 cuts, flaps folded per
side), right/left wing folds along the keel line (`keel_nose` → `keel_tail`), wing angle = 90 − dihedral.
`PARAM_SPACE` (min, max, default, unit, description) defines the surrogate design space.
`PRESETS`: dart, dart_elevator, arrow, winglet_dart, glider (unstable teaching example).

Known limitations / ideas: no free-form fold editor in the GUI yet (engine supports it), no
squash/reverse folds, single family. Nakamura-lock style designs would add nose mass and make
blunt gliders stable.

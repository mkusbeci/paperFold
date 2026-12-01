# Structural model review (2026-11-30)

A colleague of the author reviewed the structural model and raised two points:

1. **Stacked layers are artificially glued** into a laminate.
2. **St.Venant–Kirchhoff with a softened membrane** ignores that paper hardly stretches compared with how easily it
   bends, and needs a "dirty" approximation to keep the numerics working.

This document assesses both points, validates a new model against analytic solutions, and compares it with the
current one, including the study's headline result. Branch: `structural-model`. Review videos:
`OneDrive\paperFold\archive\human_in_the_loop\07_structural_model_review\`.

## Summary

> **Addendum 2026-12-01: the "no stable trim" verdict below was an artefact of the load model, not the structure.**
> Every RANS case deforms the paper with the *VLM* loads (modal aeroelastic solution) and then freezes that shape.
> - **The evidence.** The coupled URANS flight with v2b trimmed at α 5–6.6° and Cm ≈ 0. A static fluid–structure
>   iteration with steady RANS (`scripts/rans_static_fsi.py`) gave the following at 5 m/s:
>
>   | | shape from VLM loads | shape from CFD loads (converged, 4 iterations) |
>   |---|---|---|
>   | v2b, α 6° / 10° | deflection 2.8 / 5.8 mm, Cm +0.022 / +0.018 → **no trim**, margin 2 % | 1.0 / 1.5 mm, Cm −0.006 / −0.033 → **trim ≈ 5.0°, margin 12.2 %** |
>   | v1, α 6° / 10° | 1.8 / 5.8 mm, Cm +0.007 / −0.011 → margin 9.6 % | 0.55 / 2.4 mm, Cm −0.003 / −0.032 → trim ≈ 5.6°, margin 13.1 % |
>
>   CL is 15–50 % higher on the consistent shapes.
> - **The cause.** The VLM's load distribution drives the two first bending modes about 3× harder than the RANS
>   pressure on the same shape. The modes above them even get the opposite sign. About a quarter of the excess is
>   the edge vortex-lift analogy; the rest is the VLM's distribution plus aero-structural feedback, which grows for
>   the softer structures.
> - **The consequence.** With CFD-consistent shapes v1 and v2b give almost the same pitch stability for the
>   champion, so the structural model matters far less than §4–5 concluded. The study's RANS data (v1) were
>   biased: Cm too nose-up by about 0.01, CL too low. That was *conservative*: the champion's margin was
>   underestimated.
> - **Fix (proposed).** One or two static FSI iterations per RANS case, or a calibrated modal-load factor (see §8).

* **Both review points are confirmed.**
  - Stacked layers: v1 ties every node in 3D to the nearest *flat* triangle of the facing layer. That locks: a
    two-layer stack comes out between 2.6 D and 5.9 D depending on the mesh size, which is not physics.
  - Membrane: the ×0.01 softening makes folded cross-sections (keel + wing, V-sections) ~90× too flexible.
  - The global `bending_factor = 10` then compensates both, and it also makes every crease 10× stiffer than
    measured paper creases. That factor was calibrated on 2026-11-26 (the dart must be stable), before the elevator
    and centre-line-slot aero bugs were fixed.
* **New model v2.**
  - Full membrane stiffness.
  - Measured bending and crease stiffness: D = E t³/12(1-ν²), κ = D/L* ≈ 0.046 N/rad. A published paper-crease
    measurement gives 0.047 ± 0.011 N/rad.
  - Layers at their physical stacking offsets, with frictionless normal contact on a curvature-exact fit of the
    facing layer.
  - v2b: the same with bonded layers (no slip), the upper bound of interlayer friction.
  - It matches beam / plate / layered-beam analytics within 1–3 % and is mesh independent.
* **Consequence: the paper planes become ~1.5–2× more flexible.** With measured stiffness the single-layer outer
  wing panels bend up at the trailing edge. The aft wing unloads, the plane pitches up, and static margin is lost,
  more so with speed.
* **The study's headline is not robust to this.** On RANS of the v2 / v2b deformed shapes:
  - The champion (591) has **no stable trim** at 5 m/s under either layer bound (v1: 6.9° / 9.3 %).
  - The classic arrow stays stable only with bonded layers (v2b: 5.8° / 10.5 %; v2: none).
  - Mean throws: v1 16.2 vs 9.9 m (+64 %); v2 9.1 vs 10.0 m; v2b 12.1 vs 10.9 m, both with an unstable champion.
* **What decides it is measurable.** A bench test (clamp the keel, lay 0.2 g on the trailing-edge wing tip, measure
  the drop) separates the models by 3–5×; a flick test gives the first wing frequency.
* **Recommendation.** Keep v1 as the default until a bench test and a test flight of the champion exist. Then
  re-run the study with the structural model the measurements support, or run it robustly under both layer bounds.

## 1 Assessment of the current model (v1)

| item | v1 implementation (`structure/shell.py`) | finding |
|---|---|---|
| stacked layers | all layers at the same position; every vertex tied (3 directions, k = 5000 N/m) to the nearest triangle of another layer | no slip, no separation, and the node is pinned to the *chord plane* of a curved neighbour → locking (B2) |
| membrane | CST St.Venant–Kirchhoff, ×0.01 "to make Newton converge" | the study only uses the **linear modal** model (no Newton iterations), so the softening protects nothing there, but makes folded sections ~90× too soft (B3) |
| bending | discrete hinges, D × `bending_factor` 10 | the element is accurate (B1); the factor 10 is a calibration made against flight-test lore with a buggy aero model, and it compensates the two errors above |
| creases | κ = D/L*, L* = 10 mm, scaled with the factor 10 | 0.46 N/rad vs 0.047 N/rad measured for paper creases (Kresling origami study) |

On the constitutive law: for the small strains of paper, St.Venant–Kirchhoff is exact enough (large rotations, small
strains), and in the linear modal analysis the hyperelastic law reduces to linear isotropic elasticity anyway. The
problem the reviewer pointed at is the **softening**, which v2 removes. With the true stiffness ratio the sparse
shift-invert eigen-solution is well conditioned. The inextensibility then comes out of the physics; no constraint
is needed.

## 2 Benchmarks (`scripts/struct_bench.py`, linear statics, ν = 0)

| test | mesh h | v1 | v2 | analytic |
|---|---|---|---|---|
| B1 cantilever plate, w / w_plate | 8 / 4 / 2 mm | 1.20 / 1.01 / 1.04 | same | 1 |
| B2 strip folded in half, D_eff / D | 8 / 4 / 2 mm | **5.94 / 3.51 / 2.58** | 4.46 / 4.66 / 4.65 | 4.57 (crease-connected) |
| B2, coincident frictionless layers | 8 / 4 / 2 mm | – | 1.84 / 1.99 / 2.00 | 2 (free slip) |
| B2, bonded (v2b) | 8 / 4 / 2 mm | – | 7.5 / 9.2 / 8.9 | 8 (laminate) |
| B3 V-section cantilever, w / w_beam | 8 / 4 / 2 mm | **83 / 97 / 82** | 0.83 / 0.97 / 1.01 | 1 |

B2's analytic value: two layers clamped at the root and joined by the crease at the tip with lever arm t carry a
uniform couple N·t = 3PL/8, so D_eff = 32/7 D. The bounds are 2 D (free slip) and 8 D (laminate).

## 3 The new model (v2 / v2b) – `structure/layers.py`, `model.STRUCTURE_MODELS`

* **Offsets.** Every layer sits at stacking height × paper thickness along its normal. The heights come from the
  fold engine's layer order per coplanar group, as in the fold renderer. Crease vertices sit between their layers.
* **Contact.** A vertex is coupled to the facing layer (within 1.2 mm) only along that layer's normal:
  gap = n·(u_v − Σ wᵢ uᵢ).
  - The weights come from a Gaussian-weighted least-squares **quadratic** fit through the facing layer's nearby
    vertices, so constant and linear fields give exactly zero gap, and so does constant curvature.
  - Measured on the folded strip: |gap| ≤ 10⁻¹⁸ / 10⁻⁸ / 10⁻⁶ for constant / linear / quadratic fields of order
    10⁻³.
  - A first version silently fell back to a plane fit (ill-conditioned normal matrix in metres) and locked at 233 D.
    The coordinates are now non-dimensional.
* **Penalty.** k = 30·D/h². Layers interpenetrate < 0.1 % of the deflection; the stiffness changes 2–3 % between
  factors 3 and 300.
* **v2b.** The same with all three relative-displacement components tied, at factor 1000 (the tangential coupling
  needs it). With the physical offsets that is the laminate.
* **Selection.** `PaperShell(model="v1"|"v2"|"v2b")`, or the environment variable `PAPERFOLD_STRUCTURE`.
  Aero-table cache keys include the model; v1 keys are unchanged. CFD runs record `extra.structure`.
  `PAPERFOLD_DB` / `PAPERFOLD_CFD_DIR` isolate experimental runs from the project database.

### Validation on the real designs

* **Modal truncation:** a coupled static aeroelastic solution with the full stiffness matrix (VLM on the deformed
  lattice, relaxed fixed point) vs the modal model:
  - champion v2: CL 0.151 / 0.155 / 0.153 (full / 12 / 48 modes), Cm 0.048 / 0.047 / 0.049;
  - arrow v2: CL 0.092 / 0.095, Cm 0.024 / 0.021.
  The 12-mode model used in the tables is adequate.
* **Unilateral contact:** under flight load 25–34 % of the contacts would open (the loads go to whichever layer is
  nearest the lattice). An active-set solution that releases them changes the deflection by 3–6 % and CL / Cm by
  < 5 %, so closed contact in the modal model is acceptable.
* **Mesh:** 5 mm vs 8 mm mesh: frequencies and margins within 2 %.
* **Symmetry:** the elastic rolling moment at β = 0 is ≤ 0.001 (coupled).

## 4 Comparison with the current implementation

### Elastic stability, fast model (`scripts/struct_compare.py`, uncalibrated VLM, α 8°)

First natural frequency (clamped keel):

| design | v1 | v2 | v2b |
|---|---|---|---|
| 591 champion (lock) | 24.1 Hz | 15.9 Hz | 21.0 Hz |
| 463 classic arrow | 23.5 Hz | 12.4 Hz | 18.6 Hz |

Static margin at 5 / 9 m/s:

| design | v1 | v2 | v2b | rigid |
|---|---|---|---|---|
| 591 champion (lock) | 12.8 / 10.6 % | 3.0 / −2.3 % | 4.6 / −3.8 % | 14.0 % |
| 593 lock finalist | 12.4 / 8.6 % | 1.7 / −7.0 % | 3.7 / −6.2 % | 14.3 % |
| 590 lock finalist | 6.8 / −0.5 % | −11.1 / −24.7 % | −5.9 / −20.0 % | 11.0 % |
| 592 lock finalist | 7.4 / 0.3 % | −9.4 / −21.9 % | −10.1 / −23.8 % | 11.4 % |
| 579 classic (fast model's best) | 9.2 / 1.0 % | −2.8 / −13.6 % | **10.3 / 7.0 %** | 14.0 % |
| 582 classic | 10.9 / 3.6 % | −0.9 / −11.0 % | **10.3 / 4.5 %** | 15.1 % |
| 463 classic arrow | 2.8 / −4.8 % | −15.2 / −29.4 % | 2.2 / −4.1 % | 6.9 % |

Decomposition for the champion: removing only the factor 10 drops the first mode from 24 to 8 Hz. The full membrane
and physical layers bring it back to 16 Hz, and bonding to 21 Hz. Strain energy in v2: 66–82 % panel bending, 9–16 %
membrane, 9–17 % the wing-root creases.

**The family ranking depends on the layer coupling.** With bonded layers the classic designs, whose wings are
multi-layer stacks, are the most stable. With frictionless layers nothing is comfortably stable. The lock's
single-layer outer panels gain little from bonding.

### RANS on the deformed shapes and the study's throws

The same OpenFOAM set-up and α-sweep (0–16°, 5 m/s). Only the elastic shape differs. RANS ran in isolated database
copies (`data/struct_dev/paperfold_v2*.db`). The flights use the RANS acceptance's evaluation
(`rans_anchor_check.check`: table shifted onto the RANS points, 3 standard throws, 5 gust throws).

| | champion 591: RANS Cm 0° → 16° | RANS trim | mean / worst / gusts | arrow 463: RANS Cm 0° → 16° | RANS trim | mean / worst / gusts |
|---|---|---|---|---|---|---|
| v1 (published) | +0.018 → −0.026 | 6.9° / 9.3 % | 16.2 / 11.2 / 16.0 m | +0.014 → −0.056 | 4.9° / 13.8 % | 9.9 / 5.9 / 9.0 m |
| v2 | +0.006 → +0.045 | none | 9.1 / 8.3 / 5.9 m | +0.001 → +0.009 | none | 10.0 / 7.4 / 11.3 m |
| v2b | +0.010 → +0.026 | none | 12.1 / 10.9 / 13.8 m | +0.012 → −0.042 | 5.8° / 10.5 % | 10.9 / 6.8 / 10.9 m |

Lift at 8° (RANS): champion 0.258 / 0.185 / 0.208, arrow 0.162 / 0.105 / 0.138 (v1 / v2 / v2b).

## 5 Interpretation

* **The structural model now decides the study's outcome.** The v1 result (+64 %, a stable lock champion) holds
  only with v1's stiffening. Under measured paper properties the champion's single-layer outer wing makes it
  pitch-unstable at 5 m/s in RANS.
* **A classic dart that cannot trim (v2, frictionless) contradicts everyday experience.** Real darts glide stably,
  and Ng et al. report that rigid replicas fly like the paper ones. That favours significant friction locking in
  folded stacks (v2b). It does not rescue the lock champion, which is unstable in v2b too.
* **Not modelled, all of which would stiffen the paper:**
  - the slight curvature real paper wings carry (a few mm of transverse curvature stiffens a sheet strongly);
  - the paper's grain anisotropy (machine direction ~2× stiffer);
  - the real crease stiffness of the actual folds (±25 % in the literature);
  - pre-tension from the lock tab.
* **Open:** v2 / v2b are physics-based bounds, not a calibrated truth. The remaining parameters are measurable.

## 6 Proposed measurements (`scripts/struct_test_prediction.py`, video 05)

* **Bench test.** Fold the design from 80 gsm A4 and clamp the keel along its length (binder clip or two rulers).
  Lay a 0.2 g weight (a 2.5 × 10 cm strip of the same paper) on the trailing-edge wing tip and measure the corner
  drop with a ruler or a photo against a grid.

  | design | v1 | v2 | v2b |
  |---|---|---|---|
  | champion 591 | 1.8 mm | 10.0 mm | 9.2 mm |
  | arrow 463 | 0.9 mm | 4.8 mm | 1.5 mm |

  The champion tests the panel stiffness (v1 vs measured). The arrow tests interlayer friction (v2 vs v2b).
* **Flick test.** Tap the wing tip, film at 240 fps and count the cycles:

  | design | v1 | v2 | v2b |
  |---|---|---|---|
  | champion | 24 Hz | 16 Hz | 21 Hz |
  | arrow | 23.5 Hz | 12.4 Hz | 18.6 Hz |

* **Test flights of the champion and the arrow** (print `python -m paperfold.export champion`). A pitch-up / stall
  of the champion at a normal throw would confirm v2 / v2b; a stable glide would point to stiffening the models
  miss.

## 7 Next steps (proposed, not done)

1. Run the bench, flick and flight tests; pick or calibrate the model (e.g. the slip stiffness between v2 and v2b,
   the panel stiffness).
2. Re-run the study (`--hours`, as run 7) with that model as the default. Alternatively optimise robustly: a design
   must be stable under both v2 and v2b.
3. Optional model refinements: orthotropic paper (grain direction), an interlayer friction/slip modulus, and a
   geometrically nonlinear static check at higher speeds.

## 8 Addendum: CFD-consistent elastic shapes (2026-12-01)

**Trigger.** The v2b coupled URANS flight (`docs/URANS_FLIGHT.md`) flew longitudinally stable at α 5–6.6° with
Cm ≈ 0. The steady v2b RANS sweep of the same design gives Cm ≈ +0.02 at every angle. The difference between the
two is the elastic shape:
- the URANS deforms the paper with its own surface pressure;
- every steady RANS of the study and of this review deforms it with the VLM loads and freezes it.

**Static fluid–structure iteration** (`scripts/rans_static_fsi.py`): RANS → CFD paper pressure → panels → nodal
loads with inertia relief → η = Q/ω² → relaxed (0.7) new shape → RANS … Shape changes are < 3 % after 4 iterations.
Results for champion 591 at 5 m/s are in the addendum table at the top. Static margins come from the 6° and 10°
points.

| | VLM-load shapes | CFD-consistent shapes |
|---|---|---|
| v1 | 9.6 % | 13.1 % (trim ≈ 5.6°) |
| v2b | 2.4 %, Cm > 0 everywhere (no trim) | 12.2 % (trim ≈ 5.0°) |

**Diagnosis.**
- On the same (VLM-load) shape, the generalised force of the two bending modes (24 Hz, v1) is about 3× larger from
  the VLM than from the RANS pressure, and modes 3–4 even change sign.
- Without the edge-suction vortex-lift analogy, the VLM deflection at 10° falls from 5.8 to 4.7 mm, against
  2.4 mm with RANS loads. About a quarter of the excess is that edge loading at the tips; the rest is the VLM's
  load distribution.
- The softer the structure, the more the aerodynamic stiffness feeds the error back (v2b: 3.7× the consistent
  deflection).

**Consequences.**
1. The structural model was blamed for an effect of the *aerodynamic load model*. With CFD-consistent shapes the
   champion is pitch-stable under v1 and v2b alike. The measurement question of §6 is still open, but its stakes
   are much smaller.
2. All study RANS data (v1) are on over-deflected shapes. At moderate α, Cm was too nose-up by about 0.01 and CL
   too low by 15–20 %. Static margins were underestimated, so the study was conservative on pitch stability.
   Absolute trims and the calibration offsets are affected.
3. Fix options:
   - (a) one or two FSI iterations per RANS case (2–3× CFD cost);
   - (b) a modal-load correction of the VLM fitted on FSI runs (cheap, but needs more designs);
   - (c) RANS on the rigid shape plus an aeroelastic increment.

   Option (a) is the clean one for the acceptance stage.

## Reproduce

```
uv run python scripts/struct_bench.py                      # benchmarks -> data/struct_dev/bench_current.json
uv run python scripts/struct_compare.py --designs 591,463  # modes, deflection, margins per configuration
uv run python scripts/struct_modal_conv.py --design 591    # full-K coupled vs modal truncation
uv run python scripts/struct_contact_check.py --design 591 # unilateral contact (active set), symmetry
uv run python scripts/struct_flight_compare.py --tag v1    # RANS-anchored throws (+ PAPERFOLD_STRUCTURE / _DB for v2)
uv run python scripts/struct_test_prediction.py            # bench-test predictions
uv run python scripts/struct_review_videos.py              # review videos
uv run python -m pytest tests/test_structure_v2.py
```

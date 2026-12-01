# Near-wall resolution and transition model (CFD upgrade, 2026-12-01)

**Question.** The study's RANS used wall functions on a ~1.6 mm surface mesh (first cell y⁺ ≈ 10, k-ω SST, fully
turbulent). At Re ≈ 10⁵ a paper plane's boundary layers should be largely laminar. Two questions follow:
- does a resolved wall (y⁺ ≈ 1) change the results?
- does a transition model (Langtry–Menter γ-Re_θ, `kOmegaSSTLM`) change them?

Scripts: `scripts/bl_mesh_study.py` (cases), `scripts/bl_mesh_report.py` (figures),
`scripts/bl_flight_impact.py` (effect on the flights). Data: `data/cfd_bl/`. Figures:
`archive/human_in_the_loop/10_bl_transition/`.

## Mesh

- **snappyHexMesh adds no prism layers to a zero-thickness baffle.** Its medial-axis check sees zero thickness;
  0 % of the layers were added.
- **Instead: `refineWallLayer`** splits the wall-adjacent cells in the wall-normal direction. Four passes at 0.5 take
  the first cell from 1.56 mm to 0.1 mm on both faces of the sheet (`CFDSettings.layers = 4`). Meshing becomes
  serial, because the utility has no `-parallel` option.
- **Splitting every wall cell** also cut the polyhedral snapped cells at creases and free edges. That produced
  2 negative-volume cells and 139° non-orthogonality, and the solver crashed with an FPE.
- **Hexahedral wall cells only** (`topoSet`: `patchToFace` → `faceToCell` ∩ `shapeToCell hex`, before each pass):
  - about 90 % of the wall cells are refined;
  - max non-orthogonality 80°, max skewness 4.7;
  - 157k → 199k cells.
- **Coverage:** y⁺ < 2 on 91–99 % of the paper area (mean y⁺ 0.3–1.1). The rest keeps the automatic wall treatment.

## Transition model

- `kOmegaSSTLM` with fields `ReThetat` and `gammaInt`. Free-stream Re_θt comes from the Langtry–Menter correlation
  at Tu 0.5 %.
- v14's SST has no decay control, so Spalart–Rumsey ambient sources (fvModels `semiImplicitSource`) hold the
  free-stream k and ω up to the plane.
- **Model check:** the T3A flat plate (ERCOFTAC, OpenFOAM tutorial). Transition onset is at Re_x ≈ 1.1·10⁵ against
  1.4·10⁵ measured, with the correct turbulent level after it (`t3a_transition_check.png`).

## Results (V = 5 m/s, elastic shapes as in the study)

**Arrow (design 463)**

| α | study mesh, SST + wall functions | refined, SST | refined, SST-LM | refined, laminar |
|---|---|---|---|---|
| 4° | CL 0.038, CD 0.0158 | 0.038, 0.0252 | 0.038, 0.0248 | – |
| 8° | CL 0.162, CD 0.0300, Cm −0.0132 | 0.161, 0.0403, −0.0121 | 0.161, 0.0401, −0.0119 | 0.161, 0.0401, −0.0119 |
| 12° | CL 0.315, CD 0.0670, Cm −0.0342 | 0.306, 0.0787, −0.0301 | 0.306, 0.0785, −0.0300 | – |

**Run-7 champion (design 591)**

| α | study mesh | refined, SST-LM |
|---|---|---|
| 4° | CL 0.091, CD 0.0205, Cm +0.0114 | 0.092, 0.0300, +0.0110 |
| 8° | CL 0.258, CD 0.0448, Cm −0.0042 | 0.260, 0.0532, −0.0023 (SST: 0.261, 0.0532) |
| 12° | CL 0.444, CD 0.0923, Cm −0.0174 | 0.437, 0.1012, −0.0133 |

**Grid check** (arrow, 8°, SST):
- one more wall pass (first cell 0.05 mm): CD 0.0403;
- surface cells halved (412k cells): CL 0.163, CD 0.0407, Cm −0.0114.

Converged to about 1 %.

### Findings

1. **The turbulence model does not matter here; the wall resolution does.**
   - On the refined mesh, SST, SST-LM and laminar agree within 0.5 %.
   - The SST-LM intermittency at the wall is 0.05–0.27, so the flow is laminar. SST is effectively laminar too: the
     0.5 % free-stream turbulence decays before it reaches the plane, and the eddy viscosity near the wall is
     negligible.
   - Skin friction is identical to three digits.
2. **The study mesh underestimates the viscous drag by ~45 %** (CDv 0.013 vs 0.023), and the total drag by
   0.009–0.012 (20–35 % at 4–12°).
   - The 0.8 mm first cell cannot resolve a laminar boundary layer only 1–3 mm thick.
   - The resolved skin friction is above the flat-plate (Blasius) level: the leading-edge vortices drive a strong
     cross-flow along the surface.
3. **Lift and pitching moment are almost unchanged.** CL changes by less than 3 %. Cm becomes up to 0.004 less
   negative at 12°, which lowers the static margin by about 1 % (champion 9.5 → 9.2 %, arrow 12.1 → 11.6 % on the
   anchored tables).

## Effect on the flights (`bl_flight_impact.py`)

The low-fidelity table is anchored on the RANS points at 4, 8 and 12° (either mesh) and flown on the study's throws:

| | study mesh | refined mesh |
|---|---|---|
| champion 591, mean distance | 16.2 m | 12.7 m |
| arrow 463, mean distance | 9.9 m | 8.3 m |
| champion / arrow | 1.64 | 1.53 |
| L/D at 8°, champion / arrow | 5.8 / 5.4 | 4.9 / 4.0 |

- **Absolute distances** of the study are optimistic by about 15–20 %.
- **The ranking is robust.** The extra drag is a similar increment for every design, so it penalises low-drag designs
  relatively more. The arrow loses more, because its friction is a larger share of its drag.
- Flight tests of paper darts (Ng et al. 2009) give L/D 4.5–5.7. The refined champion (4.9) is inside that range;
  the arrow (4.0) is slightly below. That dart is similar to, not the same as, our arrow.

## Recommendation

- Use the refined near-wall mesh (`CFDSettings(layers=4)`) for drag-sensitive RANS. The transition model is not
  needed at these Reynolds numbers and turbulence levels: plain SST on the refined mesh gives the same answer.
- Cost:
  - SST: about 2× the run time (serial meshing, 1,200 iterations);
  - SST-LM: about 1.2×, because it converges in about 250 iterations.
- The study's surrogate and calibration data were computed on the wall-function mesh. Switching meshes means
  re-sweeping the calibration designs. Until then the study's absolute distances should be read as about 15–20 %
  optimistic.

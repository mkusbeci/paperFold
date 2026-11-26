# RANS CFD (OpenFOAM 14, WSL)

Environment: WSL `Ubuntu-22.04`, Foundation OpenFOAM 14 at `/opt/openfoam14` (`source
/opt/openfoam14/etc/bashrc`), OpenMPI 4.1, 14 cores / 28 threads (use `--use-hwthread-cpus`).
Cases live on the D: drive (`data/cfd/<case>`), the runner calls `wsl -d Ubuntu-22.04 -- bash <case>/Allrun`.

## Case (`cfd/openfoam.py::write_case`)

* Geometry: the (deformed) VLM lattice as `constant/geometry/paper.stl` — a zero-thickness surface.
* `blockMesh` box: 0.6 m upstream/side, 1.2 m downstream, 5 cm cells; one patch `farfield`.
* `snappyHexMesh`: surface level (4 5) → 3.1/1.6 mm, nearBox level 3, wakeBox level 2,
  **`faceZone paper; faceType baffle;`** → wall patches `paper`, `paper_slave` in group `paperGroup`;
  explicit feature snapping on `surfaceFeatures` (open edges). ~0.15–0.2 M cells.
* Flow direction via `freestreamVelocity` / `freestreamPressure` on `farfield` (geometry fixed).
* `incompressibleFluid`, steady SIMPLE (consistent), k-ω SST + wall functions, ν = 1.516e-5,
  I = 0.5 %, ν_t/ν = 1, 600 iterations (residualControl may stop earlier).
* `forces` function object on `paperGroup` about the CG, ρ∞ = 1.204.
* Post: `foamToVTK` (paper patches), `cutPlaneSurface` at the symmetry plane, mid-wing and wake.

Run time: ~70–120 s per case with 12–16 ranks (mesh ≈ 35 s, solve ≈ 40 s).

## Pitfalls solved

| symptom | fix |
|---------|-----|
| `not enough slots` | `mpirun --use-hwthread-cpus` |
| `Cannot find patchField entry for paper` | `decomposePar -copyZero` (fields keep the patch group entry) |
| `... for procBoundary…` | `#includeEtc "caseDicts/setConstraintTypes"` in every boundaryField |
| FPE in DICPreconditioner at iteration 1 | single cells trapped between baffles (deformed sheet self-intersects); `splitMeshRegions -parallel -disconnected -largest` after snappy |
| v14 forces file | `t ((Fp)(Fv)) ((Mp)(Mv))` in `postProcessing/forces/0/forces.dat` |
| `reconstructParMesh` | deprecated in v14 (reconstructPar handles it) |

Coefficients (`coefficients()`): average of the last 50 iterations; body axes (CX, CY, CZ, Cl, Cm, Cn,
same normalisation as the VLM tables) and wind axes (CL, CD); `unsteadiness` = rms/mean of the force.

First comparison (dart, α = 10°, V = 5): RANS CL 0.217, CD 0.040, Cm −0.041 vs VLM 0.174, 0.037, −0.016.

Ideas: mesh/iteration convergence study on 2–3 cases; laminar vs SST comparison (Re ~1e5 is
transitional: γ-ReθT transition model would be the next fidelity step); reuse one mesh for several α
when the deformation is small.

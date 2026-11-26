# Architecture

```
paperfold/
  geometry/fold.py         flat-folding engine (facets, layers, creases, cuts, steps)
  geometry/kinematics.py   crease graph -> 3D facet transforms, alignment to the geometry frame
  geometry/sheetmesh.py    conforming triangle mesh of the sheet (all layers), vertex snapping
  geometry/designs.py      parametric "classic" family, PARAM_SPACE, PRESETS
  model.py                 PaperPlane = design + pose + mesh + mass properties; PAPER_DEFAULTS
  aero/panels.py           envelope surfaces (merged coplanar layers) + quad vortex lattice
  aero/vlm.py              vortex lattice solver, suction analogy, friction, streamlines
  aero/aeroelastic.py      AeroelasticModel (maps, nonlinear loop) + ModalAeroelastic (default)
  structure/shell.py       discrete-shell FEM (torch autograd Hessians, sparse Newton)
  flight/aerotable.py      AeroTable (alpha, beta, V, rates, eta) + build_table
  flight/sim.py            6-DOF simulator, Launch / Wind / SimOptions, statistics
  cfd/openfoam.py          case writer, WSL runner, force parser, coefficients
  surrogate/db.py          SQLite (data/paperfold.db): designs, cfd_runs, models, flights, jobs
  surrogate/models.py      GP and MLP-ensemble surrogates, encode/mirror, cross-validation
  surrogate/pipeline.py    sampling, low-fi eval, CFD execution, training, active learning
  viz/cfdview.py           PyVista render of a finished RANS case
  viz/promo.py             PyVista MP4 flight video -> promo folder
  web/app.py, services.py  Flask GUI + API, caching, background jobs
  web/templates, static    pages; three.js r170 vendored in static/vendor
scripts/                   train_loop.py, tune_presets.py, quick_render.py, cfd_test.py, shoot.sh
tests/test_core.py         regression tests
data/                      (generated) db, cfd cases, models, tables, logs, shots
```

## Data flow

```
params -> build() -> FoldEngine -> find_links -> solve_pose -> alignment -> SheetMesh(V3) -> mass props
                                                     |
             envelope_surfaces -> lattice -> VLM ----+--> AeroelasticModel(maps) -> ModalAeroelastic
                                                     |                                    |
                    deformed lattice --> STL baffle --> OpenFOAM RANS        build_table (alpha,beta,V)
                                                     |                                    |
                                   dC = RANS - VLM --> surrogate -----> correction_grid --+--> FlightSim
```

## Frames

* **Sheet**: (u, v) metres, origin bottom-left of the portrait A4 sheet, nose = top.
* **Geometry** (all 3D geometry, VLM, CFD): x aft (nose at x = 0), y right wing, z up.
* **Body** (flight dynamics, table coefficients): x fwd, y right, z down. `G2B = diag(-1, 1, -1)`.
* **Earth** (sim): NED, x = launch heading.  Display (three.js): X fwd, Y up, Z right.
* Angles: alpha = atan2(w, u) in body axes; the geometry x-axis is the keel bottom line
  (wing incidence = keel depth gradient, ~ -3 deg for the dart).

## Caching

`web/services.py` caches PaperPlane / aero models (LRU in memory, keyed by a hash of the parameters)
and aero tables on disk (`data/tables/<hash>.npz`, the surrogate model id is part of the key).
Delete `data/tables` after changing physics code.

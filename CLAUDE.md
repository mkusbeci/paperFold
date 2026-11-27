# Notes for AI agents (paperFold)

Read `README.md` and `docs/ARCHITECTURE.md` first. Brief: `requirements.txt`, `implementationMethods.txt`,
`knowledge.txt`; literature in `initial_library/`.

## Environment
* Windows 11, Git-Bash + PowerShell. Python env with **uv** (`~/.local/bin/uv`), Python 3.12, `.venv`.
  Run things with `.venv/Scripts/python ...` or `uv run ...`. torch 2.14 + CUDA 12.6 (RTX 4060 8 GB).
* OpenFOAM **Foundation v14** in WSL `Ubuntu-22.04` at `/opt/openfoam14`. From Git-Bash call
  `MSYS_NO_PATHCONV=1 wsl -d Ubuntu-22.04 -- bash /mnt/...script.sh` (Git-Bash mangles `/mnt/..` paths
  otherwise). 14 cores/28 threads → `mpirun --use-hwthread-cpus`. 32 GB RAM (WSL sees 15 GB).
* GUI: `.venv/Scripts/paperfold-gui --port 5000` (restart after Python changes; delete `data/tables/`
  after physics changes). Screenshots: `scripts/shoot.sh <path> <png> [ms]`.
* Promo output folder: `C:\Users\mkusb\OneDrive\paperFold`.
* Tests: `.venv/Scripts/python -m pytest -q` (~30 s).

## Conventions
* Geometry frame x aft / y right / z up (nose at x=0); body x fwd / y right / z down; `G2B = diag(-1,1,-1)`.
* Fold angles: 180 = flat; negative angles fold the other way (winglets/elevators use negative values so
  "+" means up). Valley/mountain right/left pairs keep designs mirror symmetric.
* Surrogate target = RANS − VLM on the *same* modal-aeroelastically deformed lattice.

## Decisions & lessons (don't re-learn these)
* Envelope merge tolerance must stay ~1° (4° merged small elevator deflections into the wing).
* Sheet mesh needs vertex snapping (0.2 mm) — fold round-off made sliver triangles → singular shells.
* Shell: membrane softened ×0.01, trust-region Newton, ties keep rest offsets, keel clamped + inertia relief.
  A clamp on a single line of nodes is a pin (mechanism) — clamp regions.
* Nonlinear partitioned aeroelastic iteration oscillates for paper; use `ModalAeroelastic` (linear modal).
* `bending_factor = 10` is a *calibration* (dart stable, matches Ng et al. flight data). Biggest structural
  uncertainty; update when measurements exist.
* Flat darts trim at CL≈0 (no camber) → presets carry tuned up-elevator (`scripts/tune_presets.py`).
  The `glider` preset is statically unstable by design (documented).
* OpenFOAM: `decomposePar -copyZero`, `setConstraintTypes`, `splitMeshRegions -disconnected -largest`
  after snappy (cells trapped by baffles crash the p solver), forces file format `t ((Fp)(Fv)) ((Mp)(Mv))`.
* torch.func in multiple threads breaks ("dual Tensor ... no level") → `pipeline._prep_lock`.

## Status (2026-11-26)
Done (+ optimize.py glide optimiser, scripts/make_workflow_video.py): fold engine + 5 presets, 3D/mass, VLM (validated), shell + modal aeroelastic, aero tables,
6-DOF sim with wind/gusts, OpenFOAM pipeline (~80–120 s/case), SQLite DB, GP/MLP surrogates with CV,
active learning, Flask GUI (5 pages + docs), WebM/MP4/PNG promo output, tests.
First CFD batch (presets + 14 LHS designs × 3 + 2 AL rounds) launched via `scripts/train_loop.py`;
check `data/logs/train_loop_3.log` and the Train page.

## Next steps (suggested)
1. Inspect surrogate CV / validation; add more LHS + AL rounds; try `mlp` once n > 200.
2. CFD mesh/iteration convergence study; compare laminar vs SST; consider γ-ReθT transition model.
3. Free-form fold editor in the GUI (engine already supports arbitrary fold/cut sequences); more families
   (Nakamura lock, canard) to make stable blunt gliders.
4. Unsteady aeroelastics / flutter (UVLM or doublet lattice with the existing modes).
5. Blender export of flights for higher-quality promo renders (not installed yet).
6. Real-world calibration: weigh/measure folded planes, tip deflection under load, flight distance tests.

## Later additions (2026-11-27)
* Families `classic`, `lock` (Nakamura), `wide` (`geometry/families.py`), landscape sheets; `build()` dispatches on
  `params["family"]`; `services.full_params` is family-aware (GUI sliders are still classic-only).
* Surrogate features v2 = all family params + family one-hot (`models.encode`); old 15-input models still work via
  `encode_for` / `model_n_in`.
* Surrogate **quality gate**: corrections applied only for targets whose k-fold CV error beats *no correction* by ≥ 15 % (`pipeline.quality_gate`; R² was the wrong test — a pure bias correction scores R² ≈ 0 yet helps).
  An immature GP (n≈30) made flights much worse (arrow 11.6 m → 4.2 m).
* Flight sim: all-quadrant flat-plate aero outside the table α range (clamping produced energy gain when tumbling
  backwards), tables now α −30…50°, divergence guard (`stats["diverged"]`).
* `optimize.py` (glide / distance objectives), `study.py` + `study_report.py` (24 h study),
  `scripts/workflow_video_v2.py` (long comparative promo video).

* **No leading-edge thrust**: the VLM suction analogy used to rotate suction only on *free* edges; on attached
  leading edges (elevator flaps, surfaces touching the keel) the in-plane suction survived as thrust → negative CD,
  energy gain in flight, and the optimiser exploited it (33 m flights from 1.8 m). Now suction is removed on every
  leading/side edge (rotated to vortex lift on free ones) and the net inviscid force is clamped to zero thrust.
* Flight **energy audit** (`stats["energy_gain"]`, `energy_ok`): flights without wind must not gain mechanical
  energy; the study rejects violators. Optimisers find model bugs fast — audit outliers before trusting them.
* Study run 1 (fold-rule bugs) and run 2 (LE thrust) were aborted: `data/study_aborted_1/2`.
* Run 3 (`data/study_run3_flawed_vlm`) exposed VLM failures on optimised designs via RANS (L/D 27 vs 4.5):
  (1) near-field drag replaced by **Trefftz-plane induced drag + sharp-edge suction loss** (nodes of coincident
  wake legs merged, core 0.25 strip); (2) overlapping near-coplanar surfaces split at the bisector plane;
  (3) **elevator flaps merged into the parent wing as AVL-style control surfaces** (normal rotation, only for small
  surfaces at the parent's trailing edge) — separate flap lattices behind a hinge made the solve near-singular.
  After the fixes: VLM vs RANS RMS over 56 points CL 0.067, CD 0.020, Cm 0.031.
* Modal aeroelastic deflection capped at 20 mm; designs diverging below 12 m/s are rejected in the study;
  `pipeline.recompute_lofi()` refreshes stored low-fi values after model changes; dataset() drops invalid low-fi.

* Study run 4 (corrected physics) finished 2026-11-27: winner = classic family on a landscape sheet, 16.3 m vs 11.1 m
  arrow on the standard throw, the only gust-robust top design, RANS-verified (L/D ≈ 6). See docs/STUDY_RESULTS.md.
* `paperfold/viz/foldrender.py`: high-contrast fold renderer (per-step topological layer heights, front/back colours,
  outlines, shadows); `pl.render()` is required before screenshots when only the camera moves.
* Suno soundtrack prompts: `<promo>/soundtrack_prompts/`; `scripts/add_soundtrack.py` muxes music under a video.

## Known limitations / small issues
* VLM lattice of vertical surfaces (winglets, keel) uses the same in-plane η orientation on both sides, so
  the discretisation is not exactly mirror symmetric → |CY| ~ 0.01 at β = 0 for some designs. Flight tables
  are symmetrised (`aerotable._symmetrize`); training Δ for odd coefficients contains this noise.
* Degenerate lattice panels (strips collapsing at tips) are dropped; Biot–Savart guards 0/0.
* Runs that failed in `prepare` with NaNs before that fix: re-queue with `UPDATE cfd_runs SET status='queued' WHERE status='failed'`.

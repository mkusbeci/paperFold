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

* Study run 5 (`data/study_run5`, restarted 2026-11-27 21:12): score v2 includes gust distance; **static stability
  required** (stable trim at 2–16°, margin ≥ 3 % at 5 and 6.5 m/s — run 4's champion was statically unstable and
  flew a pitch-up transient); seeded with run 4's best designs; AL candidates pre-screened with
  `pipeline.divergence_speed` (`propose(min_divergence_speed=12)`). Lesson: a distance score over a 4-s flight does
  not imply a stable glider — always check trim and static margin of optimised designs.
* `AeroTable.trim(V, a_lo, a_hi)` now returns the lowest stable trim with CL > 0 in [-5, 30]° (it used to scan from
  -30° and could return an inverted trim); `trims()` lists all, `static_margin(alpha, V)` = -dCm/dCL.
* Promo text: never use VTK `add_text` / long matplotlib titles in videos — they overflowed the frame. Use
  `paperfold/viz/overlay.py` (`caption`, `card`, `draw_text` fit text into a box). `foldrender.fold_frames` yields
  raw frames + caption; the fold camera tracks the paper (landscape sheets). Layer offsets: flat-folded
  topological heights (`step_heights`) chain to 30+ levels — only use them while the sheet is flat; for the shaped
  3D plane use `shape_heights` (per coplanar group), otherwise wings/flaps separate visibly ("disintegrated"). VTK prints harmless SSAO shader
  errors ("vertexVC") when lines are rendered with SSAO on.
* `scripts/study_pdf.py --study data/study_run5` writes the PDF study report (methods, meshes, CFD set-up and
  convergence, validation, results, lessons, conclusions) to `<promo>/final/paperFold_study_report.pdf`; figures in
  `<study>/report/pdf_fig/`; needs the optional dependency `report` (reportlab). Text is generated from the data —
  re-read the conclusions after a new study.
* **Run 5 lesson – low-fi static margins are not certifiable:** the run-5 hall of fame (all wide gliders, AR ≈ 3)
  was stable only through the aero table's post-stall blend (`_stall_blend`, logistic width 4° → ~25 % flat-plate
  weight at 11°); RANS: CL linear to 16°, Cm about the CG nose-up from 4–16° → neutral; flown on its RANS polar the
  "winner" stalls after < 1 m. VLM–RANS Cm offsets (0.01–0.03) exceed the margins being designed for. Never crown a
  design without `scripts/rans_acceptance.py` (stage F). The stall onset for AR ≈ 3 wings should be calibrated
  against RANS (open).
* `AeroTable.add_correction` now weights the surrogate increment by (1 − stall weight): ΔC is learnt against the VLM
  *without* the blend; unweighted it counted separation twice (run 5 stage D used the unweighted version).
  Corrected tables cached in `data/tables` with that bug were deleted. With ~410 RANS runs the gate opened for CZ, Cm.
* `paperfold/flight/anchor.py`: `rans_points`, `rans_trim` (stable trim from RANS points alone), `anchor_table`
  (shift a table onto a design's RANS sweep, optional elevator re-trim); `services.run_flight(..., anchor=...)`.
  The arrow preset in the DB (design 4) has elevator 5° (presets retuned later to 3°) – compare against that one.
* **CFD surfaces had no elevator deflection (found 2026-11-28):** `prepare_run` wrote the STL from the VLM lattice,
  where elevator flaps are merged flat into the wing (only the normals rotate, `_merge_flaps`). Every RANS run of a
  design with elevator flaps since run 3 simulated an undeflected elevator (design 189: Cm(0°) −0.003 flat vs +0.012
  deflected). Fix: `panels.deflect_flaps(lat0, P)` rotates flap panel corners about the hinge for the CFD surface;
  new runs carry `extra.flap_geometry = 1`. `scripts/mark_flatflap_runs.py` relabelled the 499 affected runs (226 designs)
  `status='flatflap'` (kept on disk, excluded from all 'done' queries; DB backup `data/paperfold_backup_20261128_preflatflap.db`).
  The run-4 "RANS verification", the old VLM–RANS RMS numbers and the GP trained before that date are invalid.
  Lesson: check that the high-fidelity geometry is the same object as the low-fidelity one (diff the STL).
* **Fold animation: paper through paper (fixed 2026-11-28).** Three causes: (1) `fold_frames` added layer offsets
  to world z with the stacking of the last *completed* fold - a rotating flap kept vertical offsets (own layers
  collapsed/inverted past 90°) and sank into the layers it lands on, popping on top at the end; (2) all layers of a
  flap rotated about one crease axis at the stack base, so upper layers swung into the stationary stack; (3) the
  wing / winglet / elevator folds selected facets by *sheet* position (`rep_point()[0] > c`): corner-flap tips that
  cross the centre line end up in the other half's stack after the centre fold, so the right wing pulled a layer
  out from inside the left half. Fix: `foldrender.fold_offsets` (each moving layer turns about its own hinge height
  (h_pre + h_post)/2, stationary layers blend while the flap is steep, mountain folds animated relative to the
  stationary stack + rigid lift), `designs.half_selectors` (select by layer side of the centre fold), sliver
  heights in `_heights`. `foldrender.fold_penetrations(params)` counts events (arrow 0, champion: only the
  Nakamura lock tuck, where real paper bends). Geometry unchanged (same 3D surfaces), elastic results ~0.1 %.
* **Torn creases in the 3D pose (fixed 2026-11-28).** `kinematics.crease_gaps(eng, pose)` = creases whose two facets
  do not meet in 3D. Before the fix 49/60 sampled lock and 18/60 classic designs were torn (up to 254 mm). Causes:
  (1) `find_links` accepted facets touching only at a vertex as hinges (10 µm buffered overlap) and links whose
  flat-folded placements are not a reflection about the crease; the BFS tree then placed facets through them. Now a
  link must be >= 0.1 mm long and consistent with the engine (reflection about the crease, or identity if flat).
  (2) the Nakamura lock fold selected "nose triangle" facets by sheet position and tore off triangle parts already
  folded into the corner flaps -> now only the triangle's own layers (`tri_layers`). The study rejects designs with
  open creases ("fold tears the paper"). 59 RANS runs of 24 torn designs relabelled `status='torn'`
  (DB backup `paperfold_backup_20261128_pretorn.db`); acceptance candidates 190/296/297/299 and finalists 314/316
  re-swept. Impact on run 5's low-fi scores small (top-30 lock mean -0.07, classic -0.03; family bests unchanged),
  former champion 315 bit-identical; new champion 318 (from 299, torn before - 0.5 % ahead of 315). Lesson: test
  physical invariants of the geometry, not only plausibility.
* **Final soundtrack (chosen by the author, 2026-11-28):** `01_full_workflow_v2_B` → `05_short_clips_and_reels_B` →
  `02_ultimate_study_A`, `--switch-chapters 4,8 --xfade 4` (tracks in `<promo>/soundtracks/`), output
  `<promo>/final/paperfold_final_music.mp4`.
* `scripts/final_video.py` (+ `--preview` PNG per second in data/shots) is the final long-form video;
  `scripts/add_soundtrack.py` chains tracks with crossfades at chapter times (`--chapters ... --switch-chapters`).

## Known limitations / small issues
* VLM lattice of vertical surfaces (winglets, keel) uses the same in-plane η orientation on both sides, so
  the discretisation is not exactly mirror symmetric → |CY| ~ 0.01 at β = 0 for some designs. Flight tables
  are symmetrised (`aerotable._symmetrize`); training Δ for odd coefficients contains this noise.
* Degenerate lattice panels (strips collapsing at tips) are dropped; Biot–Savart guards 0/0.
* Runs that failed in `prepare` with NaNs before that fix: re-queue with `UPDATE cfd_runs SET status='queued' WHERE status='failed'`.

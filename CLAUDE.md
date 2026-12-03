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
* **Run 6 (2026-11-28 evening): physically foldable lock, RANS-calibrated low fidelity.**
  - Lock fold: the crease runs at/below the lowest corner-flap point lying on the nose triangle (real Nakamura: the
    tip *showing below* the flap points folds up over them). The old `lock_frac` crease could lie 10-20 mm above
    the flap points -> the tip passed through them (author's video review). < 4 mm of tip -> engine warning ->
    invalid ("lock tip too small"). Run 5's champions 318/315 are such designs (not foldable as described).
  - `surrogate/calib.py`: 6-parameter, aspect-ratio-structured calibration of the elastic VLM against RANS
    (dCm = a0 + a1 AR + (b0 + b1 AR) CL, dCL = (k0 + k1 AR) CL), leave-one-design-out CV: Cm RMSE 0.022 -> 0.012,
    CL 0.055 -> 0.036 (gate passed, unlike the 20-input GP). Physics: the VLM puts the neutral point 5-8 % of
    c_ref too far forward on low-AR swept planforms (lock, dart) and about right at AR ~3; the elastic deformation
    costs ~4 % margin in BOTH RANS and VLM (rigid-vs-elastic RANS check, designs 4 and 317) - it is real.
    `build_table(..., calib="active")` applies it before the stall blend; `data/models/calib.json`; the study
    refits it at start and after every RANS round (stage C) and re-ranks with it (stage D). The GP is kept for
    active learning only (its target was RANS - uncalibrated VLM: stacking both would double count).
  - Stall onset (`stall_alpha`, logistic width 2.5): RANS lift is linear to 16 deg for every AR (AR ~3 only a
    constant ~15 % slope loss); the old onset gave 50-60 % flat-plate weight at 16 deg and fake stability.
  - Presets retuned on the calibrated tables (`scripts/tune_presets_calibrated.py`): arrow 12 deg, dart_elevator
    8, winglet_dart 10, glider 6 (now stably trimmed), nakamura 2 (+2.4 % margin); wide_glider has no stable trim.
  - Fold animation: in the shaping phase the layer offsets settle before the creases turn (turning with flat-stack
    offsets pulled the elevator off the wing - "detached flap"); every hinge gets a crease strip joining the two
    facets' drawn edges (`FoldScene.hinges`).
  - `rans_points` / `find_design` only use elastic (aeroelastic=1) runs; rigid RANS runs exist for designs 4, 317.
  - **Calibration drift (found at the end of run 6):** stages A/B scored with calibration 7f01b349; the refit after
    the hall-of-fame RANS (9f5dc5dc: Cm gate passed, CL gate closed) made 19 of the top 24 statically unstable -
    the ES had parked them on the 3 % margin of the old calibration. Stage D rejected them, but report and
    acceptance still ranked stale stage-B scores. Fix: stages **R** (re-score the best 200 per family with the final
    calibration, `state['final_calib']`) and **B2** (short ES under it) between C and D; `Study.best()` and
    `rans_acceptance.candidates` only count evaluations with the final calibration. Lesson: when a model changes
    mid-study, every score that ranks anything must be recomputed with it. The calibration only uses V = 5 m/s,
    beta = 0 RANS sweeps, so the active-learning runs (random V/alpha/beta) do not change it.
  - **Run 6 result (stage F, 2026-11-29):** champion 458 (lock, from 447, elevator 6.3 -> 4.3 deg), RANS trim 9 deg /
    4.3 %, score 13.87, mean 14.7 m vs the arrow on its RANS sweep 9.1 m (score 8.96; `report/arrow_rans.json`), +62 %.
    The low-fi winner, classic 441 (13.35), has a 2 % RANS margin and is rejected. RANS Cm about the CG per family:
    lock falls from 0 to 12 deg (stable); classic pitches up above 8-12 deg; wide *rises* from 0 deg (unstable in RANS, although
    the calibrated VLM gives 4-5 %). The AR-linear calibration misses straight AR-3 wings (open; a family term or AR^2
    term would need more wide RANS data). `study_pdf.cm_story` summarises this from acceptance.json.
* **Centre-line slot in the lattice / CFD surface ("cut bug", found by the author in the video, 2026-11-29).**
  `panels.lattice` placed the end stations of every surface at constant eta. A wing root lies exactly on the centre
  plane, but dihedral + incidence tilt it by up to ~1 mm in the surface's (xi, eta) frame (e_xi = x projected on the
  plane has a y component), so the root line was cut along a short piece only and the root strip became a wedge:
  a slot along the centre line, 7-9 % of the wing area of the run-6 lock / wide finalists, ~7 % of the arrow and most
  classic designs with RANS runs (older lock designs up to 45 %), < 0.5 % only for run 6's best classic designs; same at winglet folds of wide designs. The CFD STL is written from the lattice, so RANS saw
  the slot too. Fix: `_edge_line` - end strips follow the real root / tip edge (boundary chain from the extreme
  vertex); test `test_lattice_covers_surfaces` (coverage + no vortex-core sensitivity: a 1st attempt let the wings
  overlap by 0.9 mm and the solution flipped sign with the core size). **Impact: run 6's champion 458 was stable
  only because of the slot** - on the closed surface its RANS Cm rises from 4 to 16 deg (no trim, 6.2 m on its RANS
  polar instead of 14.7 m); the arrow barely changes (10.0 m vs 9.1 m). `scripts/mark_slot_runs.py` relabelled 404
  of 471 RANS runs (158 designs) `status='slot'` (DB backup `paperfold_backup_20261129_preslot.db`); new runs carry
  `extra.root_edges = 1`. Run 7 (`scripts/run7_pipeline.sh`: mark, `run7_prep.py` re-sweeps 27 calibration designs,
  study `data/study_run7`, acceptance, arrow check -> `report/arrow_rans.json`). Design 462 / 463 = 458 / arrow
  copies swept on the fixed surface (`data/rootfix_ids.json`, `data/rootfix_check.json`). Lesson: check that the
  discretised surface covers the geometry (area ratio), not only that the outline is right.
* **Run 7 result (2026-11-30, `data/study_run7`, current):** 5,264 evaluations, 1,462 valid (no wide design is
  stable any more). Calibration 0ed60d2d: CL gate passed, **Cm gate closed** (0.0205 vs 0.0219) - on slot-free
  surfaces the structured VLM neutral-point error of run 6 is gone, so Cm is uncorrected; captions / PDF text branch
  on `cv['gate_Cm']` (`calib.static_margin_shift` returns 0 when the gate is closed). Champion **591** (Nakamura lock,
  from 584, elevator 11.3 -> 15.0 deg = slit limit), RANS trim 6.9 deg / 9.3 %, score 14.89, mean 16.2 m, gusts 16.0 m;
  arrow (463 = preset 4 on the fixed mesh) 9.9 m, score 8.61 -> +64 %. All 4 finalists are locks at the 15 deg limit
  (kept; noted in the report). The fast model ranked classic first (579, 7 % RANS margin, 14.9 m on its polar).
  Review checks: `<promo>/checks`, archived in `<promo>/archive/human_in_the_loop` (never delete the archive).
* **User docs and tutorials (2026-11-30):** `docs/USER_GUIDE.md`, `docs/tutorials/01-07` with runnable
  `examples/01-07_*.py` (outputs in `examples/output/`, git-ignored; images copied to `docs/img/`). New:
  `paperfold/export.py` (`python -m paperfold.export`: true-scale crease-pattern PDF + instructions; accepts presets,
  param dicts/JSON, hall_of_fame.json lists, or a `Design`), study options `--no-cfd` / `--size` (Study(no_cfd, size),
  time reserves scale with `--hours`), `surrogate/calib_default.json` (= run-7 calibration 0ed60d2d, used when
  data/models/calib.json is missing, e.g. a fresh clone), family presets `champion` (= design 591), GUI family
  selector (`/api/meta` `families`), docs route for `docs/tutorials/*` and `docs/img/*`, numpy-safe JSON in the GUI
  (the Flight page was broken by a numpy bool). Presets retuned on the run-7 calibration (arrow 12 -> 4 deg,
  winglet_dart 10 -> 4, dart_elevator 8 -> 1): with the Cm gate closed the old elevators gave no stable trim; the arrow
  preset still fails the 6.5 m/s margin (documented), `nakamura`/`glider`/`wide_glider` have no stable trim (teaching
  examples). Tutorial 7 added design 595 ("tutorial_my_dart", 2 RANS runs, batch 'tutorial') to the real DB.
  Release v1.0 (study PDF) created via the GitHub API with the git credential (no gh CLI installed).
* **GUI tutorial videos (2026-11-30):** `scripts/tutorial_videos.py` (Playwright, `uv pip install playwright`, uses
  the installed Chrome headless with GPU WebGL; DevTools screencast 30 fps -> ffmpeg). Injected overlay = cursor, click
  rings, captions, highlights, title cards; server waits shown with a "computing" badge and time-compressed. Output
  `<promo>/tutorials/paperfold_tutorial_0{0..3}_*.mp4` + `_all_in_one.mp4`. Scroll the page with JS, never the wheel
  over a 3D viewer (OrbitControls zooms). The flight page logs every flight (the recordings add some to `flights`).
  Flight page: *fly on RANS data* (`/api/design/rans`, `services.rans_design` = DB design with exactly these params and
  >= 3 elastic 5 m/s RANS points -> `run_flight(anchor=...)`); preset `champion` now holds design 591's exact params
  (RANS points in the Aero polars, 17.81 m RANS-anchored vs 12.7 m fast model on the standard throw - the fast model
  rates the champion and the arrow equal, RANS separates them).
* **LinkedIn CFD reel (2026-11-30):** `scripts/cfd_reel.py` (10 s, `--size 1080x1080` / `1920x1080`, music
  `05_short_clips_and_reels_B` from 1.6 s) -> `<promo>/linkedin_cfd_reel/` (+ `linkedin_post_cfd_reel.md`). Champion
  591 at alpha 8 (RANS run 1533; internal VTK written by `final_video._ensure_internal_vtk`). Slice planes fixed in the
  air travel aft along U in the body frame; streamwise vorticity omega.u*L/V (+-3), masked within 3 mm of the paper
  (baffle gradients are garbage: 1e6 without the mask); arrows = in-plane velocity relative to still air. Streamlines
  barely twist (~1 turn over 0.5 m: the 6-12 mm wake cells diffuse the core), so the arrows show the roll-up.
  `scripts/cfd_reels.py --variant qcrit|smoke|laser|alpha|versus|pressure|all` = 6 more scenes/styles (output
  `<promo>/linkedin_cfd_reel/variants/`, captions.md). Q-criterion falls ~30x beyond 0.3 m (mesh), so two iso levels
  (3 solid, 0.45 glass). Paper Cp per side: baffle patch normals point out of the fluid -> offset each side by
  -0.3 mm * normal. Pressure slices use cell data (point averaging across the baffle smears the jump).
* **Structural model review (2026-11-30, colleague; branch `structural-model`, docs/STRUCTURE_REVIEW.md):**
  v1 (studies 1-7) glues coincident layers with vertex->flat-triangle 3D ties (locks: 2.6-5.9 D, mesh dependent),
  softens the membrane x0.01 (folded sections ~90x too soft) and multiplies D (and crease stiffness) by 10.
  v2 = full membrane, measured D, layers at physical offsets (`structure/layers.py`, stack heights per coplanar
  group) with frictionless normal contact on a quadratic LS fit of the facing layer (non-dimensional coords - in
  metres the fit silently fell back to a plane and locked at 233 D); v2b = bonded (contact_factor 1000). Select with
  `PaperShell(model=)` / env `PAPERFOLD_STRUCTURE`; **default still v1** (the author decides after measurements).
  Table cache keys carry the model (v1 unchanged), CFD runs record `extra.structure`, env `PAPERFOLD_DB` /
  `PAPERFOLD_CFD_DIR` isolate experiments (v2 / v2b RANS of 591 + 463 live in `data/struct_dev/paperfold_v2*.db`).
  Result: with measured stiffness the champion has no stable RANS trim (v2 and v2b); the +64 % headline depends on
  v1's factor 10. Bench-test predictions: `scripts/struct_test_prediction.py`. Modal model with 12 modes matches the
  full-K coupled static solution within ~3 % (also for v2). Diagnostics on a linear modal U must use quadratic
  energies (Green strain of a linear rotation is spurious stretching). Review videos: `struct_review_videos.py`.
* **Coupled URANS free flight (2026-11-30, docs/URANS_FLIGHT.md):** `paperfold/cfd/urans.py` + `scripts/urans_flight.py`
  (body-fixed mesh from the steady case at launch; far field = relative wind `uniformInletOutlet` with a time table -
  `freestreamVelocity` cannot vary in time within a run; pressure `outletInlet`; MRF over the whole domain
  (`cellZone all;`, paper `MRFnoSlip` - v14 requires it) with a ramped rate table; `displacementLaplacian` mesh motion;
  quasi-static modal structure from the CFD surface pressure (`surfaces` FO, VTK per chunk); RK4 rigid body).
  10 ms chunks = restarts of `foamRun -parallel` (~20 s each, Courant <= 10 -> dt ~2e-4 s; Co 2 gave 4e-5 s because
  of snapping slivers). **Paper's added mass ~ its own mass: any jump in the prescribed motion at a chunk boundary is
  an added-mass impulse (1-2 N vs 0.07 N lift) and the explicit coupling diverges within 0.1 s** - the prescribed
  motion must be continuous (start where the last chunk's prescription ended, ramp to the predicted state) plus the
  added-mass partitioned correction. decomposePar writes Function1 entries as sub-dictionaries and written fields turn
  `uniform` into `nonuniform List` - edit boundary entries with `urans.replace_entry` (balanced scan), never regex.
  Checks: MRF pitch damping Cm_q -1.90 vs VLM -1.72; mesh motion exact to 1.3 um; VTK pressure force = forces FO.
  **The translational frame acceleration is NOT negligible** (my first assumption): without the uniform source
  (fvModels `acceleration`, slope dU_far/dt + Omega x U_far) a far-field change only convects in from the inlet; the
  first full flight saw alpha ~0.1 s late and diverged at t ~1 s. Added-mass matrix identified with the CFD itself
  (`scripts/urans_added_mass.py`, jump across a pulse corner): m_ww 1.27 g, I_qq 2.6e-6 (4x the plate estimate),
  m_wq 4.5e-5 kg m - used in the partitioned scheme.
  **Result (591, v1, standard throw):**
  - Longitudinally stable and plausible: climb, phugoid top at ~1 s, dive and pull-out.
  - Turned left through 112° and landed 7.6 m from launch, against 17.8 m straight for the quasi-steady study
    flight.
  - The champion is directionally unstable: `scripts/rans_lateral_check.py` gives RANS Cn_beta -0.009/rad
    (VLM -0.011) and Cl_beta -0.033 (VLM -0.077).
  - The study's throws and tables are symmetric and the RANS acceptance anchors only CX/CZ/Cm, so lateral stability
    was never tested - add Cn_beta > 0 / spiral criteria and disturbed throws to the acceptance.
* **Lateral-directional stability (2026-12-01, docs/LATERAL_STABILITY.md, run 8):** the VLM over-predicts the dihedral
  effect Cl_beta on designs with sharp free tips (no winglet: RANS 0.25-0.5 of the VLM; within 0.02 with winglets >= 3 mm)
  -> lateral term in `surrogate/calib.py` (dCl_beta = (m + n exp(-winglet/3 mm)) CL, LOO 0.027 vs 0.055; Cn_beta not
  corrected, no form passed the gate). `flight/stability.py`: glide trim + linearised 6-DOF modes (roll / spiral /
  Dutch roll). Strong (VLM) Cl_beta made the directionally unstable champion look dynamically stable; with the
  calibration its Dutch roll doubles in 1.06 s. `scripts/lateral_validation.py` reproduces the URANS departure
  qualitatively (slower). Study score v3 (+0.15 disturbed throws: 10 deg bank / 5 deg sideslip + 20 deg/s yaw, forward
  distance), validity requires lateral T2 >= 2 s; stage C adds a sideslip RANS run per hall-of-fame design; acceptance
  needs RANS Cn_beta > 0 at the trim and stable lateral modes on the RANS-anchored table (`anchor.anchor_lateral`).
  `Launch` gained `sideslip`, `yaw_rate`. Run 8 = `scripts/run8_pipeline.sh` (seeded from run 7).
  **Run 8 result (2026-12-02, `data/study_run8`, branch only):** 5,250 evaluations, 1,332 valid; calibration c7926e43
  (Cl_beta + CL gates open, Cm closed). The fast model ranks classic first, but the best classic candidates have RANS
  Cn_beta < 0 (the calibration does not correct Cn_beta) -> rejected. Champion **730** (lock, from 724, winglets
  8.7 mm, elevator 8.8 deg), RANS trim 8.6 deg / 6 %, Cn_beta +0.0097, all lateral modes damped, score v3 14.67, mean
  14.8 m vs arrow 8.66 / 9.9 m (+69 % score, +50 % mean). The arrow has Cn_beta -0.0063 at its trim (would fail the
  acceptance). Results in docs/LATERAL_STABILITY.md. Not yet in STUDY_RESULTS.md / PDF / final video (main branch
  still presents run 7).
  **URANS flight of 730 (2026-12-02, `data/urans_flight/730_v1_throw0`):** flies straight (bank < 0.3 deg, 0.10 m
  sideways), lands at 11.75 m in 2.71 s vs 16.4 m on its study RANS table. The gap is the VLM-load elastic shape:
  static FSI points (`data/urans_dev/static_fsi/730_v1_a{0,4,8,12}_V5`) move the trim 8.7 -> 6.2 deg (margin 6.7 ->
  13 %), and that table flies 12.7 m in 2.75 s. Arrow on the same throw: 9.5 -> 7.7 m, so the ratio holds (~1.65).
  Short throws are phugoid-limited (lower trim alpha = faster dive into the ground). `tower_compare.py` / `tower_video.py`
  take `--height 1.8 --urans DIR --archive DIR` for any throw; video in archive/12_champion730_urans.
  **Stage G (2026-12-02/03, `rans_acceptance.py --fsi [--arrow ID]`):** the finalists and the arrow are re-checked
  with the same rules on static-FSI RANS points (`rans_static_fsi.py`, 0/4/8/12/16 deg, two 12-rank streams via
  `ensure_fsi`; sideslip derivatives still from the study runs) -> `acceptance.json` `final_fsi`, `champion_fsi`,
  `arrow_fsi` (backup of the pre-G file: `acceptance_pre_stageG.json`). `flight.anchor.fsi_points(id)` reads
  `data/urans_dev/static_fsi/<id>_v1_a*_V5/fsi.json`; `anchor_points(anchor)` picks it when `anchor["shapes"] ==
  "fsi"` (services.run_flight, final_video `S.anc`, study_pdf). Result: trims 2.4-3.7 deg lower with ~2x the margin;
  order 727 (14.10) > 728 > 729 > 730 (13.63) - spread 3.5 %, not significant; arrow 8.66 -> 7.14 -> **champion 727,
  +97 %** (preset `champion_run8` = 727's params; `champion` stays 591 for the tutorials). final_video / study_pdf /
  STUDY_RESULTS present run 8 with the stage-G champion (`StudyData.winner` = champion_fsi, `study_champion` = 730).
  **727 tower URANS (`data/urans_flight/727_v1_throw0_h10`, 6.2 h):** 62.9 m in 12.9 s (arrow 32.8 m, x1.92); the
  CFD-consistent table gives 65.4 m with the same alpha/V history (GP 50.0, study RANS 60.2). Lateral: stable, but a
  constant -1.6 deg bank -> wide left turn (37 deg, 18.8 m sideways) held by C_l ~ 6e-5 from the not exactly
  mirror-symmetric snappy mesh (balanced by 0.08 deg sideslip; spiral mode stable). Expect such drifts in long URANS
  flights; quasi-steady tables are symmetrised. `scripts/chase_video.py --design ID --height H` = 3-panel chase view
  (GP / CFD-consistent RANS / URANS with Cp, ghosts, side+plan charts) -> archive/13_chase_tower.
  PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM - strip it or write files with Python.
* **Boundary-layer mesh / transition model (2026-12-01):** snappyHexMesh adds **0 prism layers** on a zero-thickness
  baffle (medial-axis check) - use `refineWallLayer` passes instead (`CFDSettings.layers`, serial meshing; a few snapped
  polyhedral cells cannot be cut and stay coarse). `kOmegaSSTLM` needs fields ReThetat / gammaInt; v14's SST has no
  decayControl -> ambient k / omega sources via fvModels `semiImplicitSource` (Spalart-Rumsey). T3A tutorial check:
  `data/cfd_bl/T3A`. Study script: `scripts/bl_mesh_study.py`. Split only *hex* wall cells (topoSet shapeToCell;
  splitting snapped polyhedra gave negative volumes -> FPE). **Result (docs/BL_TRANSITION.md):** SST, SST-LM and
  laminar agree within 0.5 % on the refined mesh (boundary layers effectively laminar at Re 1e5); the wall-function
  study mesh under-predicts viscous drag ~45 % (CD -0.01, 20-35 %), CL/Cm almost unchanged -> study distances ~15-20 %
  optimistic, champion/arrow ratio 1.64 -> 1.53 (ranking robust). Grid-converged to ~1 %.
* **VLM-load elastic shapes are wrong (2026-12-01, STRUCTURE_REVIEW.md §8):** every RANS case deforms the paper with
  the VLM modal solution and freezes it; the VLM loads drive the bending modes ~3x harder than the RANS pressure
  (edge vortex lift ~1/4 of it). `scripts/rans_static_fsi.py` (steady RANS <-> modal structure, 4 iterations):
  champion 591 margin v1 9.6 -> 13.1 %, v2b 2.4 % (no trim) -> 12.2 % (trim ~5 deg); CL +15-50 %, Cm ~ -0.01 at
  moderate alpha. The review's "no stable trim with measured stiffness" was this artefact (the v2b URANS flight
  trimmed at 5-6.6 deg). Study RANS data are biased conservative in pitch. Fix not yet in the pipeline (proposed:
  FSI iterations in acceptance). v2b URANS flight: `data/urans_flight/591_v2b_throw0` (lateral departure, 6.1 m).
* **Tower throw (2026-12-01, docs/URANS_FLIGHT.md "Third flight"):** `scripts/tower_compare.py` flies one design
  from 10 m with vlm / gp / calibrated / rans / rans_bl / rans_fsi tables (+ linear lateral modes) and overlays the
  URANS flight (`urans_flight.py --height 10`); `scripts/tower_video.py` renders the comparison. Arrow 463: VLM 46.6,
  GP 42.6, fast model 52.4, RANS-anchored 44.2, resolved wall 29.5, CFD-consistent shapes 38.1, **URANS 32.8 m**.
  The URANS follows the CFD-consistent-shapes table within a few % (alpha, V, CL, CD) until a growing roll
  oscillation (~0.85 Hz, bank to 54 deg) steepens the last 1.5 s; the linear Dutch roll (RANS lateral anchors) is
  -0.18 1/s at 0.86 Hz on the FSI table: the arrow is directionally unstable at low alpha (RANS Cn_beta -0.0085 at 4
  deg, +0.0013 at 8). Tables without RANS trim 2-3 deg too high (Cm uncorrected). The
  rans_fsi table needs an FSI point below its trim (0 deg): with 4-12 deg only it extrapolated to 29 m.
  **URANS performance:** prune old processor time dirs between chunks (done in urans_flight.py; 400 dirs made a chunk
  110 s instead of 27 s) and never run URANS together with study RANS (36 ranks on 28 threads: 3-10x slower).
* **Final soundtrack (chosen by the author, 2026-11-28):** `01_full_workflow_v2_B` → `05_short_clips_and_reels_B` →
  `02_ultimate_study_A`, `--switch-chapters 4,8 --xfade 4` (tracks in `<promo>/soundtracks/`), output
  `<promo>/final/paperfold_final_music.mp4`. Run 7's video (409 s, slot slides) needs `--switch 123.6,286.5`: track 2 is
  178.8 s and track 3 123 s, so check segment lengths against track lengths whenever chapters change.
* `scripts/final_video.py` (+ `--preview` PNG per second in data/shots) is the final long-form video;
  `scripts/add_soundtrack.py` chains tracks with crossfades at chapter times (`--chapters ... --switch-chapters`).

## Known limitations / small issues
* VLM lattice of vertical surfaces (winglets, keel) uses the same in-plane η orientation on both sides, so
  the discretisation is not exactly mirror symmetric → |CY| ~ 0.01 at β = 0 for some designs. Flight tables
  are symmetrised (`aerotable._symmetrize`); training Δ for odd coefficients contains this noise.
* Degenerate lattice panels (strips collapsing at tips) are dropped; Biot–Savart guards 0/0.
* Runs that failed in `prepare` with NaNs before that fix: re-queue with `UPDATE cfd_runs SET status='queued' WHERE status='failed'`.

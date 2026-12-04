# paperFold

Paper airplane **design → folding → aerodynamics & aeroelastics → CFD-trained surrogate → 6-DOF flight simulation**,
all from a single sheet of A4 paper (≤ 3 cuts, no glue).

```
uv sync --extra dev --extra report   # Python 3.12 env (torch CUDA 12.6, PyVista, Flask, ReportLab, ...)
uv run paperfold-gui                 # web GUI on http://127.0.0.1:5000
uv run pytest -q                     # regression tests (~30 s, no OpenFOAM needed)
uv run python -m paperfold.export --preset champion_run8 -o champion.pdf  # printable fold template of the champion (1:1)
uv run python examples/05_optimise.py --family lock                     # optimise a design (~4 min)
uv run python -m paperfold.study --no-cfd --size 0.05 --hours 1 --out data/study_quick   # short study, no CFD
```

## The current champion: design 727

A Nakamura-lock airplane with winglets, from one A4 sheet (preset `champion_run8`). It won run 8, which requires pitch
**and** lateral stability; the final ranking uses RANS CFD on CFD-consistent elastic shapes. In simulation it scores
+97 % against the classic arrow (`docs/STUDY_RESULTS.md`). The four finalists lie within 3.5 % of each other, so their
order is not significant. In a fully coupled URANS + aeroelastic + 6-DOF flight from a 10 m tower it flew 62.9 m
(arrow: 32.8 m). **These are simulation results, not yet confirmed by real throws.** Open topic: real folds spring back
open, which none of the runs up to run 8 modelled.

**New here? Start with the [user guide](docs/USER_GUIDE.md) and the [tutorials](docs/tutorials/README.md)**
(create, analyse, fly, score and optimise designs; write your own fold sequence; RANS CFD). The preset `champion` is
the earlier run-7 winner (directionally unstable), kept for the tutorials; the study report (PDF) attached to the
[v1.0 release](https://github.com/mkusbeci/paperFold/releases/tag/v1.0) describes that run 7.

## What it does

| Step | Where | What |
|------|-------|------|
| 1 Requirements | Workflow page | A4 sheet, ≤ 3 cuts, no glue; pipeline status, jobs, flight log |
| 2 Design & fold | `/design` | parametric fold sequences, flat-fold engine, 3D rigid-origami kinematics, fold animation, printable crease pattern, auto folding instructions, mass/CG/inertia |
| 3 Model setup | `/aero` | envelope surfaces → vortex lattice (Polhamus vortex lift, friction); discrete-shell structure on the multi-layer sheet mesh; modal static aeroelasticity; ΔCp contours, streamlines, CG/CP/NP |
| 4 Simulation & training | `/train` | OpenFOAM 14 RANS (k-ω SST) on the aeroelastically deformed sheet (snappyHexMesh baffles); multi-fidelity ΔC = RANS − VLM learned by GP / GPU MLP ensemble; k-fold CV; active learning |
| 5 Flight & data | `/flight` | 6-DOF quaternion sim with added air mass, wind & gusts; chase/side/top cameras; live wing flex; WebM recording + server-side MP4 (promo folder) |

## Validation snapshot

* Dart geometry: span 0.158 m, S = 0.0226 m², AR 1.10 — Ng et al. (AIAA 2009-3958): 0.16 m, 0.023 m², 1.1.
* VLM: rectangular AR 6 CLα = 4.25/rad, induced drag within 1 % of CL²/πAR; AR 1 delta CLα = 1.36/rad + Polhamus vortex lift.
* Dart at α = 10°, V = 5 m/s: VLM CL 0.174 / CD 0.037, RANS CL 0.217 / CD 0.040 (flight test CL ≈ 0.17, CD ≈ 0.04).
* Shell: cantilever strip within 1 % of beam theory, mesh converged.
* Arrow preset (elevator 4°, run-7 calibrated tables) trims at α ≈ 6.5°, CL ≈ 0.12 at 5 m/s (L/D ≈ 4.6).

## Documentation

* [docs/USER_GUIDE.md](docs/USER_GUIDE.md) – **user guide**: install, concepts, GUI, command-line cheat sheet
* [docs/tutorials/](docs/tutorials/README.md) – **tutorials 1–7** with runnable scripts in [examples/](examples)
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) – modules, data flow, frames, file layout
* [docs/FOLDING.md](docs/FOLDING.md) – fold engine, kinematics, sheet mesh, design family
* [docs/AERO.md](docs/AERO.md) – envelope surfaces, VLM, suction analogy, friction, coefficients
* [docs/AEROELASTIC.md](docs/AEROELASTIC.md) – shell model, calibration, modal coupling
* [docs/CFD.md](docs/CFD.md) – OpenFOAM case, meshing, runner, pitfalls
* [docs/SURROGATE.md](docs/SURROGATE.md) – dataset, models, active learning, validation
* [docs/FLIGHT.md](docs/FLIGHT.md) – aero tables, 6-DOF equations, wind, statistics, video
* [docs/GUI.md](docs/GUI.md) – pages, API endpoints, recording
* [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) – glide / distance optimiser, full-workflow promo videos
* [docs/STUDY.md](docs/STUDY.md) – the search for the ultimate paper airplane (families, score, stages)
* [docs/STUDY_RESULTS.md](docs/STUDY_RESULTS.md) – results of the study: family ceilings, the winner, lessons
* [CLAUDE.md](CLAUDE.md) – notes for AI agents continuing the work

Literature used is in `initial_library/` (local only, not in the repository — copyrighted papers).

Promo videos/screenshots go to `$PAPERFOLD_PROMO_DIR` (default `~/OneDrive/paperFold`); Suno soundtrack prompts are in
`<promo>/soundtrack_prompts/`, and `scripts/add_soundtrack.py VIDEO TRACK [TRACK2 ...]` lays one or more
crossfaded tracks under a video (fades, -16 LUFS). `scripts/final_video.py --study data/study_run7` renders the
~5 min in-depth workflow video (fold → structure → VLM → RANS → surrogate → study → flights → results) with all
text laid out by `paperfold/viz/overlay.py` (measured and fitted inside a title-safe margin).

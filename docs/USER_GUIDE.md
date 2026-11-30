# paperFold user guide

paperFold designs paper airplanes that you can actually fold: one A4 sheet, no glue, at most three cuts. It folds
the sheet step by step, models the folded paper as an elastic shell, computes the aerodynamics (vortex lattice,
calibrated against RANS CFD), flies the airplane in a 6-DOF simulator with wind and gusts, and searches the
design space for the airplane that flies furthest. This guide gets you from installation to your first optimised,
printed airplane. The developer documentation (how each model works) is linked at the end.

**Tutorials** (each comes with a runnable script in [`examples/`](../examples)):

| # | tutorial | you learn | time |
|---|---|---|---|
| 1 | [Create a design and print it](tutorials/01_create_a_design.md) | presets, families, parameters, rule checks, printable template | 10 min |
| 2 | [Analyse a design](tutorials/02_analyse_a_design.md) | lift, drag, pitching moment, trim, static margin, wing bending | 10 min |
| 3 | [Fly it](tutorials/03_fly_it.md) | the 6-DOF simulator, throws, wind, gusts | 10 min |
| 4 | [Score and compare designs](tutorials/04_score_and_compare.md) | the study's judge of a design, parameter sweeps | 10 min |
| 5 | [Optimise a design](tutorials/05_optimise.md) | evolution strategy, the full study, reading results | 15 min + run time |
| 6 | [Write your own fold sequence](tutorials/06_your_own_fold_sequence.md) | the fold engine: folds, cuts, flaps, a new airplane | 20 min |
| 7 | [RANS CFD and calibration (advanced)](tutorials/07_cfd_and_calibration.md) | OpenFOAM runs, VLM vs RANS, RANS acceptance | 30 min + run time |

---

## 1. Install

You need Windows, Linux or macOS with Python 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is used if
present (PyTorch CUDA 12.6) but not required. OpenFOAM is only needed for tutorial 7.

```
git clone https://github.com/mkusbeci/paperFold.git
cd paperFold
uv sync --extra dev --extra report       # creates .venv with all dependencies
uv run pytest -q                         # ~30 s; all tests should pass
```

Run any script with `uv run python <script>` (or activate `.venv` and use `python`). Everything paperFold writes
goes to `data/` in the repository (database, CFD cases, cached aero tables, study folders) and, for videos and
study reports, to the *promo folder* `$PAPERFOLD_PROMO_DIR` (default `~/OneDrive/paperFold`; set the environment
variable to put them elsewhere).

**The aerodynamic calibration.** The fast aerodynamic model is corrected with a small calibration fitted to the
RANS CFD runs of the published study. It ships with the package (`paperfold/surrogate/calib_default.json`), so a
fresh clone gives the same aero tables as the study report. If you run your own CFD (tutorial 7) and refit, your
own calibration in `data/models/calib.json` takes over.

## 2. Concepts in one page

* **Design = a parameter dict.** `{"family": "lock", "lock_angle": 36, "elevator": 8, ...}`. Unspecified parameters
  take the family defaults. Lengths are in metres, angles in degrees.
* **Families** are fold sequences with parameters:
  * `classic` – the dart / arrow: corners and edges to the centre line, optional blunt nose, winglets, elevators.
  * `lock` – the Nakamura lock: a nose triangle folded down and locked by a small tip; lots of paper in the nose,
    short and stable. The study's champion is a lock.
  * `wide` – a straight-wing glider with a rolled leading edge; elegant, but without nose weight it is statically
    unstable (no valid wide design exists in the explored space).
  * Your own: any sequence of folds and cuts written with the fold engine (tutorial 6).
* **Presets**: `dart`, `dart_elevator`, `arrow`, `winglet_dart`, `glider` (classic); `nakamura`, `champion` (lock);
  `wide_glider` (wide). `champion` is the winner of the published study.
* **Rules** a design must pass: the folds must be possible (no paper through paper, no torn creases in 3D), at most
  3 cuts, no aeroelastic divergence below 12 m/s, a **statically stable pitch trim** (the nose comes back down after
  a disturbance) between 2° and 16° with ≥ 3 % static margin at 5 and 6.5 m/s, and every test flight must land
  normally without gaining energy.
* **Score** (v2) = 0.45 × mean distance of three standard throws + 0.25 × worst of them + 0.30 × mean distance in
  three gust fields. Throws from 1.8 m: 6.5 m/s at 3°, 5 m/s at 0°, 8 m/s at 6°.
* **Fidelity levels**: the *fast model* (elastic vortex lattice + stall model + RANS calibration, seconds per
  design) drives every search; *RANS CFD* (OpenFOAM, ~2 min per angle) verifies the finalists. A design is only
  called a champion after it has been flown on its own RANS data (the "RANS acceptance").

Frames: geometry x points aft from the nose, y to the right wing, z up. "Elevator +" = trailing edge up.

## 3. The GUI

```
uv run paperfold-gui          # http://127.0.0.1:5000
```

The current design is shared between the pages; `?preset=<name>` on any page loads a preset
(e.g. http://127.0.0.1:5000/design?preset=champion).

**Design & Fold** – pick a preset or a family and drag the sliders; the sheet is refolded when you release a
slider. *3D model* shows the folded airplane, *Fold sequence* + ▶ animates the folding step by step (with layer
offsets, so you can check that no paper passes through paper). The right panel lists mass, size, centre of gravity
(CG), the wing modes and the divergence speed, and shows the crease pattern; **print A4 template** prints it.

![Design page](img/gui_design.png)

**Aero & Aeroelastics** – the pressure difference on the (deformed) lattice, streamlines, the CG (red), centre of
pressure (yellow) and neutral point (green), and the polars: rigid VLM, elastic VLM and – if a CFD surrogate has been
trained – the surrogate-corrected curve with its ±2σ band. A falling Cm curve means a stable airplane; the static
margin is printed below the plots.

![Aero page](img/gui_aero.png)

**Flight** – launch (speed, pitch, height, bank) and weather (wind, updraft, gusts), then *Fly*. Cameras: chase,
side, launcher, top, wide, orbit; *rec* records the view as WebM, *MP4* renders a video server-side. The first flight
of a design builds its aero tables (~15 s); later flights take a second. *fly on RANS data* is enabled when the CFD
database holds a RANS α-sweep of exactly this design (e.g. the `champion` preset = design 591): the flight then uses
the design's own RANS polar (as in the study's acceptance) – 17.8 m for the champion on the standard throw, against
~12.7 m on the fast model.

Video walkthroughs of the GUI (tour, design & fold, analyse, fly): see the [tutorials index](tutorials/README.md).

![Flight page](img/gui_flight.png)

**CFD & Surrogate** – queue RANS runs (presets, Latin hypercube, active learning), run the queue, train the
Gaussian-process / MLP surrogate and inspect its cross-validation (needs OpenFOAM, see tutorial 7).
**Workflow** – status of the whole pipeline. **Docs** – this documentation.

## 4. Command-line cheat sheet

| task | command |
|---|---|
| printable fold template (PDF, true scale) | `uv run python -m paperfold.export --preset champion -o champion.pdf` |
| template of your own parameters | `uv run python -m paperfold.export --family lock --set lock_angle=36 elevator=8 -o my.pdf` |
| template of a study result | `uv run python -m paperfold.export --params best.json -o best.pdf` |
| quick optimisation (classic family, glide ratio or distance) | `uv run python -m paperfold.optimize distance` |
| your own evolution strategy (any family) | `uv run python examples/05_optimise.py --family lock` |
| a short study without CFD (~15 min) | `uv run python -m paperfold.study --no-cfd --size 0.05 --hours 1 --workers 8 --out data/study_quick` |
| the full study (~20 h, needs OpenFOAM) | `uv run python -m paperfold.study --hours 20 --workers 8 --out data/study_mine` |
| RANS acceptance of a finished study | `uv run python scripts/rans_acceptance.py --study data/study_mine` |
| PDF study report | `uv run python scripts/study_pdf.py --study data/study_mine --out report.pdf` |
| retune the presets' elevators | `uv run python scripts/tune_presets_calibrated.py` |
| tests | `uv run pytest -q` |

## 5. From idea to a paper airplane in your hand

1. Start from a preset in the GUI or from a parameter dict (tutorial 1).
2. Check that it trims stably (tutorial 2) – if not, adjust the elevator, nose weight (`nose_drop`, lock folds) or
   keel; an airplane without a stable trim will not glide no matter how it is thrown.
3. Fly it in the simulator, also in gusts (tutorial 3).
4. Score it and let an optimiser improve it (tutorials 4 and 5).
5. Print the template at 100 % on A4 80 g/m² paper, fold along the lines (blue dashed = valley, red dash-dot =
   mountain, black = cut), set the elevators to the printed angles, and throw it level at a brisk walking pace.

## 6. Troubleshooting

* **"statically unstable … no stable trim"** – the centre of gravity is behind the neutral point or the elevator
  is wrong. More up-elevator moves the trim to a higher angle; more nose weight (blunter nose, lock folds) moves the
  CG forward. Some planforms (straight wide wings) cannot be trimmed stably without added weight.
* **"rule: …" / "fold tears the paper"** – the parameter combination is not foldable (e.g. a fold line outside the
  paper, a lock tip too small to fold over the flaps). Move the parameter back towards its default.
* **"aeroelastic divergence at x m/s"** – the wings twist up under load until they fail; usually a very shallow
  keel or large winglets.
* **Very long first flight / analysis** – the first call builds the aero table (elastic VLM over angle of attack,
  sideslip and speed); later calls are cached (`data/tables/`). Delete that folder after changing the physics.
* **The GUI shows old results** after you changed Python code – restart `paperfold-gui`.
* **Windows console shows `UnicodeEncodeError`** for symbols like ° or σ in your own scripts – use plain ASCII in
  `print`, or set `PYTHONIOENCODING=utf-8`.

## 7. Further reading

Developer documentation: [ARCHITECTURE](ARCHITECTURE.md) (modules and data flow), [FOLDING](FOLDING.md) (fold
engine, kinematics, sheet mesh), [AERO](AERO.md) (vortex lattice), [AEROELASTIC](AEROELASTIC.md) (paper shell,
modal coupling), [CFD](CFD.md) (OpenFOAM set-up), [SURROGATE](SURROGATE.md) (RANS calibration, Gaussian process,
active learning), [FLIGHT](FLIGHT.md) (aero tables, 6-DOF), [STUDY](STUDY.md) (the search), [STUDY_RESULTS](STUDY_RESULTS.md)
(results), [GUI](GUI.md) (pages and API). The full study report (PDF) is attached to the
[v1.0 release](https://github.com/mkusbeci/paperFold/releases/tag/v1.0).

# The search for the ultimate paper airplane (`paperfold/study.py`)

Long-running, resumable study:

```
uv run python -m paperfold.study --hours 20 --workers 8 --out data/study_run7 --score v2 --seed-from data/study_run6
```

Options: `--hours` (time budget; stages A/B stop early to leave time for the rest), `--workers`, `--out`,
`--score v1|v2`, `--seed-from <earlier study>`, `--no-stability`, **`--no-cfd`** (skip stage C – RANS verification,
active learning and calibration refit – for machines without OpenFOAM; the calibration stays as it is) and
**`--size`** (scales the number of designs of stages A, B, R and B2; e.g. `--size 0.05 --hours 1` is a ~15-min
tutorial run). See [tutorials/05_optimise.md](tutorials/05_optimise.md).

State: `<out>/state.json`, every evaluation: `<out>/evals.jsonl`, log: `<out>/study.log`,
report: `<out>/report/` (copied with a comparative flight video to `<promo>/<out folder name>/`).
Re-running the same command resumes at the recorded stage. `--seed-from` adds the 15 best designs per family
of an earlier study to the stage-A seeds (re-scored with the current score). Runs on record:
`data/study_run4` (score v1), `data/study_run5`, `data/study_run6` (superseded: centre-line slot in the mesh),
`data/study_run7` (current; results in STUDY_RESULTS.md). `scripts/run7_pipeline.sh` chains slot marking, the
calibration re-sweep (`scripts/run7_prep.py`), the study, the acceptance and the arrow check; `scripts/check_videos.py
watch` renders review videos at each milestone.

## Design space

Families (`geometry/families.py`, all one A4 sheet, ≤ 3 cuts, no glue, optional landscape sheet):

| family | nose / leading edge | specific parameters |
|---|---|---|
| classic | dart / arrow corner folds, optional second edge folds and blunt tip | nose_angle1, nose_angle2, nose_drop |
| lock | Nakamura lock: corners in, nose triangle down, corners again, tip locked up | lock_drop, lock_angle, lock_gap, lock_frac |
| wide | straight wing, leading edge rolled 1–3× into a spar, corner chamfers | strip, n_strips, chamfer |

Common: keel depth (nose/tail), dihedral, winglets, elevator slits (2 cuts) + deflection, sheet orientation.
Designs whose fold sequence breaks a rule (e.g. a region fold that would tear paper without a cut, an
empty fold) are invalid. Since 2026-11-28 a design is also invalid if its shaped 3D airplane leaves a crease open
(`kinematics.crease_gaps`: "fold tears the paper"); folds after the centre fold select paper by its side of the
folded stack (`designs.half_selectors`), not by its position on the flat sheet.

## Score

Three standard throws from 1.8 m (6.5 m/s at 3°, 5 m/s at 0°, 8 m/s at 6°) with the 6-DOF simulator on
an elastic-VLM aero table (α −30…50°, all-quadrant flat-plate model outside):
* score **v1** (run 4): `0.6 · mean distance + 0.4 · worst distance`
* score **v2** (run 5, default): `0.45 · mean + 0.25 · worst + 0.30 · gust distance`, where the gust distance is the
  mean of the 6.5 m/s throw in three gust realisations (σ = 0.4 m/s, L = 3 m). Run 4 showed that designs which win
  calm-air distance by climbing steeply and diving lose 50–65 % of it in gusts; v2 makes robustness part of the search.

**Run 6 low-fidelity model:** elastic VLM + RANS calibration (`paperfold/surrogate/calib.py`, aspect-ratio dependent
neutral-point shift and lift slope, cross-validated leave-one-design-out, refitted after every RANS round) + a later
stall onset. Static margins and trims in the stability rule come from the calibrated tables.

0 if any calm throw tumbles, diverges, drifts > 5 m or gains energy, or if the wing diverges aeroelastically
below 12 m/s. Stage D re-ranks with the quality-gated surrogate correction.

**Static stability (run 5+, `--no-stability` to disable):** a design is valid only with a statically stable pitch
trim (Cm = 0, dCm/dα < 0, CL > 0) at 2–16° and a static margin −dCm/dCL ≥ 3 % of the reference chord, at both
5 m/s and 6.5 m/s (from the elastic aero table the flight simulator uses). Run 4's champion failed this: its Cm
rises with α up to ~15° (RANS agrees: flat / rising Cm), its only stable trim is near stall, and its 16.3 m came
from a 4-s pitch-up transient rather than a glide. Run 4's #2–#5 pass with ~8 % margin. Run 5 was restarted with
the rule after 2,360 evaluations (`data/study_run5_aborted_unstable`). In a random sample ~1 in 6 classic, ~1 in 5
lock and 0 in 10 wide designs pass: straight wings with the CG of an unweighted sheet have no stable trim.

## Stages

A explore (LHS per family + presets) → B optimise ((1+λ)-ES, 5 starts × 20 generations × λ = 6 per family)
→ C verify (RANS α-sweeps of the hall of fame, active learning around it, GP retraining; active-learning designs
are pre-screened for aeroelastic divergence < 12 m/s — a third of run 4's AL runs were wasted on such designs)
→ **R re-score** (the 200 best designs per family re-scored with the final calibration, `state['final_calib']`)
→ **B2** (short ES under the final calibration: 2 starts per family, 12 generations, λ = 6)
→ D re-rank (top 24 with gusts) →
E report (charts, hall of fame, crease templates, comparative flight video)
→ **F RANS acceptance** (separate script, run after E):

```
uv run python scripts/rans_acceptance.py --study data/study_run7      # ~1.5 h, resumable (acceptance.json)
uv run python scripts/rans_anchor_check.py [--retrim] [--ids ...]     # any designs with a RANS alpha sweep
```

Run 5 showed that the low-fidelity static margin is not trustworthy at the few-percent level: the wide-glider hall
of fame was "stable" only through the table's post-stall blend (logistic weight ~25 % at 11° for AR ≈ 3), while RANS
gives a linear lift curve to 16° and a nose-up Cm from 4° to 16° — neutral or unstable. Stage F takes the best
distinct designs of every family, runs RANS α-sweeps (0–16°, 5 m/s), flies them on their RANS-anchored tables
(`paperfold.flight.anchor`: table shifted onto the RANS CX/CZ/Cm, constant Cm shift = elevator re-trim back to the
low-fi trim angle), converts the best re-trims into real elevator angles, sweeps those designs in RANS and flies them
without any shift. Champion = best design with a stable trim in the RANS points alone (≥ 3 % margin) and valid
flights. `final_video.py` and `study_pdf.py` use the accepted champion and RANS-anchored flights when
`<study>/report/acceptance.json` exists.

**Run 6: RANS calibration everywhere.** `surrogate/calib.py` fits six coefficients
(ΔCm = a0 + a1·AR + (b0 + b1·AR)·CL, ΔCL = (k0 + k1·AR)·CL) on all elastic RANS points at 5 m/s, β = 0, α ≤ 16°,
each part gated by leave-one-design-out CV (≥ 15 % better than no correction). `build_table(..., calib="active")`
applies it in every aero table, so A and B already run on RANS-calibrated aerodynamics. The study fits it at the
start and refits it in C. **Every score that ranks anything must come from the same calibration**: after the
run-6 refit, 303 of the 490 best designs failed the stability rule because the ES had parked them on the old
margin. That is why R and B2 exist, and why `Study.best()` and `rans_acceptance.candidates` filter on
`state['final_calib']`. Since run 6 the GP below only chooses active-learning runs; its target (RANS − uncalibrated
VLM) would double count with the calibration.

**Run 7: slot-free mesh.** The lattice (= CFD surface) had a wedge-shaped slot at wing roots (end stations at
constant η while the root edge is tilted in the surface frame); `panels._edge_line` now follows the real edge.
404 RANS runs were relabelled `status='slot'` (`scripts/mark_slot_runs.py`), 27 calibration designs re-swept. On
the corrected surfaces the Cm part of the calibration fails its gate (no significant neutral-point error any more);
only the lift part is used.

**Where the surrogate was trained and used (run 5):** A and B run on low fidelity only (VLM + paper shell + 6-DOF). The GP
surrogate (ΔC = RANS − VLM) is *trained* in C, after the hall-of-fame RANS sweeps and after every active-learning
round, and *used* twice: in C to choose the next RANS runs (active learning) and in D to correct the aero tables of
the re-ranked designs (only coefficients that pass the quality gate). F deliberately uses each design's RANS points
directly, without the surrogate.

**CFD geometry fix (2026-11-28):** the RANS surface used to be the VLM lattice, in which elevator flaps lie flat in
the wing plane (the VLM only rotates their normals). All RANS runs of designs with elevator flaps before that date
simulated an undeflected elevator and are relabelled `status='flatflap'` (`scripts/mark_flatflap_runs.py`). The CFD
surface now gets the real deflection (`paperfold.aero.panels.deflect_flaps`). Run 5's stage C/D therefore trained and
used a GP on wrong data; stage F was re-run with flap-correct RANS sweeps.

## Early observations (before the study)

* Nakamura-lock defaults: CG ~6 mm behind the neutral point (marginally unstable); straight wide gliders
  are strongly unstable unless the CG moves far forward — the study quantifies which corners of these
  families fly.
* With the corrected VLM (RMS vs RANS: CL 0.05–0.07, CD 0.01–0.02, Cm 0.03) the remaining dC is largely
  unstructured: with 194 RANS runs the GP has no skill over 'no correction' (−0.18…+0.09) → corrections stay gated off.

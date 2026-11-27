# The search for the ultimate paper airplane (`paperfold/study.py`)

Long-running, resumable study (`uv run python -m paperfold.study --hours 22 --workers 6`).
State: `data/study/state.json`, every evaluation: `data/study/evals.jsonl`, log: `data/study/study.log`,
report: `data/study/report/` (copied with a comparative flight video to `<promo>/study/`).
Re-running the command resumes at the recorded stage.

## Design space

Families (`geometry/families.py`, all one A4 sheet, ≤ 3 cuts, no glue, optional landscape sheet):

| family | nose / leading edge | specific parameters |
|---|---|---|
| classic | dart / arrow corner folds, optional second edge folds and blunt tip | nose_angle1, nose_angle2, nose_drop |
| lock | Nakamura lock: corners in, nose triangle down, corners again, tip locked up | lock_drop, lock_angle, lock_gap, lock_frac |
| wide | straight wing, leading edge rolled 1–3× into a spar, corner chamfers | strip, n_strips, chamfer |

Common: keel depth (nose/tail), dihedral, winglets, elevator slits (2 cuts) + deflection, sheet orientation.
Designs whose fold sequence breaks a rule (e.g. a region fold that would tear paper without a cut, an
empty fold) are invalid.

## Score

Three standard throws from 1.8 m (6.5 m/s at 3°, 5 m/s at 0°, 8 m/s at 6°) with the 6-DOF simulator on
an elastic-VLM aero table (α −30…50°, all-quadrant flat-plate model outside):
`score = 0.6 · mean distance + 0.4 · worst distance` (0 if any throw tumbles, diverges or drifts > 5 m).
Stage D adds gust robustness (σ = 0.4 m/s, 3 seeds) and the quality-gated surrogate correction.

## Stages

A explore (LHS per family + presets) → B optimise ((1+λ)-ES, 5 starts × 20 generations × λ = 6 per family)
→ C verify (RANS α-sweeps of the hall of fame, active learning around it, GP retraining) → D re-rank →
E report (charts, hall of fame, crease templates, comparative flight video).

## Early observations (before the study)

* Nakamura-lock defaults: CG ~6 mm behind the neutral point (marginally unstable); straight wide gliders
  are strongly unstable unless the CG moves far forward — the study quantifies which corners of these
  families fly.
* With the corrected VLM (RMS vs RANS: CL 0.05–0.07, CD 0.01–0.02, Cm 0.03) the remaining dC is largely
  unstructured: with 194 RANS runs the GP has no skill over 'no correction' (−0.18…+0.09) → corrections stay gated off.

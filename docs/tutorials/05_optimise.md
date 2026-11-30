# Tutorial 5 – Optimise a design

Script: [`examples/05_optimise.py`](../../examples/05_optimise.py) · time: 15 minutes + run time

Three ways to search, from a few minutes to a day:

| tool | searches | fidelity | run time |
|---|---|---|---|
| `examples/05_optimise.py` | one family, from one start design | full study score (stability rule, throws, gusts) | ~4 min (48 designs, 6 cores) |
| `python -m paperfold.study --no-cfd --size 0.05` | all three families, exploration + evolution strategy | full study score | ~15 min (~200 designs, 8 cores) |
| `python -m paperfold.study` | all families, ~5,000 designs, RANS verification, active learning | + OpenFOAM | ~10–20 h |

All of them optimise the score of tutorial 4 – so every design they return has passed the folding rules, the
divergence check and the stability rule.

## 1. A small evolution strategy (one family)

```
uv run python examples/05_optimise.py --family classic --generations 8 --lam 6 --workers 6
uv run python examples/05_optimise.py --family lock
```

A (1 + λ) evolution strategy: each generation mutates the current best design λ times (Gaussian steps of
`sigma × (max − min)` per parameter), evaluates the children in parallel and keeps the best; the step grows ×1.5 after
a success and shrinks ×0.8 after a failure. The core of it:

```python
from paperfold.study import clip, evaluate, space

sp = space("classic")                                  # {name: (min, max, default, unit, description)}
keys = [k for k in sp if k not in ("landscape", "gsm")]
x, best, sigma = start, evaluate(start), 0.08
for gen in range(8):
    children = [clip("classic", {**x, **{k: x[k] + rng.normal() * sigma * (sp[k][1] - sp[k][0]) for k in keys}})
                for _ in range(6)]
    results = list(pool.map(evaluate, children))       # ProcessPoolExecutor
    top = max(results, key=lambda r: r["score"])
    if top["score"] > best["score"]:
        x, best, sigma = top["params"], top, min(0.2, sigma * 1.5)
    else:
        sigma = max(0.02, sigma * 0.8)
```

Run from `my_dart` with 10° elevator (classic family):

```
start: score 10.60
generation  1: 3/6 children valid, best score 12.81 (mean 12.03 m, gusts 16.08 m), step 0.120
generation  2: 3/6 children valid, best score 12.81 ...
generation  5: 3/6 children valid, best score 12.93 (mean 12.15 m, gusts 16.12 m), step 0.092
generation  8: 1/6 children valid, best score 12.93 ...
best design: nose_angle1 45.0, nose_angle2 21.3, nose_drop 0.026, keel_nose 0.0094, keel_tail 0.0141,
             dihedral 4.0, elevator 7.7, ...
```

![optimisation progress](../img/tut_optimise.png)

It writes `examples/output/optimised_classic.json` and a printable template `optimised_classic.pdf`. Half of the
children are invalid – mostly statically unstable – which is typical: the best designs sit close to the stability
boundary, and the rule keeps the optimiser honest.

Ideas to try: change `STARTS` in the script, keep some parameters fixed (remove them from `keys`), use a
different score (e.g. only gust distance: return `r["gust_mean"]` from a wrapper around `evaluate`), or swap in
another optimiser (CMA-ES, Bayesian optimisation) – `evaluate` is all it needs.

## 2. A short study without CFD (all families)

```
uv run python -m paperfold.study --no-cfd --size 0.05 --hours 1 --workers 8 --out data/study_quick
```

The study runs its stages A → B → (C) → R → B2 → D → E (see [STUDY.md](../STUDY.md)):

* **A explore** – Latin-hypercube samples of every family plus the presets;
* **B optimise** – the evolution strategy above from the best seeds of every family;
* **C verify** – RANS CFD of the hall of fame, active learning, calibration refit (*skipped with `--no-cfd`*);
* **R / B2** – re-score the best designs with the final calibration and polish them;
* **D** – final re-ranking with gusts; **E** – report.

`--size` scales the number of designs (1.0 = the published study, ~5,000 evaluations); `--hours` is the time
budget (stages stop early to leave time for the later ones); `--workers` is the number of processes. The study is
resumable: run the same command again to continue after an interruption. A run with `--size 0.03` took 11 minutes
on 8 cores (222 evaluations, 71 valid; the best was a Nakamura lock with score 11.1).

Results in `data/study_quick/`:

| file | contents |
|---|---|
| `study.log` | progress of every stage |
| `evals.jsonl` | every evaluation (one JSON per line: params, valid, why, score, distances, margin, …) |
| `state.json` | stage, calibration history (resume information) |
| `report/report.md` | families, hall of fame, charts, templates of the top 5 |
| `report/hall_of_fame.json` | the top 10 with parameters |

Print the winner:

```
uv run python -m paperfold.export --params data/study_quick/report/hall_of_fame.json --index 0 -o best.pdf
```

Load the evaluations for your own analysis:

```python
import json
ev = [json.loads(l) for l in open("data/study_quick/evals.jsonl")]
valid = [e for e in ev if e["valid"]]
why = __import__("collections").Counter(e.get("why", "")[:40] for e in ev if not e["valid"])
```

## 3. The full study (with RANS)

```
uv run python -m paperfold.study --hours 20 --workers 8 --out data/study_mine [--seed-from data/study_quick]
uv run python scripts/rans_acceptance.py --study data/study_mine
uv run python scripts/study_pdf.py --study data/study_mine --out my_report.pdf
```

Stage C needs OpenFOAM (tutorial 7): it runs RANS α-sweeps of the hall of fame and active-learning cases,
refits the RANS calibration and re-scores everything with it. The **RANS acceptance** then flies the best distinct
designs of every family on their own RANS data, converts the trim correction into a real elevator angle, sweeps
those designs again and names the champion. This is how the published champion (preset `champion`) was found –
see [STUDY_RESULTS.md](../STUDY_RESULTS.md) and the study report.

## The quick glide optimiser (`paperfold.optimize`)

`uv run python -m paperfold.optimize glide` (trimmed L/D at 5 m/s) or `… distance` (one 6-DOF throw) is an older,
classic-family-only optimiser (16 Latin-hypercube samples + 24 local steps from the `arrow` preset, history in
`data/optim/<name>.json`, used by the GUI and the promo videos). It does **not** apply the stability rule or gusts;
use it for quick experiments, and the study score above for anything you want to build.

**Next:** [Tutorial 6 – write your own fold sequence](06_your_own_fold_sequence.md).

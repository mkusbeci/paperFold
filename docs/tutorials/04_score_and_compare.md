# Tutorial 4 – Score and compare designs

Script: [`examples/04_score_and_sweep.py`](../../examples/04_score_and_sweep.py) · time: 10 minutes (~1.5 min run time)

The study judges every design with one function. Use it to compare your own designs on exactly the same terms.

## `paperfold.study.evaluate(params)`

```python
from paperfold.study import evaluate
r = evaluate(my_dart)
print(r["valid"], r["score"], r.get("why"))
```

What it does, in order (the first failing step makes the design invalid, with the reason in `r["why"]`):

1. fold (`build`) – rule warnings → `"rule: …"`
2. 3D pose – unreachable facets → `"fold failed"`; open creases → `"fold tears the paper"`
3. aero table (elastic VLM + calibration + stall model) and the divergence speed – below 12 m/s →
   `"aeroelastic divergence at … m/s"`
4. stability rule – a stable trim between 2° and 16° with ≥ 3 % static margin at 5 **and** 6.5 m/s →
   `"statically unstable …"` / `"static margin … < 3 %"`
5. three standard throws from 1.8 m (6.5 m/s at 3°, 5 m/s at 0°, 8 m/s at 6°) – each must land normally, drift
   less than 5 m and pass the energy audit
6. three gust flights (6.5 m/s throw, σ = 0.4 m/s, length scale 3 m, seeds 1–3)

Score v2 = 0.45 × mean distance + 0.25 × worst distance + 0.30 × gust distance. The result also holds `distance`,
`worst`, `dists`, `gust_mean`, `gust_min`, `static_margin`, `trim_alpha_5`, `trim_LD`, `mass`, `span`, `length`,
`S`, `cuts`, `divergence_speed` and `seconds`. One evaluation takes 10–25 s on one core.

## A parameter sweep in parallel

```python
from concurrent.futures import ProcessPoolExecutor
from paperfold.study import evaluate

if __name__ == "__main__":                      # required for process pools on Windows
    designs = [dict(my_dart, elevator=e) for e in (0, 2, 4, 6, 8, 10, 12)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate, designs))
```

Result for `my_dart` (tutorial 1):

```
elevator  0.0 deg      INVALID: statically unstable at 5.0 m/s (no stable trim at 2-16 deg)
elevator  2.0 deg      score  6.91 | mean  7.52 m, worst  4.98 m, gusts  7.62 m | margin 13.9 %, trim 2.6 deg
elevator  4.0 deg      score  7.92 | mean  8.69 m, worst  5.41 m, gusts  8.86 m | margin 14.7 %, trim 3.5 deg
elevator  6.0 deg      score  9.06 | mean  9.80 m, worst  5.99 m, gusts 10.50 m | margin 14.9 %, trim 4.4 deg
elevator  8.0 deg      score  9.93 | mean 10.45 m, worst  6.63 m, gusts 11.89 m | margin 15.7 %, trim 5.2 deg
elevator 10.0 deg      score 10.58 | mean 10.85 m, worst  7.61 m, gusts 12.67 m | margin 14.3 %, trim 6.2 deg
elevator 12.0 deg      score 10.85 | mean 10.90 m, worst  8.32 m, gusts 12.88 m | margin 14.5 %, trim 7.1 deg
```

![elevator sweep](../img/tut_elevator_sweep.png)

Without elevator the dart trims below 2° – it dives. Each degree of up-elevator raises the trim angle; distance
and robustness grow until the trim gets close to the stall or the margin runs out. Sweeping one parameter at a
time shows such trade-offs; to find the best *combination* of 14 parameters, use an optimiser (tutorial 5).

## Tips

* **Compare like with like.** Scores depend on the calibration (`r["calibration"]`); never rank scores from
  different calibrations or score versions together (the study re-scores everything when its calibration changes).
* **Seeds are fixed.** The gust fields use seeds 1–3, so two evaluations of the same design give the same score.
* **The stability rule is strict on purpose.** Without it, optimisers find designs that turn a pitch-up into a
  long first flight and then stall – a 4-second transient, not a glider.

**Next:** [Tutorial 5 – optimise a design](05_optimise.md).

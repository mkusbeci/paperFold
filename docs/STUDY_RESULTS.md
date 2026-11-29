# Study results – the ultimate paper airplane (run 6, 2026-11-28/29)

5,762 evaluations (1,556 valid: foldable, no torn creases, aeroelastically sound, statically stable with ≥ 3 %
margin, all flights valid) over three families, score v2 = 0.45 mean + 0.25 worst + 0.30 gust distance. Every
aero table carries the RANS calibration of the VLM (`surrogate/calib.py`); the stall onset was recalibrated
against RANS, and the Nakamura lock is physically foldable. Study: `data/study_run6` (stages A–E plus R/B2,
10.5 h), RANS acceptance (stage F): `data/study_run6/report/acceptance.md`. Full PDF report:
`<promo>/final/paperFold_study_report.pdf`.

## Low-fidelity ceilings (final calibration, stages R/B2/D)

| family | evaluated | valid | best score |
|---|---|---|---|
| classic (arrow-type) | 2,180 | 695 | 13.35 |
| Nakamura lock | 2,192 | 667 | 12.27 |
| wide glider | 1,390 | 194 | 7.34 |

**Calibration drift.** Stages A/B ran with the start-of-study calibration (7f01b349: 29 designs, Cm LOO RMSE
0.0121 vs 0.0222, CL gate passed). The refit after the study's own RANS runs (9f5dc5dc: 45 designs, 216 points;
Cm 0.0143 vs 0.0190 → used, CL 0.0639 vs 0.0693 → closed) moved the neutral point by ~3 % of the chord at every
AR. 303 of the 490 best designs then failed the rules (300 on stability): the ES had parked them on the old 3 %
margin. Stages R (re-score the 200 best per family) and B2 (short ES) fixed the ranking. All rankings, the report
and the acceptance only count evaluations with `state['final_calib']`.

## RANS acceptance (stage F)

18 candidates (6 per family) got RANS α-sweeps and were flown on RANS-anchored tables with an elevator re-trim;
the best four re-trims with ≥ 3 % margin were rebuilt with the real elevator angle, swept again and flown with no
shift.

| design | family | elevator | RANS trim / margin | score | mean | worst | gusts | accepted |
|---|---|---|---|---|---|---|---|---|
| **458** (from 447) | Nakamura lock | 6.3° → 4.3° | 9.0° / 4.3 % | **13.87** | 14.7 m | 10.4 m | 15.6 m | yes |
| 459 (from 448) | Nakamura lock | 10.5° → 7.8° | 12.0° / 3.0 % | 12.93 | 13.2 m | 9.7 m | 15.3 m | yes |
| 460 (from 449) | Nakamura lock | 10.7° → 7.4° | 9.6° / 3.6 % | 12.89 | 13.1 m | 10.2 m | 14.9 m | yes |
| 461 (from 442) | classic | 9.0° → −0.6° | none | 12.58 | 13.7 m | 12.6 m | 11.0 m | no |
| arrow (design 4) | classic preset | 5° | 4.9° / 16 % | 8.96 | 9.1 m | 5.4 m | 11.8 m | – |

**Champion: design 458, Nakamura lock on a portrait sheet.** Lock angle 30°, lock fraction 0.17, lock gap 18 mm,
keel 8/10 mm, dihedral −3°, winglets 16 mm at 60°, and elevator slits 38 × 13 mm at 4.3°. Throws 16.3 / 10.4 /
17.4 m, +62 % mean distance against the arrow, both flown on their own RANS sweeps. The paper stacks up to 8 layers
at the nose, which moves the CoM 22 mm forward of a one-layer airplane of the same outline.

The low-fidelity winner, classic 441 (13.35), flies 13.9 m on its RANS polar, but its RANS margin is 2 %, so it
fails the rule. The RANS Cm about the CG (5 m/s, 0–16°) is different for each family:
* **Lock**: Cm falls from 0° to 12° in all 6 designs and is nearly flat above, so they are stable over the glide range. They
  only needed slightly less up-elevator (Cm shift −0.008 … −0.012).
* **Classic**: Cm falls up to 8° and then pitches up above 8–12° in 5 of 6 designs, which leaves small margins at
  the trim.
* **Wide (AR ≈ 3)**: Cm *rises* from 0° in all 6 designs, so they are statically unstable in RANS, although the
  calibrated VLM gives them a 4–5 % margin. On the RANS polar they fly 1.2–2.9 m. The AR-linear calibration does
  not capture the straight AR-3 wing.

## Lessons

* Calibrate with structure, not capacity: 6 physics-based coefficients passed the quality gate where a 20-input GP
  never did, and they are interpretable (VLM neutral point ~3 % c too far forward).
* When a model changes mid-study, re-score everything that ranks; never rank scores of two model versions together.
* The low-fidelity margin is still within the model error after calibration, so RANS acceptance remains necessary.
* Human review found the unfoldable lock (paper through paper at the lock fold) and the neutral-point bias (the
  question "why is every CoM behind the centre of lift?").

---

# Run 5 (2026-11-28, superseded: its lock champions were not foldable as described)


5,176 evaluations (1,611 valid: foldable, aeroelastically sound, statically stable with ≥ 3 % margin, all flights
valid) over three families, score v2 = 0.45 mean + 0.25 worst + 0.30 gust distance. Study: `data/study_run5`
(stages A–E, 11.7 h), RANS acceptance (stage F): `data/study_run5/report/acceptance.md`. Full PDF report:
`<promo>/final/paperFold_study_report.pdf`.

## Low-fidelity ceilings (stages A–D)

| family | evaluated | valid | best score |
|---|---|---|---|
| classic (arrow-type) | 1,821 | 613 | 13.06 |
| Nakamura lock | 1,817 | 546 | 12.99 |
| wide glider | 1,538 | 452 | 14.73 |

The whole low-fidelity hall of fame was wide gliders (AR ≈ 3). They were "stable" only through the aero table's
post-stall blend; in RANS their Cm stays nose-up to 16° and, flown on their own RANS polar, they score 0.9–2.7
(design 174, low-fi 14.73 → 0.92). All six wide candidates fail.

## RANS acceptance (stage F, flap-correct CFD)

18 candidates (best distinct designs per family) + the arrow got RANS α-sweeps (0–16°, 5 m/s) and were flown on
RANS-anchored tables with an elevator re-trim; the best four were rebuilt with the real elevator angle (slit
limit 15°), swept again and flown with no shift. Accepted = stable trim from the RANS points alone (≥ 3 %).

| design | family | elevator | RANS trim / margin | score | mean | worst | gusts |
|---|---|---|---|---|---|---|---|
| **318** (from 299) | Nakamura lock | 10° → 15° | 7.0° / 14 % | **15.29** | 15.4 m | 12.2 m | 17.7 m |
| 315 (from 298) | Nakamura lock | 10° → 15° | 6.9° / 14 % | 15.22 | 15.3 m | 12.2 m | 17.6 m |
| 319 (from 296) | Nakamura lock | 9.8° → 14.9° | 6.7° / 14 % | 14.98 | 15.2 m | 11.5 m | 17.6 m |
| 317 (from 295) | classic | 11.9° → 12.8° | 5.2° / 7 % | 13.63 | 13.2 m | 10.8 m | 16.6 m |
| arrow (design 4) | classic preset | 5° | 4.9° / 16 % | 8.89 | 9.0 m | 5.3 m | 11.7 m |

**Champion: design 318, Nakamura lock on a portrait sheet** – lock angle 36°, lock gap 0, lock fraction 0.12,
shallow keel (10/11 mm), dihedral 0.8°, no winglets, elevator slits 25 × 19 mm at 15° up. Throws 16.6 / 12.2 /
17.3 m, L/D ≈ 5.3 at its RANS trim, +71 % mean distance vs the arrow on the same footing (both on their own RANS
sweeps). Design 315 (from 298) is a statistical tie (0.5 % lower score); 318's parent 299 had torn 3D geometry
until the fix below, so its earlier CFD was invalid.

## CFD geometry error found in stage F

The RANS surface was exported from the vortex lattice, where elevator flaps stay flat in the wing plane (the VLM
only rotates their normals). Every RANS run of a design with elevator slits before 2026-11-28 simulated an
undeflected elevator: 499 runs (226 designs) relabelled `flatflap`; 178 valid runs remain. Fix:
`panels.deflect_flaps`. On 71 paired cases (15 designs with intact geometry) the VLM − RANS RMS fell
CL 0.055 → 0.050, CD 0.017 → 0.016, Cm 0.022 → 0.016 (Cm bias +0.016 → +0.009). With the flat elevator the lock
finalists had no RANS trim at all; with the real geometry all four pass. Run 5's stage C/D surrogate (trained on
410 runs, mostly flat elevators) is therefore not trusted; retrained on the 161 valid runs no coefficient passes
the quality gate (flights use the low-fidelity tables).

## Torn 3D shapes found in the review loop

Chasing "paper passes through paper" in the fold animation (author's video review) led to two fold-engine errors
(wing / lock folds selecting paper by its position on the flat sheet) and to a check of a physical invariant –
every crease must join its two facets in the shaped airplane. It failed for 49/60 sampled lock and 18/60 classic
designs (gaps up to 254 mm): the pose solver hinged facets that only touched at a point or whose flat-folded
placements were inconsistent. Fixed (`kinematics.find_links`, `kinematics.crease_gaps`, study rule "fold tears the
paper"); 59 RANS runs of 24 torn designs superseded, six acceptance designs re-swept, stage F repeated. Impact on
the low-fidelity search was small (top-30 lock scores −0.07 on average, classic −0.03, family bests unchanged); the
runner-up order of the lock finalists changed.

## Lessons

* Low-fidelity static margins of a few percent are below the VLM–RANS Cm error: never crown a design without
  RANS acceptance on its own polar.
* The stall blend of the aero table starts too early for AR ≈ 3 wings and created artificial stability – calibrate
  the stall onset against RANS.
* Two models that share geometry code share its bugs: diff the high-fidelity geometry against the design (here:
  two STLs with elevator 10° vs 15° differed by 0.5 mm).
* The elevator authority of 15° slits is the limiting factor for the lock designs (the re-trim wanted more).
* Test physical invariants of the geometry ("every crease joins two facets"), not only plausibility of results.
* Keep a human in the loop: the deepest bug of the final day started with a reviewer noticing a visual glitch.

---

# Run 4 (2026-11-27, superseded)

5,131 evaluations (4,368 valid) over three families (classic / Nakamura lock / wide glider, portrait or landscape
sheet), 15 evolution-strategy optimisations, 96 RANS verification runs + 6 active-learning rounds (260 valid RANS
runs in the database), gust re-ranking. Full report: `data/study/report/report.md` (copied to the promo folder
`study/`). Earlier runs were aborted because the optimiser exploited model bugs (see CLAUDE.md).

> **Correction (2026-11-27, after the study):** the run-4 winner below is **statically unstable in pitch**. In its
> elastic aero table Cm rises with α from 0° to ~15° (neutral point ~4 % of the chord ahead of the CG; the RANS
> α-sweep shows flat / rising Cm too), its only stable trim is near stall (~19°), and its 16.3 m flight is a 4-s
> pitch-up transient (α drifts 6° → 16°), not a steady glide. The score did not test stability. Run 4's #2–#5 are
> stable (~8 % margin). Run 5 (`data/study_run5`) requires a stable trim with ≥ 3 % margin; its results supersede
> this page's winner. Data: `data/study_run4`.

## Family ceilings (score = 0.6 mean + 0.4 worst distance of 3 throws from 1.8 m)

| family | best score | best mean distance |
|---|---|---|
| classic (arrow-type) | 13.61 | 14.6 m |
| wide glider (landscape) | 13.35 | 14.7 m |
| Nakamura lock | 11.56 | 12.6 m |
| reference: arrow preset | ~9.0 | ~10.6 m |

## Winner

Classic family on a **landscape** sheet: nose_angle1 36.4°, nose_angle2 28.0°,
nose_drop 43 mm, keel 13→18 mm, dihedral
0.5°, winglets 8 mm at 79°, elevator -2.2°.
Span 174 mm, length 200 mm.

* standard throw (6.5 m/s, 3°, 1.8 m): **16.3 m** vs 11.1 m for the arrow preset (+47 %), smooth flat glide
* three throws: mean 14.6 m, worst 12.1 m; **gusts (σ 0.4 m/s): 14.9 m** – the only robust design in
  the hall of fame (#2–#10 rely on a zoom-climb + dive and collapse to 5–8 m in gusts)
* RANS check of this exact design: CL/CD within ~0.03/0.01 of the VLM; L/D max ≈ 6.1 (α 8°, 5 m/s), 6.6 at 8 m/s
* parameters: `data/study/report/hall_of_fame.json` [0]; template: `template_1.png`;
  fold video: `<promo>/study/paperfold_fold_v2_ultimate_winner_*.mp4`

## Lessons

* the corrected VLM tracks RANS (RMS CL 0.05–0.07, CD 0.01–0.02, Cm 0.03); with 260 RANS runs the GP surrogate has
  no skill over "no correction" → corrections stay gated off (honest result, not a failure)
* ~1/3 of active-learning candidates near the stability edge were aeroelastically divergent (wasted RANS);
  filter candidates with a cheap divergence check next time
* the next study should include gust robustness in the score itself

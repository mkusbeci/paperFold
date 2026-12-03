# Study results – the ultimate paper airplane (run 8, 2026-12-01/02)

Run 8 adds **lateral-directional stability**: run 7's champion (design 591) turned left and landed at 7.6 m in a fully
coupled URANS + aeroelastic + 6-DOF flight, against 17.8 m straight on its quasi-steady RANS table. It is
weathercock-unstable (RANS Cn_β < 0), and the search never tested it because every throw and table is symmetric.
New in run 8 (docs/LATERAL_STABILITY.md): a RANS-calibrated dihedral term, linearised lateral modes in the validity
rule (no mode may double in < 2 s), two disturbed throws in the score (**v3** = 0.40 mean + 0.20 worst + 0.25 gusts +
0.15 disturbed), a RANS sideslip run per candidate and **RANS Cn_β > 0** in the acceptance, and **stage G**: the
finalists and the arrow re-checked on RANS of CFD-consistent elastic shapes (static FSI).
Study `data/study_run8`, acceptance `data/study_run8/report/acceptance.md`, PDF `<promo>/final/paperFold_study_report.pdf`.

## Search and study-RANS acceptance (stage F)

5,250 evaluations, 1,332 valid (classic 35 %, lock 26 %, wide 0 %); calibration c7926e43 (Cl_β and CL gates open, Cm
closed). The fast model ranks classic designs first, but the best classic candidates (600, 717, 718, 719) have RANS
Cn_β < 0 and are rejected; the calibration cannot correct Cn_β. All four finalists are Nakamura locks with ~9 mm
winglets, all accepted:

| design | elevator | RANS trim / margin | RANS Cn_β | score v3 | mean | worst | gusts | disturbed |
|---|---|---|---|---|---|---|---|---|
| 730 (from 724) | 6.9° → 8.8° | 8.6° / 6 % | +0.0097 | **14.67** | 14.8 m | 10.5 m | 17.3 m | 15.4 m |
| 727 (from 721) | 6.0° → 7.0° | 9.1° / 4 % | +0.0099 | 14.60 | 15.3 m | 10.7 m | 15.8 m | 16.0 m |
| 728 (from 723) | 4.6° → 5.2° | 9.0° / 6 % | +0.0118 | 14.24 | 14.9 m | 10.5 m | 15.2 m | 15.7 m |
| 729 (from 722) | 6.0° → 7.2° | 9.1° / 4 % | +0.0211 | 13.45 | 13.8 m | 10.5 m | 15.2 m | 13.8 m |
| arrow (463) | 5° | 4.9° / 14 % | −0.0063 | 8.66 | 9.9 m | 5.9 m | 8.8 m | 8.9 m |

**Coupled URANS check of 730** (`data/urans_flight/730_v1_throw0`, standard throw): it flies straight (bank < 0.3°,
10 cm sideways) and lands at 11.75 m, but its study RANS table predicts 16.4 m. Cause: every study RANS case deforms
the paper with the VLM loads, which bend it 2–4× too much (docs/STRUCTURE_REVIEW.md §8). A table built from RANS
of the CFD-consistent shape flies 12.7 m in 2.75 s (URANS 2.71 s).

## Stage G: CFD-consistent elastic shapes (`rans_acceptance.py --fsi`)

Static RANS ↔ structure iterations at 0, 4, 8, 12, 16° for the four finalists and the arrow
(`data/urans_dev/static_fsi`, `anchor.fsi_points`), same criteria:

| design | trim / margin | RANS Cn_β | score v3 | mean | worst | gusts | disturbed | study-RANS score |
|---|---|---|---|---|---|---|---|---|
| **727** | 5.4° / 11 % | +0.0107 | **14.10** | 15.0 m | 9.9 m | 16.9 m | 12.7 m | 14.60 |
| 728 | 5.9° / 10 % | +0.0118 | 13.87 | 14.7 m | 9.7 m | 16.6 m | 12.5 m | 14.24 |
| 729 | 5.5° / 12 % | +0.0215 | 13.75 | 14.6 m | 9.5 m | 16.6 m | 12.4 m | 13.45 |
| 730 | 6.2° / 13 % | +0.0088 | 13.63 | 14.3 m | 10.0 m | 16.1 m | 12.4 m | 14.67 |
| arrow (463) | 4.3° / 19 % | −0.0079 | 7.14 | 8.2 m | 5.1 m | 7.2 m | 7.1 m | 8.66 |

- Every finalist trims 2.4–3.7° lower and doubles its static margin; scores change by −7 % to +2 %, the arrow's by −18 %.
- **Champion: design 727** (Nakamura lock, winglets, elevator 7.0°), score 14.10 vs 7.14 for the arrow (**+97 %**;
  on study RANS 730 vs arrow was +69 %). The four finalists lie within 3.5 % of each other, which is below the
  remaining model uncertainty, so their order is not significant; the gap to the arrow is. 727 and 730 pass the
  geometry checks (no open creases, no paper through paper, no fold-engine warnings).
- Absolute distances of the study are optimistic: ~25 % from the elastic shapes (now corrected in stage G) plus
  15–20 % from the wall-function mesh (docs/BL_TRANSITION.md). Quote ratios, not metres.

**Tower throw of 727** (10 m, 6.5 m/s, coupled URANS, `data/urans_flight/727_v1_throw0_h10`):
- **Result:** 62.9 m in 12.9 s, a steady glide at α 5.5°, 5.1 m/s, L/D 6.0. The arrow from the same tower flies
  32.8 m, a ratio of 1.92.
- **Quasi-steady predictions:**

  | approach | distance |
  |---|---|
  | GP surrogate | 50.0 m |
  | study RANS table | 60.2 m |
  | CFD-consistent RANS table | 65.4 m (+4 %, same α / V history as the URANS) |

- **Lateral:** stable. The bank settles at a constant 1.6° and does not grow. A rolling-moment imbalance of
  C_l ≈ 6·10⁻⁵ from the not exactly mirror-symmetric CFD mesh holds it there, so the plane flies a wide left turn
  (37° heading change, 18.8 m sideways).
- **Details and chase video:** docs/URANS_FLIGHT.md, "Fifth flight".

## Lessons
- A symmetric test set cannot find an asymmetric failure: lateral stability has to be a rule, not an outcome.
- A high-fidelity model inherits its inputs: the RANS took its elastic shape from the VLM and inherited its bending
  error. A fully coupled flight exposed it.
- Rankings inside the model uncertainty are not results: the four locks are equivalent; the lock family's advantage
  over the arrow is the result.

# Run 7 (2026-11-29/30, superseded: its champion is directionally unstable)

Re-run after the **centre-line slot** fix (author's video review: the panel mesh, which is also the CFD surface,
left a wedge-shaped gap at the wing root; run 6's champion was stable only because of it – see CLAUDE.md).
Same method as run 6: 5,264 evaluations (1,462 valid: foldable, no torn creases, aeroelastically sound, statically
stable with ≥ 3 % margin, all flights valid), score v2 = 0.45 mean + 0.25 worst + 0.30 gust distance, every aero
table RANS-calibrated. Study: `data/study_run7` (stages A–E plus R/B2, 9.1 h after a 2.8 h calibration re-sweep),
RANS acceptance: `data/study_run7/report/acceptance.md`. Full PDF report: `<promo>/final/paperFold_study_report.pdf`.

## Low-fidelity ceilings (final calibration 0ed60d2d)

| family | evaluated | valid | best score |
|---|---|---|---|
| classic (arrow-type) | 2,183 | 813 | 14.19 |
| Nakamura lock | 2,165 | 649 | 14.00 |
| wide glider | 916 | 0 | – (all statically unstable at 5 m/s) |

**Calibration on slot-free surfaces.** 27 calibration designs were re-swept (135 RANS runs); the final fit (54
designs, 270 points) passes the gate for lift (LOO RMSE 0.035 vs 0.044) but **not for Cm** (0.0205 vs 0.0219, 6 %
better, gate 15 %): the structured neutral-point error of run 6 (3–8 % c) is no longer significant, so the Cm part is
switched off. Part of that "VLM error" was the slot, treated differently by the potential-flow and the viscous
solver. The calibration did not change during stage C, so stage R found no drift (400/400 re-scored designs valid).
With the slot closed the fast model now also agrees with run 6's RANS finding: no straight wide wing is stable.

## RANS acceptance (stage F)

12 candidates got RANS α-sweeps and were flown on RANS-anchored tables with an elevator re-trim; the best four
re-trims were rebuilt with the real elevator angle, swept again and flown with no shift.

| design | family | elevator | RANS trim / margin | score | mean | worst | gusts | accepted |
|---|---|---|---|---|---|---|---|---|
| **591** (from 584) | Nakamura lock | 11.3° → 15.0° | 6.9° / 9.3 % | **14.89** | 16.2 m | 11.2 m | 16.0 m | yes |
| 593 (from 585) | Nakamura lock | 14.7° → 15.0° | 6.4° / 10.6 % | 14.60 | 15.2 m | 11.0 m | 16.7 m | yes |
| 590 (from 586) | Nakamura lock | 12.7° → 15.0° | 5.7° / 11.4 % | 14.54 | 15.2 m | 10.8 m | 16.6 m | yes |
| 592 (from 589) | Nakamura lock | 10.8° → 15.0° | 5.5° / 12.3 % | 14.34 | 15.0 m | 10.4 m | 16.6 m | yes |
| arrow (design 463 = preset 4, fixed mesh) | classic preset | 5° | 4.9° / 13.8 % | 8.61 | 9.9 m | 5.9 m | 9.0 m | – |

**Champion: design 591, Nakamura lock on a portrait sheet.** Lock angle 37°, lock fraction 0.28, lock gap 10 mm,
lock drop 20 mm, keel 13/15 mm, dihedral −4°, no winglets, elevator slits 18 × 25 mm at 15° up. Throws 17.8 / 11.2 /
19.5 m: **+64 % mean distance and +78 % in gusts** against the arrow, both flown on their own RANS sweeps.

* The fast model ranked classic designs first (14.19 vs 14.00); on their RANS polars the locks fly further (re-trimmed
  15.1–15.8 vs 14.75 for the best classic, 579, which is stable with a 7 % RANS margin). RANS decided the family.
* Every lock needed *more* up-elevator than the fast model (Cm shift +0.008 … +0.011), and all four finalists hit the
  15° slit limit, so they trim lower (5.5–6.9°) than the fast model aimed for. The limit was kept (15° is already a
  strong deflection for a paper flap); a larger elevator range might fly a little further.
* Run 6's champion 458 on the closed surface: no stable trim, 6.2 m on its RANS polar (was 14.7 m).

## Lessons

* Two models agreeing is not validation if they share an input: the VLM and RANS shared one panel mesh and its slot.
  Check that the discretised surface covers the geometry (area ratio; now `test_lattice_covers_surfaces`).
* An interpretable calibration is a diagnostic: its neutral-point term lost significance once the mesh was fixed.
* Human review found the slot in a video frame; every automated check (tests, energy audit, stability rule, RANS
  acceptance) had passed.

---

# Run 6 (2026-11-28/29, superseded: its champion was stable only because of the centre-line slot in the shared VLM/CFD mesh)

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

# Lateral-directional stability (run 8 upgrade)

The coupled URANS flight of the run-7 champion (design 591, [URANS_FLIGHT.md](URANS_FLIGHT.md)) turned left through
112° and landed 7.6 m from launch, instead of the straight 17.8 m of the study's quasi-steady flight. The study had
never looked at lateral stability:

- every throw started exactly symmetric;
- the aero tables are mirror-symmetrised;
- the RANS acceptance anchored only CX, CZ and Cm.

This note covers what was wrong, the fix and how the study and acceptance now test it.

## 1. What RANS says about the lateral derivatives

The database holds one RANS sideslip run (β = 2–15°) for each of 38 designs in the attached range
(−5° ≤ α ≤ 16.5°), from the active-learning rounds. The lateral coefficients are odd in β, so derivative = C / β.
Compared with the elastic VLM of the same shape:

| | RMS error vs RANS (per rad) | finding |
|---|---|---|
| Cl_β (dihedral effect) | 0.055 | VLM too stable in roll, by up to 0.17. Concentrated on designs **without winglets**: RANS gives 0.25–0.5 of the VLM value for winglet-less locks, but agrees within 0.02 when the winglets are ≥ 3 mm |
| Cn_β (weathercock) | 0.024 | sign agrees in 84 % of the runs; every lock design without winglets ≥ 11 mm has Cn_β < 0 in RANS |
| CY_β | – | good (lock correlation 0.98) |

**Champion 591 at α = 6°** (steady RANS at β = ±5°):

| | Cn_β | Cl_β |
|---|---|---|
| RANS | −0.0087 | −0.033 |
| VLM | −0.011 | −0.077 |

A breakdown by surface explains both numbers:
- the keel's side force acts 26 mm ahead of the CG (destabilising, Cn_β −0.010);
- the winglets are 0.9 mm;
- in the VLM, the excess roll stability sits on the wing. Most of it comes from the Kutta–Joukowski force on the
  chordwise vortex legs in the sideslip cross-flow; only a small part is the tip side-edge suction.

## 2. Lateral calibration (`surrogate/calib.py`)

Several forms were cross-validated (leave one design out). The one that works:

    ΔCl_β = (m + n·f_tip)·CL_vlm,   f_tip = exp(−winglet / 3 mm)

Fit: m = 0.055, n = 0.30 per rad, LOO RMSE **0.027 vs 0.055** without correction; the gate passes. Cn_β is *not*
corrected: no tested form beat "no correction" by the 15 % gate (best 0.021 vs 0.024).

- The term is applied in `build_table` (odd in β, tapered like the longitudinal calibration beyond 16°).
- It is refitted with the longitudinal terms; the calibration version hash includes it, so table caches update.
- An outlier guard drops runs with |Cl_β| > 0.6 or |Cn_β| > 0.3 per rad. One early run (design 167) had VLM
  Cn_β −0.82.

## 3. Lateral modes (`flight/stability.py`)

- `glide_trim`: steady straight glide from the full 6-DOF model (Newton on du = dw = dq = 0).
- `linearise`: numerical Jacobian in (u, w, q, θ) and (v, p, r, φ). It uses the same added mass, rate derivatives
  and aeroelastic tables as the flight simulator.
- `modes`: roll, spiral and Dutch roll (or the real roots of a directional divergence), plus the least stable lateral
  root and its time to double.

Champion 591, 5 m/s glide (α 9.3°):

| lateral model | Cl_β | Cn_β | least stable lateral mode |
|---|---|---|---|
| study tables (VLM) | −0.154 | −0.013 | Dutch roll −1.6 ± 7.3i (stable) |
| RANS-calibrated | −0.064 | −0.013 | **Dutch roll +0.65 ± 4.2i, doubles in 1.06 s** |

The arrow (design 463) stays stable with either: Dutch roll damping ratio 0.36, spiral stable.

With strong roll stability (Cl_β) a directionally unstable plane can still be dynamically stable. The VLM's excess
Cl_β hid the champion's problem.

## 4. Check against the coupled URANS flight (`scripts/lateral_validation.py`)

Setup:
- same throw and RANS-anchored longitudinal table as the URANS reference flight;
- disturbance at release: a −10°/s yaw rate. The URANS flight picked this up in its first 0.1 s from asymmetric
  unsteady moments (≤ 50 µN m); its sideslip then grew almost linearly. The steady RANS asymmetry at β = 0 is
  negligible (|Cn| ≈ 1e-5).

| | landing | heading at landing | max bank | max sideslip |
|---|---|---|---|---|
| quasi-steady, study lateral model (VLM) | 17.8 m | −6.5° | 8° | 2.6° |
| quasi-steady, RANS-calibrated lateral model | 11.6 m | +34° | 33° | 38° |
| quasi-steady, RANS sideslip derivatives | 12.3 m | +16° | 27° | 7.7° |
| **URANS + aeroelastic (coupled)** | **7.6 m** | **−112°** | **46°** | **9.6°** |

Plot: `archive/human_in_the_loop/09_lateral_stability/lateral_validation.png`.

- With RANS-level roll stability, the quasi-steady model predicts the departure that the study model missed.
- It still departs more slowly than the URANS. Possible reasons:
  - unsteady lateral aerodynamics;
  - the VLM yaw damping (Cn_r ≈ 0 for this design);
  - the sideslip derivatives only being known at one α.
- The quasi-steady model with the calibration is good enough to *screen* designs, not to predict where an unstable
  one lands.

## 5. Study changes (run 8, `paperfold/study.py`)

- **Validity:** a design is valid only if no lateral mode of its trimmed 5 m/s glide doubles in less than
  `LAT_T2_MIN` = 2 s (`study.lateral_check`). This comes on top of static pitch stability.
- **Disturbed throws:** two releases of the 6.5 m/s throw are added, scored by forward distance along the launch
  heading:
  - 10° bank;
  - 5° sideslip plus 20°/s yaw rate.

  The launch gained `sideslip` and `yaw_rate` fields for this.
- **Score v3** = 0.40 mean + 0.20 worst + 0.25 gust + 0.15 disturbed (v2 = 0.45 / 0.25 / 0.30, kept for old studies).
- **Stage C:** one RANS sideslip run (α 8°, β 5°, 5 m/s) per hall-of-fame design. It feeds the lateral calibration
  refit and the acceptance.

Effect on the run-7 top designs (re-evaluated with the new rules):
- the champion and every top lock design are rejected (Dutch roll doubling in 0.45–1.06 s; winglets ≤ 0.9 mm);
- the top classic designs pass (Cn_β > 0, ~14.5 m also on the disturbed throws).

## 6. Acceptance changes (`scripts/rans_acceptance.py`, `rans_anchor_check.py`)

- Every candidate gets a RANS sideslip run at 8°, and the final designs also at 4° and 12°.
- `anchor.rans_lateral` turns these into derivatives, with C(β = 0) from the sweep at the same α.
- `anchor.anchor_lateral` shifts the table's sideslip derivatives onto them, as well as the longitudinal anchoring.
- **Accepted** now also requires:
  - **RANS Cn_β > 0 at the RANS trim** (weathercock stable);
  - no lateral mode of the RANS-anchored glide doubling in less than 2 s.

## Results of run 8

`data/study_run8` (2026-12-01 08:50 → 2026-12-02 07:38, pipeline `scripts/run8_pipeline.sh`; report
`report/report.md`, acceptance `report/acceptance.md`, arrow `report/arrow_rans.json`).

**Search.**
- 5,250 evaluations, 1,332 valid. Run 7 had 1,462 valid of 5,264, so the lateral rule cut few designs overall.
  The lock family was hit hardest: 26 % valid, against 35 % for classic. No wide design is valid.
- 112 RANS runs in stage C (incl. 16 sideslip runs) plus 6 active-learning rounds of 16.
- Final calibration c7926e43 (n = 430 points on 89 designs):

  | coefficient | LOO error, corrected | LOO error, uncorrected | gate |
  |---|---|---|---|
  | Cl_β | 0.027 | 0.048 | passed |
  | CL | 0.029 | 0.040 | passed |
  | Cm | 0.017 | 0.019 | closed (as in run 7) |

**The fast model ranks classic designs first; RANS rejects them on lateral grounds.**
- The low-fidelity hall of fame is all classic (top 10 at 14.3–14.7). Among the 12 acceptance candidates, the
  four best classic designs (600, 717, 718, 719) have **RANS Cn_β < 0** at their trim (−0.0025 to −0.0054 per
  rad): directionally unstable.
- The fast model cannot see this. No Cn_β correction passed the calibration gate, so its Cn_β is the VLM's.
  Classic designs pass the fast model's lateral-mode check.
- The two classic candidates with Cn_β > 0 (604, 720) lose 1 point when re-trimmed on their RANS polar.
- Every lock candidate has Cn_β = +0.009 to +0.022. They all carry real winglets (≈ 9 mm), which run 7's
  champion (0.9 mm) did not.

**Finalists** (own RANS sweep at 0–16° plus sideslip runs at 4, 8, 12°; all accepted):

| id | from | elevator | RANS trim / margin | RANS Cn_β | Dutch roll (1/s, Hz) | spiral (1/s) | score v3 | mean | worst | gusts | disturbed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **730** | 724 | 6.9° → 8.8° | 8.6° / 6 % | +0.0097 | −1.67, 1.7 | −0.52 | **14.67** | 14.8 m | 10.5 m | 17.3 m | 15.4 m |
| 727 | 721 | 6.0° → 7.0° | 9.1° / 4 % | +0.0099 | −1.83, 1.7 | −0.63 | 14.60 | 15.3 m | 10.7 m | 15.8 m | 16.0 m |
| 728 | 723 | 4.6° → 5.2° | 9.0° / 6 % | +0.0118 | −2.13, 1.8 | −0.71 | 14.24 | 14.9 m | 10.5 m | 15.2 m | 15.7 m |
| 729 | 722 | 6.0° → 7.2° | 9.1° / 4 % | +0.0211 | −2.53, 1.9 | −0.69 | 13.45 | 13.8 m | 10.5 m | 15.2 m | 13.8 m |

**Champion 730** (Nakamura lock): winglets 8.7 mm at 71°, anhedral 5°, elevator 8.8° on a 33 mm × 12.5 mm flap.
- Its elevator is well inside the 15° slit limit; run 7's champion sat at the limit.
- Geometry checks: no open creases, no paper-through-paper in any fold step, no fold-engine warnings.
- Compared with run 7's 591: winglets 8.7 vs 0.9 mm, a smaller lock (lock_frac 0.14 vs 0.28), and a wider,
  shorter elevator.

**Baseline arrow 463** (RANS sweep plus sideslip runs at 4, 8, 12°):
- Score v3 8.66: mean 9.9 m, worst 5.9 m, gusts 8.8 m, disturbed 8.9 m.
- RANS Cn_β is −0.0085 at 4°, +0.0013 at 8° and +0.014 at 12°, so **−0.0063 at its trim (4.9°)**. The arrow
  itself would fail the new acceptance.
- Its RANS-anchored lateral modes are still stable at 5 m/s (Dutch roll −1.5 1/s, 1.0 Hz): the roll damping
  carries it.

**Headline:**

| | champion 730 | arrow 463 | gain |
|---|---|---|---|
| score v3 | 14.67 | 8.66 | +69 % |
| mean distance | 14.8 m | 9.9 m | +50 % |
| disturbed throws | 15.4 m | 8.9 m | +73 % |

- Run 7's headline (+64 % mean) came from a design that is directionally unstable (it turned and landed at
  7.6 m in the coupled URANS flight).
- Run 8's champion is weathercock-stable in RANS, with all lateral modes damped. Its mean distance is 1.4 m
  shorter than 591's quasi-steady 16.2 m; that is the price of the winglets and the lower elevator.
- **Coupled URANS flight of 730 (2 Dec, docs/URANS_FLIGHT.md "Fourth flight"): it flies straight.** Bank < 0.3°,
  heading < 0.9°, 0.10 m sideways over 11.75 m (591: turned 112° left, 7.6 m). The lateral criteria work.
- The URANS distance (11.75 m) is 28 % below the study's 16.4 m for this throw. That is the VLM-load elastic shape
  of the study RANS: on CFD-consistent shapes (static FSI) the quasi-steady flight gives 12.7 m in 2.75 s (URANS
  2.71 s) and trim 6.2° instead of 8.7°. The arrow loses about the same with those shapes (9.5 → 7.7 m), so the
  champion / arrow ratio stays ~1.65–1.7.
- **Stage G (2 Dec, `rans_acceptance.py --fsi`):** the finalists and the arrow re-checked on RANS of CFD-consistent
  elastic shapes (static FSI at 0–16°). All four stay accepted and lie within 3.5 %; the order changes to
  **727 (14.10)**, 728 (13.87), 729 (13.75), 730 (13.63); the arrow drops to 7.14 (Cn_β −0.0079, still unstable).
  Champion of the report: 727, +97 % score over the arrow (study RANS: 730, +69 %). The order among the four
  is within the model uncertainty; the lock family's advantage is not. See docs/STUDY_RESULTS.md.
- The default structural model is still v1.

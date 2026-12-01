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

(to be filled in when the run has finished)

# Coupled free flight: unsteady RANS + aeroelastics + 6-DOF

`scripts/urans_flight.py` flies one throw of a design with time-accurate CFD instead of aero tables:

* OpenFOAM v14 URANS (k-ω SST, PIMPLE);
* the structural model (`--structure v1|v2|v2b`);
* a rigid-body integrator in Python.

Module: `paperfold/cfd/urans.py`. Reference flights: `scripts/urans_reference.py`. Video and comparison:
`scripts/urans_flight_video.py`.

## Method

| part | how |
|---|---|
| mesh | the study's snappyHexMesh case (zero-thickness baffle) for the elastically deformed shape at the launch condition; steady RANS at launch is the initial state |
| frame | body-fixed mesh |
| translation | the far field is the relative wind −V_cg in body axes (`uniformInletOutlet`, time table ramped across each chunk; pressure `outletInlet`), plus the uniform frame-acceleration source dU_far/dt + Ω × U_far in every cell (`fvModels` `acceleration`; the MRF term supplies −Ω × U) |
| rotation | one MRF zone over the whole domain about the CG (`cellZone all`), paper walls `MRFnoSlip`, far field non-rotating, rate ramped across each chunk. In the absolute-velocity form of MRF the angular-acceleration (Euler) term cancels, so time-varying rates are consistent (confirmed by the added-mass identification) |
| elastic shape | `displacementLaplacian` mesh motion (inverse-distance diffusivity); the paper points carry the structural displacement mapped through the lattice (barycentric on the CFD surface triangles) |
| structure | quasi-static modal response to the CFD surface pressure (paper + paper_slave patches → lattice panels → shell nodes, inertia relief), under-relaxed 0.5. A dynamic structure would face the added-mass instability of an explicit scheme with a structure this light |
| rigid body | RK4 at 1 ms over each chunk with the CFD force/moment history of every time step, bare paper mass and inertia (the CFD contains the fluid's added-mass reaction) |
| coupling | chunks of 10 ms (~50 CFD steps, Courant ≤ 10, Δt ≈ 2·10⁻⁴ s); each chunk is a restart of `foamRun -parallel` on 12 ranks, ~20 s wall time |

### Stabilisation: what was needed

Paper is so light that the fluid's added mass is comparable to the plane's mass. Normal translation is about
1.9 g against 5 g of paper. In pitch, the lift acting off the CG couples heave and pitch through the paper's tiny
pitch inertia (I_yy = 7.7·10⁻⁶ kg m²). Three versions:

1. **Steps at chunk boundaries.** Far-field velocity and MRF rate stepped at every chunk boundary.
   - Every step is an added-mass impulse: 1–2 N in one time step against 0.07 N of lift.
   - The explicit coupling diverged within 0.1 s: the pitch rate flipped sign every chunk and grew.
2. **Ramps across chunks plus added-mass partitioned stabilisation.** An estimate of the added mass moves to the
   left-hand side of the rigid-body equations, and the same estimate times the prescribed acceleration is added to
   the CFD force.
   - Better, but each chunk still started at the rigid body's *actual* state, while the previous chunk ended at the
     *predicted* one.
   - Those jumps still diverged.
3. **Continuous prescribed motion.** Each chunk starts where the previous chunk's prescription ended and ramps to
   the predicted state. This was stable for normal gliding.
4. **The missing frame acceleration.** The first full flight still diverged at the top of the climb (t ≈ 1 s): a
   pitch-down accelerated to 1,800 °/s, and the CFD reported positive lift at α = −24° and thrust. The cause:
   - without a frame-acceleration source, a change of the far-field relative wind only *convects* in from the inlet
     (tangential components do not even trigger a pressure response);
   - probes showed the old vertical velocity next to the plane 40 ms after a far-field step, and a vertical gust gave
     about +12 mN of lift instead of about +80 mN, so the CFD saw angle-of-attack changes ~0.1 s late.
   With the source the interior flow follows at once: +80 mN within 2 ms and a Wagner-type build-up.
5. **Added-mass matrix identified with the CFD.** Triangular velocity pulses: across a corner the velocity is
   continuous but the acceleration flips, so the force jump is purely the added-mass reaction
   (`scripts/urans_added_mass.py`). Results for the champion:

   | term | CFD | flat-plate estimate |
   |---|---|---|
   | m_ww | 1.27 g | 1.9 g |
   | I_qq | 2.6·10⁻⁶ kg m² | 0.65·10⁻⁶ |
   | coupling m_wq / m_qw | 4.9 / 4.1·10⁻⁵ kg m (symmetric within 20 %) | – |

   The full block is used in the added-mass partitioned scheme.

### Checks done

* **Frozen body:** two 10 ms chunks reproduce the steady forces (Fz 0.0744 vs 0.0743 N).
* **Rotation (MRF):** pitch damping from a 2 rad/s pitch rate gives Cm_q = −1.90 in URANS against −1.72 from the
  vortex lattice.
* **Mesh motion:** a prescribed 3 mm tip bend is reproduced on the paper points to 1.3 µm.
* **Loads:** the surface-pressure force read for the structure equals OpenFOAM's force integration to < 0.5 %
  (Fz 66.07 vs 66.3 mN; the rest is viscous).
* **Text editing** of the boundary files: `tests/test_urans_io.py`.

## Results: champion 591, structural model v1, standard throw (6.5 m/s, 3°, 1.8 m)

`data/urans_flight/591_v1_throw0/`. Video and comparison:
`OneDrive/paperFold/archive/human_in_the_loop/08_urans_flight/`. 190 chunks, ~1.6 h on 12 cores.

**Flight summary**

| | URANS + aeroelastic | quasi-steady, RANS-anchored (study) | quasi-steady, fast model |
|---|---|---|---|
| flight time | 1.90 s | 4.2 s | 3.9 s |
| landing point | 7.6 m from launch (6.5 m forward, 3.9 m left), heading −112° | 17.8 m, straight | 13.0 m, straight |
| top of climb | 2.25 m at 0.9 s | 2.6 m at 1.3 s | 2.8 m at 0.9 s |
| peak α | 6.6° | 11.6° | 30° |

**State at matching times**

| | t | x | h | V | α | pitch |
|---|---|---|---|---|---|---|
| URANS | 0.25 s | 1.55 m | 1.87 m | 5.88 m/s | 4.7° | 10.0° |
| quasi-steady, RANS-anchored | 0.25 s | 1.54 m | 1.91 m | 5.75 m/s | 5.8° | 14.9° |
| URANS | 1.0 s | – | – | 3.9 m/s | 6.2° | −8° |

* **Longitudinal motion** (stable throughout; no divergence after the frame-acceleration fix):
  - climb, phugoid top at 0.9–1.0 s, controlled pitch-down at about −15 °/s, dive, pull-out;
  - the CL of the first 0.3 s agrees with the quasi-steady RANS-anchored flight;
  - URANS pitches up more slowly (about 20 vs 35 °/s). The unsteady lift lags, and the identified pitch added
    inertia is a third of the paper's own;
  - wing deflection 0.7–1.1 mm.
* **Lateral departure.** Sideslip built up from 0.1 s to 9° at 0.8 s, roll reached −45° and the plane turned left
  through 112°.
  - The trigger: small asymmetric moments from the unsteady flow and the elastic updates (≤ 50 µN m).
  - The reason it grew: the champion is **directionally unstable**. Steady RANS at α 6°, β ±5°
    (`scripts/rans_lateral_check.py`) gives the derivatives below (body axes, per rad).

    | | CY_β | Cl_β | Cn_β |
    |---|---|---|---|
    | RANS | −0.084 | −0.033 | −0.0087 |
    | VLM | −0.090 | −0.077 | −0.011 |

    Cn_β < 0 in both models (no weathercock stability; the keel is small and the winglets are 0.9 mm). RANS has
    less than half the VLM's roll stability Cl_β.
  - The study never saw this: its throws start exactly symmetric, the tables are symmetrised, and the RANS
    acceptance anchored only CX, CZ and Cm. With a 2° bank disturbance the quasi-steady model (VLM lateral
    derivatives) drifts only slowly.

**Consequence for the study.** The quasi-steady flights are symmetric by construction. A design that is
directionally unstable will not fly the straight 17.8 m in reality; it turns. Lateral-directional stability needs to
be part of the acceptance:
- Cn_β > 0 and the spiral-mode criterion, ideally from RANS sideslip runs;
- flights with a small lateral disturbance.

## Second flight: champion 591, structural model v2b (bonded layers, measured stiffness)

`data/urans_flight/591_v2b_throw0/`. Same throw and method. The added mass was identified on the v2b launch shape:
m_ww 1.26 g, I_qq 2.2·10⁻⁶ kg m², against 1.27 g and 2.6·10⁻⁶ for v1. Video and comparison:
`08_urans_flight/urans_flight_591_v2b_throw0*`.

| | URANS v2b | URANS v1 | quasi-steady v2b, RANS-anchored | quasi-steady v2b, fast model |
|---|---|---|---|---|
| landing | 6.1 m (5.2 forward, 3.1 right) at 1.56 s | 7.6 m at 1.90 s | 12.2 m | 10.0 m |
| heading at landing | +116° | −112° | straight | straight |
| max α | 6.6° | 6.6° | 40° (pitch-up / stall) | 49° |
| max bank | 73° | 46° | 0 | 0 |
| max deflection | 4.6 mm (first 0.4 s), then ~2 mm | 1.5 mm | – | – |

- **Lateral.** Same departure as v1, mirrored and faster.
- **Longitudinal.** The URANS v2b flight is *stable*: it trims at α 5–6.6° with Cm ≈ 0. The steady v2b RANS sweep
  that the quasi-steady flights are anchored on says Cm ≈ +0.02 at every angle (no trim), so those flights pitch up
  to stall.
- **Why.** The steady RANS shapes are deformed by VLM loads, which over-deflect the paper 2–4×. With the CFD's own
  pressure, from a static fluid–structure iteration with steady RANS (`scripts/rans_static_fsi.py`), the v2b
  champion has a stable trim at about 5° with a 12 % margin, in line with the URANS. Details:
  `docs/STRUCTURE_REVIEW.md` §8.

## Third flight: 10 m tower throw of the arrow, every modelling approach

`scripts/tower_compare.py --design 463` (tables, quasi-steady flights, figure; `data/tower/463_h10/tower.json`),
`scripts/urans_flight.py --design 463 --height 10` (`data/urans_flight/463_v1_throw0_h10`, 442 chunks),
`scripts/tower_video.py` (video). Archive: `11_tower_throw/`. Standard release (6.5 m/s, pitch 3°), structural
model v1, but from 10 m so that every model reaches its own steady glide. Arrow 463 (= preset 4 on the slot-free
surface): RANS sweep 0–16° and, since run 8's arrow step, RANS sideslip runs at 4, 8, 12°. The three RANS tables
are anchored on them in the lateral derivatives too; the others use their own (VLM / calibrated) lateral
derivatives. Numbers as of 2 Dec, with run 8's final calibration (c7926e43) and GP (n = 614).

| approach | aero table | distance | time | steady glide α / V | Dutch roll (Re, f) |
|---|---|---|---|---|---|
| VLM coupled | VLM + modal aeroelastics, no RANS | 46.6 m | 10.1 s | 8.0° / 4.8 m/s | −4.9 1/s, 1.9 Hz |
| GP surrogate | VLM + GP correction (gate: CX, CZ, Cl) | 42.6 m | 7.6 s | 6.3° / 5.8 m/s | −3.7, 1.3 Hz |
| study fast model | RANS-calibrated VLM (calib c7926e43) | 52.4 m | 11.6 s | 7.6° / 4.7 m/s | −3.3, 1.3 Hz |
| RANS coupled | anchored on the design's steady RANS (VLM-load shapes, wall functions) | 44.2 m | 6.7 s | 5.2° / 6.9 m/s | −1.5, 1.0 Hz |
| RANS, resolved wall | anchored on the y⁺ ≈ 1 SST-LM polar (4–12°) | 29.5 m | 4.9 s | 5.3° / 6.7 m/s | −1.6, 1.0 Hz |
| RANS, CFD-consistent shapes | anchored on static FSI points (0, 4, 8, 12°) | 38.1 m | 5.1 s | 4.3° / 8.0 m/s | −0.18, 0.86 Hz |
| **URANS coupled** | none (time-accurate CFD + structure + 6-DOF) | **32.8 m** (32.7 fwd, 2.2 right) | **4.4 s** | α 3.5–4.3°, 9.0–9.2 m/s | growing, ≈ 0.85 Hz |

**What separates the approaches**

1. **No RANS information (VLM, GP, fast model): 43–52 m.**
   - These glide at α 6–8° and 4.7–5.7 m/s.
   - Their trim sits 2–3° above the RANS trim. The arrow has no camber and only a small elevator, so a Cm offset
     of a few thousandths moves the trim by degrees, and no table without RANS data corrects Cm.
   - The GP corrects lift and drag but has Cm gated off.
   - The calibrated fast model also has Cm uncorrected (gate closed). It adds lift slope, so it glides further.
   - All three spend the first 2 s in a deep phugoid (α to 11.7°, V down to 3.2 m/s).
2. **RANS-anchored (study mesh): 44 m.**
   - The trim drops to 5.2°, the plane flies faster and the phugoid is mild.
3. **CFD-consistent elastic shapes: 38 m.**
   - The shape deformed by the CFD pressure bends the paper less than the VLM-load shape (§8 of
     `STRUCTURE_REVIEW.md`). The arrow becomes more nose-down (Cm −0.026 vs −0.013 at 8°), trims at 4.3° and
     dives faster.
   - The extra RANS point at 0° matters. With only 4–12° the table extrapolated below the trim and gave 29 m.
4. **Resolved wall: 29.5 m.**
   - Same trim as the RANS-anchored table, but 25–35 % more viscous drag (`BL_TRANSITION.md`).
5. **URANS: 32.8 m.**
   - The coupled flight uses wall functions and deforms the paper with the CFD pressure. So it should follow the
     *CFD-consistent-shapes* table, and it does: α, V, CL and CD agree within a few percent for the first 3 s.

     | t = 2.76 s | x | h | V | α | CL | CD |
     |---|---|---|---|---|---|---|
     | URANS | 18.5 m | 4.25 m | 8.75 m/s | 3.99° | 0.047 | 0.0107 |
     | CFD-consistent shapes | 19.4 m | 3.55 m | 8.90 m/s | 4.09° | 0.044 | 0.0113 |
     | RANS-anchored (VLM-load shapes) | 17.4 m | 5.64 m | 7.49 m/s | 5.02° | 0.061 | 0.0141 |

   - It is the only flight that excites lateral motion. Every quasi-steady flight is symmetric by construction and
     flies dead straight.
   - From about 2 s a lateral oscillation grows, with roll dominant and a period of about 1.2 s. Bank goes
     +12° → −20° → +35° → −51°, while sideslip stays within 4°: roughly ×1.6 per half cycle, σ ≈ +0.8 1/s.
   - Over the last 1.5 s the banked lift (cos 50° = 0.64) steepens the descent. The flight lands 5 m short of the
     CFD-consistent-shapes table, at 32.8 m and 2.2 m to the right.
   - The linear modes agree in trend and frequency: the Dutch roll loses damping as the trim moves to low α and
     high speed. It goes from −3 to −5 1/s on the tables without RANS data to −1.5 at 6.9 m/s (RANS) and −0.18
     at 8 m/s on the CFD-consistent-shapes table, **at 0.86 Hz, the URANS frequency** (≈ 0.85 Hz).
   - The cause is in the RANS sideslip runs: the arrow is **directionally unstable at low α** (Cn_β −0.0085 at
     4°, +0.0013 at 8°). The URANS flies at α 3.5–4° and 9 m/s, beyond the linearisation point, where the mode is
     unstable.
   - The arrow, the study's baseline, would therefore fail run 8's lateral acceptance (Cn_β < 0 at its trim).

**Ranking of the approaches against the URANS (distance error):**

| approach | distance error vs URANS |
|---|---|
| RANS, resolved wall | −10 % |
| CFD-consistent shapes | +16 % |
| GP surrogate | +30 % |
| RANS-anchored | +35 % |
| VLM | +42 % |
| study fast model | +60 % |

The resolved-wall table is closest only by cancellation: it has more drag but the over-deflected VLM-load shape.
Combining both corrections (FSI shapes on a y⁺ ≈ 1 mesh) is the consistent next step. The URANS itself still uses
wall functions, so its 32.8 m is optimistic by about the same 15–20 %.

**Performance note.** Every chunk restart scanned all old time directories of the decomposed case over `/mnt/d`.
After 400 chunks a step took 110 s of wall time for 22 s of CPU. `urans_flight.py` now prunes the time directories
older than the previous chunk (checkpoints every 0.1 s are kept in `ckpt/`), which brought a chunk to 27 s. Do not
run a URANS flight while the study runs RANS: 36 MPI ranks on 28 hardware threads slowed both by 3–10×.

## Fourth flight: run 8's champion 730, standard throw

Run 8 (docs/LATERAL_STABILITY.md) selected lock design 730 because RANS says it is weathercock-stable
(Cn_β +0.0097 at its trim) and all its lateral modes are damped. Champion 591 failed exactly this test: it turned
left and landed at 7.6 m. 730 was flown with the same set-up as 591 (`scripts/urans_flight.py --design 730`,
structural model v1, 6.5 m/s, pitch 3°, 1.8 m, `data/urans_flight/730_v1_throw0`). The CFD-identified added mass
is close to 591's: m_ww 1.33 g, I_qq 3.2e-6 kg m².

**Result: 730 flies straight.** It landed 11.75 m from the launch point after 2.71 s, 0.10 m to the side.
- Bank stayed below 0.3°, heading below 0.9° and sideslip below 0.07° for the whole flight.
- At t = 1 s, 591 was banked 42° and had turned 39° left; 730 had banked 0.1° and turned 0.4°.
- Longitudinally it flew the expected phugoid: a climb to 2.47 m at t ≈ 1.05 s, a dive to pitch −21°, and a
  pull-out that met the ground at 5.8 m/s and α 5.7°.

**Why it is shorter than the study's 16.4 m.** Same throw, every approach
(`scripts/tower_compare.py --design 730 --height 1.8 --urans data/urans_flight/730_v1_throw0`):

| approach | distance | flight time | trim α | static margin |
|---|---|---|---|---|
| VLM + aeroelastic | 12.6 m | 3.67 s | 12.0° | |
| GP surrogate | 13.1 m | 3.60 s | 10.4° | |
| study fast model | 12.9 m | 3.83 s | 12.0° | |
| RANS-anchored (study data) | 16.4 m | 4.07 s | 8.7° | 6.7 % |
| RANS-anchored, CFD-consistent elastic shapes | **12.7 m** | **2.75 s** | 6.2° | 13 % |
| **URANS coupled** | **11.75 m** | **2.71 s** | (flies α 5.4–10.5°) | |

- The study's RANS cases deform the paper with the VLM loads, which over-deflect it (STRUCTURE_REVIEW.md §8).
  The static RANS ↔ structure iterations for 730 (`scripts/rans_static_fsi.py`, α 0/4/8/12°) lower Cm by
  0.005–0.024 and raise CL by 15 %: the trim moves from 8.7° to 6.2° and the margin doubles.
- The CFD-consistent table reproduces the URANS: same α history (within ~1° except at the phugoid peak), same
  speeds and 2.75 s vs 2.71 s flight time, distance +8 %.
- Trimmed at a lower α, the plane glides faster (4.8 vs 4.3 m/s) with a slightly better L/D (5.75 vs 5.37), but
  from a 1.8 m release the phugoid dive reaches the ground before the pull-out ends. The distance of a short throw
  is set by the phugoid, not by the glide ratio.
- The lateral modes on the CFD-consistent table are all damped (Dutch roll −1.5 1/s at 1.5 Hz, spiral −0.6 1/s),
  consistent with the URANS.

**Champion vs arrow on the same footing (standard throw, quasi-steady):**

| table | champion 730 | arrow 463 | ratio |
|---|---|---|---|
| RANS-anchored (study data) | 16.4 m | 9.5 m | 1.72 |
| CFD-consistent elastic shapes | 12.7 m | 7.7 m | 1.65 |

Both designs lose about 20–25 % with CFD-consistent shapes, so the ranking holds; the absolute distances of the
study are optimistic, by about 25 % from the elastic shapes plus 15–20 % from the wall functions
(docs/BL_TRANSITION.md). The arrow has no URANS flight on this throw; its tower-throw URANS (32.8 m) followed its
CFD-consistent table within a few %.

Video: `archive/human_in_the_loop/12_champion730_urans/tower_730_h1.8.mp4`
(half speed; `scripts/tower_video.py --design 730 --height 1.8 --speed 0.5 --urans data/urans_flight/730_v1_throw0 --archive ...`).

## Fifth flight: run 8's final champion 727 from the 10 m tower

Acceptance stage G re-checks the finalists on CFD-consistent elastic shapes (static RANS ↔ structure, see
LATERAL_STABILITY.md). That made lock design **727** the champion. On the study RANS it scored 14.60, 0.5 % behind 730. On the
CFD-consistent shapes it scored 14.10, 1.7 % ahead of 728 and 3.5 % ahead of 730. All finalists lie within 3.5 %,
so the order among them is not significant. 727 was thrown from the tower like the arrow in the third flight: 6.5 m/s, pitch 3°, 10 m, v1,
`data/urans_flight/727_v1_throw0_h10`. It took 1,291 chunks and 6.2 h of wall time. The CFD-identified added
mass was m_ww 1.53 g and I_qq 2.6e-6 kg m².

**Result: 62.9 m from the tower after 12.9 s** (`scripts/tower_compare.py --design 727 --height 10`):

| approach | distance | trim α | L/D at trim | steady glide V |
|---|---|---|---|---|
| VLM + aeroelastic | 48.4 m | 11.6° | 3.97 | 3.8 m/s |
| GP surrogate | 50.0 m | 9.9° | 4.37 | 4.1 m/s |
| study fast model (calibrated VLM) | 51.8 m | 11.6° | 4.24 | 3.7 m/s |
| RANS-anchored (study data) | 60.2 m | 9.2° | 5.32 | 4.3 m/s |
| RANS-anchored, CFD-consistent elastic shapes | 65.4 m | 5.4° | 6.03 | 5.1 m/s |
| **URANS coupled** | **62.9 m** | (glides at α 5.5°) | **6.0** (CL 0.172, CD 0.029) | **5.1 m/s** |

- The CFD-consistent table again reproduces the URANS. The phugoid has the same period and phase in α and V.
  The steady glide has the same α, V and L/D. The distance is 4 % longer, partly because the URANS path curves.
- Peak flex is 1.4 mm.
- The GP surrogate gives 21 % less than the URANS: no gated correction for Cm, so its trim is 4° too high.

**Lateral: stable, with a steady gentle turn.** The URANS plane settles at a bank of −1.6° (maximum 1.8°) and
sideslip −0.08°, turning left at ~2.9°/s. That gives a 37° heading change and 18.8 m sideways at landing.

The bank does not grow, which matches the linear modes on the CFD-consistent table: spiral −0.72 1/s, Dutch roll
−1.7 1/s at 1.5 Hz. A constant bank in a stable spiral needs a constant rolling moment. The launch RANS has
C_l ≈ 6·10⁻⁵ (Mx = 4.8e-6 N m), and its sign rolls the left wing down. A 0.08° sideslip balances it
(C_lβ ≈ −0.05/rad), and the coordinated-turn rate g·tanφ/V ≈ 3°/s matches the observed heading rate.

The cause is the mesh, not the design: snappyHexMesh does not produce an exactly mirror-symmetric mesh. A folded
sheet is orders of magnitude less symmetric, and real paper airplanes are trimmed straight by bending a trailing
edge. The quasi-steady flights use symmetrised tables, so they fly exactly straight.

**Champion vs arrow from the tower (URANS):** 62.9 m vs 32.8 m = **1.92**. On the CFD-consistent tables the ratio
is 65.4 vs 38.1 = 1.72. The arrow loses more in the URANS because of its growing roll oscillation (third flight).

**Chase video** (`scripts/chase_video.py --design 727 --height 10`):
`archive/human_in_the_loop/13_chase_tower/chase_727_h10.mp4`.
- Three panels, each with a camera 0.75 m behind its own true-scale airplane: surrogate (GP), RANS + aeroelastic
  (CFD-consistent table) and the fully coupled URANS.
- The URANS paper is coloured by its CFD surface Cp. The other approaches appear as ghosts.
- Side and plan views run underneath.

## Limitations

* The pressure solver ignores the uniform frame-acceleration term (exact for a zero-volume sheet) and the Euler
  term of the rotating frame (slow pitch accelerations).
* The structure is quasi-static and lags one chunk. Paper's first mode is 16–24 Hz, the flight dynamics are slower.
* Same mesh as the steady study: wall functions at y⁺ ≈ 10. A transition model (k-ω SST LM, available in v14)
  needs y⁺ ≈ 1 boundary-layer meshes on the baffles; that is the next CFD upgrade.
* No ground effect: the flight ends when the CG reaches the floor.

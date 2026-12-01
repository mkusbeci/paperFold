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

## Limitations

* The pressure solver ignores the uniform frame-acceleration term (exact for a zero-volume sheet) and the Euler
  term of the rotating frame (slow pitch accelerations).
* The structure is quasi-static and lags one chunk. Paper's first mode is 16–24 Hz, the flight dynamics are slower.
* Same mesh as the steady study: wall functions at y⁺ ≈ 10. A transition model (k-ω SST LM, available in v14)
  needs y⁺ ≈ 1 boundary-layer meshes on the baffles; that is the next CFD upgrade.
* No ground effect: the flight ends when the CG reaches the floor.

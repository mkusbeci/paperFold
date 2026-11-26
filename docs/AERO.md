# Low-fidelity aerodynamics (VLM)

Paper planes fly at Re ≈ 0.5–1.5·10⁵ (V = 3–8 m/s, l ≈ 0.25 m), α ≈ 5–15°, with sharp-edged low aspect
ratio wings (dart AR ≈ 1.1, Λ ≈ 67°) whose lift includes leading-edge vortex lift and stalls late
(≈ 30°) — see `initial_library/On_the_Aerodynamics_of_Paper_Airplanes.pdf` and the ANSYS-CFX study
(Ismail et al. 2021).

## Envelope surfaces (`aero/panels.py`)

Stacked layers are one lifting surface. Facets are grouped (union-find) when their planes agree within
**1°** and 1 mm and they touch; the union outline in an in-plane (ξ along the flow projection, η) frame
becomes a `Surface`. (A 4° tolerance used earlier silently merged small elevator deflections into the
wing — keep it small.)

## Lattice

Per surface: spanwise strips in η (blend of uniform and cosine spacing), each split chordwise between the
local LE and TE; vortex rings shifted ¼ panel aft, collocation at ¾. Trailing wakes from every TE ring,
straight along +x body axis (influence matrix independent of α/β → LU factorised once per geometry).
Free leading/side edges are flagged by testing whether an edge touches another surface.

## Solver (`aero/vlm.py`)

* BC: (U∞ − ω×r + u_ind)·n = 0 at collocation points.
* Forces: Kutta–Joukowski on every bound segment with the full local velocity → lift, induced drag,
  side force, moments (about the CG).
* **Suction analogy** (Polhamus/Lamar): on free leading and side edges the in-plane (suction) part of the
  segment force is rotated to the panel normal — sharp paper edges give vortex lift, not thrust.
* Friction: flat-plate laminar law ×`cf_factor` (1.6) on both sides of every panel.
* `velocity()` / `streamlines()` for flow visualisation (core-regularised Biot–Savart).
* Reference values: S = projected planform area (xy), b = span, c = S/b.

Validation: rectangular AR 6 CLα 4.25/rad (lifting surface theory ≈ 4.3–4.5), CDi = CL²/πAR within 1 %;
AR 1 delta CLα ≈ 1.36/rad, potential+vortex lift close to Polhamus (Kp ≈ 1.4, Kv ≈ 3.2 → vortex part
≈ 20 % low). Dart vs Ng et al.: CL 0.174, CD 0.037, L/D 4.7 at α = 10° (flight: CL 0.17, CD 0.04, L/D ≈ 5).

## Stall

VLM is attached-flow + vortex lift. `flight/aerotable.py` blends to a flat-plate normal-force model
(CN = 1.15 sin α at the planform centroid) beyond `stall_alpha(AR)` (≈ 30° for darts, 14° for AR 3.5).
The CFD correction (surrogate) refines the pre-stall range where data exists.

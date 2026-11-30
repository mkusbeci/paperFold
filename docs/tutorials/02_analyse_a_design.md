# Tutorial 2 – Analyse a design

Script: [`examples/02_analyse.py`](../../examples/02_analyse.py) · time: 10 minutes (~1 min run time)

Before flying anything, find out whether the design can glide at all: does it have a **stable trim** – an angle of
attack where the pitching moment is zero and a disturbance creates a restoring moment – and with how much margin?

## The models

* **Envelope surfaces → vortex lattice (VLM).** The folded sheet is reduced to its lifting surfaces (wings, keel,
  winglets; elevator flaps act as control surfaces), panelled and solved with a vortex-lattice method with
  leading-edge vortex lift and skin friction. Coefficients are about the centre of gravity.
* **Paper shell → modal aeroelasticity.** Paper bends. The sheet is a multi-layer elastic shell; its first modes
  are coupled linearly with the VLM, so the wings deflect under the air loads, and the *divergence speed* (where the
  twist runs away) is computed.
* **Aero table.** For the simulator, the elastic VLM is tabulated over angle of attack (−30…50°), sideslip and
  speed, corrected with the RANS calibration and blended to a flat-plate model after stall.

## In Python

```python
import numpy as np
from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic
from paperfold.aero.vlm import FlowCondition
from paperfold.flight.aerotable import build_table
from paperfold.geometry.designs import build
from paperfold.model import PaperPlane

plane = PaperPlane(build("champion"))
am = AeroelasticModel(plane)                    # surfaces, lattice, shell
modal = ModalAeroelastic(am, n_modes=8)         # elastic coupling
r = modal.solve(FlowCondition(V=5.0, alpha=8.0))
print(r.coeffs["CL"], r.coeffs["CD"], r.coeffs["Cm"], r.max_deflection)
print("divergence speed", modal.divergence_speed())     # inf = no divergence

tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                     speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
print(tab.trim(5.0, 2.0, 16.0))                 # {'alpha', 'CL', 'LD', 'sm', 'V_glide', ...} or None
print(tab.static_margin(8.0, 5.0))              # -dCm/dCL at 8 deg, fraction of the reference chord
```

* `tab.trim(V, a_lo, a_hi)` – the lowest statically stable trim (Cm = 0, dCm/dα < 0, CL > 0) in the range, or
  `None`. `tab.trims(V)` lists all of them.
* `sm` – the **static margin**: distance from the CG to the neutral point in reference chords. Positive = stable.
  The study requires ≥ 3 % at 5 and 6.5 m/s.
* `tab.meta["calib"]` – which RANS calibration the table carries.

## Result for three designs

```
arrow (preset):   S = 243 cm2, span 162 mm, wing deflection at 5 m/s 7.3 mm, no divergence
  V = 5.0 m/s: trims at alpha = 6.5 deg, CL 0.119, L/D 4.6, static margin 4.7 %
  V = 6.5 m/s: no stable trim between 2 and 16 deg (fails the study's stability rule)
study champion (lock): S = 189 cm2, span 180 mm, wing deflection 16.4 mm, no divergence
  V = 5.0 m/s: trims at alpha = 10.0 deg, CL 0.351, L/D 4.6, static margin 10.4 %
  V = 6.5 m/s: trims at alpha = 11.5 deg, CL 0.388, L/D 4.2, static margin 7.4 %
my dart:          S = 229 cm2, span 170 mm, wing deflection 11.1 mm, no divergence
  V = 5.0 m/s: trims at alpha = 5.2 deg, CL 0.085, L/D 3.9, static margin 17.7 %
  V = 6.5 m/s: trims at alpha = 5.6 deg, CL 0.094, L/D 4.6, static margin 15.7 %
```

![polars](../img/tut_polars.png)

How to read it:

* **Lift** grows linearly well past 10° on these low-aspect-ratio wings (vortex lift), so paper airplanes fly at
  higher angles than conventional wings.
* **Pitching moment**: a stable airplane has a *falling* Cm curve crossing zero. The arrow's margin shrinks at
  6.5 m/s because the elastic wings twist under load – the same paper is less stable at higher speed.
* **L/D ≈ 4–5** is typical for paper (thick, sharp-edged, low Reynolds number); the glide from 1.8 m is short, so the
  launch speed and the transition into the glide matter as much as L/D (tutorial 3).
* **Elevator** moves the Cm curve up (+ = trailing edge up) and the trim to higher α: a slower, steeper glide.
  Too much and the trim leaves the stable range.

## In the GUI

The **Aero & Aeroelastics** page shows the same polars (rigid, elastic, surrogate-corrected with ±2σ when a CFD
surrogate exists, plus RANS points of this exact design if there are any), the static margin, and in 3D the
pressure difference, streamlines and the CG / centre of pressure / neutral point markers for any α, β and speed.

**Next:** [Tutorial 3 – fly it](03_fly_it.md).

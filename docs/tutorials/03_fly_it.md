# Tutorial 3 – Fly it

Script: [`examples/03_fly.py`](../../examples/03_fly.py) · time: 10 minutes (~30 s run time)

A good glide ratio is not enough: a paper airplane is thrown fast from shoulder height and has to settle into its
glide within a metre or two. The 6-DOF simulator flies the whole throw.

## The simulator

Rigid-body 6-DOF equations (quaternions) with the aero table of tutorial 2, apparent (added) air mass, damping
derivatives, wind, updrafts and Dryden-like turbulence; the run ends when the airplane touches the floor. Every
flight is checked by an **energy audit**: without wind an airplane must not gain mechanical energy (a model error
once produced 33 m "flights" from 1.8 m – see the study report).

## In Python

```python
import numpy as np
from paperfold.flight.aerotable import build_table
from paperfold.flight.sim import FlightSim, Launch, Wind
from paperfold.geometry.designs import build
from paperfold.model import PaperPlane

plane = PaperPlane(build(my_dart))                    # my_dart from tutorial 1
tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                     speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
sim = FlightSim(tab)
out = sim.run(Launch(speed=6.5, pitch=3.0, height=1.8))                       # calm air
gust = sim.run(Launch(speed=6.5, pitch=3.0, height=1.8),
               Wind(gust_sigma=0.4, gust_length=3.0, seed=1))                  # light turbulence
print(out["stats"])
```

* `Launch(height, speed, pitch, gamma, bank, heading, pitch_rate)` – release height (m), speed (m/s), body pitch
  attitude (°), flight-path angle of the throw (°), bank, heading, pitch rate.
* `Wind(speed, direction, vertical, gust_sigma, gust_length, seed)` – mean wind (direction it blows *from*,
  relative to the launch heading: 0 = headwind, 180 = tailwind), updraft, turbulence rms and length scale, random
  seed (same seed = same gust field, so designs can be compared fairly).
* `out["stats"]` – `distance`, `flight_time`, `max_altitude`, `lateral_drift`, `glide_ratio_overall`,
  `max_alpha`, `loops`, `landed`, `energy_ok`, … ; `out["x"]`, `out["h"]`, `out["alpha"]`, `out["pitch"]`, … are
  the time histories (60 Hz).

## Result

```
6.5 m/s, 3 deg     distance 10.68 m, time aloft 1.96 s, max height 1.80 m, landed True, energy ok True
5 m/s, 0 deg       distance  6.63 m, time aloft 1.34 s, max height 1.80 m
8 m/s, 6 deg       distance 14.07 m, time aloft 2.57 s, max height 2.30 m
gusts sigma 0.4    distance 14.06 m, time aloft 2.42 s, max height 1.90 m, drift +0.02 m
1 m/s headwind     distance 10.91 m, time aloft 2.42 s, max height 1.97 m
```

![flights](../img/tut_flights.png)

The three throws are the study's standard set: a design that only works for one throw is not a good paper airplane.
Turbulence can help or hurt a single flight – that is why the study averages three gust fields.

## In the GUI

The **Flight** page flies the current design with the launch and weather sliders, shows the flight in 3D with
several cameras (the wings flex with the load), telemetry plots and the statistics, and can record the view (*rec*)
or render an MP4 on the server. Tick *fly on RANS data* to fly a design on its own RANS polar when the database has
one (the `champion` preset: 17.8 m on the standard throw, ~12.7 m on the fast model, which rates the classic arrow
about the same; on its RANS data the arrow flies 9.6 m).

**Next:** [Tutorial 4 – score and compare designs](04_score_and_compare.md).

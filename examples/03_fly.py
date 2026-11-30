"""Tutorial 3 – fly a design in the 6-DOF simulator: throws, wind and gusts.

    uv run python examples/03_fly.py

Writes examples/output/flights.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paperfold.flight.aerotable import build_table
from paperfold.flight.sim import FlightSim, Launch, Wind
from paperfold.geometry.designs import build
from paperfold.model import PaperPlane

OUT = Path(__file__).with_name("output")
OUT.mkdir(exist_ok=True)

my_dart = {"family": "classic", "nose_angle1": 42.0, "nose_angle2": 20.0, "nose_drop": 0.025,
           "keel_nose": 0.012, "keel_tail": 0.020, "dihedral": 4.0, "elevator": 8.0}

plane = PaperPlane(build(my_dart))
# aero table over alpha / beta / speed (elastic VLM, RANS calibration, stall model); takes ~10-20 s
tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                     speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
sim = FlightSim(tab)

cases = {
    # the study's three standard throws from 1.8 m (speed m/s, body pitch deg at release)
    "6.5 m/s, 3 deg": (Launch(speed=6.5, pitch=3.0, height=1.8), Wind()),
    "5 m/s, 0 deg": (Launch(speed=5.0, pitch=0.0, height=1.8), Wind()),
    "8 m/s, 6 deg": (Launch(speed=8.0, pitch=6.0, height=1.8), Wind()),
    # the same 6.5 m/s throw in light turbulence (sigma 0.4 m/s, length scale 3 m) and in a 1 m/s headwind
    "gusts sigma 0.4": (Launch(speed=6.5, pitch=3.0, height=1.8), Wind(gust_sigma=0.4, gust_length=3.0, seed=1)),
    "1 m/s headwind": (Launch(speed=6.5, pitch=3.0, height=1.8), Wind(speed=1.0, direction=0.0)),
}

fig, ax = plt.subplots(figsize=(10, 4))
for label, (launch, wind) in cases.items():
    out = sim.run(launch, wind)
    st = out["stats"]
    print(f"{label:18s} distance {st['distance']:5.2f} m, time aloft {st['flight_time']:4.2f} s, "
          f"max height {st['max_altitude']:.2f} m, drift {st['lateral_drift']:+.2f} m, "
          f"landed {st['landed']}, energy ok {st.get('energy_ok', True)}")
    ax.plot(out["x"], out["h"], label=f"{label}: {st['distance']:.1f} m")

ax.set(xlabel="distance [m]", ylabel="height [m]", title="my dart: side view of the flights")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "flights.png", dpi=120)
print("written", OUT / "flights.png")

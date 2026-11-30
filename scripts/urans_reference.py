"""Quasi-steady reference flights for the coupled URANS flight (same design, structural model and throw).

    uv run python scripts/urans_reference.py --design 591 --structure v1 [--throw 0]

Writes <out>/reference.json: the 6-DOF flight simulator (aero tables, 1 ms RK4) on
  * "anchored": the low-fidelity table shifted onto the design's steady RANS points (the study's RANS acceptance),
  * "lofi": the calibrated low-fidelity table alone.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--design", type=int, default=591)
ap.add_argument("--structure", default="v1")
ap.add_argument("--throw", type=int, default=0)
ap.add_argument("--out", default="")
a = ap.parse_args()
os.environ["PAPERFOLD_STRUCTURE"] = a.structure

from paperfold import study  # noqa: E402
from paperfold.flight.aerotable import build_table  # noqa: E402
from paperfold.flight.anchor import anchor_table, rans_points  # noqa: E402
from paperfold.flight.sim import FlightSim, Launch, SimOptions  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.surrogate import db  # noqa: E402

out = Path(a.out or ROOT / "data" / "urans_flight" / f"{a.design}_{a.structure}_throw{a.throw}")
params = db.get_design(a.design)["params"]
plane = PaperPlane.from_params(params)
res = {}
for kind in ("lofi", "anchored"):
    tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                         speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
    if kind == "anchored":
        anchor_table(tab, rans_points(a.design))
    r = FlightSim(tab).run(Launch(**study.THROWS[a.throw]), opts=SimOptions(out_hz=100.0))
    keep = ("t", "x", "y", "h", "pitch", "roll", "V", "alpha", "beta", "CL", "CD", "q")
    res[kind] = {k: [float(v) for v in r[k]] for k in keep if k in r}
    res[kind]["distance"] = float(r["stats"]["distance"])
    print(kind, "distance", round(r["stats"]["distance"], 2), "m, flight time", round(r["t"][-1], 2), "s")
(out / "reference.json").write_text(json.dumps(res))

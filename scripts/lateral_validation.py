"""Does the quasi-steady flight model reproduce the lateral departure of the coupled URANS flight?

    uv run python scripts/lateral_validation.py [--design 591] [--bank -1]

Same design, throw and RANS-anchored longitudinal table as the URANS reference flight; three lateral models:
  * "vlm":        the study's lateral derivatives (elastic VLM, no lateral calibration),
  * "calibrated": the VLM with the RANS lateral calibration (surrogate.calib, Cl_beta term),
  * "rans":       sideslip derivatives shifted onto the steady RANS +-5 deg runs (scripts/rans_lateral_check.py).
A small disturbance at release starts the asymmetric motion: by default a yaw rate of -10 deg/s, what the URANS flight
picked up in its first 0.1 s (its sideslip then grew almost linearly, i.e. a yaw kick, not a steady asymmetry: the
steady RANS at beta = 0 has |Cn| ~ 1e-5).
Also lists the linear lateral modes of each table. Writes <flight dir>/lateral_validation.json and a comparison plot
to the archive folder 09_lateral_stability.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--design", type=int, default=591)
ap.add_argument("--bank", type=float, default=0.0)
ap.add_argument("--yaw-rate", type=float, default=-10.0, help="deg/s at release: the URANS flight picked up about "
                "-10 deg/s of yaw rate in its first 0.1 s from asymmetric unsteady moments (<= 50 uN m)")
ap.add_argument("--flight-dir", default=str(ROOT / "data" / "urans_flight" / "591_v1_throw0"))
ap.add_argument("--lateral", default=str(ROOT / "data" / "urans_dev" / "lateral" / "591_v1" / "lateral.json"))
ap.add_argument("--plot", default=r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\09_lateral_stability")
a = ap.parse_args()

from paperfold import study  # noqa: E402
from paperfold.flight.aerotable import build_table  # noqa: E402
from paperfold.flight.anchor import anchor_lateral, anchor_table, rans_points  # noqa: E402
from paperfold.flight.sim import FlightSim, Launch, SimOptions  # noqa: E402
from paperfold.flight.stability import modes  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.surrogate import calib, db  # noqa: E402

params = db.get_design(a.design)["params"]
plane = PaperPlane.from_params(params)
lat = json.loads(Path(a.lateral).read_text())
rans_der = {float(lat["alpha"]): {f"{k}_beta": v for k, v in lat["rans_derivatives_per_rad"].items()}}
cal = calib.load_active()
fd = Path(a.flight_dir)
res = {}
for kind in ("vlm", "calibrated", "rans"):
    c = dict(cal, lat=[0.0, 0.0]) if kind != "calibrated" else cal
    tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                         speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8, calib=c)
    anchor_table(tab, rans_points(a.design))
    if kind == "rans":
        anchor_lateral(tab, rans_der, V=float(lat["V"]))
    sim = FlightSim(tab)
    m = modes(sim)
    r = sim.run(Launch(**study.THROWS[0], bank=a.bank, yaw_rate=a.yaw_rate), opts=SimOptions(out_hz=100.0))
    keep = ("t", "x", "y", "h", "pitch", "roll", "yaw", "V", "alpha", "beta")
    res[kind] = {k: [float(v) for v in r[k]] for k in keep}
    res[kind]["stats"] = r["stats"]
    res[kind]["modes"] = {k: m[k] for k in ("lat", "lat_eig", "lat_t2", "derivatives", "trim")} if m else None
    st = r["stats"]
    print(f"{kind:10s} landing {st['distance']:5.2f} m (x {r['x'][-1]:5.2f}, y {r['y'][-1]:+5.2f}) at {r['t'][-1]:.2f} s, "
          f"heading {r['yaw'][-1]:+7.1f} deg, max |roll| {np.max(np.abs(r['roll'])):5.1f}, max |beta| "
          f"{np.max(np.abs(r['beta'])):4.1f};  lateral modes {np.round(m['lat_eig'], 2).tolist() if m else None}, "
          f"Cl_beta {m['derivatives']['Cl_beta']:+.3f} Cn_beta {m['derivatives']['Cn_beta']:+.4f}", flush=True)
fl = json.loads((fd / "flight.json").read_text())["records"]
U = {k: [e[k] for e in fl] for k in ("t", "x", "y", "h", "roll", "yaw", "beta", "pitch")}
res["urans"] = U
print(f"URANS      landing {np.hypot(U['x'][-1], U['y'][-1]):5.2f} m (x {U['x'][-1]:5.2f}, y {U['y'][-1]:+5.2f}) at "
      f"{U['t'][-1]:.2f} s, heading {U['yaw'][-1]:+7.1f}, max |roll| {np.max(np.abs(U['roll'])):5.1f}, max |beta| "
      f"{np.max(np.abs(U['beta'])):4.1f}")
(fd / "lateral_validation.json").write_text(json.dumps(res, default=float))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
col = {"urans": "k", "vlm": "tab:blue", "calibrated": "tab:orange", "rans": "tab:green"}
lab = {"urans": "URANS + aeroelastic (coupled)", "vlm": "quasi-steady, study lateral model (VLM)",
       "calibrated": "quasi-steady, RANS-calibrated lateral model", "rans": "quasi-steady, RANS sideslip derivatives"}
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
for k in ("vlm", "calibrated", "rans", "urans"):
    d = res[k]
    lw = 2.6 if k == "urans" else 1.6
    ax[0, 0].plot(d["x"], d["y"], color=col[k], lw=lw, label=lab[k])
    ax[0, 1].plot(d["t"], d["beta"], color=col[k], lw=lw)
    ax[1, 0].plot(d["t"], d["roll"], color=col[k], lw=lw)
    ax[1, 1].plot(d["t"], np.degrees(np.unwrap(np.radians(d["yaw"]))), color=col[k], lw=lw)
ax[0, 0].set(xlabel="forward x (m)", ylabel="sideways y (m, + right)", title="plan view (launch at 0, 0)")
ax[0, 0].set_aspect("equal", adjustable="datalim")
ax[0, 1].set(xlabel="t (s)", ylabel="sideslip beta (deg)", title="sideslip")
ax[1, 0].set(xlabel="t (s)", ylabel="bank (deg)", title="bank angle")
ax[1, 1].set(xlabel="t (s)", ylabel="heading (deg)", title="heading")
for x_ in ax.flat:
    x_.grid(alpha=0.3)
ax[0, 0].legend(fontsize=9, loc="best")
fig.suptitle(f"Champion {a.design}, standard throw, disturbance at release: yaw rate {a.yaw_rate:+.0f} deg/s, bank "
             f"{a.bank:+.0f} deg - lateral models vs the coupled URANS flight", fontsize=12)
fig.tight_layout()
out = Path(a.plot)
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "lateral_validation.png", dpi=130)
print("plot", out / "lateral_validation.png")

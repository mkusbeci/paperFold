"""Tutorial 2 – analyse a design: polars, trim, static margin, wing bending, aeroelastic divergence.

    uv run python examples/02_analyse.py

Writes examples/output/polars.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic
from paperfold.aero.vlm import FlowCondition
from paperfold.flight.aerotable import build_table
from paperfold.geometry.designs import build
from paperfold.model import PaperPlane

OUT = Path(__file__).with_name("output")
OUT.mkdir(exist_ok=True)

designs = {
    "arrow (preset)": "arrow",
    "study champion (lock)": "champion",
    "my dart": {"family": "classic", "nose_angle1": 42.0, "nose_angle2": 20.0, "nose_drop": 0.025,
                "keel_nose": 0.012, "keel_tail": 0.020, "dihedral": 4.0, "elevator": 8.0},
}

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for label, p in designs.items():
    plane = PaperPlane(build(p))

    # --- 1. vortex lattice on the elastic paper (modal static aeroelasticity) ------------------------------------
    am = AeroelasticModel(plane)                 # envelope surfaces -> vortex lattice + paper shell model
    modal = ModalAeroelastic(am, n_modes=8)      # linear modal coupling: the wings bend under load
    alphas = np.arange(-4, 21, 2.0)
    res = [modal.solve(FlowCondition(V=5.0, alpha=float(a))) for a in alphas]
    CL = np.array([r.coeffs["CL"] for r in res])
    CD = np.array([r.coeffs["CD"] for r in res])
    Cm = np.array([r.coeffs["Cm"] for r in res])    # about the centre of gravity, + = nose up
    defl = max(r.max_deflection for r in res)
    v_div = modal.divergence_speed()
    print(f"\n{label}: S = {am.rigid.S * 1e4:.0f} cm2, span {am.rigid.b * 1e3:.0f} mm, "
          f"max. wing deflection at 5 m/s {defl * 1e3:.1f} mm, divergence speed "
          + (f"{v_div:.1f} m/s" if np.isfinite(v_div) else "none"))

    # --- 2. the aero table the flight simulator uses (also RANS-calibrated, stall model) -------------------------
    tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                         speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
    for V in (5.0, 6.5):
        t = tab.trim(V, 2.0, 16.0)           # stable trim: Cm = 0 with dCm/dalpha < 0 and CL > 0
        if t is None:
            print(f"  V = {V} m/s: no stable trim between 2 and 16 deg (fails the study's stability rule)")
        else:
            print(f"  V = {V} m/s: trims at alpha = {t['alpha']:.1f} deg, CL {t['CL']:.3f}, L/D {t['LD']:.1f}, "
                  f"static margin {100 * t['sm']:.1f} % of the chord (study rule: >= 3 %)")
    print("  calibration:", tab.meta.get("calib") or "none")

    axs[0].plot(alphas, CL, marker="o", label=label)
    axs[1].plot(CD, CL, marker="o", label=label)
    axs[2].plot(alphas, Cm, marker="o", label=label)

axs[0].set(xlabel="alpha [deg]", ylabel="CL", title="lift")
axs[1].set(xlabel="CD", ylabel="CL", title="drag polar")
axs[2].set(xlabel="alpha [deg]", ylabel="Cm about the CG", title="pitching moment (falling = stable)")
axs[2].axhline(0, color="grey", lw=0.8)
for ax in axs:
    ax.grid(alpha=0.3)
axs[0].legend()
fig.tight_layout()
fig.savefig(OUT / "polars.png", dpi=120)
print("\nwritten", OUT / "polars.png")

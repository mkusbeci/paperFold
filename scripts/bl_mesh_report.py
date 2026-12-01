"""Figures for the boundary-layer mesh / transition-model study (scripts/bl_mesh_study.py results).

    uv run python scripts/bl_mesh_report.py [--designs 463 591]

Per design: CL(alpha), drag polar and Cm(alpha) for the study mesh with wall functions (wf_sst), the refined
near-wall mesh with SST (bl_sst) and with the gamma-ReTheta transition model (bl_lm). The arrow (463) is shown with the
water-tunnel lift curve and the flight-test L/D of a paper dart (Ng et al. 2009; a similar, not identical dart).
Output: OneDrive archive/human_in_the_loop/10_bl_transition/bl_transition_<design>.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\10_bl_transition")
STY = {"wf_sst": ("study mesh, SST + wall functions (y+ ~ 10)", "tab:blue", "o-"),
       "bl_sst": ("near-wall refined, SST (y+ ~ 1)", "tab:orange", "s-"),
       "bl_lm": ("near-wall refined, SST-LM transition (y+ ~ 1)", "tab:green", "^-"),
       "bl_lam": ("near-wall refined, laminar", "tab:gray", "v--")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", type=int, nargs="+", default=[463, 591])
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ng = json.loads((ROOT / "data" / "cfd_bl" / "reference" / "ng2009_dart.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for did in a.designs:
        rf = ROOT / "data" / "cfd_bl" / str(did) / "results.json"
        if not rf.exists():
            continue
        res = json.loads(rf.read_text())
        bl_alphas = sorted({float(k) for v in ("bl_sst", "bl_lm") for k in res.get(v, {}) if res[v][k].get("CL")})
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))
        for var, (lab, col, mk) in STY.items():
            if var not in res:
                continue
            pts = sorted((float(k), e) for k, e in res[var].items() if e.get("CL") is not None
                         and (var != "wf_sst" or not bl_alphas or min(bl_alphas) - 4.1 <= float(k) <= max(bl_alphas) + 4.1))
            if not pts:
                continue
            al = np.array([p[0] for p in pts])
            CL = np.array([p[1]["CL"] for p in pts])
            CD = np.array([p[1]["CD"] for p in pts])
            Cm = np.array([p[1]["Cm"] for p in pts])
            ax[0].plot(al, CL, mk, color=col, label=lab)
            ax[1].plot(CD, CL, mk, color=col, label=lab)
            ax[2].plot(al, Cm, mk, color=col, label=lab)
        if did == 463:
            w = np.array(ng["water_tunnel_CL_vs_alpha"])
            m = w[:, 0] <= 20
            ax[0].plot(w[m, 0], w[m, 1], "k*", ms=9, label="paper dart, water tunnel (Ng et al. 2009)")
            ft = ng["flight_tests"]
            ax[1].add_patch(plt.Rectangle((ft["CD_range"][0], ft["CL_range"][0]), ft["CD_range"][1] - ft["CD_range"][0],
                                          ft["CL_range"][1] - ft["CL_range"][0], color="k", alpha=0.12,
                                          label="paper darts, flight tests (Ng et al.)"))
            cd = np.linspace(0.005, 0.12, 50)
            for ld in ft["LD_range"]:
                ax[1].plot(cd, ld * cd, "k:", lw=0.8)
            ax[1].text(0.06, 0.06 * ft["LD_range"][1] + 0.01, "L/D 4.5-5.7 (flight tests)", fontsize=9)
        ax[0].set(xlabel="alpha (deg)", ylabel="CL", title="lift")
        ax[1].set(xlabel="CD", ylabel="CL", title="drag polar")
        ax[2].set(xlabel="alpha (deg)", ylabel="Cm (about the CG)", title="pitching moment")
        for x in ax:
            x.grid(alpha=0.3)
        ax[0].legend(fontsize=8.5, loc="upper left")
        ax[1].set_xlim(0, None)
        name = "arrow (design 463)" if did == 463 else f"champion of run 7 (design {did})" if did == 591 else f"design {did}"
        fig.suptitle(f"Near-wall resolution and transition model, {name}, V = 5 m/s (Re ~ 1e5)", fontsize=13)
        fig.tight_layout()
        fig.savefig(OUT / f"bl_transition_{did}.png", dpi=125)
        plt.close(fig)
        print("wrote", OUT / f"bl_transition_{did}.png")


if __name__ == "__main__":
    main()

"""10 m tower throw: the same design and release flown with every modelling approach of the project.

    uv run python scripts/tower_compare.py --design 463 [--height 10] [--urans data/urans_flight/463_v1_throw0_h10]

Quasi-steady 6-DOF flights (FlightSim, 1 ms RK4, all with the modal static aeroelastic deformation of the paper):
  vlm         VLM + modal aeroelastics, no RANS information ("VLM coupled")
  gp          VLM + the GP surrogate correction (RANS - VLM, quality-gated per coefficient)  ("surrogate")
  calibrated  VLM + the physics-structured RANS calibration (lift slope, Cl_beta): the study's fast model
  rans        table anchored on the design's own steady RANS sweep (study mesh, wall functions) and, if available,
              its RANS sideslip derivatives ("RANS coupled": the RANS shapes are aeroelastic VLM-load shapes)
  rans_bl     anchored on the near-wall resolved RANS polar (scripts/bl_mesh_study.py), if available
plus the coupled URANS + aeroelastic + 6-DOF flight (scripts/urans_flight.py --height 10) when its flight.json exists.
Writes data/tower/<design>_h<height>/tower.json and the comparison figure to the archive (11_tower_throw).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\11_tower_throw")
LABEL = {"vlm": "VLM + aeroelastic (no RANS)", "gp": "GP surrogate (VLM + learned RANS correction)",
         "calibrated": "study fast model (RANS-calibrated VLM)", "rans": "RANS-anchored (study mesh)",
         "rans_bl": "RANS-anchored (near-wall resolved)", "rans_fsi": "RANS-anchored, CFD-consistent elastic shapes", "urans": "URANS + aeroelastic + 6-DOF (coupled)"}
COLOR = {"vlm": "#8c8c8c", "gp": "#b07aa1", "calibrated": "#59a14f", "rans": "#4e79a7", "rans_bl": "#76b7b2", "rans_fsi": "#e15759",
         "urans": "#f28e2b"}


def tables(design: int):
    from paperfold.flight.aerotable import build_table
    from paperfold.flight.anchor import anchor_lateral, anchor_table, rans_lateral, rans_points
    from paperfold.geometry.designs import build
    from paperfold.model import PaperPlane
    from paperfold.surrogate import calib, db
    from paperfold.surrogate import pipeline as pl
    from paperfold.web.services import full_params
    p = full_params(db.get_design(design)["params"])
    plane = PaperPlane(build(p))
    kw = dict(alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
              speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
    out, notes = {}, {}
    out["vlm"], _ = build_table(plane, calib=None, **kw)
    model, info = pl.load_model("gp")
    if model is not None:
        t, _ = build_table(plane, calib=None, **kw)
        dC, _ = pl.correction_grid(model, p, t.alpha, t.beta, t.V)
        t.add_correction(dC, f"gp#{info['id']}")
        out["gp"] = t
        notes["gp"] = {"model": info["id"], "n": info.get("n"), "gate": model.gate.tolist()}
    out["calibrated"], _ = build_table(plane, calib="active", **kw)
    notes["calibrated"] = {"version": (calib.load_active() or {}).get("version")}
    pts = rans_points(design)
    if len(pts) >= 3:
        t, _ = build_table(plane, calib="active", **kw)
        anchor_table(t, pts)
        lat = rans_lateral(design)
        if lat:
            anchor_lateral(t, lat)
        out["rans"] = t
        notes["rans"] = {"alphas": sorted(pts), "lateral_alphas": sorted(lat)}
    # RANS on CFD-consistent elastic shapes (static fluid-structure iteration, scripts/rans_static_fsi.py)
    fsi = {}
    for f in sorted((ROOT / "data" / "urans_dev" / "static_fsi").glob(f"{design}_v1_a*_V5/fsi.json")):
        h = json.loads(f.read_text())
        if h and "CX" in h[-1]:
            fsi[float(f.parent.name.split("_a")[1].split("_V")[0])] = h[-1]
    if len(fsi) >= 3:
        t, _ = build_table(plane, calib="active", **kw)
        anchor_table(t, fsi)
        if pts and rans_lateral(design):
            anchor_lateral(t, rans_lateral(design))
        out["rans_fsi"] = t
        notes["rans_fsi"] = {"alphas": sorted(fsi)}
    rf = ROOT / "data" / "cfd_bl" / str(design) / "results.json"
    if rf.exists():
        res = json.loads(rf.read_text())
        bl = {float(k): e for k, e in res.get("bl_lm", {}).items() if e.get("CL") is not None}
        if len(bl) >= 3:
            t, _ = build_table(plane, calib="active", **kw)
            anchor_table(t, bl)
            if pts and rans_lateral(design):
                anchor_lateral(t, rans_lateral(design))
            out["rans_bl"] = t
            notes["rans_bl"] = {"alphas": sorted(bl)}
    return out, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=463)
    ap.add_argument("--height", type=float, default=10.0)
    ap.add_argument("--throw", type=int, default=0)
    ap.add_argument("--urans", default="")
    ap.add_argument("--archive", default=str(OUT), help="folder for the comparison figure")
    a = ap.parse_args()
    from paperfold import study
    from paperfold.flight.sim import FlightSim, Launch, SimOptions
    from paperfold.flight.stability import modes
    th = dict(study.THROWS[a.throw], height=a.height)
    tabs, notes = tables(a.design)
    res = {}
    for k, t in tabs.items():
        sim = FlightSim(t)
        r = sim.run(Launch(**th), opts=SimOptions(out_hz=50.0, t_max=40.0))
        m = modes(sim)
        tr = t.trim(5.0, 0.0, 25.0)
        keep = ("t", "x", "y", "h", "V", "alpha", "beta", "pitch", "roll", "yaw", "CL", "CD")
        res[k] = {q: [float(v) for v in r[q]] for q in keep}
        st = r["stats"]
        res[k]["stats"] = {q: st[q] for q in ("distance", "flight_time", "max_altitude", "glide_ratio_late", "lateral_drift")}
        res[k]["trim"] = tr and {q: tr[q] for q in ("alpha", "CL", "LD", "V_glide", "sm")}
        res[k]["glide"] = m and m["trim"]
        res[k]["note"] = notes.get(k)
        if m:
            ev = np.array([complex(re, im) for re, im in m["lat_eig"]])
            osc = ev[np.abs(ev.imag) > 1e-6]
            res[k]["lateral"] = {"max_real": float(m["lat_max_real"]), "t2": m["lat_t2"] and float(m["lat_t2"]),
                                 "glide_V": float(m["trim"]["V"]), "glide_alpha": float(m["trim"]["alpha"]),
                                 "dutch_roll": [float(osc[0].real), float(abs(osc[0].imag))] if len(osc) else None,
                                 "eig": [[float(e.real), float(e.imag)] for e in ev]}
            print(f"           lateral at steady glide: max Re {m['lat_max_real']:+.2f} 1/s, T2 {m['lat_t2']}, "
                  f"oscillatory {[(round(e.real, 2), round(abs(e.imag) / 6.2832, 2)) for e in osc[::2]]} (1/s, Hz)")
        print(f"{k:10s} {st['distance']:6.2f} m in {st['flight_time']:5.2f} s, glide ratio (2nd half) "
              f"{st['glide_ratio_late'] or float('nan'):.2f}, trim {tr and round(tr['alpha'], 2)} deg L/D "
              f"{tr and round(tr['LD'], 2)}, steady glide V {m and round(m['trim']['V'], 2)} m/s", flush=True)
    ud = Path(a.urans) if a.urans else ROOT / "data" / "urans_flight" / f"{a.design}_v1_throw{a.throw}_h{a.height:g}"
    if (ud / "flight.json").exists():
        R = json.loads((ud / "flight.json").read_text())["records"]
        res["urans"] = {q: [0.0 if q in ("t", "x", "y") else (a.height if q == "h" else float(R[0][q]))] +
                        [float(e[q]) for e in R] for q in ("t", "x", "y", "h", "V", "alpha", "beta", "pitch", "roll", "yaw", "CL", "CD")}
        e = R[-1]
        res["urans"]["stats"] = {"distance": float(np.hypot(e["x"], e["y"])), "flight_time": e["t"],
                                 "landed": e["h"] <= 0.0}
        print(f"urans      {res['urans']['stats']['distance']:6.2f} m at t = {e['t']:.2f} s "
              f"({'landed' if e['h'] <= 0 else 'in flight, h = %.2f m' % e['h']})")
    od = ROOT / "data" / "tower" / f"{a.design}_h{a.height:g}"
    od.mkdir(parents=True, exist_ok=True)
    (od / "tower.json").write_text(json.dumps(res, default=float))
    plot(res, a, od)


def plot(res, a, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for k in ("vlm", "gp", "calibrated", "rans", "rans_fsi", "rans_bl", "urans"):
        if k not in res:
            continue
        d = res[k]
        lw = 2.8 if k == "urans" else 1.7
        lab = f"{LABEL[k]}: {d['stats']['distance']:.1f} m"
        ax[0, 0].plot(d["x"], d["h"], color=COLOR[k], lw=lw, label=lab)
        ax[0, 1].plot(d["t"], d["V"], color=COLOR[k], lw=lw)
        ax[1, 0].plot(d["t"], d["alpha"], color=COLOR[k], lw=lw)
        ax[1, 1].plot(d["x"], d["y"], color=COLOR[k], lw=lw)
    ax[0, 0].set(xlabel="forward distance (m)", ylabel="height (m)", title=f"side view, release at {a.height:g} m")
    ax[0, 1].set(xlabel="t (s)", ylabel="airspeed (m/s)", title="airspeed")
    ax[1, 0].set(xlabel="t (s)", ylabel="alpha (deg)", title="angle of attack")
    ax[1, 1].set(xlabel="forward distance (m)", ylabel="sideways (m)", title="plan view")
    ax[1, 1].set_aspect("equal", adjustable="datalim")
    for x in ax.flat:
        x.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=9)
    fig.suptitle(f"Tower throw of design {a.design}: one design, one release, {sum(k in res for k in LABEL)} modelling approaches", fontsize=13)
    fig.tight_layout()
    arch = Path(a.archive)
    arch.mkdir(parents=True, exist_ok=True)
    fig.savefig(arch / f"tower_{a.design}_h{a.height:g}.png", dpi=125)
    fig.savefig(od / f"tower_{a.design}_h{a.height:g}.png", dpi=110)
    print("plot", arch / f"tower_{a.design}_h{a.height:g}.png")


if __name__ == "__main__":
    main()

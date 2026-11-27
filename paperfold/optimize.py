"""Design optimisation: maximise the trimmed glide ratio of the classic family.

Objective (per design):
  * elastic VLM (modal static aeroelasticity) + surrogate correction (if a model exists)
  * pitch trim at V = 5 m/s: Cm(alpha) = 0 with dCm/dalpha < 0
  * score = L/D at trim, penalised if the static margin < `min_margin` or no trim exists
Search: Latin hypercube exploration followed by a shrinking-radius local search around the
incumbent (derivative free; every evaluation is a full fold + mesh + modal analysis, ~5-10 s).
History is written to data/optim/<name>.json for the GUI / promo video.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .aero.aeroelastic import AeroelasticModel, ModalAeroelastic
from .aero.vlm import RHO, FlowCondition
from .geometry.designs import PARAM_SPACE, PRESETS, build, default_params
from .model import PaperPlane

VARS = ["nose_angle1", "nose_angle2", "nose_drop", "keel_nose", "keel_tail", "dihedral", "elevator"]
OUT = Path(__file__).resolve().parents[1] / "data" / "optim"


def evaluate(params: dict, V: float = 5.0, model=None, min_margin: float = 0.02) -> dict:
    t0 = time.time()
    try:
        plane = PaperPlane(build(params))
        if plane.pose.unreached:
            return {"score": -10.0, "ok": False, "why": "fold failed"}
        am = AeroelasticModel(plane)
        mm = ModalAeroelastic(am, n_modes=8)
    except Exception as e:
        return {"score": -10.0, "ok": False, "why": str(e)[:80]}
    al = np.arange(-2.0, 24.01, 1.0)
    CL, CD, Cm = [], [], []
    for a in al:
        c = mm.solve(FlowCondition(V=V, alpha=a)).coeffs
        cl, cd, cm = c["CL"], c["CD"], c["Cm"]
        if model is not None:
            from .surrogate.pipeline import predict_delta
            mu, _ = predict_delta(model, params, float(a), 0.0, V)
            ar = np.radians(a)
            cl += mu[0] * np.sin(ar) - mu[2] * np.cos(ar)
            cd += -(mu[0] * np.cos(ar) + mu[2] * np.sin(ar))
            cm += mu[4]
        CL.append(cl); CD.append(cd); Cm.append(cm)
    CL, CD, Cm = map(np.array, (CL, CD, Cm))
    sel = (al >= 2) & (al <= 14)
    margin = float(-np.polyfit(CL[sel], Cm[sel], 1)[0])
    idx = np.where((Cm[:-1] > 0) & (Cm[1:] <= 0))[0]
    out = {"margin": margin, "mass": plane.mass, "S": am.rigid.S, "seconds": time.time() - t0, "ok": True}
    if not len(idx):
        out.update(score=-1.0 + 0.1 * np.tanh(margin * 10), why="no trim")
        return out
    i = idx[0]
    f = Cm[i] / (Cm[i] - Cm[i + 1])
    cl = CL[i] + f * (CL[i + 1] - CL[i])
    cd = CD[i] + f * (CD[i + 1] - CD[i])
    ld = cl / cd if cd > 0 else 0.0
    vg = float(np.sqrt(2 * plane.mass * 9.81 / (RHO * am.rigid.S * max(cl, 1e-3))))
    score = ld - 20.0 * max(0.0, min_margin - margin) - 0.5 * max(0.0, vg - 8.0)
    out.update(score=float(score), LD=float(ld), alpha=float(al[i] + f), CL=float(cl), V_glide=vg)
    return out


LAUNCH = {"speed": 6.5, "pitch": 3.0, "height": 1.8}


def evaluate_flight(params: dict, model_ok: bool = True) -> dict:
    """Distance of a standard indoor throw (6.5 m/s, 3 deg, 1.8 m) from a 6-DOF simulation."""
    t0 = time.time()
    try:
        from .flight.aerotable import build_table
        from .flight.sim import FlightSim, Launch
        plane = PaperPlane(build(params))
        if plane.pose.unreached:
            return {"score": 0.0, "ok": False, "why": "fold failed"}
        tab, _ = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                             speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
        if model_ok:
            from .surrogate.pipeline import correction_grid, load_model
            model, _ = load_model("gp")
            if model is not None and float(np.sum(model.gate)) > 0:
                dC, _ = correction_grid(model, params, tab.alpha, tab.beta, tab.V)
                tab.add_correction(dC)
        out = FlightSim(tab).run(Launch(**LAUNCH))
        st = out["stats"]
        trim = tab.trim(5.0) or {}
        valid = st["landed"] and not st.get("diverged") and np.isfinite(st["distance"]) and st["distance"] < 50.0
        return {"score": float(st["distance"]) if valid else 0.0, "valid": bool(valid), "ok": True, "LD": trim.get("LD") or 0.0, "alpha": trim.get("alpha") or 0.0,
                "margin": 0.0, "flight_time": st["flight_time"], "distance": st["distance"], "mass": plane.mass,
                "seconds": time.time() - t0}
    except Exception as e:
        return {"score": 0.0, "ok": False, "why": str(e)[:80]}


def optimise(name: str = "glide", n_explore: int = 16, n_local: int = 24, seed: int = 0, start: str = "arrow",
             use_surrogate: bool = True, progress=None, objective: str = "glide") -> dict:
    rng = np.random.default_rng(seed)
    model = None
    if use_surrogate:
        try:
            from .surrogate.pipeline import load_model
            model, _ = load_model("gp")
            if model is not None and float(np.sum(model.gate)) == 0:
                model = None              # immature surrogate: fails the CV quality gate
        except Exception:
            model = None
    base = dict(default_params(), **PRESETS[start])
    lo = np.array([PARAM_SPACE[k][0] for k in VARS])
    hi = np.array([PARAM_SPACE[k][1] for k in VARS])
    hi[VARS.index("elevator")] = 12.0
    lo[VARS.index("elevator")] = -2.0

    def to_params(x):
        p = dict(base)
        for k, v in zip(VARS, x):
            p[k] = float(v)
        p["keel_tail"] = max(p["keel_tail"], p["keel_nose"])
        p["nose_angle2"] = min(p["nose_angle2"], p["nose_angle1"] - 3.0) if p["nose_angle2"] > 0.5 else 0.0
        return p

    hist = []
    total = 1 + n_explore + n_local

    def run(x, phase):
        p = to_params(x)
        r = evaluate(p, model=model) if objective == "glide" else evaluate_flight(p, use_surrogate)
        hist.append({"x": list(map(float, x)), "params": p, "phase": phase, **r})
        if progress:
            progress(len(hist) / total, f"{phase} {len(hist)}: score {r['score']:.2f}")
        return r["score"]

    x0 = np.array([base[k] for k in VARS])
    best_x, best = x0, run(x0, "start")
    u = (np.argsort(rng.random((n_explore, len(VARS))), axis=0) + rng.random((n_explore, len(VARS)))) / n_explore
    for x in lo + u * (hi - lo):
        s = run(x, "explore")
        if s > best:
            best, best_x = s, x
    radius = 0.25
    for k in range(n_local):
        x = np.clip(best_x + rng.normal(scale=radius, size=len(VARS)) * (hi - lo), lo, hi)
        s = run(x, "local")
        if s > best:
            best, best_x = s, x
        else:
            radius = max(0.04, radius * 0.88)
    res = {"name": name, "vars": VARS, "best": to_params(best_x), "best_score": best, "history": hist,
           "surrogate": model is not None and float(np.sum(getattr(model, "gate", 0))) > 0, "start": start,
           "objective": objective, "created": time.time()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    import sys
    obj = sys.argv[1] if len(sys.argv) > 1 else "distance"
    r = optimise(name=obj, objective=obj, progress=lambda f, m: print(f"{f*100:5.1f}% {m}", flush=True))
    print("best", r["best_score"], {k: round(v, 4) for k, v in r["best"].items()})

"""Surrogate training workflow: sample -> low-fidelity -> CFD -> dataset -> train -> active learning.

Typical use (also driven from the GUI "Train" page and ``scripts/train_loop.py``)::

    from paperfold.surrogate import pipeline as pl
    pl.initial_batch(n_designs=12, per_design=3)     # Latin hypercube, queued runs
    pl.run_queue(parallel=2, procs=12)               # OpenFOAM in WSL
    pl.train("gp")                                   # fit + 5-fold CV, stored in the DB
    pl.propose(8)                                    # active learning: next CFD cases
    pl.run_queue(...); pl.train("gp") ...            # iterate

Multi-fidelity target: for every run the paper shape is first deformed by
the modal static aeroelastic model at (alpha, V); the *same* deformed lattice
is evaluated by the VLM (low fidelity) and meshed for RANS (high fidelity).
The surrogate learns  dC = C_RANS - C_VLM  as a function of design and flow.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
from pathlib import Path

import numpy as np

from ..aero.aeroelastic import AeroelasticModel, ModalAeroelastic
from ..aero.vlm import RHO, VLM, FlowCondition
from ..cfd import openfoam as of
from ..flight.aerotable import body_coeffs
from ..geometry.designs import PARAM_SPACE, PRESETS, build, default_params
from ..model import structure_model, PaperPlane
from . import db
from .models import FEATURES, PARAM_KEYS, TARGETS, cross_validate, encode, encode_for, make, mirror

CFD_DIR = Path(__import__("os").environ.get("PAPERFOLD_CFD_DIR") or db.DATA / "cfd")   # override: isolated runs
MODEL_DIR = db.DATA / "models"

# parameters held fixed during training (cosmetic / not aerodynamically independent)
FIXED = {"gsm": 80.0}


# --------------------------------------------------------------------------- sampling
def lhs(n: int, d: int, rng) -> np.ndarray:
    u = (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n
    return u


def sample_designs(n: int, seed: int = 0, around_presets: float = 0.35) -> list[dict]:
    """LHS over the design space, a share of samples perturbed around the presets."""
    rng = np.random.default_rng(seed)
    keys = [k for k in PARAM_KEYS if k not in FIXED]
    U = lhs(n, len(keys), rng)
    out = []
    presets = list(PRESETS.values())
    for i in range(n):
        p = default_params()
        if rng.random() < around_presets:
            base = dict(default_params(), **presets[rng.integers(len(presets))])
            for j, k in enumerate(keys):
                lo, hi = PARAM_SPACE[k][:2]
                p[k] = float(np.clip(base[k] + (U[i, j] - 0.5) * 0.4 * (hi - lo), lo, hi))
        else:
            for j, k in enumerate(keys):
                lo, hi = PARAM_SPACE[k][:2]
                p[k] = float(lo + U[i, j] * (hi - lo))
        p.update(FIXED)
        p["keel_tail"] = max(p["keel_tail"], p["keel_nose"])      # keel deepens towards the tail
        out.append(p)
    return out


def sample_flow(k: int, rng) -> list[tuple]:
    """Stratified flow conditions emphasising the gliding regime."""
    bins = [(-4.0, 6.0), (6.0, 14.0), (14.0, 32.0), (0.0, 20.0)]
    out = []
    for i in range(k):
        lo, hi = bins[i % len(bins)]
        a = float(rng.uniform(lo, hi))
        b = 0.0 if rng.random() < 0.65 else float(rng.uniform(2.0, 15.0))
        V = float(rng.uniform(3.0, 11.0))
        out.append((round(a, 2), round(b, 2), round(V, 2)))
    return out


def valid_design(p: dict) -> bool:
    try:
        from ..geometry.kinematics import crease_gaps
        plane = PaperPlane(build(p))
        return len(plane.pose.unreached) == 0 and plane.mass > 0.004 and not crease_gaps(plane.engine, plane.pose)
    except Exception:
        return False


def divergence_speed(p: dict, n_modes: int = 8) -> float:
    """Static aeroelastic divergence speed of a design [m/s] (0 if it cannot be folded / analysed)."""
    try:
        plane = PaperPlane(build(p))
        if plane.pose.unreached:
            return 0.0
        with _prep_lock:
            modal = ModalAeroelastic(AeroelasticModel(plane), n_modes=n_modes)
            return float(modal.divergence_speed())
    except Exception:
        return 0.0


def initial_batch(n_designs: int = 12, per_design: int = 3, seed: int = 0, batch: str | None = None) -> list[int]:
    batch = batch or f"lhs{seed}"
    rng = np.random.default_rng(seed + 100)
    ids = []
    designs = sample_designs(n_designs * 2, seed)
    n_ok = 0
    for i, p in enumerate(designs):
        if n_ok >= n_designs:
            break
        if not valid_design(p):
            continue
        did = db.add_design(f"lhs{seed}_{i:03d}", p, notes="latin hypercube sample")
        for a, b, V in sample_flow(per_design, rng):
            ids.append(db.add_run(did, a, b, V, True, "lhs", batch))
        n_ok += 1
    return ids


def add_preset_runs(alphas=(0, 5, 10, 15, 20), V=5.0, batch="presets") -> list[int]:
    ids = []
    for name, p in PRESETS.items():
        params = dict(default_params(), **p)
        did = db.add_design(name, params, notes="preset")
        for a in alphas:
            ids.append(db.add_run(did, float(a), 0.0, V, True, "preset", batch))
    return ids


# --------------------------------------------------------------------------- low fidelity
_model_cache: dict = {}


def lofi_model(params: dict):
    key = json.dumps(params, sort_keys=True)
    if key not in _model_cache:
        if len(_model_cache) > 6:
            _model_cache.pop(next(iter(_model_cache)))
        plane = PaperPlane(build(params))
        am = AeroelasticModel(plane)
        modal = ModalAeroelastic(am, n_modes=12)
        _model_cache[key] = (plane, am, modal)
    return _model_cache[key]


def lofi_eval(params: dict, alpha: float, beta: float, V: float, aeroelastic: bool = True):
    """VLM on the (modal aeroelastic) deformed shape -> body coefficients, deformed lattice, refs."""
    plane, am, modal = lofi_model(params)
    cond = FlowCondition(V=V, alpha=alpha, beta=beta)
    if aeroelastic:
        mr = modal.solve(cond)
        lat = am.displaced_lattice(mr.U)
        defl = mr.max_deflection
    else:
        lat = am.lat0
        defl = 0.0
    vlm = VLM(lat, ref_point=plane.cg, **am.ref)
    r = vlm.solve(cond)
    qS = 0.5 * RHO * V * V * vlm.S
    cb = body_coeffs(r, qS, vlm.b, vlm.c)
    ref = {"S": vlm.S, "b": vlm.b, "c": vlm.c, "cg": plane.cg.tolist(), "length": vlm.length}
    lofi = dict(zip(TARGETS, map(float, cb)))
    lofi.update({"CL": float(r.CL), "CD": float(r.CD), "max_deflection": float(defl)})
    return lofi, lat, ref


# --------------------------------------------------------------------------- CFD execution
_prep_lock = __import__("threading").Lock()


def prepare_run(run: dict, settings: of.CFDSettings | None = None) -> Path:
    design = db.get_design(run["design_id"])
    with _prep_lock:   # torch.func transforms and the model cache are not thread safe
        lofi, lat, ref = lofi_eval(design["params"], run["alpha"], run["beta"], run["V"], bool(run["aeroelastic"]))
    name = f"run{run['id']:05d}_d{run['design_id']}_a{run['alpha']:g}_b{run['beta']:g}_V{run['V']:g}"
    case = of.CFDCase(name, V=run["V"], alpha=run["alpha"], beta=run["beta"], ref=ref,
                      settings=settings or of.CFDSettings(),
                      meta={"design": design["name"], "params": design["params"], "run_id": run["id"]})
    # the VLM keeps elevator flaps in the wing plane (normals rotated only): deflect them for the CFD surface
    from ..aero.panels import deflect_flaps
    P = deflect_flaps(lofi_model(design["params"])[1].lat0, lat.P)
    d = of.write_case(CFD_DIR / name, of.lattice_triangles(P), case)
    np.save(d / "lattice_P.npy", P)
    db.update_run(run["id"], status="prepared", case_dir=str(d), lofi=lofi)
    return d


def execute_run(run_id: int, settings: of.CFDSettings | None = None) -> dict:
    run = [r for r in db.runs() if r["id"] == run_id][0]
    try:
        d = prepare_run(run, settings)
    except Exception as e:  # geometry / lofi failure
        db.update_run(run_id, status="failed", extra={"error": f"prepare: {e}"})
        return {"ok": False, "error": str(e)}
    db.update_run(run_id, status="running")
    res = of.run_case(d)
    if not res["ok"]:
        db.update_run(run_id, status="failed", seconds=res["seconds"], extra={"status": res["status"]})
        return res
    meta = json.loads((d / "case.json").read_text())["case"]
    meta["settings"] = of.CFDSettings(**{k: (tuple(v) if isinstance(v, list) else v)
                                         for k, v in meta["settings"].items()})
    case = of.CFDCase(**meta)
    f = of.read_forces(d)
    coeffs = of.coefficients(case, f)
    ms = of.mesh_stats(d)
    db.update_run(run_id, status="done", seconds=res["seconds"], cells=ms.get("cells"),
                  cfd={k: (float(v) if v is not None else None) for k, v in coeffs.items()},
                  extra={"mesh_ok": ms.get("mesh_ok"), "flap_geometry": 1, "root_edges": 1,
                         "structure": structure_model()})
    return {"ok": True, "coeffs": coeffs, "seconds": res["seconds"]}


def run_queue(max_runs: int | None = None, parallel: int = 2, procs: int = 12, n_iter: int = 600,
              progress=None, stop_flag=None) -> list[dict]:
    queued = [r for r in db.runs("queued")]
    if max_runs:
        queued = queued[:max_runs]
    settings = of.CFDSettings(n_procs=procs, n_iter=n_iter)
    results = []
    done = 0
    # low-fidelity prep is CPU/Python bound; CFD runs in WSL - overlap them with threads
    with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {}
        it = iter(queued)
        for _ in range(parallel):
            r = next(it, None)
            if r:
                futs[ex.submit(execute_run, r["id"], settings)] = r
        while futs:
            fin, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for fu in fin:
                r = futs.pop(fu)
                try:
                    out = fu.result()
                except Exception as e:
                    out = {"ok": False, "error": str(e)}
                    db.update_run(r["id"], status="failed", extra={"error": str(e)})
                results.append({"id": r["id"], **{k: v for k, v in out.items() if k != "coeffs"}})
                done += 1
                if progress:
                    progress(done / max(len(queued), 1), f"run {r['id']}: {'ok' if out.get('ok') else 'failed'}")
                if stop_flag and stop_flag():
                    continue
                nxt = next(it, None)
                if nxt:
                    futs[ex.submit(execute_run, nxt["id"], settings)] = nxt
    return results


# --------------------------------------------------------------------------- dataset / training
def dataset(include_beta_mirror: bool = True):
    X, Y, info = [], [], []
    for r in db.runs("done"):
        if not r["cfd"] or not r["lofi"]:
            continue
        d = db.get_design(r["design_id"])
        y = np.array([r["cfd"][t] - r["lofi"][t] for t in TARGETS])
        # invalid low-fidelity evaluations (aeroelastic divergence -> capped deflection, blow-ups)
        if r["lofi"].get("max_deflection", 0.0) >= 0.0199 or np.abs(y).max() > 1.0:
            continue
        X.append(encode(d["params"], r["alpha"], r["beta"], r["V"]))
        Y.append(mirror(y, r["beta"]))
        info.append({"run": r["id"], "design": d["name"], "alpha": r["alpha"], "beta": r["beta"], "V": r["V"]})
    return np.array(X), np.array(Y), info


def train(kind: str = "gp", cv_folds: int = 5) -> dict:
    X, Y, info = dataset()
    if len(X) < 4:
        raise RuntimeError(f"need at least 4 completed CFD runs, have {len(X)}")
    t0 = time.time()
    cv = cross_validate(kind, X, Y, k=min(cv_folds, len(X)))
    model = make(kind).fit(X, Y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{kind}_{int(time.time())}.pkl"
    model.save(path)
    metrics = {"cv": cv["per_target"], "n": len(X), "seconds": time.time() - t0,
               "cv_pred": cv["pred"], "cv_true": cv["true"], "cv_std": cv["std"], "info": info}
    if kind == "gp":
        metrics["relevance"] = model.relevance()
    mid = db.add_model(kind, path, metrics, len(X))
    return {"id": mid, "path": str(path), "metrics": metrics}


def load_model(kind: str | None = None):
    m = db.latest_model(kind)
    if not m:
        return None, None
    from .models import Surrogate
    model = Surrogate.load(m["path"])
    model.gate = quality_gate(m)
    return model, m


R2_GATE = 0.5


def quality_gate(info: dict, min_skill: float = 0.15) -> np.ndarray:
    """Per-target 0/1 mask: apply a correction only if it demonstrably helps.

    skill = 1 - CV_rmse(model) / rms(dC)   (rms(dC) = error of applying *no* correction).
    R^2 is the wrong test here: it compares with predicting the mean correction, so a model that
    only learns a constant bias scores ~0 although it helps.  An immature surrogate (few CFD runs)
    can be worse than no correction at all; this switches corrections on target by target once the
    cross-validated error beats doing nothing by `min_skill`."""
    met = (info or {}).get("metrics", {})
    T, P = met.get("cv_true"), met.get("cv_pred")
    if not T or not P:
        return np.zeros(len(TARGETS))
    T, P = np.asarray(T), np.asarray(P)
    rms0 = np.sqrt((T ** 2).mean(0)) + 1e-12
    rmse = np.sqrt(((P - T) ** 2).mean(0))
    return ((1 - rmse / rms0) >= min_skill).astype(float)


def predict_delta(model, params: dict, alpha, beta, V):
    x = encode_for(model, params, alpha, beta, V)
    mu, sd = model.predict(x[None])
    g = getattr(model, "gate", np.ones(len(TARGETS)))
    return mirror(mu[0], beta) * g, sd[0]


def correction_grid(model, params: dict, alphas, betas, speeds) -> tuple[np.ndarray, np.ndarray]:
    """dC on an AeroTable grid (6, na, nb, nv) and its std."""
    pts, idx = [], []
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            for k, V in enumerate(speeds):
                pts.append(encode_for(model, params, a, b, V))
                idx.append((i, j, k, b))
    mu, sd = model.predict(np.array(pts))
    dC = np.zeros((6, len(alphas), len(betas), len(speeds)))
    sC = np.zeros_like(dC)
    for (i, j, k, b), m, s in zip(idx, mu, sd):
        dC[:, i, j, k] = mirror(m, b)
        sC[:, i, j, k] = s
    dC *= getattr(model, "gate", np.ones(6))[:, None, None, None]
    # fade the correction outside the trained alpha range (keep the low-fi + stall model there)
    X, _, _ = dataset()
    if len(X):
        from .models import FLOW_RANGES
        lo, hi = FLOW_RANGES["alpha"]
        a_tr = X[:, len(PARAM_KEYS)] * (hi - lo) + lo
        amin, amax = a_tr.min() - 5, a_tr.max() + 5
        w = np.clip(1 - np.maximum(np.asarray(alphas) - amax, 0) / 10, 0, 1) * \
            np.clip(1 - np.maximum(amin - np.asarray(alphas), 0) / 10, 0, 1)
        dC *= w[None, :, None, None]
    return dC, sC


# --------------------------------------------------------------------------- active learning
def propose(n: int = 8, kind: str | None = None, n_candidates: int = 3000, seed: int | None = None,
            batch: str | None = None, dry_run: bool = False, designs: list | None = None,
            min_divergence_speed: float | None = None) -> list[dict]:
    """Select the next CFD cases ("configurations of interest").

    score = normalised predictive std  x  flight relevance  x  design promise
    * flight relevance: gaussian weight around the gliding regime (alpha 2..16 deg,
      small beta, V 3..10 m/s) - these points matter for the flight simulator
    * design promise: designs near presets or with large predicted |dCm| / |dCZ|
      (where the low-fidelity model is least trustworthy) are favoured
    * diversity: greedy batch selection with a repulsion radius in feature space
    Without a trained model the proposal falls back to space filling (LHS).
    """
    seed = int(time.time()) % 100000 if seed is None else seed
    rng = np.random.default_rng(seed)
    model, minfo = load_model(kind)
    if designs:      # perturbations of given designs (any family), e.g. the study hall of fame
        from ..study import clip, space
        base, designs = designs, []
        for i in range(max(20, n_candidates // 50)):
            b = dict(base[i % len(base)])
            fam = b.get("family", "classic")
            for k, v in space(fam).items():
                if k in b and k != "landscape":
                    b[k] = b[k] + rng.normal() * 0.06 * (v[1] - v[0])
            designs.append(clip(fam, b) if i >= len(base) else dict(base[i]))
    else:
        designs = sample_designs(max(40, n_candidates // 25), seed=seed, around_presets=0.5)
        designs = [p for p in designs if valid_design(p)][:max(20, n_candidates // 50)]
    if min_divergence_speed:     # don't spend RANS on designs that diverge aeroelastically at throw speeds
        n0 = len(designs)
        designs = [p for p in designs if divergence_speed(p) >= min_divergence_speed]
        print(f"propose: divergence screen kept {len(designs)}/{n0} designs", flush=True)
    cands = []
    for p in designs:
        for a, b, V in sample_flow(n_candidates // max(len(designs), 1), rng):
            cands.append((p, a, b, V))
    X = np.array([encode_for(model, p, a, b, V) if model is not None else encode(p, a, b, V) for p, a, b, V in cands])
    if model is None:
        score = rng.random(len(X))
    else:
        mu, sd = model.predict(X)
        Xd, Yd, _ = dataset()
        scale = Yd.std(0) + 1e-6 if len(Yd) > 2 else np.ones(6)
        unc = (sd / scale).mean(1)
        a = np.array([c[1] for c in cands])
        b = np.array([c[2] for c in cands])
        V = np.array([c[3] for c in cands])
        w_flight = np.exp(-0.5 * ((a - 9.0) / 8.0) ** 2) * np.exp(-0.5 * (b / 10.0) ** 2) * \
            np.exp(-0.5 * ((V - 6.0) / 4.0) ** 2)
        w_gap = 1.0 + (np.abs(mu[:, 4]) + np.abs(mu[:, 2])) / (np.abs(Yd[:, 4]).mean() + np.abs(Yd[:, 2]).mean() + 1e-6)
        score = unc * (0.3 + w_flight) * w_gap
    chosen = []
    s = score.copy()
    r2 = 0.15 ** 2 * X.shape[1]
    for _ in range(min(n, len(X))):
        i = int(np.argmax(s))
        chosen.append(i)
        d2 = ((X - X[i]) ** 2).sum(1)
        s = s * (1 - np.exp(-d2 / r2))
        s[i] = -np.inf
    out = []
    batch = batch or f"al{seed}"
    for i in chosen:
        p, a, b, V = cands[i]
        item = {"params": p, "alpha": a, "beta": b, "V": V, "score": float(score[i])}
        if not dry_run:
            did = db.add_design(f"al{seed}_{i:04d}", p, notes="active learning")
            item["run_id"] = db.add_run(did, a, b, V, True, "active", batch)
        out.append(item)
    return out


def validation_report(kind: str | None = None) -> dict:
    """Compare the latest model's predictions with CFD runs it was NOT trained on (newer runs)."""
    model, m = load_model(kind)
    if model is None:
        return {}
    trained = {i["run"] for i in m["metrics"].get("info", [])}
    rows = []
    for r in db.runs("done"):
        if r["id"] in trained or not r["cfd"] or not r["lofi"]:
            continue
        d = db.get_design(r["design_id"])
        true = np.array([r["cfd"][t] - r["lofi"][t] for t in TARGETS])
        if r["lofi"].get("max_deflection", 0.0) >= 0.0199 or np.abs(true).max() > 1.0:
            continue          # invalid low-fidelity evaluation (same filter as dataset())
        mu, sd = predict_delta(model, d["params"], r["alpha"], r["beta"], r["V"])
        rows.append({"run": r["id"], "pred": mu.tolist(), "std": sd.tolist(), "true": true.tolist()})
    if not rows:
        return {"n": 0}
    P = np.array([x["pred"] for x in rows])
    T = np.array([x["true"] for x in rows])
    return {"n": len(rows), "rmse": dict(zip(TARGETS, np.sqrt(((P - T) ** 2).mean(0)).tolist())), "rows": rows}


def recompute_lofi(progress=None) -> int:
    """Re-evaluate the low-fidelity coefficients of every finished RANS run with the current VLM /
    aeroelastic model (needed after low-fidelity model changes so dC = RANS - VLM stays consistent).
    Note: the RANS geometry was deformed with the model of its time; with calibrated stiffness the
    deformations are ~mm, so the mismatch is small."""
    done = [r for r in db.runs("done") if r["cfd"]]
    _model_cache.clear()
    for k, r in enumerate(done):
        d = db.get_design(r["design_id"])
        try:
            lofi, _, _ = lofi_eval(d["params"], r["alpha"], r["beta"], r["V"], bool(r["aeroelastic"]))
            extra = r["extra"] or {}
            extra["lofi_version"] = 2
            db.update_run(r["id"], lofi=lofi, extra=extra)
        except Exception as e:
            print("recompute failed", r["id"], e)
        if progress:
            progress((k + 1) / len(done), f"run {r['id']}")
    return len(done)

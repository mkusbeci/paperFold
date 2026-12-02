"""Backend services for the web GUI: design building, aero analysis, flights, training jobs.

Everything heavy is cached in memory by a key derived from the design parameters
(and the surrogate model id) and aero tables are also cached on disk in
data/tables/<hash>.npz.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..aero.aeroelastic import AeroelasticModel, ModalAeroelastic
from ..aero.vlm import G2B, RHO, VLM, FlowCondition
from ..flight.aerotable import AeroTable, build_table
from ..flight.sim import FlightSim, Launch, SimOptions, Wind
from ..geometry.designs import PARAM_SPACE, PRESETS, build, default_params
from ..model import PAPER_DEFAULTS, PaperPlane
from ..surrogate import db

TABLE_DIR = db.DATA / "tables"
import os
PROMO_DIR = Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold"))


def pkey(params: dict, extra: str = "") -> str:
    return hashlib.sha1((json.dumps(params, sort_keys=True) + extra).encode()).hexdigest()[:16]


class LRU(OrderedDict):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def get_or(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = fn()
        self[key] = v
        if len(self) > self.n:
            self.popitem(last=False)
        return v


_planes = LRU(8)
_aero = LRU(4)
_tables = LRU(8)
_lock = threading.RLock()


def full_params(params: dict | None) -> dict:
    fam = (params or {}).get("family", "classic")
    if fam != "classic":
        from ..geometry.families import family_defaults
        p = family_defaults(fam)
        for k, v in params.items():
            if k in p and k != "family" and v is not None:
                p[k] = float(v)
        return p
    p = default_params()
    if params:
        for k, v in params.items():
            if k in p and v is not None:
                p[k] = float(v)
    return p


def get_plane(params: dict) -> PaperPlane:
    p = full_params(params)
    with _lock:
        return _planes.get_or(pkey(p), lambda: PaperPlane(build(p)))


def get_aero(params: dict):
    p = full_params(params)
    with _lock:
        def mk():
            plane = get_plane(p)
            am = AeroelasticModel(plane)
            modal = ModalAeroelastic(am, n_modes=12)
            return am, modal
        return _aero.get_or(pkey(p), mk)


# --------------------------------------------------------------------------- design
def _r(a, n=6):
    return np.round(np.asarray(a, float), n).tolist()


def design_payload(params: dict) -> dict:
    p = full_params(params)
    plane = get_plane(p)
    eng = plane.engine
    mesh = plane.mesh
    # kinematic tree (BFS from root) for client-side folding animation
    from collections import deque
    adj = {}
    for L in plane.links:
        adj.setdefault(L.left, []).append(L)
        adj.setdefault(L.right, []).append(L)
    root = plane.pose.root
    seen = {root}
    order = []
    dq = deque([root])
    while dq:
        i = dq.popleft()
        for L in adj.get(i, []):
            j = L.left if L.right == i else L.right
            if j in seen:
                continue
            seen.add(j)
            order.append({"child": j, "parent": i, "a": _r(L.a), "b": _r(L.b), "s": int(L.s), "step": int(L.step),
                          "flat_open": bool(L.flat_open), "child_is_left": j == L.left})
            dq.append(j)
    T0 = plane.pose.T[root]
    steps = []
    fold_idx = 0
    for k, st in enumerate(eng.steps):
        d = {"index": k, "kind": st.kind, "name": st.name, "description": st.description, "role": st.role,
             "angle": st.angle, "fold_type": st.fold_type, "p": st.p, "q": st.q, "moving_point": st.moving_point,
             "outline": st.outline_before}
        if st.kind == "fold":
            d["fold_order"] = fold_idx
            fold_idx += 1
        steps.append(d)
    # crease pattern (sheet coords) with mountain/valley as seen from the front of the sheet
    creases = []
    for L in plane.links:
        ang = eng.steps[L.step].angle
        phi = L.s * ang
        mv = "flat" if L.flat_open else ("valley" if phi > 0 else "mountain")
        creases.append({"a": _r(np.array(L.shared.coords[0])), "b": _r(np.array(L.shared.coords[-1])), "mv": mv,
                        "step": int(L.step), "role": eng.steps[L.step].role})
    cuts = [{"a": _r(c.a), "b": _r(c.b), "step": int(c.step)} for c in eng.cuts]
    facets = [{"layer": int(f.layer), "flipped": bool(f.flipped)} for f in eng.facets]
    tri = mesh.F
    tri_sheet = mesh.V2[tri]                                  # (m,3,2)
    ext = plane.extents()
    am, modal = get_aero(p)
    vlm = am.rigid
    mp = plane.massprops
    surfaces = [{"normal": _r(s.normal, 3), "area": float(s.poly.area), "n_facets": len(s.facets)} for s in am.surfaces]
    return {
        "params": p,
        "summary": eng.summary(),
        "mass": float(mp.mass), "cg": _r(mp.cg), "inertia": _r(mp.inertia, 9),
        "extents": ext, "S": float(vlm.S), "b": float(vlm.b), "c": float(vlm.c), "AR": float(vlm.b ** 2 / vlm.S),
        "thickness": plane.thickness,
        "steps": steps, "creases": creases, "cuts": cuts,
        "discarded": [list(map(list, pg.exterior.coords)) for pg in eng.discarded],
        "sheet": {"w": eng.width, "h": eng.height},
        "kin": {"root": int(root), "T0": _r(T0), "align": _r(plane.align), "tree": order, "facets": facets},
        "tris": {"sheet": _r(tri_sheet.reshape(-1, 2), 6), "facet": mesh.tri_facet.tolist()},
        "mesh3d": {"V": _r(mesh.V3), "F": mesh.F.tolist()},
        "modes_hz": _r(modal.freq_hz, 2),
        "divergence_V": float(np.sqrt(2 * modal.divergence_q() / RHO)) if np.isfinite(modal.divergence_q()) else None,
        "surfaces": surfaces,
        "material": {"E": PAPER_DEFAULTS["E"], "nu": PAPER_DEFAULTS["nu"], "crease_length": PAPER_DEFAULTS["crease_length"],
                     "D": float(am.shell.D)},
    }


# --------------------------------------------------------------------------- aero
def _surrogate():
    try:
        from ..surrogate import pipeline as pl
        model, info = pl.load_model()
        if model is not None and float(np.sum(getattr(model, "gate", 1.0))) == 0.0:
            return None, None          # no coefficient passes the CV quality gate yet
        return model, info
    except Exception:
        return None, None


def aero_sweep(params: dict, V: float = 5.0, beta: float = 0.0, alphas=None, use_surrogate: bool = True) -> dict:
    p = full_params(params)
    am, modal = get_aero(p)
    alphas = np.arange(-6, 41, 2.0) if alphas is None else np.asarray(alphas)
    rig, ela = [], []
    for a in alphas:
        cond = FlowCondition(V=V, alpha=float(a), beta=beta)
        r = am.rigid.solve(cond)
        mr = modal.solve(cond)
        rig.append({"CL": r.CL, "CD": r.CD, "Cm": r.Cm, "CY": r.CY, "Cl": r.Cl, "Cn": r.Cn})
        ela.append({k: mr.coeffs[k] for k in ("CL", "CD", "Cm", "CY", "Cl", "Cn")} | {"defl": mr.max_deflection})
    out = {"alpha": alphas.tolist(), "rigid": rig, "elastic": ela, "V": V, "beta": beta}
    model, info = _surrogate() if use_surrogate else (None, None)
    if model is not None:
        from ..surrogate import pipeline as pl
        from ..flight.aerotable import COEFS
        cor = []
        for a, e in zip(alphas, ela):
            mu, sd = pl.predict_delta(model, p, float(a), beta, V)
            # increments are body-axis; convert CX/CZ increments to CL/CD
            ar = np.radians(a)
            dCL = mu[0] * np.sin(ar) - mu[2] * np.cos(ar)
            dCD = -(mu[0] * np.cos(ar) + mu[2] * np.sin(ar))
            sCL = np.hypot(sd[0] * np.sin(ar), sd[2] * np.cos(ar))
            cor.append({"CL": e["CL"] + dCL, "CD": e["CD"] + dCD, "Cm": e["Cm"] + mu[4], "sCL": sCL, "sCm": sd[4]})
        out["surrogate"] = cor
        out["model"] = {"id": info["id"], "kind": info["kind"], "n": info["n_train"]}
    # CFD points for this exact design
    pts = []
    for r in db.runs("done"):
        d = db.get_design(r["design_id"])
        if d and pkey(full_params(d["params"])) == pkey(p) and r["cfd"] and abs(r["V"] - V) < 1.5 and abs(r["beta"] - beta) < 1:
            pts.append({"alpha": r["alpha"], "CL": r["cfd"]["CL"], "CD": r["cfd"]["CD"], "Cm": r["cfd"]["Cm"], "V": r["V"],
                        "run": r["id"]})
    out["cfd"] = pts
    # static stability summary from the elastic curve
    a = alphas
    cl = np.array([e["CL"] for e in ela])
    cm = np.array([e["Cm"] for e in ela])
    sel = (a >= 0) & (a <= 15)
    if sel.sum() > 2:
        dcm = np.polyfit(cl[sel], cm[sel], 1)[0]
        out["static_margin"] = float(-dcm)
    return out


def aero_field(params: dict, alpha: float, beta: float, V: float, elastic: bool = True, streamlines: bool = True,
               exaggerate: float = 1.0) -> dict:
    p = full_params(params)
    plane = get_plane(p)
    am, modal = get_aero(p)
    cond = FlowCondition(V=V, alpha=alpha, beta=beta)
    if elastic:
        mr, res = modal.deformed(cond)
        U = mr.U
        lat = am.displaced_lattice(U)
        vlm = VLM(lat, ref_point=plane.cg, **am.ref)
        res = vlm.solve(cond)
    else:
        U = np.zeros_like(am.shell.X0)
        vlm = am.rigid
        lat = vlm.lat
        res = vlm.solve(cond)
    F, M = res.F, res.M
    x_cp = float(plane.cg[0] - M[1] / F[2]) if abs(F[2]) > 1e-9 else None
    # neutral point from a small alpha perturbation
    r2 = vlm.solve(FlowCondition(V=V, alpha=alpha + 1.0, beta=beta))
    dCL = r2.CL - res.CL
    x_np = float(plane.cg[0] - vlm.c * (r2.Cm - res.Cm) / dCL) if abs(dCL) > 1e-6 else None
    out = {
        "panels": _r(lat.P, 5), "dCp": _r(res.dCp, 4), "normals": _r(lat.n, 4),
        "coeffs": res.as_dict(), "F": _r(F, 6), "M": _r(M, 7), "cg": _r(plane.cg), "x_cp": x_cp, "x_np": x_np,
        "U_dir": _r(cond.U_geom() / V, 5), "mesh": {"V": _r(plane.mesh.V3 + exaggerate * U), "F": plane.mesh.F.tolist()},
        "max_deflection": float(np.linalg.norm(U, axis=1).max()),
    }
    if streamlines:
        b = vlm.b
        zc = float(plane.cg[2])
        ys = np.linspace(-0.55 * b, 0.55 * b, 9)
        seeds = [[-0.06, y, zc + dz] for y in ys for dz in (-0.012, 0.008, 0.025)]
        Uhat = cond.U_geom() / V
        seeds = [np.array(s) - Uhat * 0.0 for s in seeds]
        lines = vlm.streamlines(cond, res.gamma, np.array(seeds), length=0.55, ds=0.006)
        out["streamlines"] = [_r(l, 4) for l in lines]
    return out


# --------------------------------------------------------------------------- flight
def get_table(params: dict, use_surrogate: bool = True, progress=None):
    p = full_params(params)
    # the low-fidelity tables carry the cross-validated RANS calibration (surrogate.calib) whenever it passes its
    # gate; the GP correction learnt RANS - *uncalibrated* VLM, so it is not stacked on top (double counting)
    from ..surrogate.calib import load_active
    cal = load_active()
    model, info = None, None
    mid = f"c{cal['version']}" if cal else "c0"
    from ..model import structure_model
    if structure_model() != "v1":            # v1 keys unchanged: existing cached tables stay valid
        mid += f"_s{structure_model()}"
    key = pkey(p, mid)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f"{key}.npz"

    def mk():
        base_path = TABLE_DIR / f"{pkey(p, mid)}.npz"
        if base_path.exists():
            tab = AeroTable.from_npz(base_path)
        else:
            plane = get_plane(p)
            tab, _ = build_table(plane, progress=progress)
            tab.to_npz(base_path)
        if model is not None:
            from ..surrogate import pipeline as pl
            dC, sC = pl.correction_grid(model, p, tab.alpha, tab.beta, tab.V)
            tab.add_correction(dC, f"{info['kind']}#{info['id']}")
            tab.meta["correction_std_mean"] = float(sC.mean())
            tab.to_npz(path)
        return tab
    with _lock:
        if key in _tables:
            return _tables[key]
    if path.exists():
        tab = AeroTable.from_npz(path)
    else:
        tab = mk()
    with _lock:
        _tables[key] = tab
    return tab


def rans_design(params: dict, V: float = 5.0) -> dict | None:
    """The database design with exactly these parameters that has a RANS alpha sweep (elastic, beta = 0, speed V):
    ``{"design_id", "name", "alphas"}`` or None.  Used for flights "on RANS data" (flight.anchor)."""
    from ..flight.anchor import rans_points
    key = pkey(full_params(params))
    ids = [r["design_id"] for r in db.q("SELECT DISTINCT design_id FROM cfd_runs WHERE status='done' AND V=? AND beta=0 "
                                        "AND aeroelastic=1", (V,))]
    for did in ids:
        d = db.get_design(did)
        if d and pkey(full_params(d["params"])) == key:
            pts = rans_points(did, V)
            if len(pts) >= 3:
                return {"design_id": did, "name": d["name"], "alphas": sorted(pts)}
    return None


def run_flight(params: dict, launch: dict, wind: dict, use_surrogate: bool = True, n_modes: int = 6,
               save: bool = True, design_name: str = "", anchor: dict | None = None) -> dict:
    """``anchor = {"design_id": id, "retrim_alpha": deg | None, "shapes": None | "fsi"}`` flies on the design's
    RANS-anchored table (``flight.anchor``; replaces the surrogate correction); ``shapes="fsi"`` anchors on the RANS of
    the CFD-consistent elastic shapes (static FSI) instead of the study sweep."""
    p = full_params(params)
    if anchor:
        import copy
        from ..flight.anchor import anchor_points, anchor_table
        tab = copy.deepcopy(get_table(p, False))
        anchor_table(tab, anchor_points(anchor), retrim_alpha=anchor.get("retrim_alpha"))
    else:
        tab = get_table(p, use_surrogate)
    sim = FlightSim(tab)
    L = Launch(**{k: float(v) for k, v in (launch or {}).items() if k in Launch.__dataclass_fields__})
    Wd = Wind(**{k: (int(v) if k == "seed" else float(v)) for k, v in (wind or {}).items() if k in Wind.__dataclass_fields__})
    t0 = time.time()
    out = sim.run(L, Wd, SimOptions(t_max=40.0))
    plane = get_plane(p)
    am, modal = get_aero(p)
    k = min(n_modes, modal.Phi.shape[1])
    Phi = modal.Phi[:, :k].reshape(-1, 3, k)
    eta = np.array(out["eta"])[:, :k] if len(out["eta"]) and np.array(out["eta"]).ndim == 2 else np.zeros((len(out["t"]), k))
    stats = out["stats"]
    stats["sim_seconds"] = time.time() - t0
    stats["trim"] = tab.trim(5.0)
    stats["model"] = tab.meta.get("corrections", ["vlm"])[-1] if tab.meta.get("corrections") else "vlm+aeroelastic"
    if anchor:
        stats["model"] = f"RANS-anchored (design {int(anchor['design_id'])}" + (
            ", CFD-consistent shapes)" if anchor.get("shapes") == "fsi" else ")")
    if save:
        did = db.add_design(design_name or "flight_design", p, notes="from flight page")
        db.add_flight(did, design_name or "flight_design", L.__dict__, Wd.__dict__,
                      {k: v for k, v in stats.items() if k != "trim"} | {"trim_alpha": (stats["trim"] or {}).get("alpha")})
    traj = {k: _r(out[k], 4) for k in ("t", "x", "y", "h", "roll", "pitch", "yaw", "V", "Vg", "alpha", "beta", "CL", "CD",
                                       "qw", "qx", "qy", "qz")}
    return {
        "traj": traj, "stats": stats, "eta": _r(eta, 6),
        "mesh": {"V": _r(plane.mesh.V3), "F": plane.mesh.F.tolist(), "layer": _layer_per_tri(plane)},
        "Phi": _r(Phi, 6), "cg": _r(plane.cg), "G2B": G2B.tolist(),
        "table_meta": {k: v for k, v in tab.meta.items() if k != "params"},
    }


def _layer_per_tri(plane) -> list:
    lay = np.array([plane.engine.facets[f].layer for f in plane.mesh.tri_facet])
    return lay.tolist()


# --------------------------------------------------------------------------- jobs
_jobs_threads: dict[int, threading.Thread] = {}


def start_job(kind: str, fn, *args, **kw) -> int:
    jid = db.add_job(kind, "started")

    def progress(f, msg=""):
        db.update_job(jid, progress=float(f), message=str(msg))

    def runner():
        try:
            res = fn(*args, progress=progress, **kw)
            db.update_job(jid, status="done", progress=1.0, message="finished",
                          result=res if isinstance(res, (dict, list)) else {"result": str(res)})
        except Exception as e:
            db.update_job(jid, status="failed", message=f"{e}", result={"traceback": traceback.format_exc()})
    th = threading.Thread(target=runner, daemon=True)
    th.start()
    _jobs_threads[jid] = th
    return jid


def workflow_status() -> dict:
    runs = db.runs()
    by = {}
    for r in runs:
        by[r["status"]] = by.get(r["status"], 0) + 1
    m = db.latest_model()
    return {
        "designs": len(db.list_designs()),
        "runs": by, "runs_total": len(runs),
        "model": ({"id": m["id"], "kind": m["kind"], "n": m["n_train"],
                   "cv": {k: v["rmse"] for k, v in (m["metrics"] or {}).get("cv", {}).items()}} if m else None),
        "models": len(db.list_models()),
        "flights": len(db.list_flights(10000)),
        "jobs": db.list_jobs(8),
    }

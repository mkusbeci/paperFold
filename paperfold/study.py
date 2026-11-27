"""The search for the ultimate paper airplane (long-running, resumable study).

Stages (state in data/study/state.json, every evaluation appended to data/study/evals.jsonl):

A  explore   Latin-hypercube samples of every family (classic / lock / wide) x sheet orientation,
             evaluated in parallel worker processes with low-fidelity physics (fold -> mesh ->
             modal aeroelastic VLM aero table -> 6-DOF flights).
B  optimise  per family: (1+lambda) evolution strategy with step-size adaptation from the best
             seeds of stage A.
C  verify    RANS alpha sweeps of the hall-of-fame candidates (+ active learning around them),
             surrogate retraining (quality-gated corrections).
D  rerank    re-evaluate the top designs with the (gated) surrogate correction and a robustness
             test (throw variations + gusts).
E  report    data/study/report.md, charts, crease templates, comparative flight video
             (copied to the promo folder).

Score of a design ("ultimate" = far AND forgiving):
    distance   mean distance over 3 throws (6.5 m/s/3 deg, 5 m/s/0 deg, 8 m/s/6 deg) from 1.8 m
    worst      minimum distance of those throws (robustness)
    time       mean time aloft
    score      = 0.6 * mean distance + 0.4 * worst distance   (invalid / tumbling designs score 0)

Run:  uv run python -m paperfold.study [--hours 22] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "study"
THROWS = [dict(speed=6.5, pitch=3.0, height=1.8), dict(speed=5.0, pitch=0.0, height=1.8),
          dict(speed=8.0, pitch=6.0, height=1.8)]


def log(*a):
    msg = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "study.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# --------------------------------------------------------------------------- design space
def space(family: str) -> dict:
    from .geometry.designs import PARAM_SPACE
    from .geometry.families import COMMON, SPECIFIC
    if family == "classic":
        sp = dict(PARAM_SPACE)
    else:
        sp = {**SPECIFIC[family], **COMMON}
    sp = {k: v for k, v in sp.items() if k not in ("gsm",)}
    return sp


def sample(family: str, n: int, rng) -> list[dict]:
    sp = space(family)
    keys = list(sp)
    u = (np.argsort(rng.random((n, len(keys))), axis=0) + rng.random((n, len(keys)))) / n
    out = []
    for i in range(n):
        p = {"family": family, "gsm": 80.0}
        for j, k in enumerate(keys):
            lo, hi = sp[k][0], sp[k][1]
            p[k] = float(lo + u[i, j] * (hi - lo))
        p["keel_tail"] = max(p["keel_tail"], p["keel_nose"])
        if family == "wide":
            p["n_strips"] = float(round(p["n_strips"]))
        out.append(p)
    return out


def clip(family: str, p: dict) -> dict:
    sp = space(family)
    q = dict(p)
    for k, v in sp.items():
        if k in q:
            q[k] = float(np.clip(q[k], v[0], v[1]))
    q["keel_tail"] = max(q["keel_tail"], q["keel_nose"])
    if family == "wide":
        q["n_strips"] = float(round(q["n_strips"]))
    return q


# --------------------------------------------------------------------------- evaluation (worker)
def evaluate(params: dict, use_surrogate: bool = False, gusts: bool = False) -> dict:
    """Fold, check the rules, build the aero table, fly the standard throws."""
    import torch
    torch.set_num_threads(1)
    from .flight.aerotable import build_table
    from .flight.sim import FlightSim, Launch, Wind
    from .geometry.designs import build
    from .model import PaperPlane
    t0 = time.time()
    res = {"params": params, "family": params.get("family", "classic"), "valid": False, "score": 0.0}
    try:
        d = build(params)
        warn = d.engine.warnings
        if warn:
            res["why"] = "rule: " + warn[0][:60]
            return res
        plane = PaperPlane(d)
        if plane.pose.unreached or plane.mass < 0.0045:
            res["why"] = "fold failed"
            return res
        tab, modal = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                                 speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
        v_div = modal.divergence_speed() if modal is not None else float("inf")
        res["divergence_speed"] = v_div if np.isfinite(v_div) else None
        if v_div < 12.0:
            res["why"] = f"aeroelastic divergence at {v_div:.1f} m/s"
            res["seconds"] = time.time() - t0
            return res
        if use_surrogate:
            from .surrogate.pipeline import correction_grid, load_model
            model, _ = load_model("gp")
            if model is not None and float(np.sum(model.gate)) > 0:
                dC, _ = correction_grid(model, params, tab.alpha, tab.beta, tab.V)
                tab.add_correction(dC)
                res["corrected"] = model.gate.tolist()
        sim = FlightSim(tab)
        dists, times, landed = [], [], True
        for th in THROWS:
            o = sim.run(Launch(**th))
            st = o["stats"]
            ok = st["landed"] and not st.get("diverged") and st["distance"] < 60 and abs(st["lateral_drift"]) < 5                 and st.get("energy_ok", True)
            if not st.get("energy_ok", True):
                res["why"] = f"energy gain {st.get('energy_gain', 0):.1f} J/kg (unphysical)"
            landed &= bool(ok)
            dists.append(st["distance"] if ok else 0.0)
            times.append(st["flight_time"] if ok else 0.0)
        if gusts:
            gd = []
            for seed in (1, 2, 3):
                o = sim.run(Launch(**THROWS[0]), Wind(gust_sigma=0.4, gust_length=3.0, seed=seed))
                gd.append(o["stats"]["distance"] if o["stats"]["landed"] else 0.0)
            res["gust_mean"] = float(np.mean(gd))
            res["gust_min"] = float(np.min(gd))
        trim = tab.trim(5.0) or {}
        res.update(valid=bool(landed), distance=float(np.mean(dists)), worst=float(np.min(dists)),
                   time=float(np.mean(times)), dists=[float(x) for x in dists],
                   trim_alpha=trim.get("alpha"), trim_LD=trim.get("LD"), mass=float(plane.mass),
                   span=float(plane.extents()["span"]), length=float(plane.extents()["length"]), S=float(tab.S),
                   cuts=int(d.engine.n_cuts))
        res["score"] = float(0.6 * res["distance"] + 0.4 * res["worst"]) if landed else 0.0
    except Exception as e:
        res["why"] = f"{type(e).__name__}: {str(e)[:80]}"
    res["seconds"] = time.time() - t0
    return res


def _worker(args):
    params, kw = args
    try:
        return evaluate(params, **kw)
    except Exception:
        return {"params": params, "valid": False, "score": 0.0, "why": traceback.format_exc()[-200:]}


# --------------------------------------------------------------------------- bookkeeping
class Study:
    def __init__(self, workers: int = 4, hours: float = 22.0):
        OUT.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.deadline = time.time() + hours * 3600
        self.state_path = OUT / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"stage": "A", "started": time.time()}
        self.evals = []
        if (OUT / "evals.jsonl").exists():
            for line in (OUT / "evals.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.evals.append(json.loads(line))
        self.pool = None

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=1, default=float))

    def record(self, results, tag):
        with open(OUT / "evals.jsonl", "a", encoding="utf-8") as f:
            for r in results:
                r["tag"] = tag
                r["t"] = time.time()
                f.write(json.dumps(r, default=float) + "\n")
                self.evals.append(r)

    def run_batch(self, params_list, tag, **kw):
        if self.pool is None:
            os.environ.setdefault("OMP_NUM_THREADS", "2")
            self.pool = mp.get_context("spawn").Pool(self.workers)
        out = []
        for r in self.pool.imap_unordered(_worker, [(p, kw) for p in params_list]):
            out.append(r)
            self.record([r], tag)
        return out

    def best(self, n=10, family=None, tag_prefix=None):
        ev = [e for e in self.evals if e.get("valid") and (family is None or e.get("family") == family)
              and (tag_prefix is None or e.get("tag", "").startswith(tag_prefix))]
        ev.sort(key=lambda e: -e["score"])
        # de-duplicate (identical params)
        seen, out = set(), []
        for e in ev:
            key = json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in e["params"].items()}, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(e)
            if len(out) >= n:
                break
        return out

    def time_left(self):
        return self.deadline - time.time()

    # ------------------------------------------------------------------ stages
    def stage_A(self, per_family=(("classic", 1200), ("lock", 1200), ("wide", 900))):
        rng = np.random.default_rng(42)
        from .geometry.designs import PRESETS, default_params
        from .geometry.families import FAMILY_PRESETS
        seeds = [dict(default_params(), **v, family="classic") for v in PRESETS.values()] + \
                [dict(v) for v in FAMILY_PRESETS.values()]
        done_A = sum(1 for e in self.evals if e.get("tag", "").startswith("A"))
        params = seeds + [p for fam, n in per_family for p in sample(fam, n, rng)]
        params = params[done_A:]
        log(f"stage A: {len(params)} designs to explore ({done_A} already done)")
        t0 = time.time()
        for i in range(0, len(params), 40):
            if self.time_left() < 8 * 3600:
                log("stage A: stopping early to keep time for stages B-E")
                break
            self.run_batch(params[i:i + 40], "A")
            ev = [e for e in self.evals if e.get("tag") == "A"]
            ok = sum(1 for e in ev if e.get("valid"))
            b = self.best(1)
            log(f"stage A: {len(ev)} evaluated, {ok} valid, best {b[0]['score']:.2f} ({b[0]['family']}) "
                f"{(time.time() - t0) / max(1, i + 40):.1f} s/design" if b else "no valid yet")
        self.state["stage"] = "B"
        self.save()

    def stage_B(self, starts_per_family=5, iters=20, lam=6):
        """(1+lambda)-ES with 1/5th-success step adaptation, from the best seeds of each family."""
        rng = np.random.default_rng(7)
        for fam in ("classic", "lock", "wide"):
            sp = space(fam)
            keys = [k for k in sp if k not in ("landscape",)]
            seeds = self.best(starts_per_family, family=fam)
            for si, seed in enumerate(seeds):
                tag = f"B_{fam}_{si}"
                if any(e.get("tag") == tag for e in self.evals) and self.state.get(tag) == "done":
                    continue
                if self.time_left() < 5 * 3600:
                    log("stage B: stopping early to keep time for verification")
                    break
                x, fx = dict(seed["params"]), seed["score"]
                sigma = 0.12
                for it in range(iters):
                    cands = []
                    for _ in range(lam):
                        c = dict(x)
                        for k in keys:
                            lo, hi = sp[k][0], sp[k][1]
                            c[k] = x.get(k, sp[k][2]) + rng.normal() * sigma * (hi - lo)
                        cands.append(clip(fam, c))
                    res = self.run_batch(cands, tag)
                    best = max(res, key=lambda r: r["score"])
                    if best["score"] > fx:
                        x, fx = dict(best["params"]), best["score"]
                        sigma = min(0.3, sigma * 1.5)
                    else:
                        sigma = max(0.02, sigma * 0.8)
                    log(f"stage B {tag} it {it}: best {fx:.2f}, sigma {sigma:.3f}")
                self.state[tag] = "done"
                self.save()
        self.state["stage"] = "C"
        self.save()

    def stage_C(self, n_designs=15, alphas=(0.0, 4.0, 8.0, 12.0, 16.0), al_rounds=6, al_n=16):
        from .surrogate import db
        from .surrogate import pipeline as pl
        hof = self.best(n_designs)
        fams = {e["family"] for e in hof}
        for fam in ("classic", "lock", "wide"):          # make sure every family is represented
            if fam not in fams:
                hof += self.best(1, family=fam)
        if not self.state.get("C_queued"):
            ids = []
            for k, e in enumerate(hof):
                did = db.add_design(f"study_{e['family']}_{k:02d}", e["params"], notes=f"study hall of fame, score {e['score']:.2f}")
                for a in alphas:
                    ids.append(db.add_run(did, a, 0.0, 5.0, True, "study", "study_verify"))
                ids.append(db.add_run(did, 6.0, 0.0, 8.0, True, "study", "study_verify"))
            self.state["C_queued"] = len(ids)
            self.state["C_designs"] = [e["params"] for e in hof]
            self.save()
            log(f"stage C: queued {len(ids)} RANS runs for {len(hof)} designs")
        if self.pool is not None:      # free the CPU for OpenFOAM
            self.pool.close()
            self.pool = None
        pl.run_queue(None, parallel=2, procs=12, n_iter=600,
                     progress=lambda f, m: log(f"stage C RANS {f * 100:.0f}% {m}"))
        r = pl.train("gp")
        log("stage C: surrogate retrained n=%d R2 %s" % (r["metrics"]["n"], {k: round(v["r2"] or -9, 2) for k, v in r["metrics"]["cv"].items()}))
        for rd in range(al_rounds):
            if self.time_left() < 2.5 * 3600:
                break
            props = pl.propose(al_n, kind="gp", designs=[e["params"] for e in hof])
            log(f"stage C: active learning round {rd + 1}: {len(props)} runs")
            pl.run_queue(None, parallel=2, procs=12, n_iter=600)
            val = pl.validation_report("gp")
            r = pl.train("gp")
            log("stage C: blind validation rmse %s ; retrained n=%d R2 %s" % (
                {k: round(v, 4) for k, v in (val.get("rmse") or {}).items()}, r["metrics"]["n"],
                {k: round(v["r2"] or -9, 2) for k, v in r["metrics"]["cv"].items()}))
        self.state["stage"] = "D"
        self.save()

    def stage_D(self, n=24):
        top = self.best(n)
        log(f"stage D: re-evaluating {len(top)} designs with surrogate correction + gust robustness")
        self.run_batch([e["params"] for e in top], "D", use_surrogate=True, gusts=True)
        self.state["stage"] = "E"
        self.save()

    def stage_E(self):
        from .study_report import write_report
        path = write_report(self)
        log(f"stage E: report written {path}")
        self.state["stage"] = "done"
        self.state["finished"] = time.time()
        self.save()

    def run(self):
        log(f"study start/resume at stage {self.state['stage']}, {len(self.evals)} evaluations on record, "
            f"{self.time_left() / 3600:.1f} h budget")
        stages = {"A": self.stage_A, "B": self.stage_B, "C": self.stage_C, "D": self.stage_D, "E": self.stage_E}
        while self.state["stage"] in stages:
            st = self.state["stage"]
            t0 = time.time()
            stages[st]()
            log(f"stage {st} finished in {(time.time() - t0) / 3600:.2f} h")
        if self.pool is not None:
            self.pool.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=22.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    Study(a.workers, a.hours).run()


if __name__ == "__main__":
    main()

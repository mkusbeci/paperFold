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
    gust       mean distance of the 6.5 m/s throw in 3 gust realisations (sigma 0.4 m/s, L 3 m)
    score v1   = 0.6 * mean + 0.4 * worst                          (run 4)
    score v2   = 0.45 * mean + 0.25 * worst + 0.30 * gust          (run 5-7)
    disturbed  mean *forward* distance (along the launch heading) of the 6.5 m/s throw released with a disturbance:
               10 deg bank / 5 deg sideslip + 20 deg/s yaw rate                  (run 8+)
    score v3   = 0.40 * mean + 0.20 * worst + 0.25 * gust + 0.15 * disturbed     (run 8+, default)
    (invalid / tumbling designs score 0)

Validity (run 8+): static pitch stability (stable trim at 2-16 deg, margin >= 3 % at 5 and 6.5 m/s) and lateral-
directional dynamic stability of the trimmed glide (``flight.stability``: no lateral mode doubling faster than
LAT_T2_MIN). Run 7's champion turned through 112 deg in the coupled URANS flight: it is directionally unstable, which
symmetric throws on mirror-symmetric tables never showed; the VLM also over-predicted its dihedral effect Cl_beta
(now calibrated against RANS sideslip runs, ``surrogate.calib``).

Run:  uv run python -m paperfold.study [--hours 22] [--workers 4] [--out data/study_run5] [--score v2]
      [--seed-from data/study_run4]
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
OUT = Path(os.environ.get("PAPERFOLD_STUDY_OUT", ROOT / "data" / "study"))
THROWS = [dict(speed=6.5, pitch=3.0, height=1.8), dict(speed=5.0, pitch=0.0, height=1.8),
          dict(speed=8.0, pitch=6.0, height=1.8)]
DISTURBED = [dict(THROWS[0], bank=10.0), dict(THROWS[0], sideslip=5.0, yaw_rate=20.0)]
SCORE = os.environ.get("PAPERFOLD_STUDY_SCORE", "v3")   # set by main(); see module docstring
GUST_SEEDS = (1, 2, 3)
STABILITY = os.environ.get("PAPERFOLD_STUDY_STABILITY", "1") == "1"   # require static pitch stability (run 5+)
MIN_MARGIN = 0.03
LATERAL = os.environ.get("PAPERFOLD_STUDY_LATERAL", "1") == "1"    # require lateral-directional stability (run 8+)
LAT_T2_MIN = 2.0          # s: slowest acceptable time to double of a lateral mode (a throw lasts ~3-4 s)


def score_of(res: dict, score: str | None = None) -> float:
    if not res.get("valid"):
        return 0.0
    sc = score or SCORE
    if sc == "v1" or res.get("gust_mean") is None:
        return float(0.6 * res["distance"] + 0.4 * res["worst"])
    if sc == "v2" or res.get("disturbed") is None:
        return float(0.45 * res["distance"] + 0.25 * res["worst"] + 0.30 * res["gust_mean"])
    return float(0.40 * res["distance"] + 0.20 * res["worst"] + 0.25 * res["gust_mean"] + 0.15 * res["disturbed"])


def lateral_check(tab) -> dict:
    """Lateral-directional modes of the trimmed glide at 5 m/s from a table (``flight.stability``)."""
    from .flight.sim import FlightSim
    from .flight.stability import modes
    m = modes(FlightSim(tab), 5.0)
    if m is None:
        return {"ok": False, "why": "no steady glide found"}
    d = m["derivatives"]
    out = {"t2": m["lat_t2"], "eig": m["lat_eig"], "Cl_beta": d["Cl_beta"], "Cn_beta": d["Cn_beta"],
           "CY_beta": d["CY_beta"], "Cn_r": d["Cn_r"], "glide_alpha": m["trim"]["alpha"], "glide_V": m["trim"]["V"],
           "modes": m["lat"]}
    out["ok"] = bool(m["lat_t2"] >= LAT_T2_MIN)
    if not out["ok"]:
        z = max(m["lat_eig"], key=lambda e: e[0])
        kind = "Dutch roll" if abs(z[1]) > 1e-6 else "spiral / directional"
        out["why"] = f"laterally unstable: {kind} mode doubles in {m['lat_t2']:.2f} s (< {LAT_T2_MIN:.0f} s)"
    return out


def fly_scores(tab, score: str | None = None, gusts: bool = True) -> dict:
    """The study's flights on a table: standard throws, gust throws, disturbed throws (score v3). Returns the score
    inputs (distance, worst, time, dists, gust_mean/min, disturbed, valid, why)."""
    from .flight.sim import FlightSim, Launch, Wind
    score = score or SCORE
    sim = FlightSim(tab)
    out = {"why": None}
    dists, times, landed = [], [], True
    for th in THROWS:
        o = sim.run(Launch(**th))
        st = o["stats"]
        ok = st["landed"] and not st.get("diverged") and st["distance"] < 60 and abs(st["lateral_drift"]) < 5 \
            and st.get("energy_ok", True)
        if not st.get("energy_ok", True):
            out["why"] = f"energy gain {st.get('energy_gain', 0):.1f} J/kg (unphysical)"
        landed &= bool(ok)
        dists.append(st["distance"] if ok else 0.0)
        times.append(st["flight_time"] if ok else 0.0)
    out.update(valid=bool(landed), distance=float(np.mean(dists)), worst=float(np.min(dists)),
               time=float(np.mean(times)), dists=[float(x) for x in dists])
    if gusts:
        gd = []
        for seed in GUST_SEEDS:
            st = sim.run(Launch(**THROWS[0]), Wind(gust_sigma=0.4, gust_length=3.0, seed=seed))["stats"]
            ok = st["landed"] and not st.get("diverged") and st["distance"] < 60 and abs(st["lateral_drift"]) < 8
            gd.append(st["distance"] if ok else 0.0)
        out["gust_mean"] = float(np.mean(gd))
        out["gust_min"] = float(np.min(gd))
    if score not in ("v1", "v2"):
        dd, info = [], []
        for th in DISTURBED:
            o = sim.run(Launch(**th))
            st = o["stats"]
            ok = st["landed"] and not st.get("diverged") and st.get("energy_ok", True)
            x = float(o["x"][-1] - o["x"][0])         # forward distance along the launch heading
            dd.append(max(x, 0.0) if ok else 0.0)
            info.append({"x": x, "y": float(o["y"][-1]), "heading": float(o["yaw"][-1]),
                         "max_bank": float(np.max(np.abs(o["roll"])))})
        out["disturbed"] = float(np.mean(dd))
        out["disturbed_dists"] = dd
        out["disturbed_info"] = info
    return out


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
def evaluate(params: dict, use_surrogate: bool = False, gusts: bool | None = None, score: str | None = None,
             require_stability: bool | None = None, require_lateral: bool | None = None) -> dict:
    """Fold, check the rules, build the aero table, fly the standard throws."""
    import torch
    torch.set_num_threads(1)
    from .flight.aerotable import build_table
    from .flight.sim import FlightSim, Launch, Wind
    from .geometry.designs import build
    from .model import PaperPlane
    t0 = time.time()
    score = score or SCORE
    if gusts is None:
        gusts = score != "v1"
    if require_stability is None:
        require_stability = STABILITY
    if require_lateral is None:
        require_lateral = LATERAL and score not in ("v1", "v2")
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
        from .geometry.kinematics import crease_gaps
        if crease_gaps(d.engine, plane.pose):
            res["why"] = "fold tears the paper (crease open in the 3D shape)"
            return res
        tab, modal = build_table(plane, alphas=np.arange(-30, 50.01, 2.5), betas=np.array([-10.0, 0.0, 10.0]),
                                 speeds=np.array([2.0, 4.0, 6.5, 10.0, 15.0]), n_modes=8)
        v_div = modal.divergence_speed() if modal is not None else float("inf")
        res["divergence_speed"] = v_div if np.isfinite(v_div) else None
        if v_div < 12.0:
            res["why"] = f"aeroelastic divergence at {v_div:.1f} m/s"
            res["seconds"] = time.time() - t0
            return res
        # static pitch stability: a stable trim with positive lift at 2-16 deg and >= MIN_MARGIN static margin
        # at glide (5 m/s) and throw (6.5 m/s) speed. Run 4 showed the score alone drifts to neutral / unstable
        # designs that fly a 4-s pitch-up transient instead of a glide.
        if require_stability:
            stab = {}
            for Vs in (5.0, 6.5):
                tr = tab.trim(Vs, 2.0, 16.0)
                stab[Vs] = tr
                if tr is None or not (tr["sm"] >= MIN_MARGIN):
                    res["why"] = (f"statically unstable at {Vs} m/s (no stable trim at 2-16 deg)" if tr is None else
                                  f"static margin {100 * tr['sm']:.1f} % < {100 * MIN_MARGIN:.0f} % at {Vs} m/s")
                    res["static_margin"] = tr["sm"] if tr else None
                    res["seconds"] = time.time() - t0
                    return res
            res["static_margin"] = float(min(t["sm"] for t in stab.values()))
            res["trim_alpha_5"] = stab[5.0]["alpha"]
        if require_lateral:
            lc = lateral_check(tab)
            res["lateral"] = {k: v for k, v in lc.items() if k != "modes"}
            if not lc["ok"]:
                res["why"] = lc["why"]
                res["seconds"] = time.time() - t0
                return res
        # multi-fidelity correction: the RANS calibration is built into the table (build_table, surrogate.calib);
        # use_surrogate only records which calibration was active (stage D re-ranks after its refit in stage C)
        res["calibration"] = tab.meta.get("calib")
        fl = fly_scores(tab, score, gusts)
        why = fl.pop("why")
        if why:
            res["why"] = why
        landed = fl.pop("valid")
        res.update(fl)
        trim = tab.trim(5.0) or {}
        res.update(valid=bool(landed), trim_alpha=trim.get("alpha"), trim_LD=trim.get("LD"), mass=float(plane.mass),
                   span=float(plane.extents()["span"]), length=float(plane.extents()["length"]), S=float(tab.S),
                   cuts=int(d.engine.n_cuts))
        res["score_version"] = score
        res["score"] = score_of(res, score)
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
    def __init__(self, workers: int = 4, hours: float = 22.0, no_cfd: bool = False, size: float = 1.0):
        OUT.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.hours = hours
        self.no_cfd = no_cfd
        self.size = size                     # scales the number of designs in stages A, B, R and B2
        self.deadline = time.time() + hours * 3600
        self.state_path = OUT / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"stage": "A", "started": time.time()}
        self.evals = []
        if (OUT / "evals.jsonl").exists():
            for line in (OUT / "evals.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.evals.append(json.loads(line))
        self.pool = None

    def _reserve(self, hours: float, frac: float) -> float:
        """Seconds to keep for later stages: `hours` for a full study, `frac` of the budget for short runs."""
        return min(hours, frac * self.hours) * 3600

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

    def best(self, n=10, family=None, tag_prefix=None, calib="final"):
        """Best valid evaluations. Once stage C has fixed the final calibration (state['final_calib']), only scores
        computed with it count by default (run 6: the refit after the hall-of-fame RANS made 19 of the top 24
        stage-B designs statically unstable - the optimiser had parked them on the 3 % margin of the old one)."""
        want = self.state.get("final_calib") if calib == "final" else calib
        ev = [e for e in self.evals if e.get("valid") and (family is None or e.get("family") == family)
              and (tag_prefix is None or e.get("tag", "").startswith(tag_prefix))
              and (want is None or e.get("calibration") == want)]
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

    def prior_seeds(self, n_per_family: int = 15) -> list[dict]:
        """Best designs of an earlier study (--seed-from), re-scored here with the current score."""
        src = self.state.get("seed_from")
        if not src or not (Path(src) / "evals.jsonl").exists():
            return []
        ev = [json.loads(x) for x in (Path(src) / "evals.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        ev = [e for e in ev if e.get("valid")]
        ev.sort(key=lambda e: -e["score"])
        out, seen = [], set()
        for fam in ("classic", "lock", "wide"):
            k = 0
            for e in ev:
                key = json.dumps({a: round(b, 4) if isinstance(b, float) else b for a, b in e["params"].items()},
                                 sort_keys=True)
                if e.get("family") == fam and key not in seen:
                    seen.add(key)
                    out.append(dict(e["params"]))
                    k += 1
                if k >= n_per_family:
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
                [dict(v) for v in FAMILY_PRESETS.values()] + self.prior_seeds()
        done_A = sum(1 for e in self.evals if e.get("tag", "").startswith("A"))
        params = seeds + [p for fam, n in per_family for p in sample(fam, max(4, int(n * self.size)), rng)]
        params = params[done_A:]
        log(f"stage A: {len(params)} designs to explore ({done_A} already done)")
        t0 = time.time()
        for i in range(0, len(params), 40):
            if self.time_left() < self._reserve(8.0, 0.4):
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
            seeds = self.best(max(1, round(starts_per_family * min(1.0, self.size * 2))), family=fam)
            for si, seed in enumerate(seeds):
                tag = f"B_{fam}_{si}"
                if any(e.get("tag") == tag for e in self.evals) and self.state.get(tag) == "done":
                    continue
                if self.time_left() < self._reserve(5.0, 0.25):
                    log("stage B: stopping early to keep time for verification")
                    break
                x, fx = dict(seed["params"]), seed["score"]
                sigma = 0.12
                for it in range(max(3, round(iters * min(1.0, self.size * 2)))):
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
        if self.no_cfd:
            log("stage C: skipped (--no-cfd): no RANS verification, the calibration stays as it is")
            self.state["stage"] = "R"
            self.save()
            return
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
                if SCORE not in ("v1", "v2"):        # lateral: one sideslip run (odd coefficients, C(0) from the sweep)
                    ids.append(db.add_run(did, 8.0, 5.0, 5.0, True, "study", "study_verify"))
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
        self._refit_calibration("hall-of-fame RANS")
        for rd in range(al_rounds):
            if self.time_left() < 2.5 * 3600:
                break
            props = pl.propose(al_n, kind="gp", designs=[e["params"] for e in hof], min_divergence_speed=12.0)
            log(f"stage C: active learning round {rd + 1}: {len(props)} runs")
            pl.run_queue(None, parallel=2, procs=12, n_iter=600)
            val = pl.validation_report("gp")
            r = pl.train("gp")
            log("stage C: blind validation rmse %s ; retrained n=%d R2 %s" % (
                {k: round(v, 4) for k, v in (val.get("rmse") or {}).items()}, r["metrics"]["n"],
                {k: round(v["r2"] or -9, 2) for k, v in r["metrics"]["cv"].items()}))
            self._refit_calibration(f"active-learning round {rd + 1}")
        self.state["stage"] = "R"
        self.save()

    def _final_calib(self):
        from .surrogate import calib
        rec = calib.load_active()
        return rec["version"] if rec else None

    def stage_R(self, per_family=200):
        """Re-score the best designs of every family with the final calibration (scores of stages A/B used the
        calibration active at the time; designs optimised against it sit on its stability boundary)."""
        self.state["final_calib"] = self._final_calib()
        self.save()
        done = {json.dumps(e["params"], sort_keys=True) for e in self.evals if e.get("tag") == "R"}
        todo = []
        per_family = max(10, int(per_family * self.size))
        for fam in ("classic", "lock", "wide"):
            todo += [e["params"] for e in self.best(per_family, family=fam, calib=None)
                     if json.dumps(e["params"], sort_keys=True) not in done]
        log(f"stage R: re-scoring {len(todo)} designs with the final calibration {self.state['final_calib']}")
        for i in range(0, len(todo), 40):
            self.run_batch(todo[i:i + 40], "R")
            ev = [e for e in self.evals if e.get("tag") == "R"]
            b = self.best(1)
            log(f"stage R: {len(ev)} re-scored, {sum(1 for e in ev if e.get('valid'))} still valid"
                + (f", best {b[0]['score']:.2f} ({b[0]['family']})" if b else ""))
        for fam in ("classic", "lock", "wide"):
            ev = [e for e in self.evals if e.get("tag") == "R" and e.get("family") == fam]
            log(f"stage R: {fam}: {sum(1 for e in ev if e.get('valid'))}/{len(ev)} still valid")
        self.state["stage"] = "B2"
        self.save()

    def stage_B2(self, starts_per_family=2, iters=12, lam=6):
        """Short re-optimisation under the final calibration from the best re-scored designs of each family."""
        rng = np.random.default_rng(11)
        for fam in ("classic", "lock", "wide"):
            sp = space(fam)
            keys = [k for k in sp if k not in ("landscape",)]
            for si, seed in enumerate(self.best(max(1, round(starts_per_family * min(1.0, self.size * 2))), family=fam)):
                tag = f"B2_{fam}_{si}"
                if self.state.get(tag) == "done":
                    continue
                x, fx = dict(seed["params"]), seed["score"]
                sigma = 0.08
                for it in range(max(3, round(iters * min(1.0, self.size * 2)))):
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
                        sigma = min(0.2, sigma * 1.5)
                    else:
                        sigma = max(0.02, sigma * 0.8)
                    log(f"stage B2 {tag} it {it}: best {fx:.2f}, sigma {sigma:.3f}")
                self.state[tag] = "done"
                self.save()
        self.state["stage"] = "D"
        self.save()

    def _refit_calibration(self, why: str):
        from .surrogate import calib
        rec = calib.refit()
        if rec:
            cv = rec["cv"]
            log(f"calibration refit ({why}): {rec['designs']} designs, n={rec['n']}, LOO-design RMSE Cm "
                f"{cv['Cm_corr']:.4f} vs {cv['Cm_none']:.4f} (gate {cv['gate_Cm']}), CL {cv['CL_corr']:.4f} vs "
                f"{cv['CL_none']:.4f} (gate {cv['gate_CL']}), Cl_beta {cv.get('Clb_corr', float('nan')):.4f} vs "
                f"{cv.get('Clb_none', float('nan')):.4f} (gate {cv.get('gate_lat')}), version {rec['version']}")
            self.state.setdefault("calibrations", []).append({"why": why, "version": rec["version"], "cv": cv})
            self.save()

    def stage_D(self, n=24):
        top = self.best(n)
        log(f"stage D: re-evaluating {len(top)} designs with the refitted RANS calibration + gust robustness")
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
        if self.state["stage"] == "A" and not self.evals:
            self._refit_calibration("study start (existing RANS)")
        stages = {"A": self.stage_A, "B": self.stage_B, "C": self.stage_C, "R": self.stage_R, "B2": self.stage_B2,
                  "D": self.stage_D, "E": self.stage_E}
        while self.state["stage"] in stages:
            st = self.state["stage"]
            t0 = time.time()
            stages[st]()
            log(f"stage {st} finished in {(time.time() - t0) / 3600:.2f} h")
        if self.pool is not None:
            self.pool.close()


def main():
    global OUT, SCORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=22.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="study folder (default data/study)")
    ap.add_argument("--score", default="v3", choices=("v1", "v2", "v3"))
    ap.add_argument("--seed-from", default=None, help="earlier study folder whose best designs seed stage A")
    ap.add_argument("--no-stability", action="store_true", help="do not require static pitch stability (run 4)")
    ap.add_argument("--no-lateral", action="store_true", help="do not require lateral-directional stability (runs 1-7)")
    ap.add_argument("--no-cfd", action="store_true",
                    help="skip stage C (RANS verification + active learning; needs OpenFOAM): low fidelity only")
    ap.add_argument("--size", type=float, default=1.0,
                    help="scale the number of designs in stages A, B and B2 (e.g. 0.1 for a quick tutorial run)")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out).resolve()
    SCORE = a.score
    os.environ["PAPERFOLD_STUDY_OUT"] = str(OUT)       # spawned workers re-import this module
    os.environ["PAPERFOLD_STUDY_SCORE"] = SCORE
    global STABILITY
    STABILITY = not a.no_stability
    os.environ["PAPERFOLD_STUDY_STABILITY"] = "1" if STABILITY else "0"
    global LATERAL
    LATERAL = not a.no_lateral
    os.environ["PAPERFOLD_STUDY_LATERAL"] = "1" if LATERAL else "0"
    st = Study(a.workers, a.hours, no_cfd=a.no_cfd, size=a.size)
    st.state.setdefault("score", SCORE)               # the report states the score formula (was only set with --seed-from)
    st.save()
    if a.seed_from and "seed_from" not in st.state:
        st.state["seed_from"] = str(Path(a.seed_from).resolve())
        st.state["score"] = SCORE
        st.save()
    st.run()


if __name__ == "__main__":
    main()

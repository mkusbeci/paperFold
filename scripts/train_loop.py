"""Surrogate training loop (CLI).

    uv run python scripts/train_loop.py --presets --lhs 12 --per-design 3 --rounds 2 --al 8

1. queue preset runs (alpha sweep at 5 m/s) and/or a Latin-hypercube batch
2. run the CFD queue (OpenFOAM in WSL, `--parallel` cases x `--procs` MPI ranks)
3. train the surrogate (GP by default) with 5-fold cross-validation
4. active learning: propose `--al` new cases, run them, report validation error
   of the previous model on them, retrain; repeat `--rounds` times
"""
import argparse
import json
import time

from paperfold.surrogate import db
from paperfold.surrogate import pipeline as pl


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", action="store_true")
    ap.add_argument("--lhs", type=int, default=0)
    ap.add_argument("--per-design", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--al", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--kind", default="gp")
    ap.add_argument("--max-runs", type=int, default=None)
    a = ap.parse_args()
    jid = db.add_job("train_loop", json.dumps(vars(a)))
    if a.presets:
        log("queued presets", len(pl.add_preset_runs()))
    if a.lhs:
        log("queued LHS", len(pl.initial_batch(a.lhs, a.per_design, seed=a.seed)))
    prog = lambda f, m: (log(f"{f*100:5.1f}%", m), db.update_job(jid, progress=f, message=m))
    log("running queue:", len(db.runs("queued")))
    pl.run_queue(a.max_runs, parallel=a.parallel, procs=a.procs, n_iter=a.iters, progress=prog)
    res = None
    try:
        res = pl.train(a.kind)
        log("trained", a.kind, "n=", res["metrics"]["n"], {k: round(v["rmse"], 4) for k, v in res["metrics"]["cv"].items()})
    except Exception as e:
        log("train failed", e)
    for r in range(a.rounds):
        props = pl.propose(a.al, kind=a.kind)
        log(f"round {r+1}: proposed", [(round(p['alpha'],1), round(p['beta'],1), round(p['V'],1)) for p in props])
        pl.run_queue(None, parallel=a.parallel, procs=a.procs, n_iter=a.iters, progress=prog)
        val = pl.validation_report(a.kind)
        log("validation on new runs:", val.get("n"), {k: round(v, 4) for k, v in (val.get("rmse") or {}).items()})
        res = pl.train(a.kind)
        log("retrained n=", res["metrics"]["n"], {k: round(v["rmse"], 4) for k, v in res["metrics"]["cv"].items()})
    db.update_job(jid, status="done", progress=1.0, message="finished", result={"model": res["id"] if res else None})


if __name__ == "__main__":
    main()

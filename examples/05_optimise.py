"""Tutorial 5 – optimise a design with a small evolution strategy, then print the winner.

    uv run python examples/05_optimise.py [--family lock] [--generations 8] [--lam 6] [--workers 6]

A (1 + lambda) evolution strategy: every generation mutates the current best design lambda times (Gaussian steps
scaled to each parameter's range), evaluates the children in parallel with ``paperfold.study.evaluate`` and keeps
the best one; the step size grows after a success and shrinks after a failure. This is the same algorithm as the
study's stage B, for one family and one start. ~4 min with the defaults on 6 cores.

Writes examples/output/optimised_<family>.json / .pdf (fold template) and optimise_<family>.png (progress).
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paperfold.export import export_template
from paperfold.geometry.families import FAMILY_PRESETS, family_defaults
from paperfold.study import clip, evaluate, space

OUT = Path(__file__).with_name("output")
STARTS = {"classic": {"family": "classic", "nose_angle1": 42.0, "nose_angle2": 20.0, "nose_drop": 0.025,
                      "keel_nose": 0.012, "keel_tail": 0.020, "dihedral": 4.0, "elevator": 10.0},
          "lock": dict(FAMILY_PRESETS["nakamura"], elevator=8.0),
          "wide": dict(FAMILY_PRESETS["wide_glider"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="classic", choices=("classic", "lock", "wide"))
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--lam", type=int, default=6, help="children per generation")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    sp = space(a.family)                                    # {name: (min, max, default, unit, description)}
    keys = [k for k in sp if k not in ("landscape", "gsm")]  # keep the sheet orientation and the paper fixed
    x = clip(a.family, dict(family_defaults(a.family), **STARTS[a.family]))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        best = evaluate(x)
        print(f"start: score {best['score']:.2f}" + ("" if best["valid"] else f" (invalid: {best.get('why')})"))
        sigma, history = 0.08, [best["score"]]
        for gen in range(a.generations):
            children = []
            for _ in range(a.lam):
                c = dict(x)
                for k in keys:
                    lo, hi = sp[k][0], sp[k][1]
                    c[k] = x[k] + rng.normal() * sigma * (hi - lo)
                children.append(clip(a.family, c))           # back into the bounds, keel_tail >= keel_nose
            results = list(pool.map(evaluate, children))
            top = max(results, key=lambda r: r["score"])
            n_valid = sum(r["valid"] for r in results)
            if top["score"] > best["score"]:
                x, best = dict(top["params"]), top
                sigma = min(0.2, sigma * 1.5)                # success: larger steps
            else:
                sigma = max(0.02, sigma * 0.8)               # failure: smaller steps
            history.append(best["score"])
            print(f"generation {gen + 1:2d}: {n_valid}/{a.lam} children valid, best score {best['score']:.2f} "
                  f"(mean {best.get('distance', 0):.2f} m, gusts {best.get('gust_mean', 0):.2f} m), step {sigma:.3f}")

    print("\nbest design:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in x.items()}))
    (OUT / f"optimised_{a.family}.json").write_text(json.dumps({"params": x, "result": best}, indent=1, default=float))
    export_template(x, OUT / f"optimised_{a.family}.pdf", json_out=False, title=f"optimised {a.family}")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(range(len(history)), history, "o-")
    ax.set(xlabel="generation", ylabel="best score v2", title=f"(1+{a.lam})-ES, {a.family} family")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"optimise_{a.family}.png", dpi=120)
    print("written", OUT / f"optimised_{a.family}.pdf", "and the progress plot")


if __name__ == "__main__":
    main()

"""Tutorial 4 – score designs the way the study does, and sweep one parameter.

    uv run python examples/04_score_and_sweep.py

``paperfold.study.evaluate(params)`` is the study's complete judge of one design: fold -> rule checks -> aero
table -> divergence check -> static-stability rule -> three standard throws + three gust flights -> score.
Score v2 = 0.45 * mean distance + 0.25 * worst distance + 0.30 * gust distance (0 for an invalid design).
Writes examples/output/elevator_sweep.png.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paperfold.study import evaluate

OUT = Path(__file__).with_name("output")
MY_DART = {"family": "classic", "nose_angle1": 42.0, "nose_angle2": 20.0, "nose_drop": 0.025,
           "keel_nose": 0.012, "keel_tail": 0.020, "dihedral": 4.0, "elevator": 8.0}


def show(label, r):
    if r["valid"]:
        print(f"{label:22s} score {r['score']:5.2f} | mean {r['distance']:5.2f} m, worst {r['worst']:5.2f} m, "
              f"gusts {r['gust_mean']:5.2f} m | static margin {100 * r['static_margin']:4.1f} %, "
              f"trim {r['trim_alpha_5']:4.1f} deg | {r['seconds']:.0f} s")
    else:
        print(f"{label:22s} INVALID: {r.get('why')}")


if __name__ == "__main__":            # needed for process pools on Windows
    OUT.mkdir(exist_ok=True)
    # 1. one design -----------------------------------------------------------------------------------------------
    show("my dart", evaluate(MY_DART))

    # 2. a parameter sweep in parallel (each evaluation takes ~10-20 s on one core) ------------------------------
    elevators = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    designs = [dict(MY_DART, elevator=e) for e in elevators]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate, designs))
    for e, r in zip(elevators, results):
        show(f"elevator {e:4.1f} deg", r)

    # 3. plot: too little up-elevator -> unstable or dives; too much -> slow, steep glide ------------------------
    ok = [(e, r) for e, r in zip(elevators, results) if r["valid"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([e for e, _ in ok], [r["score"] for _, r in ok], "o-", label="score v2")
    ax.plot([e for e, _ in ok], [r["distance"] for _, r in ok], "s--", label="mean distance [m]")
    ax.plot([e for e, _ in ok], [r["gust_mean"] for _, r in ok], "^:", label="gust distance [m]")
    for e, r in zip(elevators, results):
        if not r["valid"]:
            ax.axvline(e, color="red", alpha=0.25)
    ax.set(xlabel="elevator [deg, + = trailing edge up]", title="my dart: elevator sweep (red: invalid)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "elevator_sweep.png", dpi=120)
    print("written", OUT / "elevator_sweep.png")

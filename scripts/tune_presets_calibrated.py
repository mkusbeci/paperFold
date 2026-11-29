"""Elevator of every preset for a stable 5 m/s glide on the calibrated low-fidelity aero table (the table the
study and the flight simulator use). Prints the suggested values; presets are edited by hand.

    uv run python scripts/tune_presets_calibrated.py [name ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperfold.flight.aerotable import build_table  # noqa: E402
from paperfold.geometry.designs import PRESETS, build, default_params  # noqa: E402
from paperfold.geometry.families import FAMILY_PRESETS  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402

ALL = {**{k: dict(default_params(), **v) for k, v in PRESETS.items()},
       **{k: dict(default_params(), **v) for k, v in FAMILY_PRESETS.items()}}


def trim(p, el):
    q = dict(p, elevator=el)
    tab, _ = build_table(PaperPlane(build(q)), alphas=np.arange(-5, 25.01, 1.0), betas=np.array([-5.0, 0.0, 5.0]),
                         speeds=np.array([4.0, 6.5]), n_modes=8)
    return tab.trim(5.0, 2.0, 16.0)


for name in sys.argv[1:] or ALL:
    p, best = ALL[name], None
    for el in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0):
        if abs(el) < 1e-9 and abs(p.get("elevator", 0)) < 1e-9:
            pass
        t = trim(p, el)
        txt = f"trim {t['alpha']:.1f} deg, V {t['V_glide']:.2f} m/s, margin {100 * t['sm']:.1f} %" if t else "no stable trim"
        print(f"  {name:14s} elevator {el:4.1f}: {txt}", flush=True)
        if t and t["sm"] >= 0.03 and (best is None or abs(t["V_glide"] - 5.0) < abs(best[1]["V_glide"] - 5.0)):
            best = (el, t)
    print(f"{name}: current elevator {p.get('elevator')}, BEST", (best[0], round(best[1]["alpha"], 1),
                                                                    round(best[1]["V_glide"], 2)) if best else None,
          flush=True)

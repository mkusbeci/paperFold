"""Fold-sequence review videos (same renderer as the final video) for a few designs.

    uv run python scripts/render_fold_review.py [--study data/study_run6] [--out <promo>/fold_review]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperfold.geometry.designs import PRESETS, default_params  # noqa: E402
from paperfold.geometry.families import FAMILY_PRESETS  # noqa: E402
from paperfold.viz.foldrender import fold_penetrations, render_fold_video_v2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--study", default="data/study_run6")
ap.add_argument("--out", default=str(Path(os.environ.get("PAPERFOLD_PROMO_DIR", Path.home() / "OneDrive" / "paperFold"))
                                     / "fold_review"))
a = ap.parse_args()
items = [("Nakamura lock (preset)", dict(default_params(), **FAMILY_PRESETS["nakamura"])),
         ("classic arrow (preset)", dict(default_params(), **PRESETS["arrow"])),
         ("wide glider (preset)", dict(default_params(), **FAMILY_PRESETS["wide_glider"]))]
ev_path = Path(a.study) / "evals.jsonl"
if ev_path.exists():
    ev = [json.loads(x) for x in ev_path.read_text().splitlines() if x.strip()]
    ok = [e for e in ev if e.get("valid")]
    if ok:
        best = max(ok, key=lambda e: e["score"])
        items.append((f"run-6 best so far ({best['family']}, score {best['score']:.2f})", best["params"]))
Path(a.out).mkdir(parents=True, exist_ok=True)
for name, p in items:
    pen = sum(fold_penetrations(p, n=21).values())
    r = render_fold_video_v2(p, name=name.split(" (")[0].replace(" ", "_"), out_dir=a.out)
    print(f"{name}: {r['path']}  ({r['frames']} frames, paper-through-paper events: {pen})", flush=True)

"""Study headline under a structural model: RANS-anchored flights + trims (same evaluation as the RANS acceptance).

    uv run python scripts/struct_flight_compare.py --tag v1 [--ids 591 463]
    PAPERFOLD_STRUCTURE=v2 PAPERFOLD_DB=data/struct_dev/paperfold_v2.db uv run python scripts/struct_flight_compare.py --tag v2

Uses rans_anchor_check.check (aero table of the active structural model, shifted onto the design's RANS points in
the active database). Writes data/struct_dev/flights_<tag>.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paperfold.model import structure_model  # noqa: E402
from paperfold.surrogate import db  # noqa: E402
from rans_anchor_check import check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--ids", type=int, nargs="+", default=[591, 463])
a = ap.parse_args()
out = {"structure": structure_model(), "db": str(db.DB_PATH), "designs": {}}
for did in a.ids:
    r = check(did)
    out["designs"][str(did)] = r
    t5 = (r.get("anchored_trim") or {}).get("5.0")
    raw = (r.get("raw_trim") or {}).get("5.0")
    print(f"{a.tag} {did}: mean {r.get('distance', float('nan')):.2f} m  worst {r.get('worst', float('nan')):.2f}  "
          f"gust {r.get('gust_mean', float('nan')):.2f}  score {r.get('score_v2', float('nan')):.2f}  "
          f"anchored trim {t5}  raw(lofi) trim {raw}  rans_trim {r.get('rans_trim')}  {r.get('why', '')}", flush=True)
(ROOT / "data" / "struct_dev" / f"flights_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))

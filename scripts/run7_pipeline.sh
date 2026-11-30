#!/usr/bin/env bash
# Run 7 (after the centre-line slot fix, 2026-11-29): set slotted RANS runs aside, re-sweep calibration designs,
# full study, RANS acceptance and the arrow's RANS check.  Resumable step by step (markers in data/study_run7).
set -e
cd /d/paperFold
PY=.venv/Scripts/python
OUT=data/study_run7
mkdir -p $OUT/report
step() { [ -f $OUT/.done_$1 ] && { echo "skip $1"; return 1; }; echo "=== $(date '+%F %T') step $1"; return 0; }
if step mark; then $PY scripts/mark_slot_runs.py && touch $OUT/.done_mark; fi
if step prep; then $PY scripts/run7_prep.py --per-family 9 && touch $OUT/.done_prep; fi
if step study; then $PY -m paperfold.study --hours 20 --workers 8 --out $OUT --score v2 --seed-from data/study_run6 \
    && touch $OUT/.done_study; fi
if step accept; then $PY scripts/rans_acceptance.py --study $OUT > $OUT/acceptance.log 2>&1 && touch $OUT/.done_accept; fi
if step arrow; then PAPERFOLD_STUDY_OUT=$(pwd)/$OUT $PY - <<'PYEOF' && touch $OUT/.done_arrow
import json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from rans_anchor_check import check
if __name__ == "__main__":
    ids = json.load(open("data/rootfix_ids.json"))
    r = check(int(ids["4"]), False)
    r.update(name="arrow", family="classic")
    open("data/study_run7/report/arrow_rans.json", "w").write(json.dumps(r, indent=1, default=float))
    print({k: r.get(k) for k in ("valid", "score_v2", "distance", "worst", "gust_mean", "rans_trim")})
PYEOF
fi
cp -n data/study_run6/report/flap_fix.json $OUT/report/ 2>/dev/null || true
echo "=== $(date '+%F %T') pipeline finished"

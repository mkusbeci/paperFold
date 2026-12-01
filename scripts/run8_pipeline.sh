#!/usr/bin/env bash
# Run 8 (2026-12-01, after the coupled URANS flight found run 7's champion directionally unstable): score v3 with
# disturbed throws, lateral-directional stability required (flight.stability), lateral RANS calibration (Cl_beta),
# a sideslip RANS run per hall-of-fame design, lateral acceptance criteria (RANS Cn_beta > 0, lateral modes of the
# RANS-anchored glide) and the arrow's sideslip runs for the baseline. Resumable step by step (markers in $OUT).
set -e
cd /d/paperFold
PY=.venv/Scripts/python
OUT=data/study_run8
WORKERS=${WORKERS:-6}
mkdir -p $OUT/report
step() { [ -f $OUT/.done_$1 ] && { echo "skip $1"; return 1; }; echo "=== $(date '+%F %T') step $1"; return 0; }
if step study; then $PY -m paperfold.study --hours 22 --workers $WORKERS --out $OUT --score v3 --seed-from data/study_run7 \
    && touch $OUT/.done_study; fi
if step accept; then $PY scripts/rans_acceptance.py --study $OUT > $OUT/acceptance.log 2>&1 && touch $OUT/.done_accept; fi
if step arrow; then PAPERFOLD_STUDY_OUT=$(pwd)/$OUT $PY - <<'PYEOF' && touch $OUT/.done_arrow
import json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
from rans_acceptance import ensure_lateral, run_cfd, LAT_ALPHAS_FINAL
from rans_anchor_check import check
if __name__ == "__main__":
    ids = json.load(open("data/rootfix_ids.json"))
    did = int(ids["4"])                     # the arrow preset on the slot-free surface (design 463)
    ensure_lateral(did, LAT_ALPHAS_FINAL)
    run_cfd()
    r = check(did, False)
    r.update(name="arrow", family="classic")
    open("data/study_run8/report/arrow_rans.json", "w").write(json.dumps(r, indent=1, default=float))
    print({k: r.get(k) for k in ("valid", "score", "distance", "worst", "gust_mean", "disturbed", "rans_trim",
                                 "rans_Cn_beta")})
PYEOF
fi
echo "=== $(date '+%F %T') pipeline finished"

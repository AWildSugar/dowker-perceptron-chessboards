#!/bin/bash
# Full run on the Mac mini: 3 processes on disjoint seeds (each writes its own out/seeds/<seed>.json), then a single
# process that retries the input complexes (App_I, Sub_I, trained) that were truncated below degree 3 with a larger
# budget (simplex trees up to 1.2e8, about 35 GB), then the summary.
cd "$(dirname "$0")"
mkdir -p out/logs
PY=${PY:-$HOME/project/1_plain_filts/.venv/bin/python}
$PY planted.py | tee out/logs/out_planted.txt
$PY run_barcodes.py --seeds 0 3 6 9 12 15 18 21 24 27 "$@" > out/logs/out_run0.txt 2>&1 &
$PY run_barcodes.py --seeds 1 4 7 10 13 16 19 22 25 28 "$@" > out/logs/out_run1.txt 2>&1 &
$PY run_barcodes.py --seeds 2 5 8 11 14 17 20 23 26 29 "$@" > out/logs/out_run2.txt 2>&1 &
wait
$PY run_barcodes.py --upgrade --complexes App_I Sub_I --forms trained --max-dim 3 2 --max-faces 1.2e8 \
    --time-limit 1800 > out/logs/out_run_upgrade.txt 2>&1
$PY summarize.py

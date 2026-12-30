#!/bin/bash
# Higher-degree input complexes over the top levels where they fit (see input_levels.py). Two processes, ~20 GB each.
cd "$(dirname "$0")"
mkdir -p out/logs
PY=${PY:-$HOME/project/1_plain_filts/.venv/bin/python}
$PY input_levels.py --seeds 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 "$@" > out/logs/out_levels0.txt 2>&1 &
$PY input_levels.py --seeds 1 3 5 7 9 11 13 15 17 19 21 23 25 27 29 "$@" > out/logs/out_levels1.txt 2>&1 &
wait

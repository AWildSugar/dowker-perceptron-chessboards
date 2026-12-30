"""Input complexes in higher degree over the top levels where they fit.

The main run (run_barcodes.py) uses one skeleton truncation for the whole grid, so an input complex whose bottom
levels are too large is reported in degree <= 1 only, although its top levels are small.  Here, for each input
complex stored with max_dim 1 or 2 (or too large) in out/seeds, and for max_dim k = 3 and then 2, the telescope is
computed on the top part GRID[:n] of the grid, with n the largest number of levels whose truncated skeleton fits the
budget.  The bars are those of the same filtration restricted to the levels t >= GRID[n-1]: exact in degrees <= k on
those levels (a bar alive at the last level is alive at least down to GRID[n-1]).

Both sides of every relation are units: App*(R_L u R_R) has the tagged hidden units as vertices and the input units
of both sides as witnesses; Sub* is computed through its Dowker dual App° (hidden units x tagged input units).

Output: out/input_levels/<seed>.json, {kind: {complex key: [{max_dim, levels, t_min, bars, betti, seconds}]}}.
usage: input_levels.py --seeds 0 3 ... [--forms trained] [--max-faces 6e7] [--time-limit 1800]
"""
import argparse
import json
import os
import time
from math import comb

import numpy as np

from common import load, fit_units, SEEDS
from common import OUT
from run_barcodes import matrix
from telescope import GRID, core, telescope_bars, betti_by_level


def estimate(M, n, m):
    """Upper bound on the m-subsets generated for the top n levels (facets of the cores, no prisms)."""
    tot = 0
    for t in GRID[:n]:
        B = M >= t
        rows, cols, _ = core(B)
        S = B[np.ix_(rows, cols)]
        tot += sum(comb(int(k), m) for k in S.sum(0))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS)
    ap.add_argument('--forms', nargs='*', default=['trained'])
    ap.add_argument('--max-faces', type=float, default=6e7)
    ap.add_argument('--time-limit', type=float, default=1800)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, 'input_levels'), exist_ok=True)
    log = open(os.path.join(OUT, 'input_levels.log'), 'a')

    def say(msg):
        print(msg, flush=True)
        print(msg, file=log, flush=True)

    for seed in a.seeds:
        stored = json.load(open(os.path.join(OUT, 'seeds', f'{seed}.json')))
        path = os.path.join(OUT, 'input_levels', f'{seed}.json')
        res = json.load(open(path)) if os.path.exists(path) else {}
        net = load(seed)
        units, kinds = fit_units(net)
        for kind, kd in stored['kinds'].items():
            for cx in ('App', 'Sub'):
                for form in a.forms:
                    key = f'{cx}_I_{form}'
                    c = kd['complexes'].get(key)
                    if c is None or (c['bars'] is not None and (c['max_dim'] is None or c['max_dim'] >= 3)):
                        continue
                    if key in res.get(kind, {}):
                        continue
                    us = kinds[kind]
                    M = matrix(net, us, key.rsplit('_', 1)[0], form)
                    out = []
                    for md in (3, 2):
                        n = len(GRID)
                        while n > 0 and estimate(M, n, md + 2) > a.max_faces:
                            n -= 1
                        while n > 0:
                            t0 = time.time()
                            bars, info = telescope_bars(M, GRID[:n], max_dim=md, max_faces=a.max_faces,
                                                        max_gen=a.max_faces, time_limit=a.time_limit)
                            if bars is not None:
                                break
                            n -= 1
                        if n == 0:
                            say(f'seed {seed:2d} {kind} {key} max_dim {md}: does not fit at the top level')
                            continue
                        r = dict(max_dim=md, levels=n, t_min=GRID[n - 1], bars=bars,
                                 betti=betti_by_level(bars, GRID[:n]), seconds=round(time.time() - t0, 1))
                        out.append(r)
                        say(f'seed {seed:2d} {kind} {key} max_dim {md}: levels 0.95..{GRID[n - 1]} '
                            f'top {r["betti"][0]} last {r["betti"][-1]} ({r["seconds"]}s)')
                        if n == len(GRID):
                            break
                    res.setdefault(kind, {})[key] = out
                    json.dump(res, open(path, 'w'))


if __name__ == '__main__':
    main()

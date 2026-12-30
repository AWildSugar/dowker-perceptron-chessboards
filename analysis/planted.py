"""Sanity checks of the pipeline (well under a minute).

  planted line      ideal standard circuit, A = (2, 1, 0, -1, -2) on the 5 points, one unit for every cell (p, q):
                    App*(R_L) and App*(R_R) have (1, 11) above 1/2 and (1, 0, 0, 1) from 1/2 down.
                    The grid avoids the critical value 1/2.
  planted pentagon  A_k = cos(2 pi (j - k) / 5), five functions: App*(R_L) is (1, 0, 0, 56) at the top (the
                    chessboard complex M_{5,5}); top three levels only.
  equalities        on the planted line (sides L, R, I) and on seed 1 (standard kind, side L), for App* and Sub*: the complex as defined = its Dowker dual (App° for Sub*, Sub° for App*), when
                    both fit; strong collapse = clarification only; truncated at max_dim 2 = the computed bars in
                    degrees <= 2.

    python3 planted.py
"""
import time
from collections import Counter

import numpy as np

from common import E, _gset, classify, fit_units, load, app_matrix, sub_matrix
from telescope import GRID, dowker_bars, telescope_bars


def planted(As):
    X = _gset('S4')
    Wa, Wb, WU = [], [], []
    for A in As:
        A = np.asarray(A, float)
        for p in range(5):
            for q in range(5):
                Wa.append(A[X.lab_left[p]])
                Wb.append(-A[X.lab_right[q]])
                WU.append(-(X.lab_right[q] == p).astype(float))
    return dict(Wa=np.array(Wa), Wb=np.array(Wb), WU=np.array(WU).T)


def summary(bars):
    if bars is None:
        return 'too large'
    return ', '.join(f"H{k} {m} x [{b}, {'.' if d is None else d})" for (k, b, d), m in
                     sorted(Counter(map(tuple, bars)).items(), key=lambda x: (x[0][0], -x[0][1])))


def same(a, b):
    return a is not None and b is not None and Counter(map(tuple, a)) == Counter(map(tuple, b))


def checks(name, net, us, grid, sides=('L', 'R', 'I')):
    """For App* and Sub* of each side: both orientations (dowker_bars), strong collapse against clarification only,
    and truncation at max_dim 2 against the computed bars in degrees <= 2."""
    ok = True
    for side in sides:
        for cx, M in (('App*', app_matrix(net, us, side)), ('Sub*', sub_matrix(net, us, side).T)):
            res = dowker_bars(M, grid=grid)
            md, bars = res['max_dim'], res['bars']
            r = dict(dual=res['agree'])
            o, MM = ('def', M) if res['def']['bars'] is not None else ('dual', M.T)
            r['collapse'] = same(bars, telescope_bars(MM, grid, max_dim=md, strong=False)[0])
            if md is None or md > 2:
                r['truncation'] = same([b for b in bars if b[0] <= 2], telescope_bars(MM, grid, max_dim=2)[0])
            ok &= all(v is not False for v in r.values())
            print(f'  {name} {cx}({side}) max_dim {md}: {summary(bars)}')
            print(f'  {"":{len(name)}} checks {r}', flush=True)
    return ok


if __name__ == '__main__':
    t0 = time.time()
    line = planted([[2, 1, 0, -1, -2]])
    units, kinds = fit_units(line)
    print('line kinds', {k: len(v) for k, v in kinds.items()}, classify('S4', kinds['S4'], line))
    grid = [0.95, 0.9, 0.7, 0.55, 0.45, 0.3]
    ok = checks('line', line, kinds['S4'], grid)
    pent = planted([np.cos(2 * np.pi * (np.arange(5) - k) / 5) for k in range(5)])
    units, kinds = fit_units(pent)
    print('pentagon kinds', {k: len(v) for k, v in kinds.items()}, classify('S4', kinds['S4'], pent))
    print('  pentagon L: App*', summary(telescope_bars(app_matrix(pent, kinds['S4'], 'L'), [0.95, 0.9, 0.85])[0]))
    net = load(1)
    units, kinds = fit_units(net)
    ok &= checks('seed 1 S4', net, kinds['S4'], GRID[::3], sides=('L',))
    print('all equalities hold' if ok else 'AN EQUALITY FAILED', f'({time.time() - t0:.0f}s)')

"""Barcodes of the weight complexes of every circuit (kind) of each S5 network, trained weights and fit form.

For every network in data/S_5:
  1. fit every hidden unit on every transitive S5-set and sort the kept units into kinds; label each kind's circuit
     (well-formed / a-bad / rho-bad), common.py;
  2. for every kind with at least --min-units units and every relation R in R_L, R_R, R_L u R_R (sides L, R, I),
     compute on the grid 0.95 ... 0.30 the bars of
        App*(R)  vertices the tagged hidden units, witnesses the input units (of the side);
        Sub*(R)  vertices the tagged input units (of the side), witnesses the hidden units;
     each in both orientations (as defined, and its Dowker dual: Sub° for App*, App° for Sub*), with automatic strong
     collapse and, when a complex is too large, the skeleton truncated along --max-dim (telescope.py);
     once from the trained weights and once from the fit form of the same units (same g_y).

    python3 run_barcodes.py [--seeds 0 1 ...] [--kinds S4 F20 ...] [--complexes App_L ...] [--forms trained fit]
                            [--max-dim none 3 2 1] [--time-limit 600] [--max-faces 3e7] [--redo | --upgrade]
Writes out/seeds/<seed>.json (one file per network, so several processes can run on disjoint seeds) and appends to
out/barcodes.log.  Complexes already in the file are skipped unless --redo.
"""
import argparse
import json
import os
import time

from common import OUT, SEEDS, app_matrix, classify, fit_units, load, sub_matrix
from telescope import GRID, betti_by_level, dowker_bars

COMPLEXES = ['App_L', 'App_R', 'Sub_L', 'Sub_R', 'App_I', 'Sub_I']
UNIT_KEYS = ('unit', 'g', 'kind', 'gset', 'irrep', 'irrep_r2', 'n', 'p', 'q', 'q_head', 'r2_left', 'r2_right',
             'r2_head', 'A_left', 'A_right', 'dropped')


def matrix(net, us, name, form):
    cx, side = name.split('_')
    if cx == 'App':
        return app_matrix(net, us, side, form)                  # tagged hidden units x input units
    return sub_matrix(net, us, side, form).T                     # tagged input units x hidden units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS)
    ap.add_argument('--kinds', nargs='*', default=None)
    ap.add_argument('--complexes', nargs='*', default=COMPLEXES)
    ap.add_argument('--forms', nargs='*', default=['trained', 'fit'])
    ap.add_argument('--max-dim', nargs='*', default=['none', '3', '2', '1'])
    ap.add_argument('--min-units', type=int, default=2)
    ap.add_argument('--time-limit', type=float, default=600)
    ap.add_argument('--max-faces', type=float, default=3e7)
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--upgrade', action='store_true',
                    help='recompute only complexes stored with a truncation below the first rung of --max-dim, and keep '
                         'the stored result unless the new one is less truncated')
    a = ap.parse_args()
    ladder = [None if m.lower() == 'none' else int(m) for m in a.max_dim]
    os.makedirs(os.path.join(OUT, 'seeds'), exist_ok=True)
    log = open(os.path.join(OUT, 'barcodes.log'), 'a')

    def say(msg):
        print(msg, flush=True)
        print(msg, file=log, flush=True)

    for seed in a.seeds:
        path = os.path.join(OUT, 'seeds', f'{seed}.json')
        old = json.load(open(path)) if os.path.exists(path) else {}
        net = load(seed)
        units, kinds = fit_units(net)
        res = dict(seed=seed, grid=GRID, units=[{k: u[k] for k in UNIT_KEYS if k in u} for u in units], kinds={})
        for kind, us in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
            lab = classify(kind, us, net)
            for u in us:                                          # points and signs after the Weyl alignment
                res['units'][u['unit']].update({k: u[k] for k in ('p', 'q', 'sign') if k in u})
            prev = old.get('kinds', {}).get(kind, {}).get('complexes', {})
            # keep every stored complex; the loop below only replaces the ones it is asked to compute
            k = res['kinds'][kind] = dict(label=lab, units=[u['unit'] for u in us], complexes=dict(prev))
            if len(us) < a.min_units or (a.kinds and kind not in a.kinds):
                k['complexes'] = prev
                continue
            for form in a.forms:
                for c in a.complexes:
                    key = f'{c}_{form}'
                    if a.upgrade:
                        old_r = prev.get(key)
                        if old_r is None or old_r['max_dim'] is None or (ladder[0] is not None and old_r['max_dim'] >= ladder[0]):
                            if old_r is not None:
                                k['complexes'][key] = old_r
                            continue
                    elif key in prev and not a.redo:
                        k['complexes'][key] = prev[key]
                        continue
                    t0 = time.time()
                    r = dowker_bars(matrix(net, us, c, form), ladder=ladder, time_limit=a.time_limit,
                                    max_faces=a.max_faces)
                    r['seconds'] = round(time.time() - t0, 1)
                    if a.upgrade and r['bars'] is None:
                        k['complexes'][key] = prev[key]
                        say(f"seed {seed:2d} {kind} {key}: no improvement on max_dim {prev[key]['max_dim']} ({r['seconds']}s)")
                        json.dump(res, open(path, 'w'))
                        continue
                    r['betti'] = None if r['bars'] is None else betti_by_level(r['bars'])
                    k['complexes'][key] = r
                    core = max(max(i[2] for i in r[o]['info']['levels']) for o in ('def', 'dual'))
                    say(f"seed {seed:2d} {kind:4s} {lab['label']:15s} {len(us):3d} units {key:14s} {r['seconds']:7.1f}s "
                        f"max_dim {r['max_dim']} core<={core} "
                        + ('TOO LARGE' if r['bars'] is None else f"{len(r['bars'])} bars, orientations "
                           + {True: 'agree', False: 'DISAGREE', None: 'one computed'}[r['agree']]))
                    json.dump(res, open(path, 'w'))
        json.dump(res, open(path, 'w'))


if __name__ == '__main__':
    main()

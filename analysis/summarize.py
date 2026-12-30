"""Summaries of out/seeds/*.json: per-kind tables for the text, a text summary and a figure of example barcodes.

    python3 summarize.py [--examples 1:S4 0:S4 9:S4 7:F20 1:A4 3:D6]
        -> out/summary.txt, out/summary.json, out/table_<kind>.tex, out/barcodes_examples.pdf
For each network, kind and complex: the bars (trained weights), the Betti numbers at the top (0.95) and bottom (0.30)
of the grid, whether the fit form gives the same bars, the truncation used (max_dim) and whether the two
orientations (the complex and its Dowker dual) were both computed and agree.
"""
import argparse
import glob
import json
import os
from collections import Counter

from common import OUT, gsets
from run_barcodes import COMPLEXES
from telescope import GRID

FLOOR = GRID[-1] - 0.05
TITLES = {'App_L': r'App$^\star(R_L)$', 'App_R': r'App$^\star(R_R)$', 'App_I': r'App$^\star(R_L\cup R_R)$',
          'Sub_L': r'Sub$^\star(R_L)$', 'Sub_R': r'Sub$^\star(R_R)$', 'Sub_I': r'Sub$^\star(R_L\cup R_R)$'}
ORDER = ['App_L', 'App_R', 'App_I', 'Sub_L', 'Sub_R', 'Sub_I']


def fmt_betti(b):
    return '(' + ','.join(map(str, b)) + ')' if b else '--'


def compact(bars):
    c = Counter(map(tuple, bars))
    return ', '.join(f"H{k}: {m} x [{b:.2f}, {'.' if d is None else format(d, '.2f')})"
                     for (k, b, d), m in sorted(c.items(), key=lambda x: (x[0][0], -x[0][1], -(x[0][2] or 0))))


def same(a, b):
    return a is not None and b is not None and Counter(map(tuple, a)) == Counter(map(tuple, b))


def load_all():
    res = {}
    for p in glob.glob(os.path.join(OUT, 'seeds', '*.json')):
        r = json.load(open(p))
        res[r['seed']] = r
    return dict(sorted(res.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', nargs='*', default=['1:S4', '0:S4', '9:S4', '7:F20', '1:A4', '3:D6'])
    a = ap.parse_args()
    res = load_all()
    base = {X.name: (X.label, X.n) for X in gsets()}
    labels = {}
    for r in res.values():
        for kind in r['kinds']:
            h = kind.split('/')[0]
            labels[kind] = base[h][0] if '/' not in kind else kind.split('/')[1] + f' on {base[h][1]} points'
    lines, rows = [], []
    for s, r in res.items():
        dropped = Counter(u.get('dropped', '').split(' ')[0] for u in r['units'] if u['kind'] is None)
        lines.append(f"seed {s}: kinds " + ', '.join(f"{k} {len(v['units'])}" for k, v in r['kinds'].items())
                     + f"; dropped: {dropped.get('input', 0)} (input rows), {dropped.get('head', 0)} (head row)")
        for kind, kd in r['kinds'].items():
            lab = kd['label']
            lines.append(f"  {kind} ({labels[kind]}, {lab['n']} points): {lab['label']}, {lab['units']} units"
                         + (f", cells {lab['cells']}/{lab['n'] ** 2} (+:{lab.get('cells_pos', '?')}, -:{lab.get('cells_neg', '?')}), sv {[round(x, 2) for x in lab['sv']]}"
                            if 'cells' in lab else ''))
            row = dict(seed=s, kind=kind, label=lab['label'], units=lab['units'], cells=lab.get('cells'),
                       cells_pos=lab.get('cells_pos'), cells_neg=lab.get('cells_neg'), n=lab['n'])
            for c in ORDER:
                tr, fi = kd['complexes'].get(f'{c}_trained'), kd['complexes'].get(f'{c}_fit')
                if tr is None:
                    continue
                if tr['bars'] is None:
                    lines.append(f"    {c:6s} trained: too large at every truncation")
                    row[c] = None
                    continue
                sf = same(tr['bars'], fi['bars']) if fi else None
                row[c] = dict(top=tr['betti'][0], bottom=tr['betti'][-1], same_fit=sf, max_dim=tr['max_dim'],
                              agree=tr['agree'])
                orient = {True: 'both orientations agree', False: 'ORIENTATIONS DISAGREE',
                          None: 'one orientation computed'}[tr['agree']]
                lines.append(f"    {c:6s} trained ({tr['seconds']}s, max_dim {tr['max_dim']}, {orient}): "
                             f"{compact(tr['bars'])}")
                lines.append(f"    {'':6s} top {fmt_betti(tr['betti'][0])}, bottom {fmt_betti(tr['betti'][-1])}; fit form "
                             + ('not computed' if fi is None or fi['bars'] is None else 'identical' if sf else
                                'different: ' + compact(fi['bars'])))
            rows.append(row)
    open(os.path.join(OUT, 'summary.txt'), 'w').write('\n'.join(lines) + '\n')
    json.dump(rows, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)

    # one LaTeX table per kind: one row per network in which the kind has a circuit
    for kind in sorted({row['kind'] for row in rows}):
        tex = [f"% kind {kind} ({labels[kind]}); columns: seed, label, units, cells, then top -> bottom Betti numbers "
               f"(trained) of " + ', '.join(ORDER) + r"; $^\ast$ fit form differs, $^{\dagger k}$ skeleton truncated "
               r"at max_dim k (Betti numbers up to degree k)"]
        for row in rows:
            if row['kind'] != kind or row['units'] < 2:
                continue
            cells = [str(row['seed']), FMT_LABEL.get(row['label'], row['label']),
                     str(row['units']), '--' if row['cells'] is None else f"{row['cells']}/{row['n'] ** 2}"]
            for c in ORDER:
                d = row.get(c)
                if d is None:
                    cells.append('--')
                    continue
                mark = ('' if d['same_fit'] else r'$^\ast$') + ('' if d['max_dim'] is None else f"$^{{\\dagger {d['max_dim']}}}$")
                cells.append(f"{fmt_betti(d['top'])}$\\to${fmt_betti(d['bottom'])}{mark}")
            tex.append(' & '.join(cells) + r' \\')
        open(os.path.join(OUT, 'table_' + kind.replace('/', '_') + '.tex'), 'w').write('\n'.join(tex) + '\n')
    rho_table(res)
    app_sub(res)
    figure(res, [tuple(e.split(':')) for e in a.examples], labels)


ABBR = {'well-formed': 'w', 'a-bad': r'$\hat a$', 'rho-bad': r'$\rho$', 'rho+-bad': r'$\rho_\pm$',
        'a-bad+rho-bad': r'$\hat a\rho$', 'single': '1'}
FMT_LABEL = {'well-formed': 'well-formed', 'a-bad': r'$\hat a$-bad', 'rho-bad': r'$\rho$-bad',
             'rho+-bad': r'$\rho_\pm$-bad', 'a-bad+rho-bad': r'$\hat a$-, $\rho$-bad', 'single': 'single'}
FIG_LABEL = {'well-formed': 'well-formed', 'a-bad': r'$\hat a$-bad', 'rho-bad': r'$\rho$-bad',
             'rho+-bad': r'$\rho_\pm$-bad', 'a-bad+rho-bad': r'$\hat a,\rho$-bad'}
MAIN = ['S4', 'F20', 'A4', 'D6', 'A5']


def rho_table(res):
    """out/table_rhosets.tex: one row per network; for each of the five minimal rho-sets found (S4 standard, F20 5d-0,
    A4 sign-standard, D6 5d-1, A5 sign) the number of units, the label and the occupied cells; then the other kinds
    and the dropped units."""
    tex = ['% seed & standard (S4, 5) & 5d-0 (F20, 6) & sign-standard (A4, 10) & 5d-1 (D6, 10) & sign (A5, 2) & other & '
           'dropped (input / head); entries: units, label (w well-formed, a, rho), occupied cells / |X|^2']
    for s, r in res.items():
        cells = [str(s)]
        for kind in MAIN:
            kd = r['kinds'].get(kind)
            if kd is None:
                cells.append('--')
                continue
            lab = kd['label']
            cells.append(f"{lab['units']} {ABBR[lab['label']]}" +
                         (f" {lab['cells']}/{lab['n'] ** 2}" if 'cells' in lab else ''))
        other = [k.replace('/', ':') + f" {v['label']['units']}" for k, v in r['kinds'].items() if k not in MAIN]
        cells.append(', '.join(other) or '--')
        dropped = Counter(u.get('dropped', '').split(' ')[0] for u in r['units'] if u['kind'] is None)
        cells.append(f"{dropped.get('input', 0)} / {dropped.get('head', 0)}")
        tex.append(' & '.join(cells) + r' \\')
    open(os.path.join(OUT, 'table_rhosets.tex'), 'w').write('\n'.join(tex) + '\n')


def app_sub(res):
    """out/app_sub.txt: for each kind with at least 2 units and each side, whether App* and Sub* have the same bars
    (trained, compared in the degrees both computed), against the sign balance of the circuit on that side (every
    point of the side carries units of both signs of s_y)."""
    out, tally = [], Counter()
    for s, r in res.items():
        for kind, kd in r['kinds'].items():
            lab = kd['label']
            for side, bal in (('L', lab.get('balanced_left')), ('R', lab.get('balanced_right')), ('I', None)):
                a, b = kd['complexes'].get(f'App_{side}_trained'), kd['complexes'].get(f'Sub_{side}_trained')
                if not a or not b or a['bars'] is None or b['bars'] is None:
                    continue
                md = min(x for x in (a['max_dim'], b['max_dim'], 99) if x is not None)
                eq = same([x for x in a['bars'] if x[0] <= md], [x for x in b['bars'] if x[0] <= md])
                tally[(kind if kind in MAIN else 'other', side, bal, eq)] += 1
                out.append(f"seed {s} {kind} {side} balanced {bal} App=Sub {eq}")
    lines = [f"{k[0]:4s} {k[1]} balanced {str(k[2]):5s} App*=Sub* {str(k[3]):5s}: {v}"
             for k, v in sorted(tally.items(), key=str)]
    open(os.path.join(OUT, 'app_sub.txt'), 'w').write('\n'.join(lines + [''] + out) + '\n')


def figure(res, examples, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    examples = [(int(s), k) for s, k in examples if int(s) in res and k in res[int(s)]['kinds']]
    fig, axes = plt.subplots(len(examples), len(ORDER), figsize=(2.6 * len(ORDER), 2.0 * len(examples)), squeeze=False)
    colours = ['#444444', '#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#8c564b', '#e377c2']
    for i, (s, kind) in enumerate(examples):
        kd = res[s]['kinds'][kind]
        for j, c in enumerate(ORDER):
            ax = axes[i][j]
            tr = kd['complexes'].get(f'{c}_trained')
            ax.set_xlim(1.0, FLOOR)
            ax.set_yticks([])
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(TITLES[c], fontsize=9)
            if j == 0:
                raw_lab = kd['label']['label']
                ax.set_ylabel(f"seed {s}, {labels[kind]}\n{FIG_LABEL.get(raw_lab, raw_lab)}", fontsize=8)
            if tr is None or tr['bars'] is None:
                ax.text(0.5, 0.5, 'too large', transform=ax.transAxes, ha='center')
                continue
            bars, y = tr['bars'], 0
            for k in range(max(b[0] for b in bars) + 1):
                kb = [b for b in bars if b[0] == k]
                step = max(1, len(kb) // 25)
                shown = kb[::step]
                for (_, b, d) in shown:
                    ax.plot([b, (FLOOR if d is None else d)], [y, y], color=colours[k % 7], lw=1.2)
                    y += 1
                if kb:
                    ax.text(FLOOR + 0.005, y - len(shown) / 2, f'H{k}' + (f' ({len(kb)})' if step > 1 else ''),
                            fontsize=6, color=colours[k % 7], va='center', ha='right')
            if tr['max_dim'] is not None:
                ax.text(0.02, 0.95, f"degrees <= {tr['max_dim']}", transform=ax.transAxes, fontsize=6, va='top')
            ax.set_ylim(-1, y + 1)
    for ax in axes[-1]:
        ax.set_xlabel('level t', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'barcodes_examples.pdf'))


if __name__ == '__main__':
    main()

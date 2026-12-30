"""Shared pieces of the S5 barcode analysis: the group, its transitive G-sets, the unit fits, the kinds, the relations.

Conventions:
  group elements a = 0..119 index itertools.permutations(range(5)); mul[a, b] = a o b; the task is z = x o y.
  W_1 = [Wa | Wb] (hidden x left inputs, hidden x right inputs), head WU (logits x hidden). No bias.

Relations, both sides always units (the dataset is never a vertex or witness set):
  R_L  between the hidden units Y and the left input units G_L,  valence {+, -}:  (y, a) in R^s at level t
       iff  s g_y Wa[y, a] >= t,  with g_y = 1 / max_i |W_1[y, i]|  (sup normalisation over both input blocks);
  R_R  between Y and the right input units G_R, the same with Wb;
  R_L u R_R  between Y and G_L u G_R (the two blocks side by side).
For each relation R two complexes are computed (see the section "Relational Families" of the note):
  App*(R) = D_{R_X}(Y*)  vertices the tagged hidden units (y, s), witnesses the input units;
  Sub*(R) = D_{R_Y}(X*)  vertices the tagged input units (a, s), witnesses the hidden units.  It is computed through
           its Dowker dual App°(R) = U_s D_{R^s}(Y): vertices the (untagged) hidden units, witnesses the tagged input
           units (a, s).  A hidden unit witnesses a simplex of Sub* with tags of both signs exactly when it reads some
           inputs excitatorily and others inhibitorily at the level t.

Kinds.  A kind is a rho-set (a G-set X) together with an irrep (the isotypic component carrying most of the left
row); it is named by the subgroup H when the irrep is the one whose minimal rho-set is X (NATURAL), else 'H/irrep'.
Every transitive S5-set X = G/H with 2 <= |X| <= 30 is tried (the 14 classes of subgroups H of order >= 4).
A unit is in the Wu form of eq. (3) on X when, for points p, q, q' of X and a function A on X,
    Wa[y, x] = c_L + A(x^{-1} p),   Wb[y, y'] = c_R - A_R(y' q),   WU[z, y] = c_H + B(z q')
up to a residual: each row is projected onto the functions of x^{-1} p (left), of y' q (right), of z q' (head) by
averaging over the cosets of the stabiliser of the point, and the share of the centred row's variance kept is R^2.
The kind of a unit is the smallest X on which both input rows reach R^2 >= 0.95 (on ties the best smaller R^2); the
unit is kept (Wu et al.'s rule, no size cut) when its head row also reaches R^2 >= 0.90 on that X.  (The head decides
only whether a unit is kept: a head threshold of 0.95, or choosing X with the head, drops most units of seed 4 and
splits others onto 30-point sets, because the head rows are less clean than the input rows.)  The fit form of a unit replaces its left and right rows
by these projections (the cell means, mean added back).
"""
import itertools
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'S_5')
OUT = os.path.join(HERE, 'out')
SEEDS = list(range(30))
PERMS = list(itertools.permutations(range(5)))
N = 120
R2_MIN = 0.95                  # input rows (left and right)
R2_HEAD = 0.90                 # head row, on the G-set of the input rows (Wu et al., main text)

_IDX = {p: i for i, p in enumerate(PERMS)}
MUL = np.array([[_IDX[tuple(a[b[j]] for j in range(5))] for b in PERMS] for a in PERMS])
E = _IDX[tuple(range(5))]
INV = np.array([int(np.nonzero(MUL[a] == E)[0][0]) for a in range(N)])


def _cycle_type(p):
    seen, out = set(), []
    for i in range(5):
        if i in seen:
            continue
        n, j = 0, i
        while j not in seen:
            seen.add(j)
            j = p[j]
            n += 1
        out.append(n)
    return tuple(sorted(out, reverse=True))


CYCLE = [_cycle_type(p) for p in PERMS]
FRIENDLY = {'S4': 'standard', 'F20': 'five-dim', 'A4': 'sign-standard', 'D6': 'pairs', 'A5': 'sign'}


def _closure(gens):
    H = {E}
    frontier = list(gens)
    while frontier:
        new = []
        for g in frontier:
            if g in H:
                continue
            H.add(g)
            new += [int(MUL[g, h]) for h in list(H)] + [int(MUL[h, g]) for h in list(H)]
        frontier = new
    return frozenset(H)


def _name(H):
    types = {CYCLE[h] for h in H}
    n = len(H)
    has_t = (2, 1, 1, 1) in types
    if n == 4:
        return 'C4' if (4, 1) in types else 'V4a' if has_t else 'V4n'
    if n == 6:
        return 'C6' if (3, 2) in types else 'S3' if has_t else 'S3tw'
    if n == 12:
        return 'D6' if has_t else 'A4'
    return {5: 'C5', 8: 'D4', 10: 'D5', 20: 'F20', 24: 'S4', 60: 'A5'}.get(n, f'H{n}')


def subgroup_classes():
    """Representatives of the conjugacy classes of subgroups of S5 (19 classes, 156 subgroups), by closure of pairs."""
    subs = {_closure([a, b]) for a in range(N) for b in range(a, N)}
    assert len(subs) == 156, len(subs)
    classes = {}
    for H in subs:
        key = min(tuple(sorted(int(MUL[MUL[g, h], INV[g]]) for h in H)) for g in range(N))
        classes.setdefault(key, H)
    assert len(classes) == 19
    return sorted(classes.values(), key=lambda H: -len(H))


class GSet:
    """X = G/H (left cosets g H), G acting on the left.  act[g, i] = index of g . x_i."""

    def __init__(self, H):
        self.H = sorted(H)
        self.name = _name(H)
        self.label = FRIENDLY.get(self.name, f'{N // len(H)}pt-{self.name}')
        cos, reps = {}, []
        for g in range(N):
            c = frozenset(int(MUL[g, h]) for h in H)
            if c not in cos:
                cos[c] = len(reps)
                reps.append(g)
        self.n = len(reps)
        coset_of = np.empty(N, int)
        for c, i in cos.items():
            coset_of[list(c)] = i
        self.act = coset_of[MUL[:, reps]]                       # (120, n)
        stab = [frozenset(np.nonzero(self.act[:, i] == i)[0].tolist()) for i in range(self.n)]
        self.same_stab = [[j for j in range(self.n) if stab[j] == stab[i]] for i in range(self.n)]
        # label arrays: left with point p: x -> x^{-1} p;  right / head with point q: y -> y q
        self.lab_left = self.act[INV, :].T                      # (n, 120)
        self.lab_right = self.act.T                             # (n, 120)

    def means(self, rows, lab):
        """Cell means of rows (k x 120) for the partition lab (120,), shape (k, n)."""
        C = np.zeros((N, self.n))
        C[np.arange(N), lab] = 1
        return rows @ C / (N / self.n)

    def r2(self, rows, labs):
        """R^2 of the projection of each centred row onto the functions constant on the cells of each partition."""
        r = rows - rows.mean(1, keepdims=True)
        tot = (r ** 2).sum(1) + 1e-30
        out = np.empty((len(rows), len(labs)))
        for i, lab in enumerate(labs):
            m = self.means(r, lab)
            out[:, i] = (m ** 2).sum(1) * (N / self.n) / tot
        return out


_GSETS = None


def gsets():
    global _GSETS
    if _GSETS is None:
        _GSETS = [GSet(H) for H in subgroup_classes() if 2 <= N // len(H) <= 30]
    return _GSETS


def load(seed):
    d = np.load(os.path.join(DATA, f'S5_h128_wd1_seed{seed}.npz'))
    net = {k: d[k] for k in d.files}
    if 'mul' in net:
        assert (net['mul'] == MUL).all()
    return net


def fit_units(net, r2_min=R2_MIN, r2_head=R2_HEAD):
    """Every hidden unit fitted on every G-set; returns (units, kinds).  The kind of a unit is the smallest G-set on
    which both its input rows reach r2_min (on ties the best smaller R^2); the unit is kept when its head row reaches
    r2_head on that G-set.  units: one dict per hidden unit (kind None if dropped, with the reason).
    kinds: kind name -> list of the kept units of that kind."""
    Wa, Wb, WU = (net[k].astype(np.float64) for k in ('Wa', 'Wb', 'WU'))
    head = WU.T
    g = 1 / np.maximum(np.abs(Wa).max(1), np.abs(Wb).max(1))
    fits = [(X, X.r2(Wa, X.lab_left), X.r2(Wb, X.lab_right), X.r2(head, X.lab_right)) for X in gsets()]
    units = []
    for y in range(Wa.shape[0]):
        best = None
        for X, rl, rr, rh in fits:
            m = (rl[y].max(), rr[y].max())
            if min(m) >= r2_min:
                key = (X.n, -min(m))
                if best is None or key < best[0]:
                    best = (key, X, int(rl[y].argmax()), int(rr[y].argmax()), int(rh[y].argmax()),
                            (*m, rh[y].max()))
        u = dict(unit=y, g=float(g[y]), kind=None)
        if best is None:
            u['dropped'] = 'input rows fit no G-set'
        else:
            _, X, p, q, qh, m = best
            u.update(gset=X.name, r2_left=float(m[0]), r2_right=float(m[1]), r2_head=float(m[2]))
            if m[2] < r2_head:
                u['dropped'] = f'head R^2 {m[2]:.3f} on {X.name}'
            else:
                AL = X.means(Wa[y:y + 1] - Wa[y].mean(), X.lab_left[p])[0]
                AR = -X.means(Wb[y:y + 1] - Wb[y].mean(), X.lab_right[q])[0]
                u.update(kind=X.name, n=X.n, p=p, q=q, q_head=qh, A_left=AL.tolist(), A_right=AR.tolist(),
                         fit_left=(Wa[y].mean() + AL[X.lab_left[p]]).tolist(),
                         fit_right=(Wb[y].mean() - AR[X.lab_right[q]]).tolist())
        units.append(u)
    add_irreps(net, units)
    kinds = {}
    for u in units:
        if u['kind'] is not None:
            if NATURAL.get(u['kind']) != u['irrep']:
                u['kind'] = f"{u['kind']}/{u['irrep']}"
            kinds.setdefault(u['kind'], []).append(u)
    return units, kinds


# the irrep whose minimal rho-set is the G-set (Wu et al., Table 4, with the 10-point set S5/(S3 x S2) for 5d-1)
NATURAL = {'A5': 'sign', 'S4': 'standard', 'F20': '5d-0', 'A4': 'sign-standard', 'D6': '5d-1', 'S3': '6d', 'C6': '6d'}


def _gset(name):
    name = name.split('/')[0]
    return next(X for X in gsets() if X.name == name)


def classify(kind, us, net, plane_tol=0.1, tie_tol=0.02, iters=5):
    """Wu et al.'s failure modes for the circuit of one kind, made numerical and sign-aware.
       a-bad:     the functions A (centred, normalised, modulo sign and Weyl relabelling) span more than a line:
                  second singular value / first > plane_tol;
       rho-bad:   some unsigned cell (p, q) of X x X carries no unit;
       rho+-bad:  on a single line (not a-bad), every unsigned cell (p, q) occurs, but an active ray (+A or -A)
                  misses cells of X x X (since ReLU(-u) != -ReLU(u), the two rays are distinct oriented circuits).
    A unit fixes its point p only up to the points with the same stabiliser (the Weyl group N(H)/H relabels A); the
    point is chosen so that A lines up with the circuit's common direction, breaking antipodal Weyl ties (as on A5)
    in favour of positive alignment and matching left/right sign.  The chosen points are written back into the units
    (keys p, q, sign)."""
    X = _gset(kind)
    if len(us) < 2:
        return dict(label='single', units=len(us), n=X.n)
    Wa, Wb = net['Wa'].astype(np.float64), net['Wb'].astype(np.float64)

    def cands(u, side):
        W, labs, pt, sgn = (Wa, X.lab_left, u['p'], 1) if side == 'L' else (Wb, X.lab_right, u['q'], -1)
        r = W[u['unit']] - W[u['unit']].mean()
        out = []
        for p2 in X.same_stab[pt]:
            A = sgn * X.means(r[None], labs[p2])[0]
            out.append((p2, A / (np.linalg.norm(A) + 1e-30)))
        return out

    def pick(c, ref, target_sign=1):
        best_abs = max(abs(pa[1] @ ref) for pa in c)
        near = [pa for pa in c if abs(pa[1] @ ref) >= best_abs - tie_tol]
        return max(near, key=lambda pa: target_sign * (pa[1] @ ref))

    cL = [cands(u, 'L') for u in us]
    cR = [cands(u, 'R') for u in us]
    ref = cL[0][0][1]
    for _ in range(iters):
        rows = []
        for c in cL:
            p2, A = pick(c, ref)
            rows.append(A * np.sign(A @ ref + 1e-30))
        rows = np.array(rows)
        ref = np.linalg.svd(rows, full_matrices=False)[2][0]
    if sum(np.sign(pick(c, ref)[1] @ ref + 1e-30) for c in cL) < 0:
        ref = -ref
    sv = np.linalg.svd(rows, compute_uv=False)
    sv = sv / sv[0]
    cells_pos, cells_neg = set(), set()
    signs_p, signs_q = {}, {}
    for u, c, d in zip(us, cL, cR):
        p2, A = pick(c, ref)
        sL = int(np.sign(A @ ref + 1e-30))
        q2, B = pick(d, ref, target_sign=sL)
        sR = int(np.sign(B @ ref + 1e-30))
        u['p'], u['q'] = int(p2), int(q2)
        u['sign'] = sL
        (cells_pos if sL == 1 else cells_neg).add((u['p'], u['q']))
        signs_p.setdefault(u['p'], set()).add(sL)
        signs_q.setdefault(u['q'], set()).add(sR)
    cells = sorted(cells_pos | cells_neg)
    n2 = X.n ** 2
    a_bad = bool(sv[1] > plane_tol)
    rho_bad = len(cells) < n2
    rho_pm_bad = not a_bad and not rho_bad and any(0 < len(cs) < n2 for cs in (cells_pos, cells_neg))
    if rho_pm_bad:
        label = 'rho+-bad'
    elif not (a_bad or rho_bad):
        label = 'well-formed'
    else:
        label = '+'.join(n for n, f in (('a-bad', a_bad), ('rho-bad', rho_bad)) if f)
    return dict(label=label, units=len(us), n=X.n, sv=[float(x) for x in sv[:3]], cells=len(cells),
                cells_pos=len(cells_pos), cells_neg=len(cells_neg),
                rows=len({c[0] for c in cells}), cols=len({c[1] for c in cells}),
                grid=''.join('1' if (i, j) in cells else '0' for i in range(X.n) for j in range(X.n)) if X.n <= 6 else None,
                balanced_left=all(len(v) == 2 for v in signs_p.values()),
                balanced_right=all(len(v) == 2 for v in signs_q.values()))


def rows_of(net, us, side, form='trained'):
    """Normalised rows g_y W[y, .] of the units us for side 'L', 'R' or 'I' (left and right side by side).
    form 'trained' uses the weights, 'fit' the projected rows (same g_y)."""
    def one(s):
        W = net['Wa' if s == 'L' else 'Wb'].astype(np.float64)
        key = 'fit_left' if s == 'L' else 'fit_right'
        return np.array([(W[u['unit']] if form == 'trained' else np.array(u[key])) * u['g'] for u in us])
    if side == 'I':
        return np.hstack([one('L'), one('R')])
    return one(side)


def app_matrix(net, us, side, form='trained'):
    """App*(R): rows the tagged hidden units (y, +), (y, -); columns the input units of the side."""
    r = rows_of(net, us, side, form)
    return np.vstack([r, -r])


def sub_matrix(net, us, side, form='trained'):
    """App°(R), the Dowker dual of Sub*(R): rows the hidden units; columns the tagged input units (a, +), (a, -)."""
    r = rows_of(net, us, side, form)
    return np.hstack([r, -r])


# ---------------------------------------------------------------------------------------------------------------
# Irreps.  Characters of S5 from permutation characters: fix_5 = 1 + standard, fix_6 (S5 on 6 points) = 1 + 5d-0,
# with sign twists, and the 6-dimensional one from the regular character.  Names as in Wu et al., Table 4.

def _characters():
    sign = np.array([1 if sum(c - 1 for c in CYCLE[a]) % 2 == 0 else -1 for a in range(N)])
    fix5 = np.array([sum(1 for j in range(5) if PERMS[a][j] == j) for a in range(N)])
    fix6 = np.array([(_gset('F20').act[a] == np.arange(6)).sum() for a in range(N)])
    ch = {'trivial': np.ones(N), 'sign': sign.astype(float), 'standard': fix5 - 1.0,
          'sign-standard': sign * (fix5 - 1.0), '5d-0': fix6 - 1.0, '5d-1': sign * (fix6 - 1.0)}
    reg = np.where(np.arange(N) == E, float(N), 0.0)
    ch['6d'] = (reg - sum(c[E] * c for c in ch.values())) / 6
    return ch


_CHARS = None


def irrep_shares(rows):
    """Share of the variance of each centred row (functions on G) in each isotypic component:
    P_chi f = (d / |G|) f * chi, with (f * chi)(x) = sum_g f(g) chi(g^{-1} x)."""
    global _CHARS
    if _CHARS is None:
        _CHARS = _characters()
    r = rows - rows.mean(1, keepdims=True)
    tot = (r ** 2).sum(1) + 1e-30
    out = {}
    for name, c in _CHARS.items():
        K = c[MUL[INV][:, :]]                                    # K[g, x] = chi(g^{-1} x)
        P = (c[E] / N) * r @ K
        out[name] = (P ** 2).sum(1) / tot
    return out


def add_irreps(net, units):
    """Writes into each kept unit the irrep that carries most of its left row and its share ('irrep', 'irrep_r2')."""
    us = [u for u in units if u['kind'] is not None]
    if not us:
        return
    Wa = net['Wa'].astype(np.float64)
    sh = irrep_shares(Wa[[u['unit'] for u in us]])
    names = list(sh)
    S = np.array([sh[n] for n in names]).T
    for u, s in zip(us, S):
        u['irrep'] = names[int(s.argmax())]
        u['irrep_r2'] = float(s.max())

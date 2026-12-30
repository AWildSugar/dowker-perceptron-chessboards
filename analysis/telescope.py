"""Persistence of a filtered Dowker complex on a grid of levels, through the strong-collapse cores.

Input: one incidence matrix M (vertices x witnesses, entries the normalised weights).  At level t the Dowker complex
D_t has a simplex for every set of vertices with a common witness w (M[v, w] >= t for all v in the set).  Both
sides of M are units: tagged hidden units x input units (App*), or hidden units x tagged input units (App°, the
Dowker dual of Sub*).  App*(R_L u R_R) is the matrix of the two input blocks side by side.

Strong collapse (automatic, at every level).  On the incidence matrix of D_t, a witness whose support lies in another
witness's support adds nothing and is dropped; a vertex whose row lies in another vertex's row is dominated (every
maximal simplex through it contains the other vertex) and is removed by a strong collapse.  Alternating the two until
nothing changes gives the core C_t of D_t (identical rows are the case of clarification).  The retraction
r_t: D_t -> C_t sends a removed vertex to the vertex that dominated it (followed until a kept vertex) and is
simplicial; with the inclusion i_t: C_t -> D_t, r_t i_t = id and i_t r_t is homotopic to id.
Filtration.  For s > t, D_s is a subcomplex of D_t, and f = r_t i_s: C_s -> C_t is simplicial; under the
isomorphisms induced by i_s and i_t it is the map induced by the inclusion D_s -> D_t.  So the persistence module of
the cores with the maps f is isomorphic to that of the Dowker filtration on the grid.  It is computed from the
mapping telescope of the maps f: the cylinders are triangulated by prisms, for a simplex v_0 < ... < v_k of C_s and
each j the simplex {v_0, ..., v_j, f(v_j), ..., f(v_k)}.  When f is injective on vertices no cylinder is needed:
C_s is identified with its image f(C_s), a subcomplex of C_t, and only the new simplices of C_t are added.  Homology over F_2 (gudhi).

Skeleton truncation (max_dim = k): only the faces with at most k + 2 vertices are inserted, which gives the homology
in degrees <= k exactly; bars of degree > k are dropped.  max_dim None inserts every face.

Size guard: past max_faces faces (see telescope_bars), or past the time limit, the complex is reported as too large
(bars None) instead of being computed.
"""
import time
from collections import Counter
from itertools import combinations
from math import comb

import gudhi
import numpy as np

GRID = [round(1 - 0.05 * k, 2) for k in range(1, 15)]          # 0.95, 0.90, ..., 0.30


def _maximal(M):
    """Rows of the bool matrix M that are maximal under inclusion (the first of identical rows), and for every row a
    kept row containing it."""
    if len(M) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    A = M.astype(np.float32)
    sub = (A @ (1 - A).T) == 0                                   # sub[i, j]: row i is contained in row j
    eq = sub & sub.T
    n = len(M)
    idx = np.arange(n)
    strict_above = (sub & ~eq).any(1)
    dup_before = (eq & (idx[None, :] < idx[:, None])).any(1)
    kept = ~strict_above & ~dup_before
    dom = np.where(kept, idx, np.argmax(sub & kept[None, :], axis=1))
    return np.nonzero(kept)[0], dom


def core(B, strong=True):
    """Core of the Dowker complex of the bool matrix B.  Returns (rows, cols, r): the kept rows and columns (indices
    into B) and r[u] = the kept row that the row u retracts to (-1 for an empty row).
    strong False only merges identical rows (clarification) and drops non-maximal columns."""
    rows = np.nonzero(B.any(1))[0]
    cols = np.nonzero(B.any(0))[0]
    r = np.full(B.shape[0], -1)
    r[rows] = rows
    while True:
        kc, _ = _maximal(B[np.ix_(rows, cols)].T)
        changed = len(kc) < len(cols)
        cols = cols[kc]
        S = B[np.ix_(rows, cols)]
        if strong:
            kr, dom = _maximal(S)
        else:
            _, inv = np.unique(S, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            first = {}
            dom = np.array([first.setdefault(c, i) for i, c in enumerate(inv)])
            kr = np.unique(dom)
        if len(kr) < len(rows):
            changed = True
            pos = np.full(B.shape[0], -1)
            pos[rows] = np.arange(len(rows))
            alive = r >= 0
            r[alive] = rows[dom[pos[r[alive]]]]
            rows = rows[kr]
        if not changed or not strong:
            if not strong:
                kc, _ = _maximal(B[np.ix_(rows, cols)].T)
                cols = cols[kc]
            return rows, cols, r


_COMBOS = {}


def _combos(n, m):
    if (n, m) not in _COMBOS:
        _COMBOS[n, m] = np.array(list(combinations(range(n), m)), dtype=np.int32).reshape(-1, m)
    return _COMBOS[n, m]


_BITS = 12                                                       # int64 keys for vertex ids < 4096 (else the slow path)


def _encode(a):
    """Rows of sorted vertex ids (at most 5 per row) as one int64 each, for a fast np.unique."""
    key = np.zeros(len(a), dtype=np.int64)
    for j in range(a.shape[1]):
        key = (key << _BITS) | a[:, j]
    return key


def _decode(key, m):
    out = np.empty((len(key), m), dtype=np.int64)
    for j in range(m - 1, -1, -1):
        out[:, j] = key & ((1 << _BITS) - 1)
        key = key >> _BITS
    return out


def _insert_truncated(st, simplices, max_dim, filt, max_gen):
    """Insert the faces with at most max_dim + 2 vertices of the given simplices (all faces of the small ones, the
    (max_dim + 2)-subsets of the large ones), deduplicated in numpy and inserted with insert_batch.  Returns False if
    more than max_gen subsets would have to be generated."""
    m = max_dim + 2
    assert m * _BITS <= 63, 'max_dim at most 3'
    if sum(comb(len(s), m) for s in simplices if len(s) > m) > max_gen:
        return False
    by_len = {}
    for s in simplices:
        by_len.setdefault(min(len(s), m), []).append(s)
    for k, ss in by_len.items():
        if k < m:
            arr = np.array([sorted(s) for s in ss], dtype=np.int32)
        else:
            big = max(max(s) for s in ss) >= 2 ** _BITS             # ids too large for the int64 keys: slow path
            uniq = (lambda a: np.unique(a, axis=0)) if big else np.unique
            parts, rows = [], 0
            for s in ss:
                s = np.array(sorted(s), dtype=np.int64)
                c = s[_combos(len(s), m)]
                parts.append(c if big else _encode(c))
                rows += len(parts[-1])
                if rows > 2e7:
                    parts, rows = [uniq(np.concatenate(parts))], 0
            arr = uniq(np.concatenate(parts))
            if not big:
                arr = _decode(arr, m)
        if k < m:
            arr = np.unique(arr, axis=0)
        st.insert_batch(arr.T, np.full(len(arr), filt))
    return True


def telescope_bars(M, grid=GRID, max_dim=None, strong=True, time_limit=600, max_faces=3e7, max_gen=1e8):
    """M: array (vertices x witnesses).  Returns (bars, info): bars are (degree, birth level, death level or None when
    alive at the last level); info['levels'] has per level (t, vertices of D_t, vertices of the core, witnesses of the
    core, largest facet), info['simplices'] the size of the simplex tree.  bars is None when the size guard or the time limit stops the computation: without truncation
    the faces of the simplices to insert are counted (sum of 2^|s|, an upper bound) against max_faces before each
    level; with truncation at most max_gen subsets are generated per level and the simplex tree may hold at most
    max_faces simplices after each level."""
    t0 = time.time()
    st = gudhi.SimplexTree()
    nxt, prev, info, faces = 0, None, [], 0
    for i, t in enumerate(grid):
        B = M >= t
        rows, cols, r = core(B, strong)
        S = B[np.ix_(rows, cols)]
        fmap = None
        if prev is not None:
            pid, pfacets = prev                                   # pid: vertex id -> original row of the vertex
            fmap = {v: int(r[u]) for v, u in pid.items()}       # f = r_t i_s, into the rows of the core at t
        if fmap is not None and len(set(fmap.values())) == len(fmap):
            # f injective: C_s is identified with its image in C_t, which contains it; no new copy, no prisms
            vid = {u: v for v, u in fmap.items()}
            for u in rows:
                if int(u) not in vid:
                    vid[int(u)] = nxt
                    nxt += 1
            prisms = []
        else:
            vid = {}
            for u in rows:
                vid[int(u)] = nxt
                nxt += 1
            prisms = []
            if fmap is not None:
                for f in pfacets:
                    img = [vid[fmap[v]] for v in f]
                    for j in range(len(f)):
                        prisms.append(sorted(set(f[:j + 1]) | set(img[j:])))
        ids = np.array([vid[int(u)] for u in rows])
        facets = [sorted(ids[np.nonzero(S[:, c])[0]].tolist()) for c in range(S.shape[1])]
        info.append((t, int(B.any(1).sum()), len(rows), len(cols), max((len(f) for f in facets), default=0)))
        simplices = facets + prisms
        if max_dim is None:
            faces += sum(2 ** len(s) for s in simplices)
            if faces > max_faces:
                return None, dict(levels=info, simplices=None)
            for s in simplices:
                st.insert(s, filtration=float(i))
        else:
            if not _insert_truncated(st, simplices, max_dim, float(i), max_gen) or st.num_simplices() > max_faces:
                return None, dict(levels=info, simplices=None)
        if time.time() - t0 > time_limit:
            return None, dict(levels=info, simplices=None)
        prev = ({vid[int(u)]: int(u) for u in rows}, facets)
    st.compute_persistence(homology_coeff_field=2, min_persistence=0.0, persistence_dim_max=True)
    bars = []
    for k in range(st.dimension() + 1):
        if max_dim is not None and k > max_dim:
            continue
        for b, d in st.persistence_intervals_in_dimension(k):
            bars.append((k, grid[int(round(b))], None if np.isinf(d) else grid[int(round(d))]))
    return sorted(bars, key=lambda x: (x[0], -x[1], -(x[2] or 0))), dict(levels=info, simplices=st.num_simplices())


def betti_by_level(bars, grid=GRID):
    """Betti numbers at each grid level from the bars."""
    out = []
    for t in grid:
        b = {}
        for k, s, d in bars:
            if s >= t and (d is None or d < t):
                b[k] = b.get(k, 0) + 1
        top = max(b) if b else 0
        out.append([b.get(k, 0) for k in range(top + 1)])
    return out


LADDER = (None, 3, 2, 1)


def dowker_bars(M, ladder=LADDER, max_faces=3e7, **kw):
    """Bars of the Dowker filtration of M computed in both orientations: 'def' with the rows of M as vertices (the
    complex as defined) and 'dual' with the columns as vertices (its Dowker dual; same relation, so the same
    persistence by the functorial Dowker theorem).  The skeleton is truncated along the ladder of max_dim values
    until one orientation fits the size guard.  The dual is a cross-check: when the definition was computed, the dual
    gets a budget of 20 times its simplex tree (at least 1e6, at most max_faces).  Returns a dict: max_dim used, per
    orientation the bars (None if too large), seconds and info, 'agree' (both computed and equal, else None), and
    'bars' (from 'def' when it was computed, else from 'dual')."""
    out = {}
    for md in ladder:
        out = dict(max_dim=md)
        t0 = time.time()
        bars, info = telescope_bars(M, max_dim=md, max_faces=max_faces, **kw)
        out['def'] = dict(bars=bars, info=info, seconds=round(time.time() - t0, 1))
        budget = max_faces if bars is None else min(max_faces, max(1e6, 20 * info['simplices']))
        t0 = time.time()
        bars, info = telescope_bars(M.T, max_dim=md, max_faces=budget, **kw)
        out['dual'] = dict(bars=bars, info=info, seconds=round(time.time() - t0, 1))
        d, u = out['def']['bars'], out['dual']['bars']
        out['agree'] = None if d is None or u is None else Counter(map(tuple, d)) == Counter(map(tuple, u))
        out['bars'] = d if d is not None else u
        if out['bars'] is not None:
            return out
    return out

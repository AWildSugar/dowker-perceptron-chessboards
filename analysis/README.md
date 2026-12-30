# Barcodes of the circuits of 30 trained S5 perceptrons

Data: `../data/S_5` (final weights of `S5_h128_wd1_seed0..29`; see `MANIFEST.csv`). Text: `../latex/simple.tex`.

## What is computed

**Relations** (both sides units; the dataset G×G is never a vertex or witness set), valence {+, −}, weight
filtration with the sup normalisation g_y = 1 / max_i |W_1[y, i]|: (y, a) ∈ R^s at level t iff s g_y W[y, a] ≥ t.

- R_L: hidden units × left input units G_L (from `Wa`)
- R_R: hidden units × right input units G_R (from `Wb`)
- R_L ∪ R_R: hidden units × G_L ⊔ G_R (the two blocks side by side; the "input" relation)

**Complexes**, for each relation R (note, "Relational Families"):

- App\*(R) = D_{R_X}(Y\*): vertices the tagged hidden units, witnesses the input units. App\*(R_L ∪ R_R) = L_t ∪ R_t
  is the input complex.
- Sub\*(R) = D_{R_Y}(X\*): vertices the tagged input units, witnesses the hidden units.

Each complex is computed **in both orientations**: as defined, and as its Dowker dual (Sub° for App\*, App° for Sub\*).
Both are Dowker complexes of the same relation, which grows with the level, so their persistence agrees (functorial
Dowker theorem). The output records which orientations were computed and whether their bars agree. The dual is a
cross-check, with a face budget of 20× the definition's simplex tree; it is skipped when it would be much larger.

**Kinds.** Every transitive S5-set X = G/H with 2 ≤ |X| ≤ 30 is tried (14 classes of subgroups H, order ≥ 4,
enumerated by closure). Each hidden unit's rows are projected onto Wu et al.'s eq. (3) form on X:

- left row: functions of x⁻¹p;
- right row: functions of y·q;
- head row: functions of z·q'.

The projection averages over the cosets of the point's stabiliser; R² is the share of the centred row's variance it
keeps.

- **Kind.** The smallest X on which both input rows reach R² ≥ 0.95.
- **Kept.** The unit is kept if its head row reaches R² ≥ 0.90 on that X (Wu et al.'s rule, no size cut).
- **Head threshold 0.90.** The head rows are less clean than the input rows: at 0.95 most of seed 4's units are
  dropped.
- **Labels per kind.**
  - a-bad: the functions A (modulo sign) span more than a line (second singular value / first > 0.1).
  - rho-bad: some unsigned cell (p, q) of X × X has no unit.
  - rho+-bad: on a single line (not a-bad), every unsigned cell (p, q) occurs, but an active ray (+A or −A) misses
    cells of X × X (since ReLU(−u) ≠ −ReLU(u), the two rays are separate oriented circuits).
  - Weyl alignment: A is fixed only up to the points with the same stabiliser, and the point is chosen to line A up
    with the circuit (breaking antipodal ties in favour of positive alignment and matching left/right sign).
- **Fit form.** Each input row is replaced by its projection (cell means, mean added back, same g_y).

A kind is a ρ-set together with an irrep: the irrep is the isotypic component (S5 characters, `irrep_shares`) carrying
most of the left row. Kinds are named by the subgroup when the irrep is the one whose minimal ρ-set is that G-set
(S4 standard, F20 5d-0, A4 sign-standard, D6 = S3×S2 5d-1, A5 sign, S3/C6 6d), else `H/irrep` (e.g. `D6/standard`).
`classify` also records whether every point of a side carries units of both ray signs σ_y (`balanced_left/right`).

Names: S4 standard (5 points), F20 five-dim (6), D6 pairs (10), A4 sign-standard (10), A5 sign (2); others by
subgroup (D5, D4, S3, S3tw, C6, C5, C4, V4a, V4n).

**Persistence** (`telescope.py`). The grid is 0.95, 0.90, …, 0.30.

- At each level the Dowker complex is replaced by its strong-collapse core.
  - Witnesses contained in other witnesses are dropped.
  - Dominated vertices are removed.
  - These two steps alternate; this is automatic.
- Between levels, the maps are the retraction composed with the inclusion. The mapping telescope triangulates them
  by prisms; when a map is injective, its image is a subcomplex and no cylinder is needed.
- Homology over F_2, with gudhi.
- Skeleton truncation (`--max-dim`):
  - The ladder is none, 3, 2, 1. The next truncation is used only if no orientation fits the size guard.
  - Bars of degree > max_dim are dropped.
  - Truncated results are marked in the tables (†k).

## Files

| file | what |
|---|---|
| `common.py` | group and G-sets, unit fits and kinds, labels, the relation matrices |
| `telescope.py` | strong-collapse cores, telescope, truncation, both orientations (`dowker_bars`) |
| `planted.py` | checks, < 1 min: planted line and pentagon barcodes; on the line and seed 1, definition = dual, strong collapse = clarification only, truncated = untruncated in low degrees → `out/logs/out_planted.txt` |
| `run_barcodes.py` | per network: units, kinds, labels, bars of App\*/Sub\* of L, R, I per kind, trained and fit form → `out/seeds/<seed>.json` |
| `summarize.py` | `out/summary.txt`, `out/summary.json`, `out/table_<kind>.tex`, `out/table_rhosets.tex` (per seed ρ-sets), `out/app_sub.txt` (App\* vs Sub\* against sign balance), `out/barcodes_examples.pdf` |
| `run_all.sh` | all of the above (3 processes), then one process retrying truncated input complexes with a larger budget (`--upgrade`); logs in `out/logs/` |
| `input_levels.py`, `run_input_levels.sh` | input complexes still truncated after `run_all.sh`, in degree ≤ 3 and ≤ 2 over the top levels where they fit → `out/input_levels/<seed>.json` |

Requirements: numpy, gudhi (≥ 3.9 for `insert_batch`), matplotlib.

## Note on out/seeds (2026-12-18)
The upgrade budget is time-limited, so two full runs truncated a few input complexes at different degrees. Both runs
agree on every complex both computed in full; out/seeds keeps, for each complex, the less truncated of the two
(21 input complexes come from the earlier run). A fresh run_all.sh can therefore truncate a few input complexes lower.

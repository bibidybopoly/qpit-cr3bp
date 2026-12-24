"""Builder for nbr1a_s1_4x.ipynb -- Revision Round 1, supplement S1 to R1-A.

Pre-registration: docs/R1_PREREG.md, section S1 (set up 2026-12-23).
Divergence is measured on CELL SOURCE ONLY.  Any hand-edit goes back here.
"""

import json
import os
import sys

NB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  'nbr1a_s1_4x.ipynb')

CELLS = [

("markdown", r"""
# S1 -- more seeds for R1-A's 4x arm

Pre-registration: `docs/R1_PREREG.md`, section S1. In the locked R1-A run three
of the five 4x fits collapsed to mean predictors, so the 4x edge rests on two
fits. This notebook fits NEW seeds (5, 6, 7, ...) on the identical 4x arm until
five have trained, or ten have been tried. It rescores nothing: PR1.1
(confirmed) and PR1.2 (unresolved) stand as locked.

**Wording rule, fixed before any fit.** g = mean log edge (S1) minus mean log
edge (2x arm); s = SD pooled over the two.

| g | the paper says |
|---|---|
| g < -2s | the edge keeps falling through 4x |
| -2s <= g <= +2s | the edge levels off between 2x and 4x |
| g > +2s | the edge rises again at 4x (unexplained) |
| fewer than 3 trained fits | no claim beyond "most 4x fits failed to train" |

Reads `../data/r1/qpit_dataset_r1_aug.npz` (made by `nbr1a_density`); generates
nothing. A fit that trains takes about 11-16 minutes, a collapse about one, so
expect roughly 1-1.5 hours. Each seed is saved as it finishes, and a restart
resumes. Smoke test: start Jupyter with `R1S_SMOKE=1` (30 epochs, two seeds,
`smoke_*` files).
"""),

("code", r"""
import sys, os, json, time
sys.path.insert(0, '../src')
import numpy as np
import torch

from features import build_features, Standardizer, assert_no_leakage
from splits import grouped_split, groups_disjoint
from metrics import edge_crossing
from models import MLPConfig, train_mlp, predict

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))   # as nbr1a / mknb12
t0 = time.time()

OUT_DIR = '../data/r1'
AUG = os.path.join(OUT_DIR, 'qpit_dataset_r1_aug.npz')
R1A_PRED = os.path.join(OUT_DIR, 'predictions_r1a.npz')
R1A_HIST = os.path.join(OUT_DIR, 'history_r1a.json')
CFG = MLPConfig(hidden=(256, 256, 256), activation='silu',
                max_epochs=3000, patience=150, lr_patience=50)
CFG_LONG = MLPConfig(hidden=(256, 256, 256), activation='silu',
                     max_epochs=8000, patience=150, lr_patience=50)
NEW_SEEDS = list(range(5, 15))      # at most ten new seeds
N_TRAINED = 5                       # stop once this many have trained
SMOKE = os.environ.get('R1S_SMOKE') == '1'
PFX = 'smoke_' if SMOKE else ''
if SMOKE:
    NEW_SEEDS, N_TRAINED = [5, 6], 2
    CFG = CFG_LONG = MLPConfig(hidden=(256, 256, 256), activation='silu',
                               max_epochs=30, min_epochs=1, patience=5, lr_patience=3)
PRED_PATH = os.path.join(OUT_DIR, PFX + 'predictions_r1a_s1.npz')
HIST_PATH = os.path.join(OUT_DIR, PFX + 'history_r1a_s1.json')
RES_PATH = os.path.join(OUT_DIR, PFX + 'results_r1a_s1.json')
print(f'{"SMOKE TEST" if SMOKE else "FULL RUN"}: torch {torch.__version__}, '
      f'{torch.get_num_threads()} threads')
"""),

("markdown", r"""
## The 4x arm, rebuilt exactly as `nbr1a_density` built it
"""),

("code", r"""
raw = dict(np.load('../data/qpit_dataset_w10.npz', allow_pickle=True))
n_rows = len(raw['states'])
D = {k: v for k, v in raw.items() if getattr(v, 'ndim', 0) >= 1 and len(v) == n_rows}
FLOOR = float(np.ravel(raw['floor_km'])[0])
d_km = D['d_km'].astype(float)
y = np.log10(np.maximum(d_km, FLOOR))
at_floor = D['at_floor'].astype(bool)
FAMILY_LEVELS = sorted(np.unique(D['family_id']).tolist())
X, NAMES, SCALE_MASK = build_features(D['states'], D['C'].astype(float),
                                      D['family_id'], FAMILY_LEVELS)
assert_no_leakage(NAMES)
M = grouped_split(D['group_id'], 0.20, 0.10, seed=0)
assert groups_disjoint(D['group_id'], M)
tr, va, te = M['train'], M['val'], M['test']
assert int(te.sum()) == 4035

A = dict(np.load(AUG, allow_pickle=True))
assert list(A['aug_seeds']) == [20261222, 20261223, 20261224]
yA = np.log10(np.maximum(A['d_km'].astype(float), FLOOR))
XA, namesA, _ = build_features(A['states'], A['C'].astype(float), A['family_id'],
                               FAMILY_LEVELS)
assert namesA == NAMES
a = np.isin(A['copy'], (1, 2, 3))
X4, y4 = np.vstack([X[tr], XA[a]]), np.concatenate([y[tr], yA[a]])
H1 = json.load(open(R1A_HIST))
assert len(y4) == H1['arm_4.0'][0]['n_train'] == 59298, len(y4)
sc = Standardizer(mask=SCALE_MASK).fit(X4)                 # TRAIN ROWS ONLY
X4s, Xvs, Xts = sc.transform(X4), sc.transform(X[va]), sc.transform(X[te])
print(f'4x arm: {len(y4)} training rows (matches R1-A), val {va.sum()}, test {te.sum()}')
"""),

("markdown", r"""
## Fit new seeds until five have trained

A fit has TRAINED unless `train_mlp` flags it `is_mean_predictor` (validation
R^2 < 0.05). Every attempt is kept.
"""),

("code", r"""
PRED = dict(np.load(PRED_PATH)) if os.path.exists(PRED_PATH) else {}
HIST = json.load(open(HIST_PATH)) if os.path.exists(HIST_PATH) else {}
KEEP = ('val_r2', 'is_mean_predictor', 'hit_max_epochs', 'early_stopped',
        'epochs_run', 'best_epoch', 'best_val_loss', 'config', 'seed')

def fit(seed, cfg):
    t1 = time.time()
    model, h = train_mlp(X4s, y4, Xvs, y[va], cfg=cfg, seed=seed, loss='mse')
    rec = {k: h[k] for k in KEEP}
    rec.update(seconds=time.time() - t1, n_train=len(y4))
    print(f'  seed {seed}: best epoch {h["best_epoch"]}/{h["epochs_run"]}  '
          f'val R2 {h["val_r2"]:.4f}  {rec["seconds"]/60:.1f} min'
          + ('  HIT CAP' if h['hit_max_epochs'] else '')
          + ('  MEAN PREDICTOR (collapsed)' if h['is_mean_predictor'] else ''),
          flush=True)
    return predict(model, Xts, h), rec

def save():
    np.savez_compressed(PRED_PATH, **PRED)
    with open(HIST_PATH, 'w') as fh:
        json.dump(HIST, fh, indent=1)

def n_trained():
    return sum(not h['is_mean_predictor'] for h in HIST.values())

for s in NEW_SEEDS:
    if n_trained() >= N_TRAINED:
        break
    if str(s) in HIST:
        print(f'  seed {s}: loaded'); continue
    PRED[str(s)], HIST[str(s)] = fit(s, CFG)
    save()

trained = [k for k, h in HIST.items() if not h['is_mean_predictor']]
capped = [k for k in trained if HIST[k]['hit_max_epochs']]
if len(capped) > 1:                                    # Gate 3, as in R1-A
    print(f'GATE 3: {len(capped)} trained fits hit the cap -- refitting all '
          f'{len(trained)} trained seeds at 8,000 epochs')
    for k in trained:
        if HIST[k]['config']['max_epochs'] == CFG_LONG.max_epochs:
            continue
        PRED[k], HIST[k] = fit(int(k), CFG_LONG)
        save()
print(f'{len(HIST)} seeds tried, {n_trained()} trained, '
      f'{len(HIST) - n_trained()} collapsed  [{(time.time()-t0)/60:.0f} min]')
"""),

("markdown", r"""
## Scoring, by the wording rule fixed in the pre-registration
"""),

("code", r"""
LO = float(np.log10(FLOOR))
yt, meas = y[te], ~at_floor[te]

def edges(P, keys):
    return {k: edge_crossing(yt, P[k] if isinstance(P, dict) else P[int(k)],
                             lo=LO, mask=meas) for k in keys}

E_s1 = edges(PRED, trained)
le_s1 = np.array([e['edge_log10_km'] for e in E_s1.values() if not e['void'] and not e['not_flat']])

P1 = np.load(R1A_PRED)
ok2 = [str(i) for i, h in enumerate(H1['arm_2.0']) if not h['is_mean_predictor']]
le_2 = np.array([edge_crossing(yt, P1['arm_2.0'][int(k)], lo=LO, mask=meas)['edge_log10_km']
                 for k in ok2])
ok4 = [i for i, h in enumerate(H1['arm_4.0']) if not h['is_mean_predictor']]
le_4old = [edge_crossing(yt, P1['arm_4.0'][i], lo=LO, mask=meas)['edge_log10_km'] for i in ok4]

print('S1 seeds:')
for k, h in HIST.items():
    e = E_s1.get(k)
    print(f'  seed {k}: ' + ('collapsed' if h['is_mean_predictor'] else
          f'edge {e["edge_m"]:.1f} m' + (' (void)' if e['void'] else '')
          + (' (not flat)' if e['not_flat'] else '')))
print(f'R1-A 4x seeds that trained (reported beside, not in the S1 sample): '
      + ', '.join(f'{10**v*1e3:.0f} m' for v in le_4old))

if len(le_s1) < 3:
    g = s = float('nan')
    claim = 'fewer than three trained fits: no claim beyond "most 4x fits failed to train"'
else:
    g = float(le_s1.mean() - le_2.mean())
    s = float(np.sqrt((le_s1.std(ddof=1) ** 2 + le_2.std(ddof=1) ** 2) / 2))
    claim = ('the edge keeps falling through 4x' if g < -2 * s else
             'the edge rises again at 4x (unexplained)' if g > 2 * s else
             'the edge levels off between 2x and 4x')
print(f'\nS1 mean edge {10**le_s1.mean()*1e3:.1f} m (n={len(le_s1)}) vs 2x '
      f'{10**le_2.mean()*1e3:.1f} m: g = {g:+.3f} dec, s = {s:.3f} -> {claim.upper()}')

# Post hoc, descriptive: PR1.2's slope refit with the S1 fits added
pts = []
for arm in ('arm_0.25', 'arm_0.5', 'arm_1.0', 'arm_2.0', 'arm_4.0'):
    for i, h in enumerate(H1[arm]):
        if h['is_mean_predictor']:
            continue
        e = edge_crossing(yt, P1[arm][i], lo=LO, mask=meas)
        if not e['void'] and not e['not_flat']:
            pts.append((np.log10(h['n_train']), e['edge_log10_km']))
pts += [(np.log10(len(y4)), v) for v in le_s1]
xs, ys = np.array(pts).T
A_ = np.column_stack([np.ones_like(xs), xs])
c = np.linalg.lstsq(A_, ys, rcond=None)[0]
se = float(np.sqrt(np.sum((ys - A_ @ c) ** 2) / (len(xs) - 2) * np.linalg.inv(A_.T @ A_)[1, 1]))
print(f'post hoc slope over all {len(xs)} trained fits: {c[1]:+.3f} +/- {se:.3f}')

with open(RES_PATH, 'w') as fh:
    json.dump(dict(prereg='docs/R1_PREREG.md S1', smoke=SMOKE,
                   seeds_tried=len(HIST), trained=len(trained),
                   collapsed=len(HIST) - len(trained),
                   edges_m={k: E_s1[k]['edge_m'] for k in trained},
                   mean_edge_m=float(10 ** le_s1.mean() * 1e3) if len(le_s1) else None,
                   edge_2x_m=float(10 ** le_2.mean() * 1e3), g_dec=g, pooled_sd=s,
                   claim=claim, posthoc_slope=float(c[1]), posthoc_slope_se=se,
                   n_fits_posthoc=len(xs), wall_minutes=(time.time() - t0) / 60),
              fh, indent=1)
print('written', RES_PATH)
"""),
]


def build():
    nb = dict(cells=[], metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python",
                        name="python3"),
        language_info=dict(name="python")),
        nbformat=4, nbformat_minor=5)
    for kind, src in CELLS:
        cell = dict(cell_type=kind, metadata={}, source=src.strip("\n").splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    return nb


def check_cells_compile(nb):
    """Every code cell must parse (same guard as mknb15b.py)."""
    bad = []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code':
            continue
        try:
            compile(''.join(c['source']), f'<cell {i}>', 'exec')
        except SyntaxError as e:
            bad.append((i, e))
    return bad


def sources(nb):
    return [''.join(c['source']) for c in nb['cells']]


def main():
    fresh = build()
    bad = check_cells_compile(fresh)
    if bad:
        for i, e in bad:
            print(f"cell {i} does not compile: {e}")
        print("REFUSING to write a notebook with cells that cannot run.")
        return 1
    if os.path.exists(NB):
        with open(NB, encoding='utf-8') as f:
            existing = json.load(f)
        if sources(existing) != sources(fresh):
            if '--force' not in sys.argv:
                print(f"REFUSING to overwrite {NB}: cell source has diverged.")
                print(f"Fold the hand-edit back into {__file__} and re-run, "
                      f"or pass --force to discard the notebook's version.")
                return 1
            print(f"--force: overwriting a DIVERGED {os.path.basename(NB)}")
        else:
            # Identical source -> do not write, so executed outputs survive.
            n_out = sum(len(c.get('outputs', [])) for c in existing['cells']
                        if c['cell_type'] == 'code')
            print(f"{os.path.basename(NB)}: already up to date "
                  f"({len(fresh['cells'])} cells, {n_out} executed outputs "
                  f"preserved) -- not rewriting")
            return 0
    with open(NB, 'w', encoding='utf-8') as f:
        json.dump(fresh, f, indent=1)
    print(f"wrote {NB} ({len(fresh['cells'])} cells)")
    return 0


if __name__ == '__main__':
    sys.exit(main())

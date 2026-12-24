"""Builder for nbr1b_t1_relative.ipynb -- Revision Round 1, experiment R1-B.

Pre-registration: docs/R1_PREREG.md, section R1-B.  Divergence is measured on
CELL SOURCE ONLY.  Any hand-edit goes back here.
"""

import json
import os
import sys

NB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  'nbr1b_t1_relative.ipynb')

CELLS = [

("markdown", r"""
# R1-B -- is the L1 -> L2 divergence an extrapolation in x?

Pre-registration: `docs/R1_PREREG.md`, section R1-B (locked 2026-12-21).
Answers reviewer comments R6.3 and R6.4.

T1 (train on L1, test on L2) and its matched-n family control, exactly as Week
15 built them, refit with x measured from each family's own libration point
(`features.libration_relative_x`). Seven features, `MLPConfig(max_epochs=8000,
patience=150, lr_patience=50)`, five seeds. Scored on T1's 923 far-field test
rows.

| | prediction (locked) | confirmed | unresolved | falsified |
|---|---|---|---|---|
| PR2.1 | far-field median abs error of T1 falls by >= 1.5x vs original coordinates | >= 1.5x | 1.1-1.5x | < 1.1x |
| PR2.2 | with relative x, RMSE ratio to control > 3 AND > 25% of predictions off by > 3 decades | both | one | neither |
| PR2.3 | archived T1: Spearman(abs standardized x offset, abs error) > 0.2 on >= 4/5 seeds | >= 4 | 3 | <= 2 |

**Smoke test first** with the environment variable `R1B_SMOKE=1`: one seed, a
30-epoch budget, outputs to `smoke_*` files (Gate 4 is expected to fail there).

**Runtime** about 2-3 hours (ten fits at up to 8,000 epochs, plus Gate 4).
Predictions are checkpointed to `../data/r1/` after each model.
"""),

("code", r"""
import sys, os, json, time
sys.path.insert(0, os.path.join('..', 'src'))
import numpy as np
import torch
from scipy.stats import spearmanr

from splits import leave_one_level_out, grouped_split, subsample_groups
from features import (build_features, Standardizer, assert_feature_set,
                      assert_sheet_energy, FEATURE_SET_W15, libration_relative_x)
from models import train_mlp, predict, MLPConfig
from mi import make_windows, DEAD_ZONE_KM_W12
import constants

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
z = np.load('../data/qpit_dataset_w10.npz', allow_pickle=True)
gid, fid, eid = z['group_id'], z['family_id'], z['energy_id']
states, C, d_km, at_floor = z['states'], z['C'], z['d_km'], z['at_floor']
family = z['family'].astype(str)
FLOOR_KM = float(z['floor_km'])
assert abs(FLOOR_KM - constants.FLOOR_KM) < 1e-12
assert_sheet_energy(C, eid)
assert set(np.unique(family[fid == 0])) == {'L1'} and set(np.unique(family[fid == 1])) == {'L2'}

y = np.log10(np.maximum(d_km, FLOOR_KM))
W = make_windows(d_km, ~at_floor, floor_km=FLOOR_KM, boundary_km=DEAD_ZONE_KM_W12)
FAR = W['far']
assert W['n_far'] == 8908

CFG = MLPConfig(max_epochs=8000, patience=150, lr_patience=50)
SEEDS = [0, 1, 2, 3, 4]
SMOKE = os.environ.get('R1B_SMOKE') == '1'
PFX = 'smoke_' if SMOKE else ''
if SMOKE:
    SEEDS = [0]
    CFG = MLPConfig(max_epochs=30, min_epochs=1, patience=5, lr_patience=3)
OUT_DIR = '../data/r1'
os.makedirs(OUT_DIR, exist_ok=True)
PRED_PATH = os.path.join(OUT_DIR, PFX + 'predictions_r1b.npz')
HIST_PATH = os.path.join(OUT_DIR, PFX + 'history_r1b.json')
print('SMOKE TEST' if SMOKE else 'FULL RUN')
t0 = time.time()
"""),

("markdown", r"""
## Folds and the family control -- copied from mknb15b.py

The control's pool excludes BOTH family test sets (T1's and T2's), exactly as in
Week 15, so T2's fold is built here only to define that pool.
"""),

("code", r"""
FOLDS = {}
for tag, lv in (('T1', 1), ('T2', 0)):
    m, meta = leave_one_level_out(fid, lv, gid, frac_test=0.2, frac_val=0.1, seed=0)
    FOLDS[tag] = dict(masks=m, meta=meta)
held_out_test = FOLDS['T1']['masks']['test'] | FOLDS['T2']['masks']['test']
pool = ~held_out_test
target_n = int(np.mean([FOLDS[t]['meta']['train_rows'] + FOLDS[t]['meta']['val_rows']
                        for t in ('T1', 'T2')]))
sub = subsample_groups(gid, pool, target_n / int(pool.sum()), seed=0)
inner = grouped_split(gid[sub], frac_test=0.0, frac_val=0.1, seed=0)
idx = np.flatnonzero(sub)
c_tr = np.zeros(len(gid), bool); c_tr[idx[inner['train']]] = True
c_va = np.zeros(len(gid), bool); c_va[idx[inner['val']]] = True
assert abs(int(c_tr.sum() + c_va.sum()) - target_n) / target_n <= 0.03

T1 = FOLDS['T1']['masks']
ROWS = T1['test'] & FAR
assert int(ROWS.sum()) == 923, int(ROWS.sum())
RUNS = {'T1': (T1['train'], T1['val']), 'C_family': (c_tr, c_va)}
print({k: (int(a.sum()), int(b.sum())) for k, (a, b) in RUNS.items()},
      ' scored rows', int(ROWS.sum()))

X_orig, names, scale_mask = build_features(states, C, fid, [0, 1], include_family=False)
assert_feature_set(names, FEATURE_SET_W15)
X_rel, names_r, _ = build_features(libration_relative_x(states, family), C, fid,
                                   [0, 1], include_family=False)
assert names_r == names
print('x, original:', X_orig[:, 0].min(), X_orig[:, 0].max(),
      '  relative:', X_rel[:, 0].min(), X_rel[:, 0].max())
"""),

("code", r"""
def fit_one(Xall, tr, va, seed):
    sc = Standardizer(scale_mask).fit(Xall[tr])
    model, h = train_mlp(sc.transform(Xall[tr]), y[tr], sc.transform(Xall[va]), y[va],
                         cfg=CFG, loss='mse', seed=seed)
    keep = {k: h[k] for k in ('val_r2', 'is_mean_predictor', 'hit_max_epochs',
                              'early_stopped', 'epochs_run', 'best_epoch',
                              'best_val_loss', 'config', 'seed')}
    return predict(model, sc.transform(Xall), h), keep

PRED = dict(np.load(PRED_PATH)) if os.path.exists(PRED_PATH) else {}
HIST = json.load(open(HIST_PATH)) if os.path.exists(HIST_PATH) else {}

def save():
    np.savez_compressed(PRED_PATH, **PRED)
    with open(HIST_PATH, 'w') as fh:
        json.dump(HIST, fh, indent=1)

def run(name, Xall, tr, va, seeds=SEEDS):
    if name in PRED:
        print(f'{name}: loaded'); return
    ps, hs = [], []
    for s in seeds:
        t1 = time.time()
        p, h = fit_one(Xall, tr, va, s)
        h['seconds'] = time.time() - t1
        ps.append(p); hs.append(h)
        print(f'  {name} seed {s}: best epoch {h["best_epoch"]}/{h["epochs_run"]}  '
              f'val R2 {h["val_r2"]:.4f}  {h["seconds"]/60:.1f} min'
              + ('  HIT CAP' if h['hit_max_epochs'] else '')
              + ('  MEAN PREDICTOR' if h['is_mean_predictor'] else ''), flush=True)
    PRED[name], HIST[name] = np.stack(ps), hs
    save()
"""),

("markdown", r"""
## Gate 4 -- does original-coordinate T1 reproduce Week 15?

Refit seed 0 of T1 in the original coordinates and compare its best epoch with
`history_wk15.json`. If it differs, all five original-coordinate seeds are
refit here and THEY, not the archive, are the comparison for PR2.1.
"""),

("code", r"""
W15H = json.load(open('../data/wk15/history_wk15.json'))
want = W15H['T1'][0]['best_epoch']
run('T1_orig_seed0', X_orig, *RUNS['T1'], seeds=[0])
got = HIST['T1_orig_seed0'][0]['best_epoch']
GATE4 = dict(archived_best_epoch=want, refit_best_epoch=got, passed=(got == want))
print(f'Gate 4: archived best epoch {want}, refit {got} -> '
      f'{"PASS" if GATE4["passed"] else "FAIL: refitting all five seeds"}')
if GATE4['passed']:
    REF = np.load('../data/wk15/predictions_wk15.npz')['T1'][:len(SEEDS)]
    REF_SRC = 'archive (predictions_wk15.npz)'
else:
    run('T1_orig', X_orig, *RUNS['T1'])
    REF, REF_SRC = PRED['T1_orig'], 'refit in this notebook'
print('PR2.1 reference:', REF_SRC)
"""),

("code", r"""
run('T1_rel', X_rel, *RUNS['T1'])
run('C_family_rel', X_rel, *RUNS['C_family'])
print(f'fits done [{(time.time()-t0)/60:.0f} min]')
"""),

("markdown", r"""
## Scoring
"""),

("code", r"""
yt = y[ROWS]
def err(P):
    return P[:, ROWS] - yt[None, :]

# PR2.1 -- pooled-over-seeds median absolute far-field error
med_ref = float(np.median(np.abs(err(REF))))
med_rel = float(np.median(np.abs(err(PRED['T1_rel']))))
ratio21 = med_ref / med_rel
v21 = 'confirmed' if ratio21 >= 1.5 else 'unresolved' if ratio21 >= 1.1 else 'falsified'
print(f'PR2.1: median |err| original {med_ref:.3f} dec, relative {med_rel:.3f} dec, '
      f'ratio {ratio21:.2f} -> {v21.upper()}')

# PR2.2 -- transfer still fails with relative x
rmse = lambda P: np.sqrt(np.mean(err(P) ** 2, axis=1))
r_t, r_c = rmse(PRED['T1_rel']), rmse(PRED['C_family_rel'])
ratio22 = float(r_t.mean() / r_c.mean())
off3 = float(np.mean(np.abs(err(PRED['T1_rel'])) > 3))
a, b = ratio22 > 3, off3 > 0.25
v22 = 'confirmed' if a and b else 'unresolved' if a or b else 'falsified'
print(f'PR2.2: RMSE T1_rel {r_t.mean():.2f} vs control {r_c.mean():.2f} -> ratio '
      f'{ratio22:.2f}; off > 3 decades {off3:.1%} -> {v22.upper()}')

# PR2.3 -- dose-response in the ARCHIVED original T1 (no training involved)
ARCH = np.load('../data/wk15/predictions_wk15.npz')['T1']        # all five seeds
xtr = X_orig[T1['train'], 0]
zx = np.abs((X_orig[ROWS, 0] - xtr.mean()) / xtr.std())
rhos = [float(spearmanr(zx, np.abs(ARCH[s, ROWS] - yt)).statistic) for s in range(5)]
n_pos = sum(r > 0.2 for r in rhos)
v23 = 'confirmed' if n_pos >= 4 else 'unresolved' if n_pos == 3 else 'falsified'
print(f'PR2.3: |z_x| range {zx.min():.1f}-{zx.max():.1f} SD; Spearman per seed '
      f'{np.round(rhos, 3)} -> {n_pos}/5 above 0.2: {v23.upper()}')

# Context, not scored: the original-coordinate numbers on the same rows
r_o = rmse(REF)
print(f'\ncontext: original T1 RMSE {r_o.mean():.2f} dec, off > 3 decades '
      f'{np.mean(np.abs(err(REF)) > 3):.1%}; relative-x control RMSE {r_c.mean():.2f}')
with open(os.path.join(OUT_DIR, PFX + 'results_r1b.json'), 'w') as fh:
    json.dump(dict(prereg='docs/R1_PREREG.md R1-B', smoke=SMOKE, gate4=GATE4,
                   reference=REF_SRC,
                   PR2_1=dict(verdict=v21, median_abs_err_orig=med_ref,
                              median_abs_err_rel=med_rel, ratio=ratio21),
                   PR2_2=dict(verdict=v22, rmse_ratio=ratio22, frac_off_3dec=off3,
                              rmse_T1_rel=r_t.tolist(), rmse_C_rel=r_c.tolist()),
                   PR2_3=dict(verdict=v23, spearman_per_seed=rhos),
                   wall_minutes=(time.time() - t0) / 60), fh, indent=1)
print('written', os.path.join(OUT_DIR, PFX + 'results_r1b.json'))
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

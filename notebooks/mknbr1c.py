"""Builder for nbr1c_gmos_basin.ipynb -- Revision Round 1, experiment R1-C.

Pre-registration: docs/R1_PREREG.md, section R1-C, plus amendments A3 and A4.
Divergence is measured on CELL SOURCE ONLY.  Any hand-edit goes back here.
"""

import json
import os
import sys

NB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  'nbr1c_gmos_basin.ipynb')

CELLS = [

("markdown", r"""
# R1-C -- does distance to the family predict whether GMOS converges?

Pre-registration: `docs/R1_PREREG.md`, section R1-C (locked 2026-12-21), with
amendments **A3** (success is judged on the torus, not on the stored slice) and
**A4** (a fifth direction kind, `T`, normal to the tori themselves; reported,
not scored). Answers reviewer comments R3.1, R3.3-R3.7.

18 converged tori (3 per family-energy cell, at the 20th/50th/80th amplitude
percentiles). Each is displaced as a whole curve by 1 m to 100 km (11
half-decade levels) in each direction kind, and handed to one fixed-energy
GMOS solve: `converge_torus(..., C_target=<member C>, tol=1e-10, itmax=20)`.
A predictor arm adds the candidates continuation actually makes.

| | prediction (locked) | confirmed | unresolved | falsified |
|---|---|---|---|---|
| PR3.1 | at measured d0 <= 124.6 m, >= 95% succeed in every scored kind | >= 95% | 80-95% (lowest kind) | < 80% |
| PR3.2 | median basin radius, kind N, >= 1 km (A2: 5% tolerance) | >= 0.95 km | 0.30-0.95 km | < 0.30 km |
| PR3.3 | median radius U smaller than N by >= one grid step, and U < N on >= 12/18 tori | both | one | neither |
| PR3.4 | median radii P and V within one grid step | <= x3.16 | two steps | >= three steps |
| PR3.5 | successful N trials: Spearman(d0, iterations) > 0.5 | > 0.5 | 0.2-0.5 | < 0.2 |
| PR3.6 | predictor f = 0.1: median d0 < 124.6 m and all 18 succeed | both | one | neither |

**Run it on all cores.** Trials run in parallel processes (`WORKERS` below);
results are checkpointed to `../data/r1/basin_r1c.json` every few trials, so an
interrupted run resumes where it stopped. Expect roughly 1-2 hours on six cores.
Set the environment variable `R1C_SMOKE=1` before starting Jupyter to run a
one-torus, two-level smoke test instead (writes to a separate file).
"""),

("code", r"""
import os, sys, json, time
# One BLAS thread per worker.  Set BEFORE the pool spawns its workers, which
# import numpy fresh and read these at import.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
SRC = os.path.abspath(os.path.join('..', 'src'))
sys.path.insert(0, SRC)

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import spearmanr

import basin
from constants import LU, MU_EARTH_MOON

SMOKE = os.environ.get('R1C_SMOKE') == '1'
DATA = os.path.abspath(os.path.join('..', 'data'))
OUT_DIR = os.path.join(DATA, 'r1')
OUT = os.path.join(OUT_DIR, 'basin_r1c_smoke.json' if SMOKE else 'basin_r1c.json')
RESULTS = os.path.join(OUT_DIR, 'results_r1c_smoke.json' if SMOKE else 'results_r1c.json')
os.makedirs(OUT_DIR, exist_ok=True)

# The six archives the w10 dataset was built from -- NOT L2_E2_dense.npz.
TAGS = ['L1_E0', 'L1_E1', 'L1_E2', 'L2_E0', 'L2_E1', 'L2_E2']
PATHS = {t: os.path.join(DATA, 'families', f'{t}.npz') for t in TAGS}

KINDS = list(basin.KINDS) + list(basin.KINDS_A4)    # A4 adds 'T' (reported only)
LEVELS = list(range(len(basin.LEVELS_KM)))
PRED_FRACS = list(basin.PRED_FRACS)
RNG_SEED = 20261222
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 1))
EDGE_KM = 0.12462                                    # triage threshold, 124.6 m

if SMOKE:
    TAGS = ['L2_E1']
    LEVELS = [0, 10]
    PRED_FRACS = [0.1]
print(f"{'SMOKE TEST' if SMOKE else 'FULL RUN'}: {len(TAGS)} families, kinds {KINDS}, "
      f"{len(LEVELS)} levels, workers {WORKERS}")
print('levels km:', [round(basin.LEVELS_KM[l], 6) for l in LEVELS])
"""),

("markdown", r"""
## Base tori, and Gate 5

Three members per family, nearest the 20th, 50th and 80th amplitude
percentiles. Gate 5: each, undisplaced, must converge in <= 2 iterations. A base
that fails is replaced by the nearest member that passes, and the replacement is
logged.
"""),

("code", r"""
def gate5(tag, idx):
    rec = basin.run_trial(dict(path=PATHS[tag], idx=idx, kind='none',
                               key=f'{tag}|{idx}|none', tag=tag))
    return rec['converged'] and rec['n_iter'] <= 2, rec

BASES, GATE5 = [], []
for tag in TAGS:
    mem = basin.members_for(PATHS[tag])
    picks = basin.select_base(mem)
    if SMOKE:
        picks = picks[1:2]
    for q, i in zip((0.2, 0.5, 0.8) if not SMOKE else (0.5,), picks):
        order = [i] + [j for k in range(1, len(mem))
                       for j in (i - k, i + k) if 0 <= j < len(mem)]
        for j in order:
            if j in [b['idx'] for b in BASES if b['tag'] == tag]:
                continue
            ok, rec = gate5(tag, j)
            GATE5.append(dict(tag=tag, quantile=q, idx=j, passed=ok,
                              n_iter=rec['n_iter'], code=rec['code']))
            if ok:
                BASES.append(dict(tag=tag, quantile=q, idx=j,
                                  A_km=mem[j]['amplitude'] * LU,
                                  replaced=(j != i), original=i))
                break
            print(f"  GATE 5: {tag} member {j} failed ({rec['code']}, "
                  f"{rec['n_iter']} its) -- trying a neighbour")
for b in BASES:
    print(f"{b['tag']}  q={b['quantile']:.1f}  member {b['idx']:3d}  "
          f"A = {b['A_km']:6.1f} km" + ('   (REPLACED)' if b['replaced'] else ''))
assert len(BASES) == len(TAGS) * (1 if SMOKE else 3), 'Gate 5 could not seat every base'
"""),

("markdown", r"""
## Trial specs

Direction vectors come from a separate random stream per (base, kind),
`default_rng([20261222, base, kind])`, so adding or dropping a kind (A4) never
changes another kind's draws. Each vector is fixed across all distance levels,
so distance is the only thing that varies along a series.
"""),

("code", r"""
SPECS = []
for b_i, b in enumerate(BASES):
    for k_i, kind in enumerate(['N', 'U', 'P', 'V', 'T']):
        if kind not in KINDS:
            continue
        rng = np.random.default_rng([RNG_SEED, b_i, k_i])
        r = (None if kind == 'U' else
             rng.standard_normal(6 if kind in ('N', 'T') else 3).tolist())
        for lv in LEVELS:
            SPECS.append(dict(path=PATHS[b['tag']], tag=b['tag'], idx=b['idx'],
                              kind=kind, level=lv, d_km=basin.LEVELS_KM[lv], r=r,
                              key=f"{b['tag']}|{b['idx']}|{kind}|{lv}"))
    for f in PRED_FRACS:
        SPECS.append(dict(path=PATHS[b['tag']], tag=b['tag'], idx=b['idx'],
                          kind='pred', f=f, level=None,
                          key=f"{b['tag']}|{b['idx']}|pred|{f}"))
print(len(SPECS), 'trials')
"""),

("markdown", r"""
## Run

Resumes from the checkpoint: any spec whose key is already recorded is skipped.
"""),

("code", r"""
RECORDS = {}
if os.path.exists(OUT):
    with open(OUT) as fh:
        RECORDS = {r['key']: r for r in json.load(fh)['records']}
    print(f'resuming: {len(RECORDS)} trials already done')

def _save():
    with open(OUT, 'w') as fh:
        json.dump(dict(prereg='docs/R1_PREREG.md R1-C + A3/A4', smoke=SMOKE,
                       bases=BASES, gate5=GATE5,
                       records=list(RECORDS.values())), fh, indent=1)

todo = [s for s in SPECS if s['key'] not in RECORDS]
t0 = time.time()
if todo:
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(basin.run_trial, s): s['key'] for s in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            RECORDS[rec['key']] = rec
            if SMOKE or n % 10 == 0 or n == len(todo):
                _save()
                el = time.time() - t0
                print(f'  {n}/{len(todo)} done, {el/60:.1f} min, '
                      f'~{el/n*(len(todo)-n)/60:.0f} min left', flush=True)
_save()
R = list(RECORDS.values())
print(f'{len(R)} records; {sum(r["success"] for r in R)} successes; '
      f'{sum(str(r["code"]).startswith("exception") for r in R)} exceptions')
"""),

("markdown", r"""
## Scoring, exactly as locked (plus amendments)

Basin radius (per base, per kind) = measured initial distance `d0_km` at the
largest level of the unbroken run of successes from 1 m (`basin.basin_radius`).
Success = converged AND the converged torus within 10 m of the family by the
slice test (A3). PR3.1-PR3.6 are scored on kinds N, U, P, V and the predictor
arm; kind T (A4) is reported beside them and scored by nothing.
"""),

("code", r"""
def series(kind):
    out = {}
    for b in BASES:
        rs = [r for r in R if r['tag'] == b['tag'] and r['idx'] == b['idx']
              and r['kind'] == kind]
        out[(b['tag'], b['idx'])] = basin.basin_radius(rs) if rs else float('nan')
    return out

RAD = {k: series(k) for k in KINDS}
MED = {k: float(np.nanmedian(list(v.values()))) for k, v in RAD.items()}
print(f"{'kind':>5} {'median radius km':>17}   per-base radii km")
for k in KINDS:
    print(f"{k:>5} {MED[k]:17.4g}   " + ' '.join(f'{v:.3g}' for v in RAD[k].values()))

def steps(a, b):
    # grid steps (half-decades) between two radii; inf if either is zero
    return float('inf') if min(a, b) <= 0 else abs(np.log10(a / b)) / 0.5

V = {}
# PR3.1
rates = {}
for k in ('N', 'U', 'P', 'V'):
    rs = [r for r in R if r['kind'] == k and r['d0_km'] is not None
          and r['d0_km'] <= EDGE_KM]
    rates[k] = (float(np.mean([r['success'] for r in rs])) if rs else float('nan'), len(rs))
low = min(v[0] for v in rates.values())
V['PR3.1'] = ('void' if not np.isfinite(low) else
              'confirmed' if low >= 0.95 else 'unresolved' if low >= 0.80 else 'falsified',
              {k: dict(rate=v[0], n=v[1]) for k, v in rates.items()})
# PR3.2 (A2: 5% tolerance on the grid thresholds)
mN = MED['N']
V['PR3.2'] = ('void' if not np.isfinite(mN) else
              'confirmed' if mN >= 0.95 else 'unresolved' if mN >= 0.30 else 'falsified',
              dict(median_N_km=mN))
# PR3.3
mU = MED['U']
c1 = (mU <= 0) or (mN > 0 and mN / max(mU, 1e-300) >= 10 ** 0.5)
n_smaller = sum(RAD['U'][key] < RAD['N'][key] for key in RAD['N'])
c2 = n_smaller >= (12 if not SMOKE else 1)
V['PR3.3'] = ('confirmed' if c1 and c2 else 'unresolved' if c1 or c2 else 'falsified',
              dict(median_U_km=mU, median_N_km=mN, U_smaller_on=n_smaller,
                   of=len(RAD['N'])))
# PR3.4
s = steps(MED['P'], MED['V'])
V['PR3.4'] = ('void' if np.isnan(s) else
              'confirmed' if s <= 1 + 1e-9 else 'falsified' if s >= 3 - 1e-9 else 'unresolved',
              dict(median_P_km=MED['P'], median_V_km=MED['V'], grid_steps=s))
# PR3.5
ok = [r for r in R if r['kind'] == 'N' and r['success']]
rho = float(spearmanr([r['d0_km'] for r in ok], [r['n_iter'] for r in ok]).statistic) \
    if len(ok) > 2 else float('nan')
V['PR3.5'] = ('void' if not np.isfinite(rho) else
              'confirmed' if rho > 0.5 else 'unresolved' if rho >= 0.2 else 'falsified',
              dict(spearman=rho, n=len(ok)))
# PR3.6
pr = [r for r in R if r['kind'] == 'pred' and r['f'] == 0.1]
med_d0 = float(np.median([r['d0_km'] for r in pr])) if pr else float('nan')
all_ok = bool(pr) and all(r['success'] for r in pr)
a, b2 = med_d0 < EDGE_KM, all_ok
V['PR3.6'] = ('void' if not pr else
              'confirmed' if a and b2 else 'unresolved' if a or b2 else 'falsified',
              dict(median_d0_km=med_d0, all_succeed=all_ok, n=len(pr)))
for k, (v, d) in V.items():
    print(f'{k}: {v.upper():11s} {d}')
print('(void = the statistic could not be computed, e.g. too few trials)')
"""),

("markdown", r"""
## What A3 changed

For transparency: how many trials would have been scored differently under the
locked-as-written success rule (converged curve within 10 m of the STORED slice
surface). A converged curve that is another longitudinal slice of a family torus
fails that rule while being on the family.
"""),

("code", r"""
conv = [r for r in R if r['converged']]
flip = [r for r in conv if (r['d1_km'] < basin.SUCCESS_KM) != r['success']]
print(f'{len(conv)} converged trials; {len(flip)} scored differently under the '
      f'stored-slice rule')
by = {}
for r in flip:
    by.setdefault(r['kind'], 0); by[r['kind']] += 1
print('by kind:', by)

print('\nPredictor arm (realistic continuation candidates):')
for f in PRED_FRACS:
    pr = [r for r in R if r['kind'] == 'pred' and r['f'] == f]
    if pr:
        print(f'  f={f}: median d0 {np.median([r["d0_km"] for r in pr])*1e3:9.3f} m, '
              f'{sum(r["success"] for r in pr)}/{len(pr)} succeed, '
              f'median iterations {np.median([r["n_iter"] or 0 for r in pr]):.0f}')

print('\nSuccess rate by level and kind:')
print('level  d_km     ' + '  '.join(f'{k:>5}' for k in KINDS))
for lv in LEVELS:
    row = []
    for k in KINDS:
        rs = [r for r in R if r['kind'] == k and r['level'] == lv]
        row.append(f'{np.mean([r["success"] for r in rs]):5.2f}' if rs else '    -')
    print(f'{lv:5d}  {basin.LEVELS_KM[lv]:8.4g} ' + '  '.join(row))

secs = [r['seconds'] for r in R if r.get('seconds')]
print(f'\nsolve time: median {np.median(secs):.1f} s, max {np.max(secs):.1f} s')
with open(RESULTS, 'w') as fh:
    json.dump(dict(verdicts={k: v[0] for k, v in V.items()},
                   detail={k: v[1] for k, v in V.items()},
                   median_radius_km=MED,
                   radius_km={k: {f'{t}|{i}': x for (t, i), x in v.items()}
                              for k, v in RAD.items()},
                   a3_flips=len(flip), a3_flips_by_kind=by), fh, indent=1)
print('written', RESULTS)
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

"""Mutation check for the Revision Round 1 src additions (docs/R1_PREREG.md).

Run from the repo root:  python scripts/mutate_r1.py   (or pass mutant numbers)
Copies the repo (minus venv, notebooks and large data) to a scratch folder in
the system temp directory, applies one mutant at a time, runs the named tests, and reports
whether each mutant was KILLED.  33/33 killed on 2026-12-21.

Hand-written mutants for the Revision Round 1 src additions.  Each mutant is
applied to a scratch copy, the named tests run, and the mutant must be KILLED
(a test fails).  Same practice as the Week 13/15 audits: mutants are listed,
not generated, so each one is a plausible bug."""
import os, shutil, subprocess, sys
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import tempfile
SCR = os.path.join(tempfile.gettempdir(), 'qpit_mutwork_r1')   # scratch copy, outside the repo
M = [
 # metrics.edge_crossing
 ('src/metrics.py', 'hit = np.flatnonzero(mb >= c + rise_dec)', 'hit = np.flatnonzero(mb >= c - rise_dec)', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', '        if m.sum() >= min_bin_n:\n            ctr.append', '        if m.sum() >= 1:\n            ctr.append', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', 'if hit.size == 0 or hit[0] == 0:', 'if hit.size == 0:', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', 'e = float(np.interp(c + rise_dec, [mb[j - 1], mb[j]], [ctr[j - 1], ctr[j]]))', 'e = float(ctr[j])', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', 'not_flat=bool(np.isfinite(flat_ptp) and flat_ptp > rise_dec)', 'not_flat=bool(np.isfinite(flat_ptp) and flat_ptp > 10 * rise_dec)', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', '    y, p = _apply_mask(y, p, mask)\n    ref = y < ref_below', '    ref = y < ref_below', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', '    below = ctr < ref_below', '    below = ctr < 0.0', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', 'edge_m=float(10 ** e * 1e3))', 'edge_m=float(10 ** e))', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', 'def edge_crossing(y_true, y_pred, lo, mask=None,', 'def edge_crossing(y_true, y_pred, lo=-3.81, mask=None,', 'tests/test_metrics.py', 'edge'),
 ('src/metrics.py', '    c = float(p[ref].mean())\n\n    edges', '    c = float(np.median(p))\n\n    edges', 'tests/test_metrics.py', 'edge'),
 # constants / features
 ('src/constants.py', 'X_L1: float = 0.8369151257723572', 'X_L1: float = 0.8369151257733572', 'tests/test_features.py', 'libration'),
 ('src/constants.py', 'X_L2: float = 1.155682165444884', 'X_L2: float = 1.155682165454884', 'tests/test_features.py', 'libration'),
 ('src/features.py', "        s[fam == lab, 0] -= xL", "        s[fam == lab, 1] -= xL", 'tests/test_features.py', 'libration'),
 ('src/features.py', "LIBRATION_X = {'L1': X_L1, 'L2': X_L2}", "LIBRATION_X = {'L1': X_L2, 'L2': X_L1}", 'tests/test_features.py', 'libration'),
 ('src/features.py', "    if unknown:\n        raise ValueError(f\"family labels with no libration point: {unknown}\")", "    pass", 'tests/test_features.py', 'libration'),
 ('src/features.py', "    s = np.array(states, dtype=float, copy=True)\n    if s.ndim != 2 or s.shape[1] != 6:\n        raise ValueError(f\"states must be (n, 6), got {s.shape}\")\n    fam", "    s = np.asarray(states, dtype=float)\n    fam", 'tests/test_features.py', 'libration'),
 # sampling.smooth_normal_field
 ('src/sampling.py', "        cols.append(t3)", "        pass", 'tests/test_sampling.py', 'smooth'),
 ('src/sampling.py', "    return V / nrm[:, None]", "    return V", 'tests/test_sampling.py', 'smooth'),
 ('src/sampling.py', "    Q, R = np.linalg.qr(A)                              # batched", "    Q, R = np.linalg.qr(A)\n    Q = A / np.linalg.norm(A, axis=1)[:, None, :]", 'tests/test_sampling.py', 'smooth'),
 ('src/sampling.py', "    if np.any(diag < 1e-10 * np.maximum(scale, 1e-300)):\n        raise ValueError(\"tangents are degenerate (parallel) at some node\")", "    pass", 'tests/test_sampling.py', 'smooth'),
 ('src/sampling.py', "    if np.any(nrm < 1e-12 * max(np.linalg.norm(r), 1e-300)):\n        raise ValueError(\"r lies in the tangent space at some node\")", "    pass", 'tests/test_sampling.py', 'smooth'),
 # basin
 ('src/basin.py', "        if not r['success']:\n            break", "        if not r['success']:\n            continue", 'tests/test_qpit_integration.py', 'basin_radius'),
 ('src/basin.py', "    rs = sorted(records, key=lambda r: r['level'])", "    rs = list(records)", 'tests/test_qpit_integration.py', 'basin_radius'),
 ('src/basin.py', "    if len(set(levels)) != len(levels):\n        raise ValueError(\"duplicate levels in one (torus, kind) series\")", "    pass", 'tests/test_qpit_integration.py', 'basin_radius'),
 ('src/basin.py', "    if len(set(idx)) != len(idx):", "    if False:", 'tests/test_qpit_integration.py', 'select_base'),
 ('src/basin.py', "        if kind == 'P':\n            W[:, :3] = r3", "        if kind == 'V':\n            W[:, :3] = r3", 'tests/test_qpit_integration.py', 'direction_fields'),
 ('src/basin.py', "        if kind == 'T':\n            F = np.array", "        if kind == 'X':\n            F = np.array", 'tests/test_qpit_integration.py', 'direction_fields'),
 ('src/basin.py', "        ds = float(spec['f']) * qpit.curve_amplitude(U0) * np.sqrt(U0.shape[0])", "        ds = float(spec['f']) * qpit.curve_amplitude(U0)", 'tests/test_qpit_integration.py', 'predictor'),
 ('src/basin.py', "    return U0 + (float(spec['d_km']) / LU) * W, T, rho", "    return U0 + float(spec['d_km']) * W, T, rho", 'tests/test_qpit_integration.py', 'requested_distance'),
 ('src/basin.py', "    rec['success'] = bool(rec['converged'] and rec['d1_torus_km'] is not None\n                          and rec['d1_torus_km'] < SUCCESS_KM)", "    rec['success'] = bool(rec['converged'] and rec['d1_km'] is not None\n                          and rec['d1_km'] < SUCCESS_KM)", 'tests/test_qpit_integration.py', 'run_trial'),
 ('src/basin.py', "        r = minimize_scalar(lambda s_: f(c + s_), bounds=(-half, half),\n                            method='bounded', options=dict(xatol=1e-15 * T))\n        return float(r.fun), c + float(r.x)", "        r = minimize_scalar(f, bounds=(c - half, c + half),\n                            method='bounded', options=dict(xatol=1e-15 * T))\n        return float(r.fun), float(r.x)", 'tests/test_qpit_integration.py', 'torus_slice'),
 ('src/basin.py', "        t = t + T if t < 0.0 else t", "        t = max(t, 0.0)", 'tests/test_qpit_integration.py', 'torus_slice'),
 ('src/basin.py', "SUCCESS_KM = 0.010", "SUCCESS_KM = 0.100", 'tests/test_qpit_integration.py', 'preregistration'),
]
which = sys.argv[1:] or None
killed = 0; rows = []
for n, (f, old, new, tf, k) in enumerate(M):
    if which and str(n) not in which: continue
    if os.path.exists(SCR): shutil.rmtree(SCR)
    shutil.copytree(WORK, SCR, ignore=shutil.ignore_patterns('__pycache__', 'venv', '.git', '*.ipynb', 'results', 'figures', 'papers', 'wk1*', 'qpit_dataset_w10.npz', '.pytest_cache'))
    path = os.path.join(SCR, f); s = open(path, encoding='utf-8').read()
    if s.count(old) != 1:
        rows.append((n, 'NOT APPLIED', f, old[:50])); continue
    open(path, 'w', encoding='utf-8').write(s.replace(old, new))
    r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider', tf, '-k', k],
                       cwd=SCR, capture_output=True, text=True, timeout=600)
    status = 'killed' if r.returncode != 0 else 'SURVIVED'
    killed += status == 'killed'
    rows.append((n, status, f, old.strip().splitlines()[0][:60]))
for row in rows: print(*row, sep='  |  ')
print(f"{killed}/{len(rows)} killed")

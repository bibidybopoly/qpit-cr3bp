"""GMOS convergence against distance from the family.  Revision Round 1, R1-C.

WHAT THIS ANSWERS.  The triage benchmark called a candidate "worth solving"
when it lay within 124.6 m of the family -- the network's own dead-zone edge,
never a measured property of the solver (reviewer R3.3).  Here the solver is
asked directly: displace a converged invariant curve by a known distance in a
known direction, hand it to GMOS, and record whether it converges back onto the
family and in how many iterations.  Locked design and predictions:
docs/R1_PREREG.md, section R1-C.

WHOLE CURVES, NOT STATES.  GMOS solves a curve.  Every candidate here is a full
31-51 node invariant curve, which is also the answer to the "states are not
seeds" point.

WHY A MODULE AND NOT NOTEBOOK CODE.  The 846 trials run in parallel processes.
On Windows a worker process is SPAWNED, not forked, so the function it runs must
be importable by name from a module; a function defined in a notebook cell is
not.  Everything a worker needs is therefore here, and the notebook only builds
specs and scores records.

DIRECTION KINDS (each a smooth field around the curve, so a candidate looks like
a curve and not like noise):
  'N'  one random 6-D vector projected onto each node's normal space (normal
       to the surface of STORED SLICES, as the dataset's offsets were)
  'T'  as 'N' but with the flow direction removed too, so normal to the tori
       themselves (amendment A4)
  'U'  the torus's own unstable bundle (qpit.torus_bundle)
  'P'  one random unit POSITION vector, the same at every node, zero velocity
  'V'  one random unit VELOCITY vector, the same at every node, zero position
plus 'pred' (a constant-energy tangent-predictor step of size f*A*sqrt(N), the
candidates continuation actually produces) and 'none' (the member itself, Gate 5).
"""

from __future__ import annotations

import time

import numpy as np

import qpit
from constants import LU, MU_EARTH_MOON
from densify import load_family
from sampling import surface_point, smooth_normal_field
from torus_field import surface_distance

KINDS = ('N', 'U', 'P', 'V')

#: Amendment A4: 'T' is normal to the tori themselves (flow direction removed
#: too), not only to the surface of stored slices.  Reported, not scored.
KINDS_A4 = ('T',)

#: 11 displacement levels, 1 m to 100 km in half-decade steps, in km.
LEVELS_KM = tuple(float(v) for v in 10.0 ** np.arange(-3.0, 2.0 + 1e-9, 0.5))

#: Predictor step sizes, as fractions f in ds = f * A * sqrt(N).
PRED_FRACS = (0.1, 0.5, 1.0)

#: Success requires the converged torus to lie within this of the family, km,
#: measured by `torus_slice_distance_km` (amendment A3).  The sparse L2 E2
#: family's interpolation error is ~2 m at its widest gap.
SUCCESS_KM = 0.010

#: The one solver call every candidate gets.  Locked in the pre-registration.
SOLVER = dict(tol=1e-10, itmax=20)

_MEMBERS = {}
_BUNDLES = {}


def members_for(path):
    """Family members, loaded once per process."""
    if path not in _MEMBERS:
        _MEMBERS[path] = load_family(path)
    return _MEMBERS[path]


def select_base(members, quantiles=(0.2, 0.5, 0.8)):
    """Indices of the members nearest the given amplitude quantiles.

    Raises if two quantiles land on the same member, since the design counts
    three distinct tori per family.
    """
    A = np.array([m['amplitude'] for m in members])
    idx = [int(np.argmin(np.abs(A - np.quantile(A, q)))) for q in quantiles]
    if len(set(idx)) != len(idx):
        raise ValueError(f"quantiles {quantiles} map to repeated members {idx}")
    return idx


def member_tangents(members, i):
    """Both surface tangents at member i's own nodes.  Returns (t_th, t_al).

    t_alpha is the secant to the neighbouring member, exactly as the dataset
    sampler builds it.  The last member has no upper neighbour, so it uses the
    gap below at alpha = 1.
    """
    U0 = members[i]['U0']
    th = qpit.node_angles(U0.shape[0])
    if i < len(members) - 1:
        gi, a = i, np.zeros_like(th)
    else:
        gi, a = i - 1, np.ones_like(th)
    _, t_th, t_al = surface_point(members, gi, a, th)
    return t_th, t_al


def bundle_for(path, i, mu=MU_EARTH_MOON):
    """Unstable bundle of member i, computed once per process."""
    key = (path, i)
    if key not in _BUNDLES:
        m = members_for(path)[i]
        _BUNDLES[key] = qpit.torus_bundle(m['U0'], m['T'], m['rho'], mu,
                                          which='unstable')[0]
    return _BUNDLES[key]


def direction_field(kind, path, i, r=None, mu=MU_EARTH_MOON):
    """Unit displacement direction at every node of member i.  (N, 6)."""
    members = members_for(path)
    N = members[i]['U0'].shape[0]
    if kind in ('N', 'T'):
        t_th, t_al = member_tangents(members, i)
        F = None
        if kind == 'T':
            F = np.array([qpit.vector_field(u, mu) for u in members[i]['U0']])
        return smooth_normal_field(t_th, t_al, np.asarray(r, float), t_extra=F)
    if kind == 'U':
        return bundle_for(path, i, mu)
    if kind in ('P', 'V'):
        r3 = np.asarray(r, float).reshape(-1)
        if r3.shape != (3,):
            raise ValueError(f"kind {kind!r} needs a 3-vector, got {r3.shape}")
        r3 = r3 / np.linalg.norm(r3)
        W = np.zeros((N, 6))
        if kind == 'P':
            W[:, :3] = r3
        else:
            W[:, 3:] = r3
        return W
    raise ValueError(f"unknown direction kind {kind!r}")


def candidate(spec, mu=MU_EARTH_MOON):
    """The curve, T and rho handed to GMOS for one trial spec."""
    path, i, kind = spec['path'], int(spec['idx']), spec['kind']
    m = members_for(path)[i]
    U0, T, rho = m['U0'], m['T'], m['rho']
    if kind == 'none':
        return U0.copy(), T, rho
    if kind == 'pred':
        t, _ = qpit.torus_tangent(U0, T, rho, mu, pin='C', pin_target=m['C'])
        ds = float(spec['f']) * qpit.curve_amplitude(U0) * np.sqrt(U0.shape[0])
        return qpit.unpack_X(qpit.pack_X(U0, T, rho) + ds * t)
    W = direction_field(kind, path, i, spec.get('r'), mu)
    return U0 + (float(spec['d_km']) / LU) * W, T, rho


def family_distance_km(U, members):
    """Median and max over nodes of the labeller's distance to the family, km."""
    d = surface_distance(np.asarray(U, float), members)['d'] * LU
    return float(np.median(d)), float(np.max(d))



def torus_slice_distance_km(U, T, members, mu=MU_EARTH_MOON, n_tau=128,
                            n_refine=3):
    """Is the invariant curve U a slice of a torus IN THE FAMILY?  km.

    AMENDMENT A3 (docs/R1_PREREG.md).  The family archive stores ONE
    stroboscopic slice per torus -- the invariant curve at a longitudinal
    phase pinned to the previous member during continuation.  The labeller
    measures distance to the surface those slices form, which is a 2-D
    section of the 3-D set the tori sweep at fixed energy.  So a curve lying
    EXACTLY on a family torus, but at another longitudinal phase, is labelled
    far away: flowing a stored curve by 1e-4 TU moves it 14.7 km along its
    own torus and the labeller reports 39 km.  GMOS fixes the phase only
    relative to its own iterate, so a converged curve is generically such a
    slice, and `family_distance_km` cannot say whether it is on the family.

    The test that can: flow U for tau in [0, T].  The longitudinal angle
    advances 2*pi over T, so some tau carries U onto the stored slice of its
    torus, where the labeller reads ~0 if (and only if) the torus belongs to
    the family.  Returns (min over tau of the median node distance, tau*).

    Coarse grid of n_tau phases over [0, T), then a bounded Brent
    refinement in a bracket of one grid step either side (wrapping through
    tau = 0) around each of the n_refine best grid phases.  One dense-output integration per
    node; every labeller call is batched.
    """
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize_scalar
    from cr3bp_3d import cr3bp_rhs_3d

    U = np.asarray(U, float)
    T = float(T)
    step = T / n_tau
    # Integrated one grid step PAST T so a bracket around the last grid
    # phase can extend beyond T without leaving the dense output.
    sols = []
    for u in U:
        sol = solve_ivp(cr3bp_rhs_3d, [0.0, T + step], u, args=(mu,),
                        method='DOP853', rtol=1e-12, atol=1e-12,
                        dense_output=True)
        if not sol.success:
            raise RuntimeError(f"flow for slice test failed: {sol.message}")
        sols.append(sol.sol)

    def flowed(taus):
        return np.concatenate([np.stack([s(t) for s in sols]) for t in taus])

    def f(t):
        # PHASE WRAP.  Flowing by T maps the curve onto itself (rotated by
        # rho), so a slice at negative tau is the slice at tau + T.  Without
        # the wrap a minimum just below T is unreachable from the grid point
        # at tau = 0, which is exactly where a curve displaced slightly
        # DOWNSTREAM of its stored slice puts it.
        t = t + T if t < 0.0 else t
        return float(np.median(surface_distance(flowed([t]), members)['d']) * LU)

    taus = np.linspace(0.0, T, n_tau, endpoint=False)
    d = surface_distance(flowed(taus), members)['d'].reshape(n_tau, -1) * LU
    med = np.median(d, axis=1)
    best, tau = float(med.min()), float(taus[int(np.argmin(med))])
    # Refine around the n_refine best grid phases, not only the best: the
    # coarse grid moves the slice by ~T/n_tau along the torus, so the grid
    # minimum is a bracket, not an answer.
    #
    # RECENTRED.  scipy's bounded Brent stops when the bracket is within
    # sqrt(eps)*|x| + xatol/3, so optimising tau directly (|tau| ~ 3) cannot
    # resolve better than ~4e-8 TU -- about 15 m of slice motion on this
    # V-shaped objective (39 m per 1e-7 TU, measured).  Optimising an offset
    # s about the grid phase keeps |s| below one grid step, which takes the
    # floor to ~1 cm, the labeller's own precision (measured 8-11 mm on
    # stored curves flowed by 1e-4, 0.4 and 1.3 TU).  A second, narrower pass
    # was tried and bought nothing below that.
    def refine(c, half):
        r = minimize_scalar(lambda s_: f(c + s_), bounds=(-half, half),
                            method='bounded', options=dict(xatol=1e-15 * T))
        return float(r.fun), c + float(r.x)

    for k in np.argsort(med)[:n_refine]:
        v, t1 = refine(float(taus[k]), step)
        if v < best:
            best, tau = v, t1
    return best, (tau + T) % T

def run_trial(spec, mu=MU_EARTH_MOON):
    """One candidate, one solve.  Returns a JSON-serialisable record.

    Exceptions inside the solve (an integrator failure on a wild candidate, for
    instance) are RECORDED as a failed trial with the message, not raised: one
    bad candidate must not kill a pool of 846, and a failure to solve is
    exactly the outcome being measured.
    """
    members = members_for(spec['path'])
    m = members[int(spec['idx'])]
    rec = {k: spec[k] for k in ('key', 'tag', 'idx', 'kind') if k in spec}
    rec.update(level=spec.get('level'), d_km_nominal=spec.get('d_km'),
               f=spec.get('f'), C_target=float(m['C']),
               A0_km=float(m['amplitude'] * LU))
    try:
        U, T, rho = candidate(spec, mu)
        rec['d0_km'], rec['d0_km_max'] = family_distance_km(U, members)
        t0 = time.perf_counter()
        out = qpit.converge_torus(U, T, rho, mu, C_target=float(m['C']),
                                  verbose=False, **SOLVER)
        rec['seconds'] = time.perf_counter() - t0
        rec.update(code=out['code'], converged=bool(out['converged']),
                   n_iter=int(out['n_iter']))
        if out['converged']:
            rec['d1_km'], rec['d1_km_max'] = family_distance_km(out['U0'], members)
            rec['d1_torus_km'], rec['tau_star'] = torus_slice_distance_km(
                out['U0'], out['T'], members, mu)
            rec['A1_km'] = float(out['amplitude'] * LU)
            rec['dC'] = float(out['C'] - m['C'])
        else:
            rec['d1_km'] = rec['d1_km_max'] = rec['A1_km'] = rec['dC'] = None
            rec['d1_torus_km'] = rec['tau_star'] = None
    except Exception as exc:                       # recorded, not raised
        rec.update(code=f'exception: {type(exc).__name__}: {exc}',
                   converged=False, n_iter=None,
                   seconds=rec.get('seconds'), d1_km=None, d1_km_max=None,
                   d1_torus_km=None, tau_star=None, A1_km=None, dC=None)
        rec.setdefault('d0_km', None)
        rec.setdefault('d0_km_max', None)
    # Amendment A3: on the family means SOME slice of the converged torus lies
    # on the stored surface, not that the returned slice does.
    rec['success'] = bool(rec['converged'] and rec['d1_torus_km'] is not None
                          and rec['d1_torus_km'] < SUCCESS_KM)
    return rec


def basin_radius(records):
    """Basin radius for ONE (torus, kind): the measured initial distance at the
    largest level of the unbroken run of successes starting from the smallest
    level.  0.0 if the smallest level fails.

    Records are sorted by `level` here rather than trusted in order, since a
    process pool returns them as they finish.
    """
    rs = sorted(records, key=lambda r: r['level'])
    levels = [r['level'] for r in rs]
    if len(set(levels)) != len(levels):
        raise ValueError("duplicate levels in one (torus, kind) series")
    radius = 0.0
    for r in rs:
        if not r['success']:
            break
        radius = float(r['d0_km'])
    return radius

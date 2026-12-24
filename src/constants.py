"""The single definition of every physical constant in this project.

WHY THIS EXISTS.  These numbers had 23 literal homes between them: FLOOR_KM in
8 files, LU in 10 (plus `LU_KM` in features.py as an 11th spelling of the same
number), mu in 3, the L2 halo #29 state in 4.  All of them agreed except mu,
where `features.py` carried `0.012150585609624` -- 23 ULP below the value in
`cr3bp.py` -- which shifted a computed Jacobi constant by ~4e-16 and made an
exact feature-C vs solver-C comparison impossible for no reason anyone would
have found.  That is Risk 20's shape, and one copy per file is how it recurs.

NOTHING IS RE-EXPORTED AWAY.  Every module that used to define one of these
now imports it from here and keeps exposing it under its old name, so
`from cr3bp import MU_EARTH_MOON` and `from sampling import FLOOR_KM` still
work exactly as before.  No notebook, script or test call site had to change.

This module imports nothing from the project, so it can never be part of an
import cycle.
"""

from __future__ import annotations

# =========================================================================
# CR3BP system parameters
# =========================================================================

#: Earth-Moon mass parameter, mu = m2 / (m1 + m2).
#: Re-exported by cr3bp, cr3bp_3d and features.  `features.py` keeps its own
#: `jacobi_constant` implementation deliberately independent of `cr3bp_3d`
#: (see its module docstring) -- that independence is about the CONVENTION,
#: not about holding a different number, so it takes mu from here.
MU_EARTH_MOON: float = 0.01215058560962404

#: Characteristic length: the Earth-Moon distance, in km.  Nondimensional
#: CR3BP positions are multiplied by this to report in km.
LU: float = 384400.0

#: Alias kept because `features.py` spells it `LU_KM`.
LU_KM: float = LU


# =========================================================================
# Labelling
# =========================================================================

#: Label-surface INTERPOLATION floor, in km (10 cm).  NOT `FLOOR_KM`.
#:
#: Two different floors exist in this project and they are not
#: interchangeable.  This one is the error of treating the family as an
#: interpolable surface at the 12.3 km design gap:
#: `densify.interp_error_km(12.3)` = 1.007e-4 km, rounded to 1e-4.  It is a
#: property of the family's SPACING and falls as g^2 under densification.
#: `FLOOR_KM` below is the measured REPRODUCIBILITY floor and does not fall
#: however finely the family is densified.  `torus_field.label_states` uses
#: this one; `sampling.label_and_pack`, which produced the shipped dataset,
#: uses `FLOOR_KM`.  It lived as a bare 1e-4 literal in torus_field.py --
#: exactly the shape Risk 20 takes, and the more dangerous version of it,
#: because the two numbers are close enough to look like a typo of each other.
INTERP_FLOOR_KM: float = 1.0e-4

#: Measured reproducibility floor, in km (0.155 m).
#:
#: NOT a tolerance and not a choice: re-deriving a torus by a different route
#: lands 2-155 mm from the surface, so the surface is not determined below
#: this however finely the family is densified.  It is the sigma_3 ~ 2.0e-4
#: result -- the curves themselves are the limit, not the spacing.  The Week 11
#: target is log10(max(d, FLOOR_KM)) and `at_floor` is d < FLOOR_KM, so this
#: number defines both the target and its censoring indicator.
FLOOR_KM: float = 1.55e-4


# =========================================================================
# The project's reference orbit
# =========================================================================

#: L2 halo #29 -- the Week 8 target orbit, [x, y, z, vx, vy, vz], nondimensional.
#:
#: C = 3.060334, rho/2pi = 0.293229, hyperbolic multiplier 146.4.  Hardcoded
#: rather than rebuilt from `orbits.compute_halo_family` so the suite stays fast
#: and independent of continuation settings.  Regenerated from a Richardson L2
#: seed (Az = 0.03) corrected by `halo_corrector`, then pseudo-arclength
#: continuation at ds = 0.004; it came out at index 75 of that family, so the
#: INDEX is not portable but the orbit is.  Southern branch (z0 < 0); the family
#: is symmetric in z.
#:
#: If this ever needs refreshing, the identifying pair is (C, rho/2pi), not the
#: index.  Treat as read-only -- it is a tuple so a caller cannot mutate the
#: shared object by accident.
HALO29_STATE: tuple = (1.043805201996, 0.0, -0.075586294085,
                       0.0, 0.392206924669, 0.0)

#: Period of HALO29_STATE, nondimensional.
HALO29_PERIOD: float = 3.131511429611

#: Jacobi constant of HALO29_STATE under this project's convention
#: (C = 2U - v^2, with the mu(1-mu)/2 term OMITTED).  Including that term would
#: give 3.072337.  `tests/test_features.py` pins the convention.
HALO29_C: float = 3.060334


# =========================================================================
# Collinear libration points  (Revision Round 1, docs/R1_PREREG.md)
# =========================================================================

#: x-coordinates of L1 and L2 in the rotating frame, nondimensional, for
#: MU_EARTH_MOON above.  Roots of dOmega/dx = 0 on the x-axis (y = z = 0),
#: solved once with scipy.optimize.brentq (xtol 1e-16) and hardcoded, like
#: HALO29_STATE, so nothing downstream depends on a root-finder's settings.
#: `tests/test_features.py` re-solves the equation and pins both values.
#:
#: Used by `features.libration_relative_x`, which R1-B substitutes for the
#: raw x coordinate to test whether the L1 -> L2 divergence is an
#: extrapolation in x.  If MU_EARTH_MOON ever changes these must be
#: re-derived; the test fails loudly if they are not.
X_L1: float = 0.8369151257723572
X_L2: float = 1.155682165444884

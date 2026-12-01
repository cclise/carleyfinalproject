"""Tests for model.py.  Run:  .venv/bin/python -m pytest -v"""

import numpy as np
import pytest

import model

HOUR = 3600


def eq1_fraction(t, m0):
    """The paper's integrated rate law (Cohen et al. 2013, Eq. 1): M(t) / M(inf).

    Written independently of model.py, straight from the paper's formulas.
    """
    kp, kn, k2, nc, n2 = model.K_PLUS, model.KN, model.K2, model.NC, model.N2
    lam = np.sqrt(2 * kp * kn * m0**nc)
    kap = np.sqrt(2 * kp * k2 * m0 ** (n2 + 1))
    c_plus = lam**2 / (2 * kap**2)
    c_minus = -c_plus
    k_inf = np.sqrt(2 * kap**2 / (n2 * (n2 + 1)) + 2 * lam**2 / nc)
    k_inf_tilde = np.sqrt(k_inf**2 - 4 * c_plus * c_minus * kap**2)
    b_plus = (k_inf + k_inf_tilde) / (2 * kap)
    b_minus = (k_inf - k_inf_tilde) / (2 * kap)
    # The paper writes this with e^(kappa*t); dividing top and bottom by it
    # (x = e^(-kappa*t)) gives the same value without overflowing at long times.
    x = np.exp(-kap * t)
    ratio = (b_plus + c_plus) / (b_minus + c_plus) * (b_minus * x + c_plus) / (b_plus * x + c_plus)
    return 1 - ratio ** (k_inf**2 / (kap * k_inf_tilde)) * np.exp(-k_inf * t)


# ---- (1) No peptide, no aggregation ----
def test_zero_monomer_gives_no_aggregation():
    t, P, M = model.simulate(m0=0.0)
    assert np.all(P == 0)
    assert np.all(M == 0)


# ---- (2) Mass balance: monomer + fibril mass = m0 ----
@pytest.mark.parametrize("m0_uM", [1, 3, 5])
def test_mass_balance(m0_uM):
    m0 = m0_uM * 1e-6
    t, P, M = model.simulate(m0=m0, t_end=30 * HOUR)  # long enough to finish even at 1 uM
    m = m0 - M
    tol = 1e-7 * m0  # solver error allowance: 10x the solver's rtol of 1e-8, far below anything visible
    # Fibril mass never goes negative or above the peptide we started with,
    # so free monomer is never negative or above m0.
    assert np.all(M >= -tol)
    assert np.all(M <= m0 + tol)
    assert np.allclose(m + M, m0)
    # Peptide only moves one way, monomer -> fibril, and ends up (almost) all in fibrils.
    assert np.all(np.diff(M) >= -tol)
    assert M[-1] / m0 > 0.999


# ---- (3) S-shaped curve with a lag phase ----
def test_curve_is_sigmoidal_with_lag_phase():
    m0 = 3e-6
    t, P, M = model.simulate(m0=m0)
    f = M / m0
    rate = np.gradient(f, t)

    # Lag phase: almost nothing aggregated in the first 15 minutes,
    # and the growth rate starts at zero.
    assert np.interp(0.25 * HOUR, t, f) < 0.01
    assert model.rates(0, [0.0, 0.0], m0)[1] == 0

    # Growth phase: the rate rises to a single peak in the middle of the reaction,
    # then falls. That peak is the inflection point that makes an S, not an r-shape.
    peak = np.argmax(rate)
    assert 0.1 < f[peak] < 0.9
    assert np.all(np.diff(rate[: peak + 1]) >= -1e-12)    # speeding up before the peak
    assert np.all(np.diff(rate[peak:]) <= 1e-12)          # slowing down after it

    # Plateau: flat by the end.
    assert f[-1] > 0.999
    assert rate[-1] < 1e-3 * rate[peak]


# ---- (4) Matches the paper's analytical solution, Eq. 1 ----
@pytest.mark.parametrize("m0_uM", [1, 2, 3, 5, 10])
def test_matches_paper_eq1(m0_uM):
    m0 = m0_uM * 1e-6
    t, P, M = model.simulate(m0=m0, t_end=30 * HOUR)
    f_sim = M / m0
    f_eq1 = eq1_fraction(t, m0)

    # Eq. 1 is an approximation, not an exact solution of the rate equations.
    # Its error grows at low m0 (about 0.013 at 5 uM, 0.031 at 1 uM), where primary
    # nucleation matters relatively more. Allow up to 0.05 of m0 at any time.
    assert np.max(np.abs(f_sim - f_eq1)) < 0.05
    # Half-times agree within 5%.
    t_half_sim = model.half_time(t, f_sim)
    t_half_eq1 = model.half_time(t, f_eq1)
    assert t_half_sim == pytest.approx(t_half_eq1, rel=0.05)


# ---- (5) Reproduces the paper's measured scaling exponent, gamma = -1.33 +/- 0.03 ----
def test_scaling_exponent_matches_paper():
    # Fig. 1A: half-times for 10 starting concentrations between 1 and 5 uM.
    m0_values = np.geomspace(1e-6, 5e-6, 10)
    half_times = []
    for m0 in m0_values:
        t, P, M = model.simulate(m0=m0, t_end=30 * HOUR)
        half_times.append(model.half_time(t, M / m0))

    # gamma is the slope of log(half-time) against log(m0): t_half ~ m0^gamma.
    gamma, intercept = np.polyfit(np.log(m0_values), np.log(half_times), 1)

    # Theory (Table 1): between -1.5 (secondary nucleation only, n2 = 2)
    # and -1.0 (primary nucleation only, nc = 2).
    assert -1.5 < gamma < -1.0
    # The paper's measured value, within its stated uncertainty.
    assert gamma == pytest.approx(-1.33, abs=0.03)
    # Higher concentration always aggregates faster.
    assert np.all(np.diff(half_times) < 0)

"""Simplest model of amyloid-beta42 aggregation (Cohen et al. 2013, PNAS).

Tracks two quantities over time:
  P = number concentration of fibrils (how many fibrils there are)
  M = mass concentration of fibrils (how much peptide is inside fibrils)
Free monomer is whatever is not in fibrils: m = m0 - M.

  dP/dt = kn * m^nc + k2 * m^n2 * M    (new fibrils: primary + secondary nucleation)
  dM/dt = 2 * k_plus * m * P           (fibrils grow at both ends: elongation)

Run:  .venv/bin/python model.py
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# ---- Rate constants from Cohen et al. 2013, Fig. 5 (units: molar, seconds) ----
K_PLUS = 3e6   # elongation rate constant, 1/(M*s)
KN = 3e-4      # primary nucleation rate constant, 1/(M*s) when nc = 2
K2 = 1e4       # secondary nucleation rate constant, 1/(M^2*s) when n2 = 2
NC = 2         # reaction order of primary nucleation
N2 = 2         # reaction order of secondary nucleation

# ---- Starting conditions ----
M0 = 3e-6               # initial monomer concentration: 3 micromolar, in molar
T_END = 10 * 3600       # simulate 10 hours, in seconds


def rates(t, y, m0=M0, k2=K2):
    """Return [dP/dt, dM/dt] for the current fibril number P and mass M.

    Pass k2=0 to switch secondary nucleation off.
    """
    P, M = y
    m = max(m0 - M, 0.0)  # free monomer; never let rounding make it negative
    dP_dt = KN * m**NC + k2 * m**N2 * M
    dM_dt = 2 * K_PLUS * m * P
    return [dP_dt, dM_dt]


def simulate(m0=M0, t_end=T_END, k2=K2):
    """Solve the equations from t = 0 to t_end (seconds), starting with no fibrils."""
    times = np.linspace(0, t_end, 1001)
    solution = solve_ivp(
        rates,
        (0, t_end),
        [0.0, 0.0],               # P(0) = 0, M(0) = 0
        t_eval=times,
        method="LSODA",
        rtol=1e-8,
        atol=[1e-24, 1e-16],      # tiny tolerances because P and M are tiny numbers in molar
        args=(m0, k2),
    )
    P, M = solution.y
    return solution.t, P, M


def half_time(t, fraction):
    """Time at which the aggregated fraction first reaches 0.5."""
    return np.interp(0.5, fraction, t)


def half_time_at(m0, k2=K2):
    """Half-time (seconds) for one starting concentration, however long or short it is."""
    t_end = 10 * 3600
    while True:
        t, P, M = simulate(m0=m0, t_end=t_end, k2=k2)
        if M[-1] / m0 > 0.6:
            break
        t_end *= 4
    # Rerun over a window sized to this half-time, so the 1001 recorded time points
    # are close together around 50% even when the reaction takes only seconds.
    rough = half_time(t, M / m0)
    t, P, M = simulate(m0=m0, t_end=3 * rough, k2=k2)
    return half_time(t, M / m0)


def main():
    t, P, M = simulate()
    hours = t / 3600
    fraction = M / M0
    print(f"Fibril mass after {hours[-1]:.0f} h: {fraction[-1]:.3f} of m0")
    print(f"Half-time: {half_time(hours, fraction):.2f} h")

    plt.plot(hours, fraction)
    plt.xlabel("Time (h)")
    plt.ylabel("Fibril mass fraction, M / m0")
    plt.title(f"Abeta42 aggregation, m0 = {M0 * 1e6:g} µM")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.savefig("aggregation.png", dpi=150, bbox_inches="tight")
    print("Saved plot to aggregation.png")


if __name__ == "__main__":
    main()

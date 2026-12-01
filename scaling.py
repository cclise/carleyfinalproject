"""Scaling of the half-time with starting monomer concentration (Cohen et al. 2013, Fig. 1A).

Runs the model at 10 starting concentrations between 1 and 5 uM, fits the slope of
log(half-time) vs log(m0) (the scaling exponent gamma), and compares it to the paper's
measured -1.33 +/- 0.03.

Run:  .venv/bin/python scaling.py
"""

import matplotlib.pyplot as plt
import numpy as np

import model

PAPER_GAMMA = -1.33
PAPER_ERROR = 0.03


def half_time_at(m0):
    """Half-time (seconds) for one starting concentration, running long enough to pass 50%."""
    t_end = 10 * 3600
    while True:
        t, P, M = model.simulate(m0=m0, t_end=t_end)
        if M[-1] / m0 > 0.6:
            break
        t_end *= 4
    # Rerun over a window sized to this half-time, so the 1001 recorded time points
    # are close together around 50% even when the reaction takes only seconds.
    rough = model.half_time(t, M / m0)
    t, P, M = model.simulate(m0=m0, t_end=3 * rough)
    return model.half_time(t, M / m0)


def fit_gamma(m0_values, half_times):
    """Slope and intercept of the straight-line fit to log(half-time) vs log(m0)."""
    return np.polyfit(np.log(m0_values), np.log(half_times), 1)


def main():
    # ---- The paper's experiment: 10 concentrations from 1 to 5 uM ----
    m0_values = np.geomspace(1e-6, 5e-6, 10)
    half_times = np.array([half_time_at(m0) for m0 in m0_values])
    gamma, intercept = fit_gamma(m0_values, half_times)

    print(" m0 (uM)   half-time (h)")
    for m0, th in zip(m0_values, half_times):
        print(f"  {m0 * 1e6:5.2f}      {th / 3600:5.2f}")
    print(f"\nModel slope (gamma): {gamma:.3f}")
    print(f"Paper:               {PAPER_GAMMA} +/- {PAPER_ERROR}")
    inside = abs(gamma - PAPER_GAMMA) <= PAPER_ERROR
    print(f"Within the paper's uncertainty: {'yes' if inside else 'no'}")

    # ---- Wider sweep: how the local slope changes with concentration ----
    wide_m0 = np.geomspace(1e-9, 1e-4, 31)   # 1 nM to 100 uM
    wide_half = np.array([half_time_at(m0) for m0 in wide_m0])
    local_slope = np.gradient(np.log(wide_half), np.log(wide_m0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: the paper's Fig. 1A, reproduced by the model
    uM = m0_values * 1e6
    ax1.loglog(uM, half_times / 3600, "o", label="model half-times")
    fit_line = np.exp(intercept) * m0_values**gamma / 3600
    ax1.loglog(uM, fit_line, "-", label=f"fit: slope = {gamma:.2f}")
    ax1.set_xlabel("Starting monomer concentration m0 (µM)")
    ax1.set_ylabel("Half-time (h)")
    ax1.set_title(f"Model slope {gamma:.2f}  vs  paper {PAPER_GAMMA} ± {PAPER_ERROR}")
    ax1.legend()
    ax1.grid(alpha=0.3, which="both")

    # Right: the slope is not one number; it drifts from -1 toward -1.5
    ax2.semilogx(wide_m0 * 1e6, local_slope, "-", color="black", label="model, local slope")
    ax2.axhline(-1.0, color="tab:blue", ls="--", label="-1: primary nucleation only")
    ax2.axhline(-1.5, color="tab:red", ls="--", label="-1.5: secondary nucleation only")
    ax2.axhspan(PAPER_GAMMA - PAPER_ERROR, PAPER_GAMMA + PAPER_ERROR,
                color="tab:green", alpha=0.25, label="paper: -1.33 ± 0.03")
    ax2.axvspan(1, 5, color="gray", alpha=0.15, label="paper's range, 1–5 µM")
    m_star = model.KN / model.K2
    ax2.axvline(m_star * 1e6, color="gray", ls=":", label=f"M* = kn/k2 = {m_star * 1e9:.0f} nM")
    ax2.set_xlabel("Starting monomer concentration m0 (µM)")
    ax2.set_ylabel("Local scaling exponent")
    ax2.set_title("Where the slope comes from")
    ax2.set_ylim(-1.6, -0.9)
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("scaling.png", dpi=150)
    print("Saved plot to scaling.png")


if __name__ == "__main__":
    main()

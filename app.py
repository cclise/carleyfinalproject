"""Interactive web app for the amyloid-beta42 aggregation model.

Run locally:  .venv/bin/streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import model

PAPER_GAMMA = -1.33
PAPER_ERROR = 0.03
HOUR = 3600
ON_COLOR = "tab:purple"
OFF_COLOR = "tab:orange"

st.set_page_config(page_title="Amyloid-beta Aggregation", layout="wide")


# ---- Cached calculations (Streamlit reruns the whole script on every slider move) ----
@st.cache_data
def curve(m0_uM, k2, t_end_h):
    """Fibril mass fraction over time for one starting concentration."""
    t, P, M = model.simulate(m0=m0_uM * 1e-6, t_end=t_end_h * HOUR, k2=k2)
    return t / HOUR, M / (m0_uM * 1e-6)


@st.cache_data
def half_time_h(m0_uM, k2):
    return model.half_time_at(m0_uM * 1e-6, k2=k2) / HOUR


@st.cache_data
def scaling(k2):
    """Half-times at 10 concentrations from 1 to 5 uM (the paper's Fig. 1A range) and the fitted slope."""
    m0_uM = np.geomspace(1, 5, 10)
    halves = np.array([half_time_h(m, k2) for m in m0_uM])
    gamma, intercept = np.polyfit(np.log(m0_uM), np.log(halves), 1)
    return m0_uM, halves, gamma, intercept


# ---- Header ----
st.title("How fast does amyloid-beta42 aggregate?")
st.markdown(
    "In Alzheimer's disease, the amyloid-beta42 peptide clumps into long fibrils. "
    "This model follows **Cohen et al. (2013, PNAS)**: new fibrils form when free peptides meet "
    "(*primary nucleation*) or on the surface of fibrils that already exist (*secondary nucleation*), "
    "and fibrils grow by adding peptides to their ends (*elongation*). "
    "Move the slider to change how much peptide you start with."
)
st.markdown("**Video demo:** [watch on YouTube](https://youtu.be/84rNcl_FUjE)")

# ---- Controls ----
with st.sidebar:
    st.header("Controls")
    m0_uM = st.slider("Starting concentration m₀ (µM)", 0.5, 10.0, 3.0, 0.1)
    secondary_on = st.toggle("Secondary nucleation", value=True,
                             help="Off sets k₂ = 0, so new fibrils only form from free peptides meeting.")
    st.caption(
        "Rate constants from Cohen et al. 2013, Fig. 5: "
        "k₊ = 3×10⁶ M⁻¹s⁻¹, kₙ = 3×10⁻⁴ M⁻¹s⁻¹, k₂ = 10⁴ M⁻²s⁻¹, n_c = n₂ = 2."
    )

k2 = model.K2 if secondary_on else 0.0
other_k2 = 0.0 if secondary_on else model.K2
mode = "on" if secondary_on else "off"
other_mode = "off" if secondary_on else "on"
color = ON_COLOR if secondary_on else OFF_COLOR
other_color = OFF_COLOR if secondary_on else ON_COLOR

# ---- Half-time ----
th = half_time_h(m0_uM, k2)
th_other = half_time_h(m0_uM, other_k2)
col1, col2 = st.columns(2)
col1.metric(f"Half-time (secondary nucleation {mode})", f"{th:.2f} h")
col2.metric(f"Half-time if secondary nucleation were {other_mode}", f"{th_other:.2f} h",
            delta=f"{th_other - th:+.2f} h", delta_color="off")

# ---- Plots ----
left, right = st.columns(2)

with left:
    st.subheader("Aggregation over time")
    t_end_h = 2.5 * max(th, th_other)
    t, f = curve(m0_uM, k2, t_end_h)
    t_o, f_o = curve(m0_uM, other_k2, t_end_h)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, f, color=color, lw=2.5, label=f"secondary nucleation {mode}")
    ax.plot(t_o, f_o, color=other_color, lw=1.5, ls="--", alpha=0.7,
            label=f"secondary nucleation {other_mode}")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.plot([th], [0.5], "o", color=color)
    ax.annotate(f"half-time {th:.2f} h", (th, 0.5), xytext=(8, -14), textcoords="offset points")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Fraction of peptide in fibrils, M / m₀")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, t_end_h)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "With secondary nucleation, fibrils make more fibrils, so the curve has a flat lag phase "
        "and then shoots up. Without it, growth starts right away but builds slowly."
    )

with right:
    st.subheader("Half-time vs starting concentration")
    fig, ax = plt.subplots(figsize=(6, 4))
    for this_k2, this_color, label, width in [
        (model.K2, ON_COLOR, "secondary on", 2.5 if secondary_on else 1.2),
        (0.0, OFF_COLOR, "secondary off", 1.2 if secondary_on else 2.5),
    ]:
        m0s, halves, gamma, intercept = scaling(this_k2)
        ax.loglog(m0s, halves, "o", color=this_color, ms=4)
        ax.loglog(m0s, np.exp(intercept) * m0s**gamma, color=this_color, lw=width,
                  label=f"{label}: slope {gamma:.2f}")
    if 1 <= m0_uM <= 5:
        ax.plot([m0_uM], [th], "*", color="black", ms=14, label="your slider value")
    ax.set_xlabel("Starting concentration m₀ (µM)")
    ax.set_ylabel("Half-time (h)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    gamma_on = scaling(model.K2)[2]
    gamma_off = scaling(0.0)[2]
    st.caption(
        f"The slope (scaling exponent γ) over 1–5 µM, the paper's range. "
        f"With secondary nucleation the model gives **γ = {gamma_on:.2f}**; "
        f"the paper measured **{PAPER_GAMMA} ± {PAPER_ERROR}**. "
        f"Without it, γ = {gamma_off:.2f}, close to the −1 expected for primary nucleation alone, "
        f"which doesn't match the data."
    )

# ---- Explanation ----
with st.expander("What's going on? The model and the threshold question"):
    st.markdown(
        r"""
The model tracks the number of fibrils $P$ and the mass of peptide in fibrils $M$.
Free peptide is whatever is left: $m = m_0 - M$.

$$\frac{dP}{dt} = k_n m^{n_c} + k_2 m^{n_2} M \qquad\qquad \frac{dM}{dt} = 2 k_+ m P$$

- $k_n m^{n_c}$: **primary nucleation**, free peptides meeting to start a new fibril.
- $k_2 m^{n_2} M$: **secondary nucleation**, new fibrils starting on the surface of existing ones.
  Because it grows with $M$, it creates positive feedback.
- $2 k_+ m P$: **elongation**, each fibril adding peptides at both ends.

**Is there a threshold concentration?** Not a sharp one in starting peptide: the half-time falls
smoothly as a power law. The paper's threshold is an amount of *fibrils*, $M^* = k_n/k_2$
(about 10–30 nM). Once that much fibril exists, secondary nucleation takes over as the main
source of new aggregates, and of the toxic oligomers that come with them.

Source: Cohen, S. I. A. et al. (2013). Proliferation of amyloid-β42 aggregates occurs through a
secondary nucleation mechanism. *PNAS* 110(24), 9758–9763.
[doi:10.1073/pnas.1218402110](https://doi.org/10.1073/pnas.1218402110)
"""
    )

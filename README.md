https://carley-amyloid.streamlit.app/

# How fast does amyloid-beta42 aggregate?

An interactive model of amyloid-beta42 aggregation kinetics, built for the 02-120 final project.

**Live app:** https://carley-amyloid.streamlit.app/ (works in any browser, nothing to install)

**Video demo:** https://youtu.be/84rNcl_FUjE

**Question:** How does the starting amyloid-beta concentration affect how fast it aggregates, and is there a threshold concentration that speeds aggregation up?

## What the app does

- **Slider:** choose the starting peptide concentration, m₀, from 0.5 to 10 µM.
- **Aggregation curve:** the fraction of peptide in fibrils over time.
- **Half-time:** how long until half the peptide is in fibrils.
- **Scaling plot:** half-time against m₀ on log–log axes, with the fitted slope (the scaling exponent γ).
- **Secondary nucleation toggle:** turn fibril-catalyzed nucleation off (k₂ = 0) to compare the two mechanisms.

## The model

The model follows Cohen et al. (2013). It tracks the fibril number P and fibril mass M. Free monomer is m = m₀ − M.

```
dP/dt = kn·m^nc + k2·m^n2·M     (primary nucleation + secondary nucleation)
dM/dt = 2·k+·m·P                (elongation at both fibril ends)
```

Rate constants (paper's Fig. 5): k₊ = 3×10⁶ M⁻¹s⁻¹, kₙ = 3×10⁻⁴ M⁻¹s⁻¹, k₂ = 10⁴ M⁻²s⁻¹, n_c = n₂ = 2.

## How I checked it

| Check | Result |
|---|---|
| m₀ = 0 gives no aggregation | ✅ |
| Fibril mass stays between 0 and m₀ and only increases | ✅ |
| Curve is S-shaped, with a lag phase | ✅ |
| Matches the paper's analytical solution (Eq. 1) at 1–10 µM | ✅ within 0.05 of m₀ |
| Scaling exponent over 1–5 µM vs the paper's measured −1.33 ± 0.03 | ✅ model gives −1.30 |

These checks are automated tests in `test_model.py` (see "How to run it" below). `scaling.py` makes
the scaling plot, `scaling.png`.

**Answer to the threshold question:** there's no sharp threshold in starting peptide; the half-time falls smoothly as a power law. The threshold the paper identifies is an amount of *fibrils*, M* = kₙ/k₂ (roughly 10–30 nM). Above it, secondary nucleation becomes the main source of new aggregates.

## Files

| File | What it is |
|---|---|
| `app.py` | The web app |
| `model.py` | The model: rate equations, solver, half-time |
| `scaling.py` | Script that makes `scaling.png` (half-time vs m₀ and the local slope) |
| `test_model.py`, `test_app.py` | Tests |
| `journal/` | Build journal of AI coding sessions |

## How to run it

**Online:** open https://carley-amyloid.streamlit.app/. Move the slider to change the starting
concentration, and flip the **Secondary nucleation** switch to compare the two mechanisms.
If the app has been idle, click the button to wake it up (about 30 seconds).

**On your own computer** (needs Python 3):

```
git clone https://github.com/cclise/carleyfinalproject.git
cd carleyfinalproject
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest
.venv/bin/streamlit run app.py      # the app
.venv/bin/python -m pytest -v       # the tests
.venv/bin/python scaling.py         # remakes scaling.png
```

`streamlit run` prints a local address (usually http://localhost:8501); open it in your browser.

## Reference

Cohen, S. I. A., Linse, S., Luheshi, L. M., et al. (2013). Proliferation of amyloid-β42 aggregates occurs through a secondary nucleation mechanism. *PNAS* 110(24), 9758–9763. https://doi.org/10.1073/pnas.1218402110

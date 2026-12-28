# Provenance of the forecasters' reference alignment

What the names, order, defaults and refusal words of `VAR`, `GARCH`, `ExponentialSmoothing`, `ARIMA` and
`UnobservedComponents` (`../statespace`) were compared with. No source code was copied or ported and no Modular source was
read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source, read for behaviour |
| --- | --- |
| `VAR`, `UnobservedComponents`, `ExponentialSmoothing`'s `initialization_method` words, `ARIMA`'s trend rule and criteria | statsmodels 0.15.0 (BSD-3-Clause): `tsa/vector_ar/var_model.py`, `tsa/statespace/structural.py`, `tsa/statespace/mlemodel.py`, `tsa/holtwinters/model.py`, `tsa/exponential_smoothing/initialization.py`, `tsa/arima/model.py` |
| `GARCH` | arch 9.0.0 (NCSA): `univariate/volatility.py` |

# Provenance of the forecasters' reference alignment

What the names, order, defaults and refusal words of `VAR`, `GARCH`, `ExponentialSmoothing`, `ARIMA` and
`UnobservedComponents` (`../statespace`) were compared with. No source code was copied or ported and no Modular source was
read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source, read for behaviour |
| --- | --- |
| `VAR`, `UnobservedComponents`, `ExponentialSmoothing`'s `initialization_method` words, `ARIMA`'s trend rule and criteria | statsmodels 0.15.0 (BSD-3-Clause): `tsa/vector_ar/var_model.py`, `tsa/statespace/structural.py`, `tsa/statespace/mlemodel.py`, `tsa/holtwinters/model.py`, `tsa/exponential_smoothing/initialization.py`, `tsa/arima/model.py` |
| `VAR.fit`'s trends (1, t, t squared before the regressors, t from 1) and the order search's constant | statsmodels 0.15.0 (BSD-3-Clause): `tsa/vector_ar/var_model.py`; H. Luetkepohl, *New Introduction to Multiple Time Series Analysis*, Springer, 2005, sections 3.2 and 4.3 |
| `GARCH` | arch 9.0.0 (NCSA): `univariate/volatility.py`, `univariate/mean.py` (`arch_model`'s words) |
| `ETS`'s argument order | statsforecast 2.1.1 (Apache-2.0): `models.py`, `AutoETS` |

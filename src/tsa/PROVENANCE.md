# Provenance of the forecasters' reference alignment

What the names, order, defaults and refusal words of `VAR`, `GARCH`, `ExponentialSmoothing`, `ARIMA` and
`UnobservedComponents` (`../statespace`) were compared with. No source code was copied or ported and no Modular source was
read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source, read for behaviour |
| --- | --- |
| `VAR`, `UnobservedComponents`, `ExponentialSmoothing`'s `initialization_method` words, `ARIMA`'s trend rule and criteria | statsmodels 0.15.0 (BSD-3-Clause): `tsa/vector_ar/var_model.py`, `tsa/statespace/structural.py`, `tsa/statespace/mlemodel.py`, `tsa/holtwinters/model.py`, `tsa/exponential_smoothing/initialization.py`, `tsa/arima/model.py` |
| `VAR.fit`'s trends (1, t, t squared before the regressors, t from 1) and the order search's constant | statsmodels 0.15.0 (BSD-3-Clause): `tsa/vector_ar/var_model.py`; H. Luetkepohl, *New Introduction to Multiple Time Series Analysis*, Springer, 2005, sections 3.2 and 4.3 |
| `GARCH` | arch 9.0.0 (NCSA): `univariate/volatility.py`, `univariate/mean.py` (`arch_model`'s words) |
| `GARCH`'s densities, powers, regression means and forecasts (`../sequence/garch*.mojo`) | behaviour: arch 9.0.0 (NCSA): `univariate/distribution.py`, `univariate/volatility.py`, `univariate/mean.py`. The formulas: B. E. Hansen, "Autoregressive conditional density estimation", *International Economic Review* 35 (1994) 705-730 (the skewed t); D. B. Nelson, "Conditional heteroskedasticity in asset returns", *Econometrica* 59 (1991) 347-370 (the generalized error density); Z. Ding, C. W. J. Granger and R. F. Engle, *Journal of Empirical Finance* 1 (1993) 83-106 (the power); F. Corsi, *Journal of Financial Econometrics* 7 (2009) 174-196 (the averaged lags) |
| `ETS`'s argument order | statsforecast 2.1.1 (Apache-2.0): `models.py`, `AutoETS` |

# Time series

The time-series models forecast future values of a series from its past, or split a series into trend
and seasonal parts. Most of them fit a whole batch of series at once: pass a 2-D array with one series
per row, and each series gets its own parameters.

| Use | Estimators |
|---|---|
| ARIMA and seasonal ARIMA | `ARIMA`, `AutoARIMA` |
| Exponential smoothing | `ETS` (with `damped=True`, the default, for a damped trend), `ExponentialSmoothing` |
| Theta methods | `Theta`, `AutoTheta`, `OptimizedTheta`, `DynamicTheta`, `DynamicOptimizedTheta` |
| Intermittent demand | `CrostonClassic`, `CrostonOptimized`, `CrostonSBA` |
| Several series that move together | `VAR` |
| Volatility | `GARCH` |
| Trend and season decomposition | `STL` |
| Trend, seasonality and holidays | `ProphetForecaster` |

## ARIMA

The data goes to `fit`, not to the constructor. `forecast(steps)` returns one row of forecasts per
series.

```python
import numpy as np
import mojolearn

y = np.random.default_rng(0).standard_normal((16, 200)).cumsum(axis=1).astype(np.float32)

model = mojolearn.ARIMA(order=(1, 1, 1)).fit(y)
print(model.forecast(10).shape)       # (16, 10)
```

`AutoARIMA` searches over orders for each series and picks the best by an information criterion:

```python
auto = mojolearn.AutoARIMA(y).search(d=range(2), p=range(3), q=range(3)).fit()
print(auto.forecast(10).shape)
```

Both classes take `level` in `predict` and `forecast`, for example `model.forecast(10, level=0.95)`, and return the
predictions with the bounds that cover with probability `level`, as `predict_interval` and `forecast_interval` do. Inside the series every prediction is one step ahead: given the values before it,
its error is one term of the model's noise, so the bounds are the prediction plus and minus a normal quantile times
the root of the fitted noise variance, the same width at every step (as in statsforecast's `predict_in_sample`). Past
the end the errors add up: `j` steps ahead the variance is the noise variance times the sum of the squares of the
model's first `j` moving-average weights, its differences included.

```python
mean, lower, upper = auto.forecast_interval(10, level=0.95)
```

## Exponential smoothing and theta

`ETS`, `Theta` and their relatives fit on `fit(y)` and forecast `h` steps with `predict(h)`, which
returns a dictionary with the forecasts under `"mean"`.

```python
t = np.arange(120, dtype=np.float32)
series = 50 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 12).astype(np.float32)

ets = mojolearn.ETS(season_length=12, model="AAA", damped=False).fit(series)
print(ets.predict(12)["mean"].shape)  # (12,)

theta = mojolearn.Theta(season_length=12).fit(series)
print(theta.predict(12)["mean"])
```

A `"Z"` in `model` leaves that part to the data: `ETS(season_length=12, model="ZZZ", damped=None)` fits every admissible
combination of error, trend and season to each series and keeps the one with the smallest corrected AIC.

## Fitted values and residuals

Each forecaster keeps what its fit implies about the observed series, under the reference library's names. Each is
computed the first time you read it after a fit, by the model's own prediction or filter, and then kept; a model whose
results you never read does no extra work.

| Estimator | Attributes | As in |
|---|---|---|
| `ARIMA` | `fittedvalues_` (the one-step in-sample predictions, `predict(0, n)`), `resid_` | statsmodels |
| `ExponentialSmoothing`, `ETS` | `fittedvalues_`, `resid_` | statsmodels (`fittedvalues`, `resid`) |
| `GARCH` | `resid_` (y minus the fitted mean), `std_resid_` (divided by `conditional_volatility_`) | arch |

`AutoARIMA.search(..., trace=True)` also keeps `trace_`: one row per series and candidate order tried, (series, p, d,
q, P, D, Q, s, k, criterion); each series' chosen order is its first candidate of lowest criterion.

```python
ets = mojolearn.ETS(season_length=12, model="AAA", damped=False).fit(series)
print(ets.fittedvalues_.shape, ets.resid_.shape)  # (120,) (120,)
```

## Decomposition

```python
parts = mojolearn.STL(series, period=12).fit()
trend, seasonal, resid = parts.trend, parts.seasonal, parts.resid
```

## Saving a model

`ARIMA` and `ExponentialSmoothing` save to a file and load back:

```python
model.save("arima.npz")
loaded = mojolearn.ARIMA.load("arima.npz")
```

## Devices and numeric modes

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `identical` is the
default. On Apple GPUs you can choose `fast` instead, which is tuned for speed and does not promise
identical bits: call `mojolearn.set_numeric_mode()` with `"fast"`. See [Numeric modes](numeric_modes.md).

## See also

- [Choosing an estimator](choosing_an_estimator.md)
- API reference: [Time series](../api/time_series.rst)

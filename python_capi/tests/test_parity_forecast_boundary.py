# SPDX-License-Identifier: Apache-2.0
"""The parallel forecasting functions' refusals at the Python boundary: what the old package's
bindings/mojolearn/tests/test_forecast_boundary.py (last at e8b04101e1^) checked and no current file did (audit
parity-tests E, chunk 8): series_per_shard refused unless a positive integer, exogenous regressors refused with
NotImplementedError, a series index outside the fitted batch an IndexError (the core's words,
src/parallel/parallel_shard_common_run.mojo `... must be a positive integer`, src/parallel/parallel_forecast_native_run.mojo).
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _arima(batch=5):
    series = np.ascontiguousarray(np.random.default_rng(3).standard_normal((batch, 48)).astype(np.float32))
    return ml.ARIMA(order=(1, 0, 0)).fit(series)


def _hw(batch=5):
    y = np.ascontiguousarray((10.0 + np.random.default_rng(4).standard_normal((batch, 40))).astype(np.float32))
    return ml.ExponentialSmoothing(y, ts_num=batch, seasonal_periods=4, seasonal="additive").fit()


@pytest.mark.parametrize("width", [0, -1, True, 1.5])
def test_parallel_forecast_invalid_partition(width):
    with pytest.raises(ValueError, match="positive integer"):
        ml.parallel_forecasting.forecast_arima(_arima(), 3, series_per_shard=width)


def test_parallel_forecast_explicit_boundaries():
    with pytest.raises(NotImplementedError, match="exogenous"):
        ml.parallel_forecasting.predict_arima(_arima(), 0, 10, exog=np.ones((5, 10), np.float32))
    with pytest.raises(IndexError):
        ml.parallel_forecasting.forecast_exponential_smoothing(_hw(), index=5)

"""Python publication, adapter and lifetime seams of time-series fitted state.

ARIMA, Holt-Winters and Theta numerical/state comparisons live in direct native
checks. Keep actual public output owners, read-only fitted arrays, refits and
finalizers here. All four numerical fitted-state families have native checks.
"""
import gc

import numpy as np
import pytest

import mojolearn as ml
from mojolearn import _backend


def _count(binding, name):
    module = _backend.binding(binding)
    entry = getattr(module, name, None)
    if entry is None:
        pytest.skip(binding + " has no resident entries (host column)")
    return entry


def test_arima_resident_public_outputs_and_lifetime():
    count = _count("_mojolearn_arima", "arima_resident_count")
    y = np.random.default_rng(7).normal(size=(3, 80)).astype(np.float32)
    before = count()
    model = ml.ARIMA(order=(1, 1, 1), maxiter=5).fit(y)
    first = np.asarray(model.forecast(6))
    first_bytes = first.tobytes()
    assert count() == before + 1
    again = np.asarray(model.forecast(9))
    inside = np.asarray(model.predict(10, 90))
    # Numerical resident/per-call comparisons now use the native ARIMA entries.
    # These checks exercise actual public shape/dtype packing and output owners.
    for result, width in ((first, 6), (again, 9), (inside, 80)):
        assert result.shape == (3, width) and result.dtype == np.float32
    assert not np.shares_memory(first, again)
    assert not np.shares_memory(first, inside)
    assert first.tobytes() == first_bytes
    assert count() == before + 1
    with pytest.raises(ValueError):
        np.asarray(model.params_)[0, 0] = 1.0
    model.fit(y[:, ::-1].copy())  # A refit replaces the arrays and resident owner.
    latest = np.asarray(model.forecast(3))
    assert latest.shape == (3, 3) and latest.dtype == np.float32
    gc.collect()
    assert count() == before + 1
    del model
    gc.collect()
    assert count() == before
    assert first.tobytes() == first_bytes


def test_arima_exog_resident_public_output_and_owners():
    count = _count("_mojolearn_arima", "arima_resident_count")
    rng = np.random.default_rng(11)
    y = rng.normal(size=(2, 64)).astype(np.float32)
    exog = rng.normal(size=(2, 64, 1)).astype(np.float32)
    future = rng.normal(size=(2, 5, 1)).astype(np.float32)
    before = count()
    model = ml.ARIMA(order=(1, 0, 0), maxiter=5).fit(y, exog)
    future_bytes = future.tobytes()
    got = np.asarray(model.forecast(5, future))
    saved_result = got.tobytes()
    assert got.shape == (2, 5) and got.dtype == np.float32
    assert count() == before + 1
    assert future.tobytes() == future_bytes
    assert not np.shares_memory(got, future)
    del model
    gc.collect()
    assert count() == before
    assert got.tobytes() == saved_result


def test_holtwinters_resident_public_outputs_and_lifetime():
    count = _count("_mojolearn_tsa", "holtwinters_resident_count")
    y = (np.sin(np.arange(4 * 48) * 0.5).reshape(4, 48) + 3.0).astype(np.float32)
    before = count()
    model = ml.ExponentialSmoothing(y, seasonal="add", seasonal_periods=4, ts_num=4).fit()
    # Numerical per-call/resident words and independent state equations moved
    # to holtwinters_state_{cpu,gpu}.mojo. Keep the actual public fitted owner,
    # horizon-dependent result packing, lazy resident slot and finalizer here.
    spans = [(10, 40), (40, 56), (50, 60)]
    for start, end in spans:
        got = np.asarray(model.predict(start, end))
        # cuML's layout, the documented one (bindings/mojolearn/_tsa_impl.py forecast): (h, ts_num), time-major
        # (lane gs-fix-2: this test asserted (ts_num, h); wrong test).
        assert got.shape == (end - start, 4) and got.dtype == np.float32
    got = np.asarray(model.forecast(7))
    assert got.shape == (7, 4) and got.dtype == np.float32
    assert count() == before + 1
    del model
    gc.collect()
    assert count() == before


def test_theta_changed_horizon_publication_and_cache_owners():
    y = (np.arange(3 * 60, dtype=np.float32).reshape(3, 60) % 7 + 10.0).astype(np.float32)
    model = ml.AutoTheta(season_length=7).fit(y)
    first = model.predict(7)
    first_info = model.info_
    first_info_bytes = np.asarray(first_info).tobytes()
    first_names = tuple(model.model_)
    long = model.predict(14)
    cached = model.predict(14)
    # Fit/tail numerical comparisons and independent closed forms now live in
    # checks/native_tests/theta_state_*.mojo. Keep real Python dict/Array/list
    # publication and owner isolation across changed/cached horizons here.
    for result, horizon in ((first, 7), (long, 14), (cached, 14)):
        assert set(result) == {"mean"}
        values = np.asarray(result["mean"])
        assert values.shape == (3, horizon) and values.dtype == np.float32
    assert long is not cached and long["mean"] is not cached["mean"]
    assert not np.shares_memory(np.asarray(long["mean"]), np.asarray(cached["mean"]))
    assert model.info_ is not first_info
    assert np.asarray(first_info).tobytes() == first_info_bytes
    assert np.asarray(model.info_).shape == (3, 8)
    assert isinstance(model.model_, list) and tuple(model.model_) == first_names


def test_prophet_prediction_publishes_distinct_result_and_trend_owners():
    t = np.arange(120, dtype=np.float64)
    y = (np.sin(t / 7.0) + t / 50.0).astype(np.float32)
    model = ml.ProphetForecaster().fit(t, y)
    future = np.arange(130, dtype=np.float64)
    first = np.asarray(model.predict(future))
    first_trend_owner = model.trend_
    first_trend = np.asarray(first_trend_owner)
    first_bytes = first.tobytes()
    trend_bytes = first_trend.tobytes()
    params_owner = model.params_
    params_bytes = np.asarray(params_owner).tobytes()
    second = np.asarray(model.predict(future))
    second_trend = np.asarray(model.trend_)
    # Repeated numeric words and independent state equations now live in
    # prophet_state_{cpu,gpu}_suite.mojo. Keep actual Python publication here.
    for result in (first, first_trend, second, second_trend):
        assert result.shape == (130,) and result.dtype == np.float32
    assert model.trend_ is not first_trend_owner
    assert not np.shares_memory(first, second)
    assert not np.shares_memory(first_trend, second_trend)
    assert model.params_ is params_owner
    assert np.asarray(params_owner).tobytes() == params_bytes
    assert first.tobytes() == first_bytes and first_trend.tobytes() == trend_bytes
    del model
    gc.collect()
    assert first.tobytes() == first_bytes and first_trend.tobytes() == trend_bytes

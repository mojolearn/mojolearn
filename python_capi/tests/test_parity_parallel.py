# SPDX-License-Identifier: Apache-2.0
"""The multi-GPU drivers against the plain estimator, through the shipped adapter over the C library (audit
parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's tests (bindings/mojolearn/tests/, last held at e8b04101e1^): test_parallel_api_regression,
test_parallel_shard_payloads, test_parallel_arima_serialization, test_parallel_forecasting, test_parallel_host_shards,
test_parallel_pool_numpy_parity and test_parallel_worker_raw_results. Each driver's answer is the estimator's own
one-device answer, so each test compares the parallel form with the plain form on the same data, bit for bit. The C
smokes (src/capi/tests/smoke_p1b.h, function_estimator_cases_p1a.json / _p1b.json) hold one case per driver; these
tests keep what the old ones asked beyond it: classifier labels of every kind with more tree ranges than devices,
two calls in a row, the forecasting drivers' partitions wider than one series, ARIMA's other orders and trends with
its model file, radius rows with distances and sorting, a device='cpu' member in a GPU process, the Gram PCA and the
KernelRidge predict driver.

Devices come from MOJOLEARN_PAR_DEVICES (comma-separated indices, default "0"). Expected values are the plain
estimator's outputs (no NumPy math). Independent tests, no shared state (pytest -n <cores>).
"""
import os

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _devices():
    raw = os.environ.get("MOJOLEARN_PAR_DEVICES", "0")
    return [int(v) for v in raw.split(",") if v.strip()]


def _gpu_column():
    return ml.column()["device"] != "cpu"


gpu_only = pytest.mark.skipif(not _gpu_column(), reason="this driver runs on a GPU column only (the CPU library "
                              "refuses it by the column rule, function_conformance_p1a.json)")


def _same(label, got, want):
    g, w = np.asarray(got), np.asarray(want)
    assert g.dtype == w.dtype and g.shape == w.shape, (label, g.dtype, w.dtype, g.shape, w.shape)
    assert g.tobytes() == w.tobytes(), label


def _fixture(rows=96, features=5, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, features)).astype(np.float32)
    score = X[:, 0] + 0.5 * X[:, 1]
    return X, score


def _labels(kind, score):
    bins = np.digitize(score, [-0.5, 0.5])  # three classes (the input's layout, not a reference value)
    if kind == "int":
        return (bins * 7 - 3).astype(np.int64)
    if kind == "str":
        return np.array(["low", "mid", "high"])[bins]
    if kind == "bool":
        return score > 0
    if kind == "list":
        return [int(v) for v in bins]
    raise AssertionError(kind)


# ---- fit_forest: a classifier keeps its class labels (old test_parallel_api_regression, test_parallel_shard_payloads)

@pytest.mark.parametrize("kind", ["int", "str", "bool", "list"])
@pytest.mark.parametrize("cls_name", ["RandomForestClassifier", "ExtraTreesClassifier"])
def test_fit_forest_classifier_publishes_the_plain_classes_and_predictions(kind, cls_name):
    X, score = _fixture()
    y = _labels(kind, score)
    cls = getattr(ml, cls_name)
    kw = dict(n_estimators=6, max_depth=4, random_state=5)
    parallel = cls(**kw)
    # trees_per_shard=2: three tree ranges, more than the devices of a one- or two-device run
    ml.parallel_ensemble.fit_forest(parallel, X, y, devices=_devices(), trees_per_shard=2)
    plain = cls(**kw).fit(X, y)
    assert list(parallel.classes_) == list(plain.classes_)
    assert type(parallel.classes_) is type(plain.classes_)
    assert parallel.n_classes_ == plain.n_classes_
    for method in ("predict", "predict_proba"):
        _same(method, getattr(parallel, method)(X), getattr(plain, method)(X))


def test_fit_forest_two_calls_in_a_row_each_use_their_own_operands():
    X, score = _fixture()
    y = _labels("int", score)
    kw = dict(n_estimators=4, max_depth=3, random_state=1)
    first = ml.RandomForestClassifier(**kw)
    ml.parallel_ensemble.fit_forest(first, X, y, devices=_devices(), trees_per_shard=1)
    X2 = np.ascontiguousarray(X[::-1])
    y2 = np.ascontiguousarray(y[::-1])
    second = ml.RandomForestClassifier(**kw)
    ml.parallel_ensemble.fit_forest(second, X2, y2, devices=_devices(), trees_per_shard=1)
    _same("second call", second.predict_proba(X), ml.RandomForestClassifier(**kw).fit(X2, y2).predict_proba(X))
    _same("first call", first.predict_proba(X), ml.RandomForestClassifier(**kw).fit(X, y).predict_proba(X))


# ---- ParallelQueries radius rows (old test_parallel_shard_payloads)

@pytest.mark.parametrize("return_distance,sort_results", [(True, False), (True, True), (False, False)])
def test_parallel_queries_radius_rows_are_the_estimators(return_distance, sort_results):
    X, _ = _fixture(rows=200, features=4, seed=9)
    m = ml.RadiusNeighbors(radius=1.2).fit(X[:150])
    q = np.ascontiguousarray(X[150:])
    kw = dict(return_distance=return_distance, sort_results=sort_results)
    with ml.parallel_neighbors.ParallelQueries(m, devices=_devices(), rows_per_shard=8) as pq:
        got = pq.query(q, method="radius_neighbors", **kw)
    expected = m.radius_neighbors(q, **kw)
    if return_distance:
        got_d, got_i = got
        exp_d, exp_i = expected
    else:
        got_i, exp_i = got, expected
    assert len(got_i) == len(exp_i) == len(q)
    for row in range(len(q)):  # driver-loop: over the query rows' ragged results
        assert np.asarray(got_i[row]).tobytes() == np.asarray(exp_i[row]).tobytes(), row
        if return_distance:
            assert np.asarray(got_d[row]).tobytes() == np.asarray(exp_d[row]).tobytes(), row


# ---- fit_arima: the merged model is the plain fit's model file (old test_parallel_arima_serialization)

def _arima_series():
    rng = np.random.default_rng(7)
    return np.ascontiguousarray(np.cumsum(rng.standard_normal((5, 32)), axis=1).astype(np.float32))


@pytest.mark.parametrize("order,trend", [((1, 0, 0), None), ((0, 1, 1), None), ((1, 0, 0), "n"), ((1, 0, 0), "c")])
def test_fit_arima_writes_the_plain_model_file(order, trend):
    data = _arima_series()
    params = dict(order=order, trend=trend, numeric_mode="identical")
    plain = ml.ARIMA(**params).fit(data)
    model = ml.ARIMA(**params)
    ml.parallel_classical.fit_arima(model, data, series_per_shard=2)
    assert model.get_params()["trend"] == trend
    assert model.k_ == plain.k_
    saved = model.save_bytes()
    assert saved == plain.save_bytes()
    loaded = ml.ARIMA.load_bytes(saved)
    assert loaded.get_params()["trend"] == trend
    assert loaded.k_ == model.k_
    for name in ("params_", "llf_", "aic_", "bic_"):
        _same(name, getattr(loaded, name), getattr(model, name))


def test_fit_arima_returns_the_estimator_it_was_given():
    model = ml.ARIMA(order=(1, 0, 0))
    assert ml.parallel_classical.fit_arima(model, _arima_series(), series_per_shard=2) is model


# ---- the forecasting drivers' partitions (old test_parallel_forecasting)

@pytest.mark.parametrize("batch,shard", [(1, 1), (5, 1), (5, 2), (5, 3), (5, 9)])
def test_arima_partition_matches_the_estimator(batch, shard):
    rng = np.random.default_rng(3)
    series = np.ascontiguousarray(rng.standard_normal((batch, 48)).astype(np.float32))
    model = ml.ARIMA(order=(1, 0, 0)).fit(series)
    _same("predict_arima", ml.parallel_forecasting.predict_arima(model, 40, 52, series_per_shard=shard),
          model.predict(40, 52))
    _same("forecast_arima", ml.parallel_forecasting.forecast_arima(model, 4, series_per_shard=shard),
          model.forecast(4))


@pytest.mark.parametrize("batch,shard", [(1, 1), (5, 1), (5, 2), (5, 3), (5, 9)])
def test_exponential_smoothing_partition_matches_the_estimator(batch, shard):
    rng = np.random.default_rng(4)
    y = np.ascontiguousarray((10.0 + rng.standard_normal((batch, 40))).astype(np.float32))
    model = ml.ExponentialSmoothing(y, ts_num=batch, seasonal_periods=4, seasonal="additive").fit()
    _same("forecast_exponential_smoothing",
          ml.parallel_forecasting.forecast_exponential_smoothing(model, 3, series_per_shard=shard), model.forecast(3))


# ---- a member's own device (old test_parallel_host_shards)

def _scaler_data(rows=64, cols=6, seed=3):
    return np.random.default_rng(seed).random((rows, cols), dtype=np.float32)


# (one library is one column in this package: a member's explicit device is this column's device; device='cpu' on a
# GPU column is refused in the core's words, the conformance replay's on_gpu row)

@pytest.mark.parametrize("columns_per_shard", [2, 3])
def test_a_member_with_an_explicit_device_is_sharded_with_its_own_bits(columns_per_shard):
    device = ml.column()["device"]
    x = _scaler_data()
    own = ml.StandardScaler(device=device).fit(x)
    sharded = ml.StandardScaler(device=device)
    ml.parallel_preprocessing.fit_scaler(sharded, x, devices=[0], columns_per_shard=columns_per_shard)
    _same("mean_", sharded.mean_, own.mean_)
    _same("var_", sharded.var_, own.var_)
    _same("transform_scaler",
          ml.parallel_preprocessing.transform_scaler(sharded, x, devices=[0], columns_per_shard=columns_per_shard),
          own.transform(x))
    assert sharded.get_params()["device"] == device


@pytest.mark.parametrize("explicit", [False, True])
def test_the_default_and_the_column_device_keep_the_columns_bits(explicit):
    x = _scaler_data()
    own = ml.StandardScaler().fit(x)
    sharded = ml.StandardScaler(device=ml.column()["device"] if explicit else None)
    ml.parallel_preprocessing.fit_scaler(sharded, x, devices=[0], columns_per_shard=2)
    _same("mean_", sharded.mean_, own.mean_)


# ---- the Gram PCA and the KernelRidge predict driver (old test_parallel_pool_numpy_parity,
#      test_parallel_worker_raw_results)

@gpu_only
def test_fit_gram_estimator_pca_is_the_plain_fit():
    X = np.random.default_rng(0).standard_normal((4096, 12)).astype(np.float32)
    par = ml.PCA(n_components=4)
    ml.parallel_classical.fit_gram_estimator(par, X, devices=[0])
    plain = ml.PCA(n_components=4).fit(X)
    for name in ("components_", "mean_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
        got, want = getattr(par, name), getattr(plain, name)
        assert type(got) is type(want), name
        _same(name, got, want)
    for name in ("n_components_", "n_features_in_", "noise_variance_"):
        assert getattr(par, name) == getattr(plain, name), name
    _same("transform", par.transform(X), plain.transform(X))
    Z = plain.transform(X)
    _same("inverse_transform", par.inverse_transform(Z), plain.inverse_transform(Z))


@gpu_only
def test_apply_kernel_method_is_kernel_ridge_predict():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((256, 6)).astype(np.float32)
    est = ml.KernelRidge(alpha=1.0, kernel="rbf").fit(X, rng.standard_normal(256).astype(np.float32))
    plain = est.predict(X)
    got = ml.parallel_classical.apply_kernel_method(est, X, devices=[0])
    assert type(got) is type(plain)
    assert np.asarray(got).dtype == np.float32  # predict: the kernel's float32 for every caller
    _same("apply_kernel_method", got, plain)

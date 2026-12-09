# SPDX-License-Identifier: Apache-2.0
"""Fitted state, parameters and repeated calls at the Python boundary (audit parity-tests E, chunk 4).

Ported from the old package's tests (bindings/mojolearn/tests/, last at e8b04101e1^): the PUBLIC behaviour each old
test pinned, through the package under test. The old tests' mechanisms (per-model records, the `_cfg` dict, native
owner pins, debug-allocator subprocesses, frame inspection) no longer exist and are not ported. No expected value is
computed with NumPy math: every assertion is an equality of two public routes, a stored literal or an invariant.

- test_native_sgd_weight_lifetime.py: SGDClassifier with balanced or unit class weights over equal class counts is the
  unweighted fit, bit for bit, binary and multiclass, with per-sample weights; the inputs are not changed.
- test_native_decomp_buffer_owners.py: UMAP(init='pca') fits twice to the same bits; EllipticEnvelope.score takes
  its sample_weight in every storage (strided, memoryview, array.array, float64, read-only) to one answer.
- test_native_model_records.py: a fitted forest still predicts, same bits, after a parameter is deleted or rebound
  by hand (Andrew, 2026-12-06), and so do its deep copies; set_params(**get_params()) then fit equals a fresh fit.
- test_native_parallel_public_boundary.py: ParallelForestPredictor holds its own copy of the forest, closes twice and
  refuses a predict once closed.
- test_native_prep_composition_lifecycle.py: RFE and IterativeImputer refuse transform before fit with the
  NotFittedError (a ValueError and an AttributeError); fit_transform equals transform; get_support(indices=True) is
  the positions of the mask.
- test_native_steady_state.py: repeated public calls keep no Python memory and no reference to their inputs.
- test_native_caller_frame.py: the feature-name warning is a UserWarning attributed to the caller's line, and an
  'error' filter stops the call (the words: src/checks/native_tests/parity_nativelayout.mojo).

PARALLEL PLAN: every test is independent (its own estimators and inputs, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import copy
import gc
import sys
import tracemalloc
import warnings
from array import array

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()


def _outcome(call):
    try:
        result = call()
    except Exception as error:  # the refusal itself is the observable outcome
        return ("raise", type(error).__name__, str(error))
    return ("ok", np.asarray(result).tobytes())


def _rng_rows(seed, rows, cols):
    return np.random.default_rng(seed).normal(size=(rows, cols)).astype(np.float32)


# ---- test_native_sgd_weight_lifetime.py::test_unit_class_weights_preserve_weighted_sgd_fit


@pytest.mark.parametrize("n_classes", [2, 3])
def test_unit_class_weights_preserve_weighted_sgd_fit(n_classes):
    labels = np.arange(n_classes, dtype=np.int32) * 10 + 7
    y = np.tile(labels, 32)
    x = _rng_rows(53, len(y), 5)
    weights = np.linspace(.25, 2, len(y), dtype=np.float32)
    weights[::11] = 0
    before_x, before_y, before_w = x.copy(), y.copy(), weights.copy()
    options = dict(loss="modified_huber", max_iter=5, tol=None, random_state=3, numeric_mode="identical")
    baseline = ml.SGDClassifier(**options).fit(x, y, sample_weight=weights)
    # equal class counts make balanced weights exactly one: explicit unit weights and balanced weights preserve the
    # fit, including the nonuniform per-sample weights
    for class_weight in ("balanced", dict.fromkeys(map(int, labels), 1.0)):
        actual = ml.SGDClassifier(class_weight=class_weight, **options).fit(x, y, sample_weight=weights)
        for name in ("coef_", "intercept_"):
            a = np.asarray(getattr(actual, name), dtype=np.float32)
            b = np.asarray(getattr(baseline, name), dtype=np.float32)
            assert np.isfinite(a).all(), (name, class_weight)
            assert a.tobytes() == b.tobytes(), (name, class_weight)
        assert np.asarray(actual.classes_).tolist() == np.asarray(baseline.classes_).tolist()
        assert (np.asarray(actual.decision_function(x)).tobytes()
                == np.asarray(baseline.decision_function(x)).tobytes())
        assert actual.n_iter_ == baseline.n_iter_
        assert actual.t_ == baseline.t_
    assert x.tobytes() == before_x.tobytes()
    assert y.tobytes() == before_y.tobytes()
    assert weights.tobytes() == before_w.tobytes()


# ---- test_native_decomp_buffer_owners.py


def test_umap_pca_start_fits_twice_to_the_same_bits():
    # LocallyLinearEmbedding's repeat is src/checks/native_tests/mani_decomp_repeat.mojo `lle_iterative_lifetime`
    x = _rng_rows(51, 64, 5)
    before = x.copy()
    first = None
    for _ in range(2):
        model = ml.UMAP(n_neighbors=8, n_components=2, n_epochs=8, init="pca", random_state=3,
                        numeric_mode="identical").fit(x)
        result = np.asarray(model.embedding_)
        assert result.shape == (64, 2)
        assert np.isfinite(result).all()
        if first is None:
            first = result.tobytes()
        else:
            assert result.tobytes() == first
    assert x.tobytes() == before.tobytes()


@pytest.fixture(scope="module")
def elliptic_case():
    x = _rng_rows(52, 96, 4)
    model = ml.EllipticEnvelope(contamination=.15, random_state=1, support_fraction=.7,
                                numeric_mode="identical").fit(x)
    labels = np.asarray(model.predict(x)).copy()
    labels[::3] *= -1
    return model, x, labels


@pytest.mark.parametrize("storage", ["strided", "memoryview", "array", "float64", "readonly"])
def test_elliptic_score_takes_its_weights_in_every_storage(elliptic_case, storage):
    model, x, labels = elliptic_case
    values = np.linspace(.25, 2, len(x), dtype=np.float32)  # every value exact in float32 and float64
    reference = model.score(x, labels, sample_weight=values.copy())
    assert 0.0 < reference < 1.0  # a third of the labels were flipped
    if storage == "strided":
        backing = np.zeros(2 * len(values), dtype=np.float32)
        backing[::2] = values
        weights = backing[::2]
    elif storage == "memoryview":
        weights = memoryview(values.copy())
    elif storage == "array":
        weights = array("f", values.tolist())
    elif storage == "float64":
        weights = values.astype(np.float64)
    else:
        weights = values.copy()
        weights.flags.writeable = False
    for _ in range(2):
        assert model.score(x, labels, sample_weight=weights) == reference
    assert np.asarray(weights, dtype=np.float32).tobytes() == values.tobytes()


# ---- test_native_model_records.py


FORESTS = [
    ("RandomForestClassifier", {"n_estimators": 4, "random_state": 0}, True),
    ("RandomForestRegressor", {"n_estimators": 4, "random_state": 0}, False),
    ("ExtraTreesClassifier", {"n_estimators": 4, "random_state": 0}, True),
    ("ExtraTreesRegressor", {"n_estimators": 4, "random_state": 0}, False),
    ("DecisionTreeClassifier", {"random_state": 0}, True),
    ("DecisionTreeRegressor", {"random_state": 0}, False),
]

CASES = [
    ("RandomForestClassifier", {"n_estimators": 4, "random_state": 0}, True),
    ("AdaBoostClassifier", {"n_estimators": 3, "random_state": 0}, True),
    ("GradientBoostingRegressor", {"n_estimators": 3}, False),
    ("KernelRidge", {"alpha": 1.0}, False),
    ("GaussianProcessRegressor", {}, False),
    ("LinearDiscriminantAnalysis", {}, True),
]


def _data(classifier):
    x = np.random.default_rng(0).random((40, 4), dtype=np.float32)
    # targets as stored literals of the rows: the first column's threshold, or a fixed weighted sum
    y = (x[:, 0] > 0.5).astype(np.int64) if classifier else (x @ np.arange(1, 5, dtype=np.float32))
    return x, y


@pytest.mark.parametrize("name,params,classifier", FORESTS, ids=[c[0] for c in FORESTS])
def test_fitted_forest_predicts_after_a_parameter_is_deleted(name, params, classifier):
    # Andrew 2026-12-06: as scikit-learn (whose predict reads no constructor parameter), a fitted forest whose
    # parameter was deleted or rebound by hand still predicts, and so do its deep copies, with the same bits
    x, y = _data(classifier)
    model = getattr(ml, name)(**params).fit(x, y)
    expected = _outcome(lambda: model.predict(x))
    assert expected[0] == "ok"
    twin = copy.deepcopy(model)
    for edited in (model, twin):
        try:
            del edited.max_depth
        except AttributeError:
            pass  # a parameter held off the instance: rebinding below is the edit
        edited.min_samples_leaf = object()
    late = copy.deepcopy(model)  # copied after the edits
    for _ in range(2):
        assert _outcome(lambda: model.predict(x)) == expected
        assert _outcome(lambda: twin.predict(x)) == expected
        assert _outcome(lambda: late.predict(x)) == expected


@pytest.mark.parametrize("name,params,classifier", CASES, ids=[c[0] for c in CASES])
def test_set_params_after_predict_then_refit_matches_a_fresh_fit(name, params, classifier):
    x, y = _data(classifier)
    model = getattr(ml, name)(**params).fit(x, y)
    first = _outcome(lambda: model.predict(x))
    assert _outcome(lambda: model.predict(x)) == first
    assert model.set_params(**model.get_params(deep=False)) is model
    refit = model.fit(x, y)
    fresh = getattr(ml, name)(**params).fit(x, y)
    assert _outcome(lambda: refit.predict(x)) == _outcome(lambda: fresh.predict(x))


def _tabular(kind):
    x = np.random.default_rng(1).random((48, 4), dtype=np.float32)
    if kind == "clf":
        return (x, (x[:, 0] > 0.5).astype(np.int64)), "predict", (x,)
    if kind == "reg":
        return (x, x @ np.arange(1, 5, dtype=np.float32)), "predict", (x,)
    if kind == "predict":
        return (x,), "predict", (x,)
    return (x,), "transform", (x,)


def _series(_kind):
    y = np.cumsum(np.random.default_rng(1).random(80)).astype(np.float64)
    return (y,), "forecast", (3,)


def _sequences(_kind):
    x = np.random.default_rng(1).random((24, 6, 3), dtype=np.float32)
    return (x, (x[:, 0, 0] > 0.5).astype(np.int64)), "predict", (x,)


RESIDENT_CASES = [
    ("GaussianProcessRegressor", {}, _tabular, "reg"),
    ("SVC", {}, _tabular, "clf"),
    ("KernelRidge", {"alpha": 1.0}, _tabular, "reg"),
    ("TruncatedSVD", {"n_components": 2, "random_state": 0}, _tabular, "transform"),
    ("KMeans", {"n_clusters": 3, "random_state": 0, "n_init": 1}, _tabular, "predict"),
    ("RandomForestClassifier", {"n_estimators": 4, "random_state": 0}, _tabular, "clf"),
    ("ARIMA", {"order": (1, 0, 0)}, _series, None),
    ("GRUClassifier", {"hidden_size": 4, "max_epochs": 1, "random_state": 0}, _sequences, None),
]


@pytest.mark.parametrize("name,params,data,kind", RESIDENT_CASES, ids=[c[0] for c in RESIDENT_CASES])
def test_set_params_after_resident_predict_then_refit(name, params, data, kind):
    cls = getattr(ml, name, None)
    if cls is None:
        pytest.skip("%s is not served by this package" % name)
    fit_args, method, call_args = data(kind)
    model = cls(**params).fit(*fit_args)
    first = _outcome(lambda: getattr(model, method)(*call_args))
    assert _outcome(lambda: getattr(model, method)(*call_args)) == first
    assert model.set_params(**model.get_params(deep=False)) is model
    refit = model.fit(*fit_args)
    fresh = cls(**params).fit(*fit_args)
    assert _outcome(lambda: getattr(refit, method)(*call_args)) == _outcome(lambda: getattr(fresh, method)(*call_args))


# ---- test_native_parallel_public_boundary.py::test_predictor_snapshot_and_repeated_close


def test_parallel_forest_predictor_snapshot_and_repeated_close():
    if COLUMN["device"] != "gpu":
        pytest.skip("ParallelForestPredictor holds its trees on GPUs")
    x = np.arange(24, dtype=np.float32).reshape(12, 2)
    forest = ml.RandomForestRegressor(n_estimators=3, max_depth=2, numeric_mode="identical",
                                      inference_engine="parallel_groves").fit(x, x[:, 0])
    expected = np.asarray(forest.predict(x)).tobytes()
    pool = ml.parallel_ensemble.ParallelForestPredictor(forest, devices=(0,))
    assert pool.n_estimators_ == 3 and pool.n_features_in_ == 2
    forest.set_params(n_estimators=5)  # the predictor holds its own copy of the fitted forest
    assert pool.n_estimators_ == 3
    assert np.asarray(pool.predict(x)).tobytes() == expected
    assert pool.__enter__() is pool
    pool.close()
    pool.close()  # twice: nothing to free
    with pytest.raises(Exception, match="closed"):
        pool.predict(x)


# ---- test_native_prep_composition_lifecycle.py


def _composition(owner):
    if owner == "rfe":
        return ml.RFE(ml.Ridge(alpha=1), n_features_to_select=2)
    return ml.IterativeImputer(max_iter=1)


@pytest.mark.parametrize("owner", ["rfe", "imputer"])
def test_unfitted_composition_preserves_not_fitted_contract(owner):
    model = ml.RFE(ml.Ridge()) if owner == "rfe" else ml.IterativeImputer()
    with pytest.raises(ValueError) as error:
        model.transform(np.ones((4, 3), np.float32))
    assert isinstance(error.value, AttributeError)
    assert isinstance(error.value, ml.NotFittedError)
    assert "not fitted" in str(error.value)


@pytest.mark.parametrize("owner", ["rfe", "imputer"])
def test_composition_fit_transform_equals_transform(owner):
    x = np.arange(32, dtype=np.float32).reshape(8, 4) / 32
    y = x[:, 0].copy()
    model = _composition(owner)
    result = model.fit_transform(x, y) if owner == "rfe" else model.fit_transform(x)
    again = model.transform(x)
    assert np.asarray(result).tobytes() == np.asarray(again).tobytes()
    if owner == "rfe":
        mask = [bool(keep) for keep in np.asarray(model.get_support()).tolist()]
        indices = np.asarray(model.get_support(indices=True)).tolist()
        assert sum(mask) == 2
        assert indices == [i for i, keep in enumerate(mask) if keep]


# ---- test_native_steady_state.py::test_repeated_calls_keep_nothing

WARM, WINDOWS, CALLS = 200, 4, 200
# Bytes per call that may remain in the quietest window (the old test's bound: allocator arenas settle unevenly up to
# about 100 bytes per call on a flat path; a retained returned array, key string or argument list keeps kilobytes)
BOUND = 512


def _growth(operation, inputs, warm, calls):
    for _ in range(warm):  # driver-loop: warm caches, lazy imports and pools
        operation()
    gc.collect()
    counts = [sys.getrefcount(v) for v in inputs]
    tracemalloc.start()
    kept = []
    try:
        gc.collect()
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(WINDOWS):  # driver-loop: the measurement windows
            for _ in range(calls):  # driver-loop: the repeated public operation under test
                operation()
            gc.collect()
            after = tracemalloc.get_traced_memory()[0]
            kept.append((after - before) / calls)
            before = after
    finally:
        tracemalloc.stop()
    return min(kept), [sys.getrefcount(v) - c for v, c in zip(inputs, counts)]


def _kmeans_predict():
    x = np.arange(24, dtype=np.float32).reshape(12, 2)
    model = ml.KMeans(n_clusters=2, n_init=1, random_state=0).fit(x)
    return (lambda: model.predict(x)), (x,), (WARM, CALLS)


def _sequential_fit():
    model = ml.Sequential().linear(1).compile(optimizer="sgd", lr=0.03)
    x = np.arange(12, dtype="f4").reshape(4, 3)
    y = np.arange(4, dtype="f4")
    return (lambda: model.fit(x, y, epochs=1)), (x, y), (50, 100)


@pytest.mark.parametrize("build", [_kmeans_predict, _sequential_fit], ids=["KMeans.predict", "Sequential.fit"])
def test_repeated_calls_keep_nothing(build):
    operation, inputs, (warm, calls) = build()
    per_call, changed = _growth(operation, inputs, warm, calls)
    assert changed == [0] * len(inputs), changed
    assert per_call < BOUND, per_call


# ---- test_native_caller_frame.py::test_host_feature_warning_preserves_attribution_without_frame_callbacks


def _invoke(model, values):
    return model.predict(values)


_INVOKE_LINE = _invoke.__code__.co_firstlineno + 1


@pytest.mark.parametrize("name", ["ElasticNet", "Lasso", "KMeans"])
def test_feature_name_warning_is_attributed_to_the_callers_line(name):
    pd = pytest.importorskip("pandas")
    x = np.arange(24, dtype=np.float32).reshape(6, 4) / 4 - 1
    frame = pd.DataFrame(x, columns=[str(i) for i in range(4)])
    cls = getattr(ml, name)
    model = cls(n_clusters=2, n_init=1, random_state=0) if name == "KMeans" else cls()
    model = model.fit(frame) if name == "KMeans" else model.fit(frame, x[:, 0] - x[:, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = np.asarray(model.predict(frame)).tobytes()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        actual = _invoke(model, x)
    named = [w for w in caught if "was fitted with feature names" in str(w.message)]
    assert len(named) == 1, [str(w.message) for w in caught]
    assert named[0].category is UserWarning
    assert named[0].filename == __file__, named[0].filename
    assert named[0].lineno == _INVOKE_LINE, named[0].lineno
    assert np.asarray(actual).tobytes() == expected
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="was fitted with feature names"):
            _invoke(model, x)

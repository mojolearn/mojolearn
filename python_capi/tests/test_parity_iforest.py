# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): IsolationForest's public boundary as the old test_host_iforest_native.py,
test_iforest_boundary.py, test_iforest_output_boundary.py and test_iforest_save_forest.py checked it
(bindings/mojolearn/tests/ at e8b04101e1^): admitted input forms score as float32 does, refusals and their classes,
returned dtypes and the relation between the three outputs, the fit's own copy of the caller's rows, and the saved,
pickled and copied forest. The knob resolution, kernel-error and non-finite words are checked natively
(src/checks/native_tests/host_iforest_run.mojo); the old host class's stored-knob rebinding, Python scalar hooks,
replaced builtins and private `_x` / `_if_forest` state were mechanisms of the old package and are gone with it.

PARALLEL PLAN: independent tests (own estimators; save tests write only under their own tmp_path):
`pytest -n <cores>`."""
import copy
import pickle
import warnings

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

METHODS = ("score_samples", "decision_function", "predict")


def _x(rows=64, cols=6, seed=3):
    return np.ascontiguousarray(np.random.default_rng(seed).standard_normal((rows, cols)).astype(np.float32))


def _binary(rows=40, cols=2, seed=1):
    """0/1 rows: every admitted dtype holds them exactly."""
    return (np.random.default_rng(seed).random((rows, cols)) < 0.5).astype(np.float32)


def _forest(**kw):
    kw.setdefault("n_estimators", 7)
    kw.setdefault("max_samples", 16)
    kw.setdefault("random_state", 11)
    return ml.IsolationForest(**kw)


def _scores(model, query):
    return tuple(np.asarray(getattr(model, m)(query)).copy() for m in METHODS)


def _assert_same(got, want):
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


# ---- test_host_iforest_native.py


@pytest.mark.parametrize("kind", ["list", "fortran", "strided", "big_endian", "half", "int16", "bool", "uint64"])
def test_iforest_dense_input_forms_score_as_float32(kind):
    x = _binary()
    model = _forest().fit(x)
    if kind == "list":
        q = x.tolist()
    elif kind == "fortran":
        q = np.asfortranarray(x)
    elif kind == "strided":
        q = np.repeat(x, 2, axis=1)[:, ::2]
    elif kind == "big_endian":
        q = x.astype(">f4")
    elif kind == "half":
        q = x.astype(np.float16)
    elif kind == "int16":
        q = x.astype(np.int16)
    elif kind == "bool":
        q = x.astype(bool)
    else:
        q = x.astype(np.uint64)
    _assert_same(_scores(model, q), _scores(model, x))


@pytest.mark.parametrize("format", ["csr", "csc", "coo"])
def test_iforest_sparse_query_refused(format):
    sparse = pytest.importorskip("scipy.sparse")
    model = _forest().fit(_binary())
    for method in METHODS:
        with pytest.raises(TypeError, match="dense data is required"):
            getattr(model, method)(sparse.csr_matrix(_binary()).asformat(format))


@pytest.mark.parametrize("field,value,plain", [("max_samples", np.int64(16), 16), ("max_samples", np.float32(0.75), 0.75),
                                               ("n_estimators", np.int64(7), 7)])
def test_iforest_numpy_scalar_parameters_fit_as_python_scalars(field, value, plain):
    x = _binary()
    a = _forest(**{field: value}).fit(x)
    b = _forest(**{field: plain}).fit(x)
    _assert_same(_scores(a, x), _scores(b, x))


@pytest.mark.parametrize("field,value", [("warm_start", True), ("verbose", True)])
def test_iforest_unsupported_controls_refused(field, value):
    with pytest.raises(NotImplementedError):
        _forest(**{field: value}).fit(_binary())


def test_iforest_outputs_survive_the_model_and_input():
    x = _binary()
    model = _forest().fit(x)
    outputs = [getattr(model, m)(x) for m in METHODS]
    kept = [np.asarray(o).copy() for o in outputs]
    model.close()
    del model, x
    for o, k in zip(outputs, kept):
        np.testing.assert_array_equal(np.asarray(o), k)


def test_iforest_fit_predict_is_predict_after_fit():
    x = _binary()
    np.testing.assert_array_equal(np.asarray(_forest().fit_predict(x)), np.asarray(_forest().fit(x).predict(x)))


def test_iforest_dataframe_feature_warning_and_torch_inputs():
    pd = pytest.importorskip("pandas")
    x = _binary()
    model = _forest().fit(pd.DataFrame(x, columns=["a", "b"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.score_samples(x)
    assert len(caught) == 1
    torch = pytest.importorskip("torch")
    np.testing.assert_array_equal(np.asarray(model.predict(torch.tensor(x))), np.asarray(model.predict(x)))


@pytest.mark.parametrize("method", METHODS)
def test_iforest_unfitted_shape_and_complex_refusals(method):
    with pytest.raises(Exception):
        getattr(ml.IsolationForest(), method)([[1.0, 2.0]])
    model = _forest().fit(_binary())
    for bad in (np.ones((3, 3), np.float32), np.ones(2, np.float32), np.empty((0, 2), np.float32),
                np.ones((3, 2), np.complex64)):
        with pytest.raises(Exception):
            getattr(model, method)(bad)


# ---- test_iforest_boundary.py


def test_iforest_fit_copies_and_never_changes_the_caller_matrix():
    X = _x(rows=256)
    reference = X.copy()
    a = ml.IsolationForest(n_estimators=8, random_state=5).fit(X)
    b = ml.IsolationForest(n_estimators=8, random_state=5).fit(reference.copy())
    assert X.flags.writeable and X.tobytes() == reference.tobytes()
    sa = np.asarray(a.score_samples(reference)).tobytes()
    assert sa == np.asarray(b.score_samples(reference)).tobytes()
    X[:] = 0.0
    assert np.asarray(a.score_samples(reference)).tobytes() == sa


def test_iforest_public_scores_are_the_float32_scores_widened():
    X = _x(rows=256)
    a = ml.IsolationForest(n_estimators=8, random_state=5).fit(X)
    s = np.asarray(a.score_samples(X))
    d = np.asarray(a.decision_function(X))
    assert s.dtype == np.float64 and d.dtype == np.float64
    assert s.tobytes() == s.astype(np.float32).astype(np.float64).tobytes()
    assert d.tobytes() == (s.astype(np.float32) - np.float32(a.offset_)).astype(np.float64).tobytes()


@pytest.mark.parametrize("form", ["float64", "strided", "fortran"])
def test_iforest_fit_keeps_its_cast_copy_and_matches_the_float32_fit(form):
    reference = _x(rows=256)
    if form == "float64":
        X = reference.astype(np.float64)
    elif form == "strided":
        X = np.repeat(reference, 2, axis=1)[:, ::2]
    else:
        X = np.asfortranarray(reference)
    a = ml.IsolationForest(n_estimators=8, random_state=5).fit(X)
    b = ml.IsolationForest(n_estimators=8, random_state=5).fit(reference.copy())
    sa = np.asarray(a.score_samples(reference)).tobytes()
    assert sa == np.asarray(b.score_samples(reference)).tobytes()
    X[...] = 0.0
    assert np.asarray(a.score_samples(reference)).tobytes() == sa


# ---- test_iforest_output_boundary.py


def test_iforest_method_outputs_and_predict_is_the_sign_of_decision():
    X = np.random.default_rng(7).random((32, 2), dtype=np.float32)
    model = ml.IsolationForest(n_estimators=2, max_samples=4, random_state=7).fit(X)
    q = X[:3]
    for method in METHODS:
        result = np.asarray(getattr(model, method)(q))
        assert result.shape == (3,)
        if method == "predict":
            assert set(result.tolist()) <= {-1, 1}
        else:
            assert np.issubdtype(result.dtype, np.floating) and np.all(np.isfinite(result))
    decision = np.asarray(model.decision_function(q))
    np.testing.assert_array_equal(np.asarray(model.predict(q)), np.where(decision < 0, -1, 1))


# ---- test_iforest_save_forest.py


def _data():
    rng = np.random.default_rng(11)
    return (np.ascontiguousarray(rng.random((256, 4), dtype=np.float32)),
            np.ascontiguousarray(rng.random((17, 4), dtype=np.float32)))


def _mutate(X):
    X[:] = X[::-1] * np.float32(3.0) + np.float32(1.0)


@pytest.mark.parametrize("contamination", ["auto", 0.1])
def test_save_after_in_place_edit_scores_the_fitted_forest(tmp_path, contamination):
    X, query = _data()
    model = ml.IsolationForest(n_estimators=8, max_samples=64, random_state=3, contamination=contamination).fit(X)
    before = _scores(model, query)
    _mutate(X)
    path = tmp_path / "iforest"
    model.save(path)
    loaded = ml.IsolationForest.load(path)
    assert loaded.offset_ == model.offset_ and loaded.max_samples_ == model.max_samples_
    assert loaded.n_features_in_ == 4
    _assert_same(_scores(loaded, query), before)


def test_pickle_and_copy_after_in_place_edit_score_the_fitted_forest():
    X, query = _data()
    model = ml.IsolationForest(n_estimators=8, max_samples=64, random_state=5).fit(X)
    before = _scores(model, query)
    _mutate(X)
    _assert_same(_scores(pickle.loads(pickle.dumps(model)), query), before)
    _assert_same(_scores(copy.deepcopy(model), query), before)
    _assert_same(_scores(copy.copy(model), query), before)
    _assert_same(_scores(model, query), before)


def test_loaded_forest_saves_and_pickles_again(tmp_path):
    X, query = _data()
    model = ml.IsolationForest(n_estimators=4, max_samples=32, random_state=9).fit(X)
    before = _scores(model, query)
    model.save(tmp_path / "a")
    loaded = ml.IsolationForest.load(tmp_path / "a")
    loaded.save(tmp_path / "b")
    _assert_same(_scores(ml.IsolationForest.load(tmp_path / "b"), query), before)
    _assert_same(_scores(pickle.loads(pickle.dumps(loaded)), query), before)


def test_refit_of_a_loaded_forest_uses_the_new_data(tmp_path):
    X, query = _data()
    ml.IsolationForest(n_estimators=4, max_samples=32, random_state=9).fit(X).save(tmp_path / "a")
    loaded = ml.IsolationForest.load(tmp_path / "a")
    X2 = np.ascontiguousarray(X[::-1] * np.float32(2.0))
    fresh = ml.IsolationForest(n_estimators=4, max_samples=32, random_state=9).fit(X2)
    loaded.fit(X2)
    _assert_same(_scores(loaded, query), _scores(fresh, query))


def test_unfitted_save_is_refused(tmp_path):
    with pytest.raises(Exception, match="not fitted"):
        ml.IsolationForest().save(tmp_path / "never")


def test_host_column_loads_scores_and_resaves_a_saved_forest(tmp_path):
    X, query = _data()
    model = ml.IsolationForest(n_estimators=8, max_samples=64, random_state=13, contamination=0.1).fit(X)
    before = _scores(model, query)
    _mutate(X)
    path = tmp_path / "forest"
    model.save(path)
    loaded = ml.host_model(str(path))
    assert loaded.vendor_used() == "cpu"
    _assert_same(_scores(loaded, query), before)
    loaded.save(tmp_path / "again")
    _assert_same(_scores(ml.host_model(str(tmp_path / "again")), query), before)

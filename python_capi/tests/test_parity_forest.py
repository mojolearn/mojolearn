# SPDX-License-Identifier: Apache-2.0
"""RandomForest and ExtraTrees (classifier and regressor) at the Python boundary of the generated adapter: the
parameters as given and as cloned, the refusals of a bad inference_engine, numeric_mode, n_jobs and device, the
engine the fit reports (inference_engine_), pickling and the model file, the labels as the first-max class of
predict_proba, a failed refit, scikit-learn's Pipeline / GridSearchCV and score with sample_weight, and labels given
as a Python list.

Moved from the old package's tests (audit parity-tests E, chunk 2, 2026-12-09), each test's inputs and expected
values as they were, from bindings/mojolearn/tests/ at e8b04101e1^: test_forest_export_protocol.py,
test_forest_fit_mode.py, test_forest_inference_engine.py, test_forest_list_label_admission_cost.py and
test_forest_protocol.py.

What changed in the move, and why:
- The old tests set and read the Python-side model arrays and private methods (`_prediction_engine`,
  `_capture_fit_mode`, `_fit_numeric_mode`, `_refresh_config`, `_cfg`, `_validate_params`, the npz archive's
  `format` tag): those were the old door's own state. Here the same decisions are read from the public attributes
  (inference_engine_, get_params, predictions, the saved file reloaded).
- One library is one numeric mode: the old switch of a fitted model to the other mode ("was fitted ...") has no
  counterpart; the other mode's answer is test_conformance.py's. The mode spelled loosely (' IDENTICAL ') is the
  loaded library's own mode spelled so.
- A refusal the old door raised at fit may now be raised when the value is set (set_params checks it at once): each
  is asserted around both.
- score's expected value is the core's own metric (ml.metrics.accuracy_score / r2_score), never NumPy or
  scikit-learn arithmetic; the first-max label is found with plain comparisons.
- The list-label test keeps its equality (the list fit predicts the same bytes as the array fit); its wall-clock
  bound was a measurement of the old admission and is not a test here.

PARALLEL PLAN: every test makes its own estimators and files (tmp_path); nothing is shared, so `pytest -n <cores>`
splits them (four classes per parametrized test).
"""
import pickle

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

COLUMN = ml.column()
MODE = COLUMN["numeric_mode"]
NAMES = ["ExtraTreesClassifier", "ExtraTreesRegressor", "RandomForestClassifier", "RandomForestRegressor"]
CLASSIFIERS = ["ExtraTreesClassifier", "RandomForestClassifier"]
ARRAYS = ("_offsets", "_colid", "_quesval", "_left_child", "_leaves")


def _cls(name):
    return getattr(ml, name)


def _classifier(name):
    return "Classifier" in name


def _data(name):
    rng = np.random.default_rng(0)
    X = rng.random((40, 4), dtype=np.float32)
    if _classifier(name):
        return X, (X[:, 0] > 0.5).astype(np.int32)
    return X, (2.0 * X[:, 0] + X[:, 1]).astype(np.float32)


def _fit(name, **kw):
    X, y = _data(name)
    kw.setdefault("n_estimators", 4)
    kw.setdefault("max_depth", 3)
    kw.setdefault("random_state", 0)
    return _cls(name)(**kw).fit(X, y), X, y


def _outputs(model, name, X):
    return np.asarray(model.predict_proba(X) if _classifier(name) else model.predict(X))


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint32 if a.dtype == np.float32 else np.uint64)


# ---------------------------------------------------------------- test_forest_export_protocol.py


@pytest.mark.parametrize("name", NAMES)
def test_a_fit_exports_the_same_model_and_file_twice(name, tmp_path):
    first, _, _ = _fit(name, inference_engine="sequential")
    second, _, _ = _fit(name, inference_engine="sequential")
    assert [np.asarray(getattr(first, a)).tobytes() for a in ARRAYS] == \
        [np.asarray(getattr(second, a)).tobytes() for a in ARRAYS]
    first.save(tmp_path / "a.mojolearn")
    second.save(tmp_path / "b.mojolearn")
    assert (tmp_path / "a.mojolearn").read_bytes() == (tmp_path / "b.mojolearn").read_bytes()


# ---------------------------------------------------------------- test_forest_fit_mode.py


@pytest.mark.parametrize("name", NAMES)
def test_default_mode_and_pickle(name):
    model, X, _ = _fit(name, n_estimators=2)
    assert model.get_params()["numeric_mode"] is None
    first = np.asarray(model.predict(X))
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["numeric_mode"] is None
    np.testing.assert_array_equal(np.asarray(restored.predict(X)), first)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mode", ["", 0, False, 1, "other"])
def test_invalid_mode_refused(name, mode):
    model, X, y = _fit(name, n_estimators=2, numeric_mode=MODE)
    with pytest.raises(ValueError, match="numeric_mode"):
        model.numeric_mode = mode
        model.predict(X)
    with pytest.raises(ValueError, match="numeric_mode"):
        _cls(name)(n_estimators=2, max_depth=3, random_state=0, numeric_mode=mode).fit(X, y)


@pytest.mark.parametrize("name", NAMES)
def test_score_and_a_loose_mode_spelling(name):
    model, X, y = _fit(name, n_estimators=2, numeric_mode=" %s " % MODE.upper())
    pred = np.asarray(model.predict(X))
    if _classifier(name):
        expected = float(np.asarray(ml.metrics.accuracy_score(y, pred)).reshape(-1)[0])
    else:
        expected = float(np.asarray(ml.metrics.r2_score(y, pred)).reshape(-1)[0])
    assert model.score(X, y) == pytest.approx(expected, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_saved_model_predicts_as_the_fitted_one(name, tmp_path):
    model, X, _ = _fit(name, n_estimators=2, numeric_mode=MODE, inference_engine="sequential")
    path = tmp_path / "model.mojolearn"
    model.save(path)
    loaded = _cls(name).load(path)
    expected = np.asarray(model.predict(X))
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), expected)
    loaded.numeric_mode = MODE
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), expected)
    loaded.numeric_mode = None
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), expected)


# ---------------------------------------------------------------- test_forest_inference_engine.py


@pytest.mark.parametrize("name", NAMES)
def test_auto_engine_is_sequential_in_identical(name):
    assert _cls(name)().inference_engine == "auto"
    auto, _, _ = _fit(name, inference_engine="auto")
    assert auto.inference_engine_ == ("sequential" if MODE == "identical" else "parallel_groves")
    explicit, _, _ = _fit(name, inference_engine="sequential")
    assert explicit.inference_engine_ == "sequential"


@pytest.mark.parametrize("name", NAMES)
def test_engine_reported_and_revalidated(name):
    model, X, y = _fit(name, inference_engine="parallel_groves", numeric_mode=MODE)
    assert model.get_params()["inference_engine"] == "parallel_groves"
    assert model.inference_engine_ == "parallel_groves"
    sequential, _, _ = _fit(name, inference_engine="sequential", numeric_mode=MODE)
    assert sequential.inference_engine_ == "sequential"
    with pytest.raises(ValueError, match="inference_engine"):
        model.inference_engine = "bad"
        model.predict(X)
    with pytest.raises(ValueError, match="inference_engine"):
        _cls(name)(inference_engine=False).fit(X, y)


@pytest.mark.parametrize("name", NAMES)
def test_resident_model_repeats_and_pickles(name):
    model, X, _ = _fit(name, inference_engine="parallel_groves", numeric_mode=MODE)
    first = _outputs(model, name, X)
    np.testing.assert_array_equal(_bits(_outputs(model, name, X)), _bits(first))
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(_bits(_outputs(restored, name, X)), _bits(first))


@pytest.mark.parametrize("name", CLASSIFIERS)
@pytest.mark.parametrize("engine", ["sequential", "parallel_groves", "auto"])
def test_classifier_labels_are_the_first_max_of_the_vote(name, engine):
    model, X, _ = _fit(name, inference_engine=engine, numeric_mode=MODE)
    proba = np.asarray(model.predict_proba(X)).tolist()
    classes = np.asarray(model.classes_).tolist()
    expected = []
    for row in proba:  # the first-max class, by plain comparisons
        best = 0
        for k in range(1, len(row)):
            if row[k] > row[best]:
                best = k
        expected.append(classes[best])
    assert np.asarray(model.predict(X)).tolist() == expected


@pytest.mark.parametrize("name", NAMES)
def test_identical_auto_keeps_the_sequential_bits_and_engine_in_the_file(name, tmp_path):
    if MODE != "identical":
        pytest.skip("auto is the sequential engine in identical mode only")
    auto, X, _ = _fit(name, inference_engine="auto")
    assert auto.inference_engine_ == "sequential"
    explicit, _, _ = _fit(name, inference_engine="sequential")
    np.testing.assert_array_equal(_bits(_outputs(auto, name, X)), _bits(_outputs(explicit, name, X)))
    path = tmp_path / "auto.mojolearn"
    auto.save(path)
    assert _cls(name).load(path).inference_engine_ == "sequential"
    groves, _, _ = _fit(name, inference_engine="parallel_groves")
    groves.save(path)
    assert _cls(name).load(path).inference_engine_ == "parallel_groves"


# ---------------------------------------------------------------- test_forest_list_label_admission_cost.py


def test_list_labels_fit_as_array_labels():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 16)).astype(np.float32)
    y = (X[:, 3] > 0).astype(np.int64)
    array_model = ml.RandomForestClassifier(n_estimators=2, max_depth=4, random_state=7).fit(X, y)
    list_model = ml.RandomForestClassifier(n_estimators=2, max_depth=4, random_state=7).fit(X, y.tolist())
    assert np.asarray(list_model.predict_proba(X)).tobytes() == np.asarray(array_model.predict_proba(X)).tobytes()


# ---------------------------------------------------------------- test_forest_protocol.py


@pytest.mark.parametrize("name", NAMES)
def test_clone_raw_parameters_mode_and_fitted_state(name):
    base = pytest.importorskip("sklearn.base")
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted
    import inspect
    original_count = np.int64(3)
    model = _cls(name)(n_estimators=original_count, max_depth=None, numeric_mode=MODE)
    assert model.get_params()["n_estimators"] is original_count
    assert "numeric_mode" in inspect.signature(_cls(name)).parameters
    assert model.max_depth is None
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    X, y = _data(name)
    model.fit(X, y)
    check_is_fitted(model)
    copied = base.clone(model)
    assert copied.get_params() == model.get_params()
    assert not copied.__sklearn_is_fitted__()
    assert copied.numeric_mode == MODE
    assert base.is_classifier(copied) == _classifier(name)
    assert base.is_regressor(copied) == ("Regressor" in name)
    assert pickle.loads(pickle.dumps(copied)).get_params() == copied.get_params()


@pytest.mark.parametrize("name", NAMES)
def test_refused_settings_leave_the_fit_in_place(name):
    model, X, _ = _fit(name, n_estimators=2)
    want = np.asarray(model.predict(X))
    with pytest.raises(ValueError):
        model.set_params(unknown=1)
    for bad, match in ((dict(device="invalid"), "device"), (dict(numeric_mode="typo"), "numeric_mode")):
        with pytest.raises(ValueError, match=match):
            model.set_params(**bad)
        assert model.__sklearn_is_fitted__()
        np.testing.assert_array_equal(np.asarray(model.predict(X)), want)
    assert model.set_params(max_depth=2) is model
    assert model.get_params()["max_depth"] == 2
    assert model.set_params() is model


@pytest.mark.parametrize("name", NAMES)
def test_pipeline_search_and_weighted_score(name):
    pytest.importorskip("sklearn")
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    classifier = _classifier(name)
    X = np.tile(np.array([[-2.], [2.]], np.float32), (12, 1))
    y = np.tile(np.array(["negative", "positive"]) if classifier else np.array([0., 1.]), 12)
    pipeline = Pipeline([("scale", StandardScaler()),
                         ("model", _cls(name)(n_estimators=4, random_state=0, numeric_mode=MODE))])
    search = GridSearchCV(pipeline, {"model__max_depth": [1, 2]}, cv=3, n_jobs=1, error_score="raise")
    assert search.fit(X, y) is search
    assert search.best_params_["model__max_depth"] in (1, 2)
    best = search.best_estimator_[-1]
    assert best.max_depth == search.best_params_["model__max_depth"]
    assert search.score(X, y) == pytest.approx(1.0)
    w = np.arange(1, len(y) + 1, dtype=np.float32)
    Xs = search.best_estimator_[0].transform(X)
    pred = np.asarray(best.predict(Xs))
    if classifier:
        expected = ml.metrics.accuracy_score(y, pred, sample_weight=w)
    else:
        expected = ml.metrics.r2_score(y.astype(np.float32), pred.astype(np.float32), sample_weight=w)
    assert best.score(Xs, y, sample_weight=w) == pytest.approx(float(np.asarray(expected).reshape(-1)[0]),
                                                               rel=1e-6, abs=1e-6)
    with pytest.raises(ValueError, match="one-dimensional"):
        best.score(Xs, y[:, None])
    with pytest.raises(ValueError, match="lengths differ"):
        best.score(Xs, y[:-1])


@pytest.mark.parametrize("name", NAMES)
def test_failed_refit_cannot_reuse_old_model(name):
    pytest.importorskip("sklearn")
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted
    rng = np.random.default_rng(0)
    X = rng.random((40, 4), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype(np.int32)
    model = _cls(name)(n_estimators=2, max_depth=2, random_state=0).fit(X, y)
    assert model.__sklearn_is_fitted__()
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.fit(bad, y)
    assert not model.__sklearn_is_fitted__()
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


@pytest.mark.parametrize("name", NAMES)
def test_constructor_checks_at_fit(name):
    X, y = _data(name)
    model = _cls(name)(max_depth=3, n_jobs=None)
    assert model.max_depth == 3
    with pytest.raises(NotImplementedError, match="n_jobs"):
        model.n_jobs = 2
        model.fit(X, y)
    with pytest.raises(ValueError, match="inference_engine"):
        _cls(name)(max_depth=3, inference_engine="typo").fit(X, y)
    fitted = _cls(name)(max_depth=3, n_estimators=2, inference_engine="auto").fit(X, y)
    assert fitted.inference_engine_ in ("sequential", "parallel_groves")

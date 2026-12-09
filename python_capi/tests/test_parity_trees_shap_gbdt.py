# SPDX-License-Identifier: Apache-2.0
"""TreeExplainer over GradientBoosting at the Python boundary: what the old package's
bindings/mojolearn/tests/test_trees_shap_gbdt.py (last at e8b04101e1^) checked there and no current file did (audit
parity-tests E, chunk 8): admission, refusals with their classes, close(), the returned arrays' shapes and dtypes, and
the additivity the values promise against the model's own predict through the public API (each interaction row sums
to the SHAP value; the SHAP values plus the expected value are the raw score). The hand-computed cases are the native
check src/checks/native_tests/xtrees_shap_gbdt_check.mojo. No reference is computed: the asserts are invariants
between two outputs of the library. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data(seed=0, rows=400, cols=4):
    rng = np.random.default_rng(seed)
    X = rng.random((rows, cols), dtype=np.float32)
    y = (X[:, 0] * X[:, 1] + X[:, 2]).astype(np.float32)
    return X, y


def _additive(e, X, raw):
    phi = np.asarray(e.shap_values(X), dtype=np.float64)
    ev = np.asarray(e.expected_value, dtype=np.float64)
    total = phi.sum(axis=1) + ev
    np.testing.assert_allclose(total, np.asarray(raw, dtype=np.float64), atol=1e-4)
    return phi


def test_symmetric_tree_shapes_dtype_and_additivity():
    X, y = _data()
    model = ml.GradientBoosting(n_estimators=8, max_depth=4, random_state=0).fit(X, y)
    e = ml.TreeExplainer(model, X[:100])
    phi = np.asarray(e.shap_values(X[:6]))
    assert phi.shape == (6, 4) and phi.dtype == np.float32
    assert isinstance(e.expected_value, float)
    assert e.n_outputs_ == 1 and e.n_features_in_ == 4
    _additive(e, X[:6], model.predict(X[:6]))
    inter = np.asarray(e.shap_interaction_values(X[:6]))
    assert inter.shape == (6, 4, 4) and inter.dtype == np.float32
    np.testing.assert_allclose(inter.sum(axis=2), phi, atol=1e-4)
    np.testing.assert_allclose(inter, inter.transpose(0, 2, 1), atol=1e-5)


def test_symmetric_tree_needs_data():
    X, y = _data()
    model = ml.GradientBoosting(n_estimators=4, max_depth=3, random_state=0).fit(X, y)
    with pytest.raises(NotImplementedError):
        ml.TreeExplainer(model)  # SymmetricTree models store no leaf weights


def test_depthwise_uses_its_leaf_weights():
    X, y = _data(1)
    model = ml.GradientBoosting(n_estimators=6, max_depth=4, grow_policy="Depthwise", random_state=0).fit(X, y)
    e = ml.TreeExplainer(model)
    _additive(e, X[:8], model.predict(X[:8]))
    with_data = ml.TreeExplainer(model, X[:100])
    _additive(with_data, X[:8], model.predict(X[:8]))


def test_multiclass_has_an_output_axis():
    X, _ = _data(2, rows=300, cols=3)
    c = (X[:, 0] * 3).astype(np.int64)
    model = ml.GradientBoosting(n_estimators=4, max_depth=3, loss="MultiClass", random_state=0).fit(X, c)
    e = ml.TreeExplainer(model, X[:80])
    phi = np.asarray(e.shap_values(X[:5]))
    raw = np.asarray(model.predict(X[:5]), dtype=np.float64)
    assert phi.shape == (5, 3, raw.shape[1])
    ev = np.asarray(e.expected_value)
    assert ev.shape == (raw.shape[1],)
    np.testing.assert_allclose(phi.sum(axis=1) + ev, raw, atol=1e-4)
    inter = np.asarray(e.shap_interaction_values(X[:5]))
    assert inter.shape == (5, 3, 3, raw.shape[1])
    np.testing.assert_allclose(inter.sum(axis=2), phi, atol=1e-4)


def test_classifier_adapter_explains_its_decision_function():
    X, y = _data(3)
    labels = (y > np.median(y)).astype(np.int64)
    model = ml.GradientBoostingClassifier(n_estimators=6, max_depth=3, random_state=0).fit(X, labels)
    e = ml.TreeExplainer(model, X[:100])
    _additive(e, X[:6], model.decision_function(X[:6]))
    reg = ml.GradientBoostingRegressor(n_estimators=6, max_depth=3, random_state=0).fit(X, y)
    _additive(ml.TreeExplainer(reg, X[:100]), X[:6], reg.predict(X[:6]))


def test_missing_values_follow_predict():
    X, y = _data(4)
    Xn = X.copy()
    Xn.reshape(-1)[::7] = np.nan  # every column sees NaN in training: nan_mode 'Min' sends it left
    model = ml.GradientBoosting(n_estimators=6, max_depth=4, random_state=0).fit(Xn, y)
    e = ml.TreeExplainer(model, Xn[:100])
    _additive(e, Xn[:10], model.predict(Xn[:10]))
    # a feature that held no NaN in training: under nan_mode 'Min' predict sends a NaN there below every border
    # (AsFalse; 7e5fb2daf8, 2026-11-20, ended the AsIs refusal), and the explainer follows predict: its values add up
    # to predict's margin on those rows, as a query and as background (smoke2-trees-neighbors, 2026-11-30)
    clean = ml.GradientBoosting(n_estimators=4, max_depth=3, random_state=0).fit(X, y)
    ce = ml.TreeExplainer(clean, X[:100])
    bad = X[:3].copy()
    bad[1, 2] = np.nan
    _additive(ce, bad, clean.predict(bad))
    _additive(ml.TreeExplainer(clean, np.concatenate([bad, X[:97]])), bad, clean.predict(bad))
    # nan_mode='Forbidden' keeps the refusal: there the caller said a NaN is an error
    forbidden = ml.GradientBoosting(n_estimators=4, max_depth=3, random_state=0, nan_mode="Forbidden").fit(X, y)
    fe = ml.TreeExplainer(forbidden, X[:100])
    with pytest.raises(ValueError):
        fe.shap_values(bad)
    with pytest.raises(ValueError):
        ml.TreeExplainer(forbidden, bad)


def test_refusals_and_close():
    X, y = _data(5)
    with pytest.raises(RuntimeError):
        ml.TreeExplainer(ml.GradientBoosting(), X[:10])  # not fitted
    model = ml.GradientBoosting(n_estimators=4, max_depth=3, random_state=0).fit(X, y)
    with pytest.raises(ValueError):
        ml.TreeExplainer(model, X[:10, :3])
    e = ml.TreeExplainer(model, X[:50])
    with pytest.raises(ValueError):
        e.shap_values(X[:3, :3])
    e.close()
    with pytest.raises(RuntimeError):
        e.shap_values(X[:3])
    with pytest.raises(RuntimeError):
        e.shap_interaction_values(X[:3])


def test_categorical_model_is_refused():
    rng = np.random.default_rng(6)
    X = np.column_stack([rng.random(300), rng.integers(0, 3, 300)]).astype(np.float32)
    y = (X[:, 0] + X[:, 1]).astype(np.float32)
    model = ml.GradientBoosting(n_estimators=4, max_depth=3, cat_features=[1], random_state=0).fit(X, y)
    with pytest.raises(NotImplementedError):
        ml.TreeExplainer(model, X[:50])

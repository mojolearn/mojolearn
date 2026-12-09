# SPDX-License-Identifier: Apache-2.0
"""RFE, SelectKBest and the mutual-information functions at the Python boundary: what the old package's tests asserted
and no current test does (audit parity-tests E, chunk 4, 2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/
test_native_prep_select_door.py and test_native_prep_no_callbacks.py).

Refusals keep the old package's exception classes and words; a user callable is refused without being called. The
results are checked by exact invariants or by the equality of two public routes (RFE's predict is its estimator_'s
predict on the kept columns; a weighted RFE's predict is the same estimator fitted on the kept columns with the same
weights; SelectKBest(mutual_info_classif).scores_ is mutual_info_classif(X, y)). No reference is computed here.

Independent tests, no shared state (pytest -n <cores>)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data(n=300, d=8, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = (rng.standard_normal((n, d)) + y[:, None] * np.linspace(0, 1.2, d)).astype(np.float32)
    yr = (X[:, 0] * 2 + rng.standard_normal(n)).astype(np.float32)
    return X, y, yr


class LinearDiscriminantAnalysis:
    """A foreign estimator that shares a Mojolearn class's name (the old test used scikit-learn's)."""

    def __init__(self):
        self.calls = []

    def get_params(self, deep=True):
        self.calls.append("get_params")
        return {}

    def fit(self, X, y):
        self.calls.append("fit")
        return self


def test_rfe_refuses_a_foreign_estimator_without_calling_it():
    X, y, _ = _data()
    foreign = LinearDiscriminantAnalysis()
    with pytest.raises(TypeError, match="LinearDiscriminantAnalysis"):
        ml.RFE(foreign).fit(X, y)
    assert foreign.calls == []


def test_rfe_refuses_a_callable_importance_getter_without_calling_it():
    X, y, _ = _data()
    calls = []

    def getter(est):
        calls.append(1)
        return est.coef_

    with pytest.raises(TypeError, match="callable"):
        ml.RFE(ml.LinearDiscriminantAnalysis(), importance_getter=getter).fit(X, y)
    assert calls == []


def test_rfe_parameter_refusals():
    X, y, _ = _data()
    with pytest.raises(ValueError, match="importance_getter must be"):
        ml.RFE(ml.LinearDiscriminantAnalysis(), importance_getter=5).fit(X, y)
    with pytest.raises(ValueError, match="step must be > 0"):
        ml.RFE(ml.LinearDiscriminantAnalysis(), step=0).fit(X, y)
    with pytest.raises(AttributeError):
        ml.RFE(ml.LinearDiscriminantAnalysis()).predict(X)


def test_rfe_refuses_a_keyword_its_estimator_does_not_take():
    X, y, _ = _data(n=150, d=6)
    with pytest.raises(TypeError, match="unexpected keyword argument 'sample_weight'"):
        ml.RFE(ml.LinearDiscriminantAnalysis()).fit(X, y, sample_weight=np.ones(len(y), np.float32))


def test_rfe_over_a_regressor_has_no_predict_proba():
    X, _, _ = _data(n=150, d=6)
    fitted = ml.RFE(ml.Ridge(), n_features_to_select=2).fit(X, X[:, 0])
    with pytest.raises(AttributeError, match="predict_proba"):
        fitted.predict_proba(X)


@pytest.mark.parametrize("kw, kept", [(dict(n_features_to_select=3, step=2), 3),
                                      (dict(n_features_to_select=0.4, step=0.25), 3),
                                      (dict(), 4),
                                      (dict(importance_getter="coef_", n_features_to_select=2), 2)])
def test_rfe_selection_and_its_estimator(kw, kept):
    X, y, _ = _data()
    rfe = ml.RFE(ml.LinearDiscriminantAnalysis(), **kw).fit(X, y)
    support = np.asarray(rfe.support_).astype(bool)
    ranking = np.asarray(rfe.ranking_)
    assert rfe.n_features_ == kept and int(support.sum()) == kept and rfe.n_features_in_ == X.shape[1]
    assert ((ranking == 1) == support).all()
    assert sorted(set(ranking.tolist())) == list(range(1, int(ranking.max()) + 1))
    kept_cols = np.asarray(rfe.transform(X))
    assert kept_cols.tobytes() == np.ascontiguousarray(X[:, support]).astype(kept_cols.dtype).tobytes()
    assert np.asarray(rfe.predict(X)).tobytes() == np.asarray(rfe.estimator_.predict(kept_cols)).tobytes()
    assert np.asarray(rfe.predict_proba(X)).tobytes() == np.asarray(rfe.estimator_.predict_proba(kept_cols)).tobytes()
    assert rfe.score(X, y) == rfe.estimator_.score(kept_cols, y)
    again = ml.RFE(ml.LinearDiscriminantAnalysis(), **kw).fit_transform(X, y)
    assert np.asarray(again).tobytes() == kept_cols.tobytes()


@pytest.mark.parametrize("name, kwargs", [
    ("Ridge", {"alpha": 0.5}), ("BayesianRidge", {"max_iter": 20}),
    ("SVR", {"kernel": "linear", "max_iter": 100}), ("LinearSVR", {"max_iter": 100}),
    ("Lasso", {"alpha": 0.01}), ("ElasticNet", {"alpha": 0.01}),
])
def test_rfe_weighted_fit_is_the_estimators_weighted_fit(name, kwargs):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(48, 4)).astype(np.float32)
    y = (X[:, 0] - 0.7 * X[:, 2] + 0.1 * rng.normal(size=48)).astype(np.float32)
    weights = np.linspace(0.25, 2, len(y), dtype=np.float32)
    cls = getattr(ml, name)
    selector = ml.RFE(cls(**kwargs), n_features_to_select=2).fit(X, y, sample_weight=weights)
    actual = selector.predict(X)
    cols = np.asarray(selector.support_).astype(bool)
    direct = cls(**kwargs).fit(np.ascontiguousarray(X[:, cols]), y, sample_weight=weights)
    assert np.asarray(actual).tobytes() == np.asarray(direct.predict(np.ascontiguousarray(X[:, cols]))).tobytes()


def test_rfe_passes_a_forests_fit_keywords():
    X, y, _ = _data(n=48, d=4)
    selector = ml.RFE(ml.RandomForestClassifier(n_estimators=3, max_depth=3), n_features_to_select=2)
    selector.fit(X, y, sample_weight=np.ones(len(y), np.float32), feature_importances=True)
    assert np.asarray(selector.estimator_.feature_importances_).shape == (2,)


def test_select_kbest_refuses_a_user_score_function_without_calling_it():
    X, y, _ = _data(n=150, d=6)
    calls = []

    def score(X, y):
        calls.append(1)
        return np.ones(X.shape[1])

    with pytest.raises(TypeError, match="a user callable is not supported"):
        ml.SelectKBest(score, k=2).fit(X, y)
    assert calls == []


def test_select_kbest_mutual_info_is_the_function():
    X, y, _ = _data(n=150, d=6)
    sel = ml.SelectKBest(ml.mutual_info_classif, k=3).fit(X, y)
    assert np.asarray(sel.scores_).tobytes() == np.asarray(ml.mutual_info_classif(X, y)).tobytes()


def test_mutual_info_refusals():
    X, y, _ = _data()
    with pytest.raises(NotImplementedError, match="1 <= n_neighbors <= 32"):
        ml.mutual_info_classif(X, y, n_neighbors=33)
    with pytest.raises(ValueError, match="Invalid string value"):
        ml.mutual_info_classif(X, y, discrete_features="some")
    with pytest.raises(ValueError, match="mask has 3 entries"):
        ml.mutual_info_classif(X, y, discrete_features=[True, False, True])
    with pytest.raises(IndexError, match="out of bounds for 8 features"):
        ml.mutual_info_classif(X, y, discrete_features=[8])
    with pytest.raises(ValueError, match="a bool mask or indices"):
        ml.mutual_info_classif(X, y, discrete_features=[1.5])
    with pytest.raises(ValueError, match="different numbers of rows"):
        ml.mutual_info_regression(X, y[:10].astype(np.float32))


def test_mutual_info_regression_refuses_a_continuous_column_declared_discrete():
    X, _, yr = _data()
    with pytest.raises(ValueError, match="discrete feature 0 has one sample per value"):
        ml.mutual_info_regression(X, yr, discrete_features=True, n_neighbors=4)

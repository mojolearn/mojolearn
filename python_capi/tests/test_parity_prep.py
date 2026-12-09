# SPDX-License-Identifier: Apache-2.0
"""Callback refusals and API shape of the preprocessing and meta classes at the Python boundary: what the old package's
tests asserted and no current test does (audit parity-tests E, chunk 4, 2026-12-09; from e8b04101e1^
bindings/mojolearn/tests/test_native_prep_no_callbacks.py and test_native_prep_scores_door.py).

A Python callable or an object posing as a Mojolearn estimator is refused and never called; the four SimpleImputer
strategies with add_indicator fit and transform; the classifiers have no fit_transform (scikit-learn's classifiers are
not transformers); the meta-estimators fit, predict and score with Mojolearn members and a Mojolearn splitter.

Independent tests, no shared state (pytest -n <cores>)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _gaps(seed, n=120, d=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    X[:, 1] += X[:, 0]
    X[rng.random((n, d)) < 0.15] = np.nan
    return X


def _classes(seed=0, n=150, d=6):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = (rng.standard_normal((n, d)) + y[:, None] * np.linspace(0, 1.2, d)).astype(np.float32)
    return X, y


def test_simple_imputer_refuses_a_strategy_callable_without_calling_it():
    calls = []

    def strategy(column):
        calls.append(1)
        return 0.0

    with pytest.raises(ValueError, match="is not valid"):
        ml.SimpleImputer(strategy=strategy).fit(_gaps(0))
    assert calls == []


@pytest.mark.parametrize("name", ["mean", "median", "most_frequent", "constant"])
def test_simple_imputer_strategies_with_indicator(name):
    X, Xh = _gaps(1), _gaps(2)
    imp = ml.SimpleImputer(strategy=name, add_indicator=True).fit(X)
    out = np.asarray(imp.transform(Xh))
    missing = [j for j in range(X.shape[1]) if np.isnan(X[:, j]).any()]
    assert out.shape == (Xh.shape[0], Xh.shape[1] + len(missing))
    assert not np.isnan(out[:, :Xh.shape[1]]).any()
    seen = ~np.isnan(Xh)
    assert out[:, :Xh.shape[1]][seen].tobytes() == Xh[seen].astype(out.dtype).tobytes()
    ind = out[:, Xh.shape[1]:]
    assert ind.tobytes() == np.isnan(Xh[:, missing]).astype(ind.dtype).tobytes()


@pytest.mark.parametrize("name", ["GaussianNB", "MultinomialNB", "BernoulliNB", "ComplementNB", "CategoricalNB",
                                  "QuadraticDiscriminantAnalysis"])
def test_classifiers_have_no_fit_transform(name):
    cls = getattr(ml, name)
    assert not hasattr(cls, "fit_transform")
    assert not hasattr(cls(), "fit_transform")


@pytest.mark.parametrize("name", [
    "VotingRegressor", "VotingClassifier", "StackingRegressor", "StackingClassifier",
    "MultiOutputRegressor", "MultiOutputClassifier", "OneVsRestClassifier", "CalibratedClassifierCV",
])
def test_meta_estimators_with_mojolearn_members_and_splitter(name):
    X, labels = _classes(seed=17, n=48, d=4)
    y = (X[:, 0] - 0.25 * X[:, 1]).astype(np.float32)
    cv = ml.KFold(2, shuffle=True, random_state=1)
    if name in ("VotingRegressor", "StackingRegressor"):
        members = [("ridge", ml.Ridge()), ("bayes", ml.BayesianRidge(max_iter=20))]
        estimator = ml.VotingRegressor(members) if name == "VotingRegressor" else ml.StackingRegressor(members, cv=cv)
    elif name in ("VotingClassifier", "StackingClassifier"):
        members = [("logistic", ml.LogisticRegression(max_iter=30)), ("bayes", ml.GaussianNB())]
        estimator = (ml.VotingClassifier(members, voting="soft") if name == "VotingClassifier"
                     else ml.StackingClassifier(members, cv=cv))
        y = labels
    elif name == "MultiOutputRegressor":
        estimator, y = ml.MultiOutputRegressor(ml.Ridge()), np.column_stack([y, -y])
    elif name == "MultiOutputClassifier":
        estimator, y = ml.MultiOutputClassifier(ml.LogisticRegression(max_iter=30)), np.column_stack([labels, labels % 2])
    elif name == "OneVsRestClassifier":
        estimator, y = ml.OneVsRestClassifier(ml.LogisticRegression(max_iter=30)), labels
    else:
        estimator, y = ml.CalibratedClassifierCV(cv=cv), labels
    estimator.fit(X, y)
    output = estimator.predict(X)
    score = estimator.score(X, y)
    assert np.asarray(output).shape == np.asarray(y).shape
    assert np.isfinite(float(score))


def test_meta_estimator_refuses_a_spoofed_member_without_calling_it():
    calls = []

    class Fake:
        __module__ = "mojolearn"

        def get_params(self, **kwargs):
            calls.append("params")
            return {}

        def fit(self, *args, **kwargs):
            calls.append("fit")
            return self

        def predict(self, *args):
            calls.append("predict")
            return []

        def __repr__(self):
            calls.append("repr")
            return "Fake"

    X, labels = _classes(n=24, d=3)
    with pytest.raises(TypeError):
        ml.VotingRegressor([("fake", Fake())]).fit(X, labels.astype(np.float32))
    assert calls == []

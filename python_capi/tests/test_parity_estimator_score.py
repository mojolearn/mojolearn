# SPDX-License-Identifier: Apache-2.0
"""`score` at the Python boundary for the estimators whose score path the old package's tests
bindings/mojolearn/tests/test_estimator_score_coverage_p1.py and test_estimator_score_p2.py (last at e8b04101e1^)
covered, and no current file did (audit parity-tests E, chunk 8): a classifier's score is the accuracy of its own
predict, a regressor's the R^2 of its own predict; score refuses an unfitted model (NotFittedError), a y of another
length and another feature count (ValueError "features"); RidgeCV's alpha grid and its fit refusals; StackingRegressor's
fit_transform is its members' predictions, and n_jobs does not change it.

The reference side of each score is the library's own metric function (ml.metrics.accuracy_score, ml.metrics.r2_score)
on the estimator's own predictions: two routes of the core compared, no NumPy or scikit-learn math. PARALLEL PLAN:
every test is independent (`pytest -n <cores>`)."""
import warnings

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_rng = np.random.default_rng(0)
_N = 60
X = _rng.normal(size=(_N, 4)).astype(np.float32)
_W = np.array([1.0, -2.0, 0.5, 0.0], np.float32)
Y_REG = (X @ _W + 0.1 * _rng.normal(size=_N)).astype(np.float32)
Y_POS = (np.exp(0.15 * (X @ _W)) + 0.1).astype(np.float32)
Y_BIN = (X[:, 0] + 0.3 * _rng.normal(size=_N) > 0).astype(np.int32)
X_BOOL = (X > 0).astype(np.float32)
X_CAT = _rng.integers(0, 3, (_N, 4)).astype(np.float32)
Y_CAT = ((X_CAT[:, 0] + (_rng.random(_N) < 0.2)) % 3).astype(np.int32)
Y_SEMI = Y_BIN.copy()
Y_SEMI[::3] = -1
X_OUT = X.copy()
X_OUT[:3] += 8
Y_OUT = np.ones(_N, np.int32)
Y_OUT[:3] = -1
X_1D = _rng.random(_N).astype(np.float32)
Y_1D = (X_1D + 0.1 * _rng.normal(size=_N)).astype(np.float32)

REG, CLF = "regressor", "classifier"
# (estimator name, init kwargs, X, y for fit (None: unsupervised), y for score, kind)
CASES = [
    pytest.param("EllipticEnvelope", dict(random_state=0), X_OUT, None, Y_OUT, CLF, id="EllipticEnvelope"),
    pytest.param("ARDRegression", {}, X, Y_REG, Y_REG, REG, id="ARDRegression"),
    pytest.param("BayesianRidge", {}, X, Y_REG, Y_REG, REG, id="BayesianRidge"),
    pytest.param("GammaRegressor", {}, X, Y_POS, Y_POS, REG, id="GammaRegressor"),
    pytest.param("PoissonRegressor", {}, X, Y_POS, Y_POS, REG, id="PoissonRegressor"),
    pytest.param("TweedieRegressor", dict(power=1.5), X, Y_POS, Y_POS, REG, id="TweedieRegressor"),
    pytest.param("IsotonicRegression", {}, X_1D, Y_1D, Y_1D, REG, id="IsotonicRegression"),
    pytest.param("Lars", {}, X, Y_REG, Y_REG, REG, id="Lars"),
    pytest.param("LassoLars", dict(alpha=0.01), X, Y_REG, Y_REG, REG, id="LassoLars"),
    pytest.param("LogisticRegressionCV", dict(cv=3), X, Y_BIN, Y_BIN, CLF, id="LogisticRegressionCV"),
    pytest.param("PassiveAggressiveClassifier", dict(random_state=0), X, Y_BIN, Y_BIN, CLF,
                 id="PassiveAggressiveClassifier"),
    pytest.param("PassiveAggressiveRegressor", dict(random_state=0), X, Y_REG, Y_REG, REG,
                 id="PassiveAggressiveRegressor"),
    pytest.param("Perceptron", dict(random_state=0), X, Y_BIN, Y_BIN, CLF, id="Perceptron"),
    pytest.param("QuantileRegressor", dict(alpha=0.0), X, Y_REG, Y_REG, REG, id="QuantileRegressor"),
    pytest.param("RidgeCV", {}, X, Y_REG, Y_REG, REG, id="RidgeCV"),
    pytest.param("RidgeClassifier", {}, X, Y_BIN, Y_BIN, CLF, id="RidgeClassifier"),
    pytest.param("SGDClassifier", dict(random_state=0), X, Y_BIN, Y_BIN, CLF, id="SGDClassifier"),
    pytest.param("SGDRegressor", dict(random_state=0), X, Y_REG, Y_REG, REG, id="SGDRegressor"),
    pytest.param("LabelPropagation", {}, X, Y_SEMI, Y_BIN, CLF, id="LabelPropagation"),
    pytest.param("LabelSpreading", {}, X, Y_SEMI, Y_BIN, CLF, id="LabelSpreading"),
    pytest.param("NearestCentroid", {}, X, Y_BIN, Y_BIN, CLF, id="NearestCentroid"),
    pytest.param("SVGP", dict(n_inducing=8), X, Y_REG, Y_REG, REG, id="SVGP"),
    pytest.param("BernoulliNB", {}, X_BOOL, Y_BIN, Y_BIN, CLF, id="BernoulliNB"),
    pytest.param("CategoricalNB", {}, X_CAT, Y_CAT, Y_CAT, CLF, id="CategoricalNB"),
    pytest.param("ComplementNB", {}, X_CAT, Y_CAT, Y_CAT, CLF, id="ComplementNB"),
]
ARGS = "name,kw,Xf,yf,ys,kind"


def _fitted(name, kw, Xf, yf):
    model = getattr(ml, name)(**kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(Xf) if yf is None else model.fit(Xf, yf)


def _metric(kind, y, pred):
    if kind == CLF:
        return float(ml.metrics.accuracy_score(y, pred))
    return float(ml.metrics.r2_score(np.asarray(y, np.float32), np.asarray(pred, np.float32).reshape(-1)))


@pytest.mark.parametrize(ARGS, CASES)
def test_score_matches_own_predictions(name, kw, Xf, yf, ys, kind):
    model = _fitted(name, kw, Xf, yf)
    got = model.score(Xf, ys)
    assert isinstance(float(got), float)
    assert got == pytest.approx(_metric(kind, ys, model.predict(Xf)), rel=1e-4, abs=1e-5)
    # small, separable problems: every model learns something
    assert got > (0.5 if kind == CLF else 0.3)


@pytest.mark.parametrize(ARGS, CASES)
def test_score_refuses_unfitted_model(name, kw, Xf, yf, ys, kind):
    with pytest.raises(ml.NotFittedError):
        getattr(ml, name)(**kw).score(Xf, ys)


@pytest.mark.parametrize(ARGS, CASES)
def test_score_refuses_short_labels(name, kw, Xf, yf, ys, kind):
    model = _fitted(name, kw, Xf, yf)
    with pytest.raises(ValueError):
        model.score(Xf, ys[:-1])


@pytest.mark.parametrize(ARGS, [c for c in CASES if c.values[2].ndim == 2])
def test_score_refuses_other_feature_count(name, kw, Xf, yf, ys, kind):
    model = _fitted(name, kw, Xf, yf)
    with pytest.raises(ValueError, match="features"):
        model.score(Xf[:, :3], ys)


def test_ridgecv_fit_selects_alpha_from_grid():
    model = ml.RidgeCV(alphas=[0.1, 1.0, 10.0]).fit(X, Y_REG)
    assert float(model.alpha_) == pytest.approx(0.1)
    assert np.all(np.abs(np.asarray(model.coef_, np.float64) - _W) <= 0.05)


@pytest.mark.parametrize("kw,args", [
    pytest.param(dict(alphas=[-1.0]), (X, Y_REG), id="negative-alpha"),
    pytest.param(dict(alphas=[]), (X, Y_REG), id="empty-alphas"),
    pytest.param({}, (X, Y_REG[:-1]), id="short-y"),
    pytest.param({}, (X[:, :, None], Y_REG), id="3d-X"),
])
def test_ridgecv_fit_refuses_bad_input(kw, args):
    with pytest.raises(ValueError):
        ml.RidgeCV(**kw).fit(*args)


# ---- part 2: ensembles, neighbors, kernels, linear SVMs, MLPs and recurrent estimators

def _cls_data(n=60, d=4, seed=0):
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(np.int64)
    return (rng.standard_normal((n, d)) + y[:, None] * 2.0).astype(np.float32), y


def _reg_data(n=60, d=4, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    return x, (x[:, 0] * 2 - x[:, 1] + 0.1 * rng.standard_normal(n)).astype(np.float32)


def _seq_data(n=32, t=4, d=3, seed=2):
    x = np.random.default_rng(seed).standard_normal((n, t, d)).astype(np.float32)
    return x, (x[:, -1, 0] + 0.5 * x[:, -2, 1]).astype(np.float32)


CLASSIFIERS = {
    "AdaBoostClassifier": lambda: ml.AdaBoostClassifier(ml.DecisionTreeClassifier(max_depth=2), n_estimators=3,
                                                        random_state=0),
    "BaggingClassifier": lambda: ml.BaggingClassifier(ml.DecisionTreeClassifier(max_depth=4), n_estimators=3,
                                                      random_state=0),
    "DARTClassifier": lambda: ml.DARTClassifier(n_estimators=4, random_state=0),
    "ExtraTreesClassifier": lambda: ml.ExtraTreesClassifier(n_estimators=4, random_state=7),
    "RandomForestClassifier": lambda: ml.RandomForestClassifier(n_estimators=4, max_depth=5, random_state=7),
    "KNeighborsClassifier": lambda: ml.KNeighborsClassifier(n_neighbors=3),
    "LinearSVC": lambda: ml.LinearSVC(max_iter=200),
    "MLPClassifier": lambda: ml.MLPClassifier(hidden_layer_sizes=(5,), max_iter=5, random_state=0),
}

REGRESSORS = {
    "AdaBoostRegressor": lambda: ml.AdaBoostRegressor(ml.DecisionTreeRegressor(max_depth=3), n_estimators=3,
                                                      random_state=0),
    "BaggingRegressor": lambda: ml.BaggingRegressor(ml.DecisionTreeRegressor(max_depth=4), n_estimators=3,
                                                    random_state=0),
    "DARTRegressor": lambda: ml.DARTRegressor(n_estimators=4, num_leaves=15, max_depth=5, min_child_samples=5,
                                              random_state=0),
    "ExtraTreesRegressor": lambda: ml.ExtraTreesRegressor(n_estimators=4, random_state=7),
    "RandomForestRegressor": lambda: ml.RandomForestRegressor(n_estimators=4, max_depth=5, random_state=7),
    "KNeighborsRegressor": lambda: ml.KNeighborsRegressor(n_neighbors=3),
    "KernelRidge": lambda: ml.KernelRidge(alpha=1.0),
    "GaussianProcessRegressor": lambda: ml.GaussianProcessRegressor(),
    "ElasticNet": lambda: ml.ElasticNet(alpha=0.01, max_iter=50),
    "Lasso": lambda: ml.Lasso(alpha=0.01, max_iter=50),
    "QNRegressor": lambda: ml.QNRegressor(l2_strength=0.5),
    "LinearSVR": lambda: ml.LinearSVR(C=4.0, epsilon=0.05),
    "MLPRegressor": lambda: ml.MLPRegressor(hidden_layer_sizes=(5,), max_iter=5, random_state=0),
}

SEQ_CLASSIFIERS = {
    "LSTMClassifier": lambda: ml.LSTMClassifier(hidden_size=4, batch_size=16, max_epochs=2),
    "GRUClassifier": lambda: ml.GRUClassifier(hidden_size=4, batch_size=16, max_epochs=2),
    "RNNClassifier": lambda: ml.RNNClassifier(hidden_size=4, batch_size=16, max_epochs=2),
}

SEQ_REGRESSORS = {
    "LSTMRegressor": lambda: ml.LSTMRegressor(hidden_size=4, batch_size=16, max_epochs=2),
    "GRURegressor": lambda: ml.GRURegressor(hidden_size=4, batch_size=16, max_epochs=2),
    "RNNRegressor": lambda: ml.RNNRegressor(hidden_size=4, batch_size=16, max_epochs=2),
}


def _check_classifier_score(model, x, y):
    pred = np.asarray(model.predict(x)).reshape(-1)
    assert model.score(x, y) == pytest.approx(_metric(CLF, y, pred), abs=1e-6)
    with pytest.raises(ValueError):
        model.score(x, y[:-1])


def _check_regressor_score(model, x, y):
    assert model.score(x, y) == pytest.approx(_metric(REG, y, model.predict(x)), abs=1e-3)
    with pytest.raises(ValueError):
        model.score(x, y[:-1])


@pytest.mark.parametrize("name", sorted(CLASSIFIERS))
def test_classifier_score_matches_its_predictions_and_refuses_short_y(name):
    x, y = _cls_data()
    _check_classifier_score(CLASSIFIERS[name]().fit(x, y), x, y)


@pytest.mark.parametrize("name", sorted(REGRESSORS))
def test_regressor_score_is_r2_of_its_predictions_and_refuses_short_y(name):
    x, y = _reg_data()
    _check_regressor_score(REGRESSORS[name]().fit(x, y), x, y)


@pytest.mark.parametrize("name", sorted(SEQ_CLASSIFIERS))
def test_recurrent_classifier_score(name):
    x, y = _seq_data()
    yc = (y > 0).astype(np.int64)
    _check_classifier_score(SEQ_CLASSIFIERS[name]().fit(x, yc), x, yc)


@pytest.mark.parametrize("name", sorted(SEQ_REGRESSORS))
def test_recurrent_regressor_score(name):
    x, y = _seq_data()
    _check_regressor_score(SEQ_REGRESSORS[name]().fit(x, y), x, y)


def test_stacking_regressor_fit_transform_stacks_member_predictions():
    x, y = _reg_data()
    m = ml.StackingRegressor([("a", ml.DecisionTreeRegressor(max_depth=3)),
                              ("b", ml.DecisionTreeRegressor(max_depth=5))],
                             final_estimator=ml.DecisionTreeRegressor(max_depth=3), cv=3)
    z = np.asarray(m.fit_transform(x, y))
    assert z.shape == (len(x), 2)
    for j, member in enumerate(m.estimators_):
        assert np.all(np.abs(z[:, j] - np.asarray(member.predict(x), np.float64).reshape(-1))
                      <= 1e-6 + 1e-6 * np.abs(z[:, j]))
    assert z.tobytes() == np.asarray(m.transform(x)).tobytes()
    with pytest.raises(ValueError):
        m.transform(x[:, :2])


def test_stacking_regressor_fit_transform_parallel_jobs_match_serial():
    x, y = _reg_data()
    members = lambda: [("a", ml.DecisionTreeRegressor(max_depth=3))]  # noqa: E731
    assert (np.asarray(ml.StackingRegressor(members(), n_jobs=2).fit_transform(x, y)).tobytes()
            == np.asarray(ml.StackingRegressor(members()).fit_transform(x, y)).tobytes())

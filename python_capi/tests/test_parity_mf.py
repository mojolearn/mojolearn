# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 4): the meta-estimator member fits (lanes mf-*, 2026-11-23) the old Python tests checked end
to end and no current file checks, through the public estimators of the package under test (`mojolearn_capi`, the
installed `mojolearn` when MOJOLEARN_LIB_DIR is unset).

The native checks src/checks/native_tests/mf_*.mojo hold each lane's typed pieces (a member's words, a scorer row, a
draw); their docstrings leave the end-to-end fits to these Python tests (mf_nbr6_decomp_manifold.mojo,
mf_rfe7_sources.mojo, mf_gbdt5_rfe_extras.mojo, mf_del8_unit_classes.mojo). Ported from bindings/mojolearn/tests at
e8b04101e1^: test_mf_del8_refusals.py, test_mf_door7_shap_members.py, test_mf_ens6_members.py,
test_mf_ens6b_refusals.py, test_mf_fitadm7_metric_rows.py, test_mf_iterimp7_members.py, test_mf_lin6_members.py,
test_mf_nbr6_members.py, test_mf_r9d_scorer_rows.py, test_mf_rfe6_members.py, test_mf_rfe7_members.py,
test_mf_rows8b_search_rows.py, test_mf_rows8c_search_rows.py, test_mf_rows8d_search_rows.py,
test_rfe_gbdt_fit_params.py.

What is checked is an invariant between two public calls of the package (a search's refit member against the
estimator's own fit on the same rows; a search's split score against the scorer called on the fold's own fit; an
explainer's values against the model's own output; RFE's ranking against its elimination written out over the
estimator's own fitted attribute), or the refusal words the old test asserted. No reference value is computed with
scikit-learn. The private attributes the old tests also compared (`_grouping`, `_alpha`, `_C`, `_knn`,
`_transform_config`, `_keep`, `_bounds_k`) are not part of the public surface and are not read here.

PARALLEL PLAN: every test is independent (own estimators, own inputs, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import copy
import pickle
import warnings

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _generated_estimators as gen  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

MS = ml.model_selection
METRICS = ml.metrics


def need(name):
    cls = getattr(gen, name, None)
    if cls is None:
        pytest.skip("%s is not offered at this schema" % name)
    return cls


def refused(call, words, kind=Exception):
    with pytest.raises(kind) as info:
        call()
    text = rt.core_text(info.value)
    assert words in text, text
    return info.value


def same(a, b, what=""):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=what)


def _member(est, X, y=None, scoring=None, error_score=np.nan):
    """The refit estimator of a one-split, one-point search (train = test = every row): the member route."""
    every = np.arange(len(X))
    params = est.get_params(deep=False)
    name = sorted(params)[0]
    if scoring is None and getattr(est, "score", None) is None:
        scoring = "r2"
    search = need("GridSearchCV")(est, {name: [params[name]]}, cv=[(every, every)], scoring=scoring, refit=True,
                                  error_score=error_score)
    search.fit(X, y)
    return search.best_estimator_


def _same_attrs(member, own, names):
    for name in names:
        same(getattr(member, name), getattr(own, name), name)


# ---- old test_mf_del8_refusals.py


def _imbalanced(n=60, d=4, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = np.zeros(n, dtype=np.int64)
    y[:3] = 2  # three rows of class 2: small draws often lack it
    y[3:20] = 1
    X[:, 0] += y
    return X, y


@pytest.mark.parametrize("max_features", [3, 1.0])
def test_bagging_members_hold_every_class(max_features):
    # scikit-learn 1.9.1 _bagging.py:164-172: a weight-taking member is fitted on the whole y with the draw's counts
    X, y = _imbalanced()
    m = need("BaggingClassifier")(need("DecisionTreeClassifier")(random_state=0), n_estimators=12, max_samples=6,
                                  max_features=max_features, bootstrap=True, random_state=0).fit(X, y)
    for est in m.estimators_:
        assert np.asarray(est.classes_).tolist() == [0, 1, 2]
    proba = np.asarray(m.predict_proba(X))
    assert proba.shape == (len(y), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert set(np.unique(np.asarray(m.predict(X))).tolist()) <= {0, 1, 2}


def test_bagging_weighted_without_bootstrap_warns():
    X, y = _imbalanced()
    with pytest.warns(UserWarning, match=r"When fitting BaggingClassifier with sample_weight it is recommended to "
                                         r"use bootstrap=True, got False\."):
        need("BaggingClassifier")(need("DecisionTreeClassifier")(random_state=0), n_estimators=3, max_samples=0.5,
                                  bootstrap=False, random_state=0).fit(X, y, sample_weight=np.ones(len(y)))


def test_bagging_nonfinite_x_is_the_forest_words():
    X, y = _imbalanced()
    X[5, 1] = np.nan
    refused(lambda: need("BaggingClassifier")(need("DecisionTreeClassifier")(), n_estimators=3,
                                              random_state=0).fit(X, y), "contains NaN or infinity")


def _voting_data(seed, n=30):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)).astype(np.float32), rng.normal(size=n).astype(np.float32)


def test_voting_regressor_nonfinite_x_is_refused_before_any_fit():
    X, y = _voting_data(0)
    X[2, 0] = np.inf
    m = need("VotingRegressor")([("t", need("DecisionTreeRegressor")(random_state=0)),
                                 ("u", need("DecisionTreeRegressor")(random_state=1))])
    refused(lambda: m.fit(X, y), "Input X contains NaN or infinity")
    with pytest.raises(Exception):  # not fitted: no member was fitted
        m.predict(X)


def test_voting_regressor_inconsistent_lengths_are_sklearns_words():
    X, y = _voting_data(1)
    m = need("VotingRegressor")([("t", need("DecisionTreeRegressor")(random_state=0))])
    refused(lambda: m.fit(X, y[:-1]), "inconsistent numbers of samples: [30, 29]", ValueError)


def test_voting_regressor_nonfinite_y_is_refused():
    X, y = _voting_data(2)
    y[4] = np.nan
    m = need("VotingRegressor")([("t", need("DecisionTreeRegressor")(random_state=0))])
    refused(lambda: m.fit(X, y), "Input y contains NaN or infinity")


def test_calibrated_over_a_served_base_calibrates():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(90, 4)).astype(np.float32)
    y = (np.arange(90) % 3).astype(np.int64)
    X[:, 0] += y
    m = need("CalibratedClassifierCV")(need("LogisticRegression")(), cv=3).fit(X, y)
    proba = np.asarray(m.predict_proba(X))
    assert proba.shape == (90, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


# ---- old test_mf_door7_shap_members.py


def _clf(n_classes=2, seed=0, n=300, d=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    score = X[:, 0] + 0.7 * X[:, 1] - 0.5 * X[:, 2]
    if n_classes == 2:
        y = (score > 0).astype(np.int64)
    else:
        y = np.digitize(score, [-0.5, 0.5]).astype(np.int64)
    return X, y


def _search_lr(cv=3):
    return need("GridSearchCV")(need("LogisticRegression")(), {"C": [0.1, 1.0]}, cv=cv)


_SHAP_MODELS = {
    "vote_calibrated_nb": lambda: need("VotingClassifier")(
        [("lr", need("LogisticRegression")()), ("cal", need("CalibratedClassifierCV")(need("GaussianNB")(), cv=3))],
        voting="soft"),
    "vote_calibrated_lda": lambda: need("VotingClassifier")(
        [("cal", need("CalibratedClassifierCV")(need("LinearDiscriminantAnalysis")(), cv=3)),
         ("nb", need("GaussianNB")())], voting="soft"),
    "vote_search": lambda: need("VotingClassifier")([("search", _search_lr()), ("nb", need("GaussianNB")())],
                                                    voting="soft"),
    "vote_search_shuffle": lambda: need("VotingClassifier")(
        [("search", _search_lr(need("ShuffleSplit")(n_splits=3, test_size=0.25, random_state=0))),
         ("nb", need("GaussianNB")())], voting="soft"),
    "stack_search": lambda: need("StackingClassifier")([("search", _search_lr()), ("nb", need("GaussianNB")())],
                                                       cv=3),
    "vote_stack_kfold": lambda: need("VotingClassifier")(
        [("stack", need("StackingClassifier")([("lr", need("LogisticRegression")()), ("nb", need("GaussianNB")())],
                                              cv=need("KFold")(n_splits=3))),
         ("nb", need("GaussianNB")())], voting="soft"),
}


@pytest.mark.parametrize("name", sorted(_SHAP_MODELS))
@pytest.mark.parametrize("n_classes", [2, 3])
def test_member_served_classifier_is_additive(name, n_classes):
    X, y = _clf(n_classes)
    m = _SHAP_MODELS[name]().fit(X, y)
    bg, rows = X[:12], X[200:205]
    want = np.asarray(m.predict_proba(rows), dtype=np.float64)
    ke = need("KernelExplainer")(m, bg)
    phi = np.asarray(ke.shap_values(rows))
    assert phi.shape == (5, 4, n_classes)
    np.testing.assert_allclose(phi.sum(1) + np.asarray(ke.expected_value), want, atol=1e-5)
    pe = need("PermutationExplainer")(m, bg, random_state=0)
    pp = np.asarray(pe.shap_values(rows, npermutations=10))
    np.testing.assert_allclose(pp.sum(1) + np.asarray(pe.expected_value), want, atol=1e-5)


def test_member_served_regressor_search_is_additive():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4)).astype(np.float32)
    y = (X @ np.asarray([1.0, -2.0, 0.5, 0.0], dtype=np.float32) + 0.1 * rng.normal(size=300)).astype(np.float32)
    m = need("VotingRegressor")([("search", need("GridSearchCV")(need("Ridge")(), {"alpha": [0.1, 1.0]}, cv=3)),
                                 ("lin", need("LinearRegression")())]).fit(X, y)
    bg, rows = X[:12], X[200:205]
    ke = need("KernelExplainer")(m, bg)
    phi = np.asarray(ke.shap_values(rows))
    want = np.asarray(m.predict(rows), dtype=np.float64).reshape(-1)
    np.testing.assert_allclose(phi.sum(1) + np.asarray(ke.expected_value), want, rtol=1e-6, atol=1e-4)


def test_member_served_expected_value_is_the_background_mean():
    X, y = _clf(3)
    m = _SHAP_MODELS["vote_calibrated_nb"]().fit(X, y)
    bg = X[:12]
    ke = need("KernelExplainer")(m, bg)
    want = np.asarray(m.predict_proba(bg), dtype=np.float64).mean(0)
    np.testing.assert_allclose(np.asarray(ke.expected_value), want, atol=1e-6)


# ---- old test_mf_ens6_members.py


def _sequences():
    x = np.arange(48, dtype=np.float32).reshape(8, 3, 2) / 48
    return x, x[:, -1, 0].copy()


def test_recurrent_builtin_schedule_member_equals_own_fit():
    x, y = _sequences()

    def make():
        return need("RNNRegressor")(hidden_size=4, max_epochs=2, batch_size=4, random_state=7,
                                    lr_schedule=need("StepLR")(0.01, step_size=2, gamma=0.5),
                                    numeric_mode="identical")

    own = make().fit(x, y)
    member = _member(make(), x, y, scoring="r2")
    _same_attrs(member, own, ["params_", "loss_curve_"])
    same(member.predict(x), own.predict(x), "predict")


def test_recurrent_callable_schedule_refused_natively():
    x, y = _sequences()
    est = need("RNNRegressor")(hidden_size=4, max_epochs=1, batch_size=4, random_state=7)
    est.lr_schedule = lambda t: 0.01
    refused(lambda: _member(est, x, y, scoring="r2", error_score="raise"), "built-in native schedule", TypeError)


def test_quantile_subsample_below_one_is_sklearns_refusal():
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    refused(lambda: need("QuantileTransformer")(n_quantiles=5, subsample=0).fit(X),
            "The 'subsample' parameter of QuantileTransformer must be an int in the range [1, inf) or None. "
            "Got 0 instead.", ValueError)


def test_kbins_subsample_and_random_state():
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    refused(lambda: need("KBinsDiscretizer")(n_bins=3, subsample=2.5).fit(X),
            "The 'subsample' parameter of KBinsDiscretizer must be an int", ValueError)
    refused(lambda: need("KBinsDiscretizer")(n_bins=3, subsample=10, random_state=1.5).fit(X),
            "The 'random_state' parameter of KBinsDiscretizer", ValueError)
    # a RandomState is read only when the rows are drawn: no draw, a fit; a draw, the words
    rng = np.random.RandomState(0)
    need("KBinsDiscretizer")(n_bins=3, subsample=100, random_state=rng).fit(X)
    refused(lambda: need("KBinsDiscretizer")(n_bins=3, subsample=10, random_state=rng).fit(X),
            "pass an integer random_state", TypeError)


def test_calibrated_label_propagation_binary_marker_is_sklearns_failure():
    X = np.arange(40, dtype=np.float32).reshape(20, 2) / 40
    y = np.where(np.arange(20) % 2 == 0, 1, -1)
    est = need("CalibratedClassifierCV")(need("LabelPropagation")(), ensemble=False, cv=2)
    refused(lambda: est.fit(X, y), "index 1 is out of bounds for axis 1 with size 1", IndexError)


# ---- old test_mf_ens6b_refusals.py


def _small():
    X = np.array([[0.0, 0.1], [0.2, 0.0], [1.0, 1.1], [1.2, 0.9], [2.0, 2.1], [2.2, 1.9],
                  [0.1, 0.3], [1.1, 1.0], [2.1, 2.0], [0.3, 0.2]], dtype=np.float32)
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0], dtype=np.int32)
    return X, y


def _grid(**kw):
    return need("GridSearchCV")(need("LogisticRegression")(max_iter=50), {"C": [1.0, 0.5]}, **kw)


def test_numpy_integer_cv_scores_as_its_int():
    X, y = _small()
    want = _grid(cv=2).fit(X, y).cv_results_["mean_test_score"]
    got = _grid(cv=np.int64(2)).fit(X, y).cv_results_["mean_test_score"]
    same(got, want)


def test_numpy_integer_cv_below_two_is_kfolds_refusal():
    X, y = _small()
    refused(lambda: _grid(cv=np.int64(1)).fit(X, y), "got n_splits=1.", ValueError)


# ---- old test_mf_fitadm7_metric_rows.py


def _three_classes():
    X = np.array([[0.0, 0.1], [0.2, 0.0], [1.0, 1.1], [1.2, 0.9], [2.0, 2.1], [2.2, 1.9],
                  [0.1, 0.3], [1.1, 1.0], [2.1, 2.0], [0.3, 0.2], [1.3, 1.2], [2.3, 2.2]], dtype=np.float32)
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int32)
    return X, y


def test_calibrated_over_search_with_metric_row_fits():
    X, y = _three_classes()
    search = need("GridSearchCV")(need("LogisticRegression")(max_iter=50), {"C": [0.5, 1.0]}, cv=2,
                                  scoring=ml.make_scorer(METRICS.zero_one_loss, greater_is_better=False))
    cal = need("CalibratedClassifierCV")(search, cv=2).fit(X, y)
    proba = np.asarray(cal.predict_proba(X))
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_stacking_unknown_stack_method_is_the_doors_words():
    X, y = _three_classes()
    refused(lambda: need("StackingClassifier")([("lr", need("LogisticRegression")(max_iter=50))],
                                               stack_method="bogus").fit(X, y),
            "stack_method must be auto, predict_proba, decision_function or predict")


# ---- old test_mf_iterimp7_members.py


def _labels(seed=0, n=240, d=4, low=-1, high=3):
    rng = np.random.default_rng(seed)
    base = rng.integers(low, high, n)
    X = np.stack([np.clip(base + ((j * 7 + rng.integers(0, 2, n)) % 2), low, high - 1) for j in range(d)],
                 axis=1).astype(np.float32)
    X[rng.random((n, d)) < 0.25] = np.nan
    return X


def _by_hand(imputer, X):
    """The fitted imputer's rounds redone with each step's own estimator through its public fit and predict (one
    fresh estimator per step, as scikit-learn clones), in the fitted order, from the initial imputation. Every
    column of these inputs has observed values (none is dropped) and min_value / max_value are the defaults (no
    clip)."""
    mask = np.isnan(np.asarray(X, dtype=np.float32))
    xt = np.asarray(imputer.initial_imputer_.transform(X), dtype=np.float32).copy()
    for j, nbl, fitted in imputer.imputation_sequence_:
        nbl = list(nbl)
        miss = mask[:, j]
        est = type(fitted)(**fitted.get_params(deep=False))
        est.fit(xt[~miss][:, nbl], xt[~miss, j])
        if miss.any():
            xt[miss, j] = np.asarray(est.predict(xt[miss][:, nbl]), dtype=np.float32)
    return xt


_PROPAGATORS = [lambda: need("LabelPropagation")(kernel="knn", n_neighbors=5, max_iter=50),
                lambda: need("LabelSpreading")(kernel="knn", n_neighbors=5, max_iter=50)]


@pytest.mark.parametrize("make", _PROPAGATORS)
def test_label_propagation_marker(make):
    X = _labels(1)
    imp = need("IterativeImputer")(estimator=make(), max_iter=1, imputation_order="ascending")
    got = np.asarray(imp.fit_transform(X))
    want = _by_hand(imp, X)
    assert np.array_equal(got, want), np.argwhere(got != want)[:4]
    for _, _, est in imp.imputation_sequence_:
        assert -1.0 not in [float(c) for c in np.asarray(est.classes_)], est.classes_
    assert np.array_equal(np.asarray(imp.transform(X)), got)


@pytest.mark.parametrize("make", _PROPAGATORS)
def test_label_propagation_copied_transform(make):
    X, Xh = _labels(5), _labels(6)
    imp = need("IterativeImputer")(estimator=make(), max_iter=2).fit(X)
    want = np.asarray(imp.transform(Xh))
    assert np.array_equal(np.asarray(copy.deepcopy(imp).transform(Xh)), want)
    assert np.array_equal(np.asarray(pickle.loads(pickle.dumps(imp)).transform(Xh)), want)


def test_iterative_imputer_search_over_classifier():
    X = _labels(2, low=0, high=3)
    search = need("GridSearchCV")(need("LogisticRegression")(max_iter=200), {"C": [1.0]}, cv=2, refit=True)
    imp = need("IterativeImputer")(estimator=search, max_iter=1)
    got = np.asarray(imp.fit_transform(X))
    want = _by_hand(imp, X)
    assert np.array_equal(got, want), np.argwhere(got != want)[:4]


def test_iterative_imputer_no_predict_refused_in_sklearn_words():
    with pytest.raises(ValueError) as error:
        need("IterativeImputer")(estimator=need("NearestNeighbors")(n_neighbors=3)).fit(_labels(3))
    assert str(error.value) == ("The 'estimator' parameter of IterativeImputer must be None or an object implementing "
                                "'fit' and 'predict'. Got a NearestNeighbors instance instead."), str(error.value)


# ---- old test_mf_lin6_members.py


def _lin(n=40, d=3, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X, (X[:, 0] + 0.5 * X[:, 1]).astype(np.float32)


def _pairs(n, k=3):
    rows = np.arange(n)
    return [(rows[rows % k != f], rows[rows % k == f]) for f in range(k)]


def _same_tables(member, own, names):
    for name in names:
        left, right = getattr(member, name), getattr(own, name)
        if isinstance(right, dict):  # LogisticRegressionCV's scores_: {class: array}
            assert isinstance(left, dict) and sorted(left) == sorted(right), name
            for key in right:
                same(left[key], right[key], name + "[" + repr(key) + "]")
            continue
        same(left, right, name)


@pytest.mark.parametrize("name,attrs", [
    ("RidgeCV", ["coef_", "intercept_", "alpha_", "best_score_"]),
    ("LassoCV", ["coef_", "intercept_", "alpha_", "mse_path_"]),
    ("ElasticNetCV", ["coef_", "intercept_", "alpha_", "l1_ratio_", "mse_path_"]),
])
def test_listed_cv_member_equals_own_fit(name, attrs):
    X, y = _lin()
    est = need(name)
    own = est(cv=_pairs(len(X))).fit(X, y)
    member = _member(est(cv=_pairs(len(X))), X, y, scoring="r2")
    _same_tables(member, own, attrs)
    same(member.predict(X), own.predict(X), "predict")


def test_listed_cv_logistic_member_equals_own_fit():
    X, y = _lin()
    labels = (y > 0).astype(np.int64)
    own = need("LogisticRegressionCV")(cv=_pairs(len(X))).fit(X, labels)
    member = _member(need("LogisticRegressionCV")(cv=_pairs(len(X))), X, labels, scoring="accuracy")
    _same_tables(member, own, ["coef_", "intercept_", "C_", "scores_"])


@pytest.mark.parametrize("name,kwargs", [
    ("Nystroem", {"kernel": "rbf", "gamma": 0.5, "n_components": 8, "random_state": 3}),
    ("RBFSampler", {"gamma": 0.5, "n_components": 8, "random_state": 3}),
])
def test_fast_kernel_approx_member_equals_own_fit(name, kwargs):
    if ml.column().get("numeric_mode") != "fast":
        pytest.skip("this library is not the fast set (MOJOLEARN_LIB_NAME chooses it)")
    X, _ = _lin()
    est = need(name)
    own = est(numeric_mode="fast", **kwargs).fit(X)
    member = _member(est(numeric_mode="fast", **kwargs), X)
    same(member.transform(X), own.transform(X), "transform")


# ---- old test_mf_nbr6_members.py


def test_ocsvm_precomputed_member_equals_own_fit():
    X, _ = _lin()
    K = (X @ X.T).astype(np.float32)
    ones = np.ones(len(X), dtype=np.int64)
    own = need("OneClassSVM")(kernel="precomputed", nu=0.3).fit(K)
    member = _member(need("OneClassSVM")(kernel="precomputed", nu=0.3), K, ones, scoring="accuracy")
    _same_attrs(member, own, ["support_", "dual_coef_", "offset_", "n_features_in_"])
    assert np.asarray(member.support_vectors_).shape == (len(np.asarray(own.support_)), 0)
    same(member.decision_function(K), own.decision_function(K), "decision_function")


def test_kpca_precomputed_member_equals_own_fit():
    X, _ = _lin()
    K = (X @ X.T).astype(np.float32)
    own = need("KernelPCA")(n_components=2, kernel="precomputed").fit(K)
    member = _member(need("KernelPCA")(n_components=2, kernel="precomputed"), K)
    _same_attrs(member, own, ["eigenvalues_", "eigenvectors_"])
    same(member.transform(K[:5]), own.transform(K[:5]), "transform")


@pytest.mark.parametrize("cls", ["PolynomialCountSketch", "SkewedChi2Sampler"])
def test_randomstate_seed_member_equals_own_fit(cls):
    X, _ = _lin()
    X = np.abs(X)
    est = need(cls)
    own = est(n_components=8, random_state=np.random.RandomState(0)).fit(X)
    member = _member(est(n_components=8, random_state=np.random.RandomState(0)), X)
    same(member.transform(X), own.transform(X), "transform")


def test_svgp_inducing_points_member_equals_own_fit():
    X, y = _lin()
    Z = X[::5].copy()
    own = need("SVGP")(inducing_points=Z).fit(X, y)
    member = _member(need("SVGP")(inducing_points=Z), X, y, scoring="r2")
    _same_attrs(member, own, ["Z_", "elbo_"])
    same(member.predict(X), own.predict(X), "predict")


def test_fastica_w_init_member_equals_own_fit():
    X, _ = _lin(d=3)
    w = np.eye(2, dtype=np.float32) + 0.1
    own = need("FastICA")(n_components=2, w_init=w).fit(X)
    member = _member(need("FastICA")(n_components=2, w_init=w), X)
    _same_attrs(member, own, ["components_", "mixing_", "n_iter_"])


def test_dictionary_learning_inits_member_equal_own_fit():
    X, _ = _lin(d=4)
    code = np.ones((len(X), 3), dtype=np.float32)
    atoms = np.eye(3, 4, dtype=np.float32)
    kw = dict(n_components=3, code_init=code, dict_init=atoms, max_iter=5, random_state=0)
    own = need("DictionaryLearning")(**kw).fit(X)
    member = _member(need("DictionaryLearning")(**kw), X)
    _same_attrs(member, own, ["components_", "n_iter_"])
    kw = dict(n_components=3, dict_init=atoms, max_iter=2, random_state=0)
    own = need("MiniBatchDictionaryLearning")(**kw).fit(X)
    member = _member(need("MiniBatchDictionaryLearning")(**kw), X)
    _same_attrs(member, own, ["components_"])


def test_sparse_pca_inits_member_equal_own_fit():
    X, _ = _lin(d=4)
    kw = dict(n_components=2, V_init=np.eye(2, 4, dtype=np.float32), U_init=np.ones((len(X), 2), dtype=np.float32),
              max_iter=5, random_state=0)
    own = need("SparsePCA")(**kw).fit(X)
    member = _member(need("SparsePCA")(**kw), X)
    _same_attrs(member, own, ["components_", "mean_"])


def test_isomap_radius_member_equals_own_fit():
    X, _ = _lin()
    own = need("Isomap")(n_neighbors=None, radius=3.0, n_components=2).fit(X)
    member = _member(need("Isomap")(n_neighbors=None, radius=3.0, n_components=2), X)
    _same_attrs(member, own, ["embedding_", "dist_matrix_"])
    same(member.transform(X[:4]), own.transform(X[:4]), "transform")


@pytest.mark.parametrize("init", ["random", "pca", "array"])
def test_umap_init_member_equals_own_fit(init):
    X, _ = _lin(n=60)
    start = (np.arange(120, dtype=np.float32).reshape(60, 2) / 60.0) if init == "array" else init
    own = need("UMAP")(n_neighbors=8, n_epochs=20, init=start, random_state=3).fit(X)
    member = _member(need("UMAP")(n_neighbors=8, n_epochs=20, init=start, random_state=3), X)
    _same_attrs(member, own, ["embedding_"])


def test_umap_seed_beyond_float64_member_equals_own_fit():
    X, _ = _lin(n=60)
    seed = 2 ** 60 + 1
    own = need("UMAP")(n_neighbors=8, n_epochs=20, random_state=seed).fit(X)
    member = _member(need("UMAP")(n_neighbors=8, n_epochs=20, random_state=seed), X)
    _same_attrs(member, own, ["embedding_"])
    same(member.transform(X[:4]), own.transform(X[:4]), "transform")


# ---- old test_mf_r9d_scorer_rows.py (and the search helpers of r9c / rows8b)

_TESTS = [[0, 2, 4, 9], [1, 3, 5, 10], [6, 7, 8, 11]]


def _folds(n, tests=_TESTS):
    every = np.arange(n)
    return [(np.setdiff1d(every, np.array(t)), np.array(t)) for t in tests]


def _x(n=12):
    return np.linspace(0.0, 1.0, 2 * n, dtype=np.float32).reshape(n, 2)


def _search(estimator, grid, X, y, scoring, error_score="raise", cv=None, tests=_TESTS):
    return need("GridSearchCV")(estimator, grid, cv=_folds(len(X), tests) if cv is None else cv, scoring=scoring,
                                error_score=error_score, refit=False).fit(X, y)


def _fold_scores(make, X, y, score, tests=_TESTS):
    """`score(fitted, X_test, y_test)` of a fresh estimator fitted on each fold's train rows (the package's own
    fit, response and metric function: what the scorer is defined to compute)."""
    out = []
    for train, test in _folds(len(X), tests):
        fitted = make().fit(X[train], y[train])
        out.append(float(score(fitted, X[test], y[test])))
    return np.asarray(out, dtype=np.float64)


def _split_scores(search, folds=3):
    return np.asarray([search.cv_results_["split%d_test_score" % f][0] for f in range(folds)], dtype=np.float64)


def test_r2_over_predict_log_proba_scores_the_log_of_the_positive_column():
    X = _x()
    y = (np.arange(12) % 2).astype(np.int64)
    scorer = ml.make_scorer(METRICS.r2_score, response_method="predict_log_proba")
    search = _search(need("LogisticRegression")(max_iter=30), {"C": [1.0]}, X, y, scorer)
    # scikit-learn's _get_response_values: a binary classifier's predict_log_proba gives the positive column
    want = _fold_scores(lambda: need("LogisticRegression")(max_iter=30, C=1.0), X, y,
                        lambda f, xt, yt: METRICS.r2_score(
                            yt.astype(np.float32),
                            np.ascontiguousarray(np.asarray(f.predict_log_proba(xt), dtype=np.float32)[:, 1])))
    np.testing.assert_allclose(_split_scores(search), want, rtol=1e-5, atol=1e-6)


def test_a_metric_row_with_a_response_tuple_scores_the_first_method_the_class_has():
    X = _x()
    y = (np.arange(12) % 2).astype(np.int64)
    scorer = ml.make_scorer(METRICS.hinge_loss, response_method=("decision_function", "predict"),
                            greater_is_better=False)
    search = _search(need("LogisticRegression")(max_iter=30), {"C": [1.0]}, X, y, scorer)
    # the first method LogisticRegression has is decision_function; greater_is_better=False is the negated loss
    want = _fold_scores(lambda: need("LogisticRegression")(max_iter=30, C=1.0), X, y,
                        lambda f, xt, yt: -METRICS.hinge_loss(yt, f.decision_function(xt)))
    np.testing.assert_allclose(_split_scores(search), want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", ["fast", "identical"])
def test_numeric_mode_of_either_tier_scores_on_that_tier(mode):
    X = _x()
    y = np.linspace(0.0, 2.0, 12, dtype=np.float32)
    scorer = ml.make_scorer(METRICS.r2_score, numeric_mode=mode)
    estimator = need("KNeighborsRegressor")(n_neighbors=3, numeric_mode="identical")
    try:
        want = _fold_scores(lambda: need("KNeighborsRegressor")(n_neighbors=3, numeric_mode="identical"), X, y,
                            lambda f, xt, yt: METRICS.r2_score(yt, f.predict(xt), numeric_mode=mode))
    except Exception as error:  # the tier is not in this library: the search raises the same words
        words = rt.core_text(error)[:40]
        refused(lambda: _search(estimator, {"n_neighbors": [3]}, X, y, scorer), words, type(error))
        return
    search = _search(estimator, {"n_neighbors": [3]}, X, y, scorer)
    np.testing.assert_allclose(_split_scores(search), want, rtol=1e-5, atol=1e-6)


# ---- old test_mf_rfe6_members.py


def _rfe_data(n=64, d=6, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = (x[:, 0] + 0.6 * x[:, 2] - 0.3 * x[:, 4] > 0).astype(np.int64)
    t = (2.0 * x[:, 0] - x[:, 2] + 0.25 * x[:, 4] ** 2).astype(np.float32)
    return x, y, t


def _forest(name):
    return need(name)(n_estimators=4, max_depth=4, random_state=0)


def test_forest_leaf_importances_under_a_search_equal_the_forest_itself():
    x, y, _ = _rfe_data()
    every = np.arange(len(x))
    search = need("GridSearchCV")(_forest("RandomForestClassifier"), {"max_depth": [4]}, cv=[(every, every)],
                                  refit=True)
    member = need("RFE")(search, n_features_to_select=3,
                         importance_getter="best_estimator_.feature_importances_").fit(x, y)
    leaf = need("RFE")(_forest("RandomForestClassifier"), n_features_to_select=3,
                       importance_getter="feature_importances_").fit(x, y)
    same(member.support_, leaf.support_, "support_")
    same(member.ranking_, leaf.ranking_, "ranking_")
    same(member.predict(x), leaf.predict(x), "predict")
    kept = int(np.asarray(member.support_).sum())
    assert np.asarray(member.estimator_.best_estimator_.feature_importances_).shape == (kept,)


def _eliminate_by_importance(make, x, t, keep, **fit_kw):
    """scikit-learn's RFE with step=1 written out over the estimator's own importances (index bookkeeping only)."""
    features = list(range(x.shape[1]))
    while len(features) > keep:
        imp = [float(v) for v in np.asarray(make().fit(x[:, features], t, **fit_kw).feature_importances_)]
        weakest = min(range(len(features)), key=lambda i: (imp[i], i))  # the stable argsort's first
        del features[weakest]
    return [c in features for c in range(x.shape[1])]


def test_weighted_forest_regressor_rounds_equal_its_own_weighted_importances():
    x, _, t = _rfe_data()
    w = np.linspace(0.5, 2.0, len(x)).astype(np.float32)
    est = _forest("RandomForestRegressor").fit(x, t, sample_weight=w, feature_importances=True)
    imp = np.asarray(est.feature_importances_)
    assert imp.shape == (x.shape[1],) and imp.dtype == np.float32
    member = need("RFE")(_forest("RandomForestRegressor"), n_features_to_select=3).fit(x, t, sample_weight=w)
    want = _eliminate_by_importance(lambda: _forest("RandomForestRegressor"), x, t, 3, sample_weight=w,
                                    feature_importances=True)
    assert [bool(v) for v in np.asarray(member.support_)] == want


# ---- old test_mf_rfe7_members.py


def _rfe7_data(n=72, d=7, seed=11, classes=2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    score = x[:, 0] + 0.7 * x[:, 2] - 0.4 * x[:, 5]
    if classes == 2:
        y = (score > 0).astype(np.int64)
    else:
        y = np.digitize(score, [-0.5, 0.5]).astype(np.int64)
    t = (2.0 * x[:, 0] - x[:, 3] + 0.3 * x[:, 6]).astype(np.float32)
    return x, y, t


def _written_out(make, attribute, x, y, n_select):
    """RFE's elimination written out over the estimator's own fitted attribute: fit on the supported columns, the
    attribute squared (summed over rows for a table), drop the smallest (ties by column order), rank."""
    d = x.shape[1]
    support = [True] * d
    ranking = [1] * d
    while sum(support) > n_select:
        cols = [c for c in range(d) if support[c]]
        values = np.asarray(getattr(make().fit(x[:, cols], y), attribute), dtype=np.float64)
        rows = [values.tolist()] if values.ndim == 1 else values.tolist()
        keys = [sum(r[i] * r[i] for r in rows) for i in range(len(cols))]
        weakest = min(range(len(cols)), key=lambda i: (keys[i], i))
        support[cols[weakest]] = False
        ranking = [r + (0 if support[c] else 1) for c, r in enumerate(ranking)]
    return support, ranking


@pytest.mark.parametrize("classes", [2, 3])
def test_linear_svc_rounds_read_the_member_coef(classes):
    x, y, _ = _rfe7_data(classes=classes)
    make = lambda: need("SVC")(kernel="linear", C=1.0)  # noqa: E731
    rfe = need("RFE")(make(), n_features_to_select=3).fit(x, y)
    support, ranking = _written_out(make, "coef_", x, y, 3)
    assert [bool(v) for v in np.asarray(rfe.support_)] == support
    assert [int(v) for v in np.asarray(rfe.ranking_)] == ranking
    cols = [c for c in range(x.shape[1]) if support[c]]
    same(rfe.predict(x), make().fit(x[:, cols], y).predict(x[:, cols]), "predict")


def test_linear_svr_rounds_read_the_member_coef():
    x, _, t = _rfe7_data()
    make = lambda: need("SVR")(kernel="linear", C=1.0)  # noqa: E731
    rfe = need("RFE")(make(), n_features_to_select=2, importance_getter="coef_").fit(x, t)
    _, ranking = _written_out(make, "coef_", x, t, 2)
    assert [int(v) for v in np.asarray(rfe.ranking_)] == ranking


@pytest.mark.parametrize("cls, getter, positive", [("GaussianNB", "theta_", False),
                                                   ("MultinomialNB", "feature_log_prob_", True),
                                                   ("LinearDiscriminantAnalysis", "means_", False)])
def test_named_feature_wide_attribute(cls, getter, positive):
    x, y, _ = _rfe7_data(classes=3)
    if positive:
        x = np.abs(x)
    make = lambda: need(cls)()  # noqa: E731
    rfe = need("RFE")(make(), n_features_to_select=3, importance_getter=getter).fit(x, y)
    _, ranking = _written_out(make, getter, x, y, 3)
    assert [int(v) for v in np.asarray(rfe.ranking_)] == ranking


@pytest.mark.parametrize("cls, getter", [("StandardScaler", "scale_"), ("MinMaxScaler", "data_range_"),
                                         ("KMeans", "cluster_centers_"), ("PCA", "components_"),
                                         ("KernelRidge", "X_fit_")])
def test_named_array_table_rows_and_blocks(cls, getter):
    x, y, t = _rfe7_data()
    kwargs = {"n_clusters": 3, "random_state": 0} if cls == "KMeans" else ({"n_components": 2} if cls == "PCA" else {})
    make = lambda: need(cls)(**kwargs)  # noqa: E731
    target = t if cls == "KernelRidge" else y
    rfe = need("RFE")(make(), n_features_to_select=3, importance_getter=getter).fit(x, target)
    _, ranking = _written_out(make, getter, x, target, 3)
    assert [int(v) for v in np.asarray(rfe.ranking_)] == ranking


def test_meta_with_a_plain_getter():
    x, y, _ = _rfe7_data()
    every = np.arange(len(x))
    search = lambda: need("GridSearchCV")(need("LinearDiscriminantAnalysis")(), {"tol": [1e-4]},  # noqa: E731
                                          cv=[(every, every)])
    kept = need("RFE")(search(), n_features_to_select=x.shape[1]).fit(x, y)
    assert all(bool(v) for v in np.asarray(kept.support_))
    same(kept.predict(x), search().fit(x, y).predict(x), "predict")
    refused(lambda: need("RFE")(search(), n_features_to_select=3).fit(x, y),
            "RFE needs an estimator with coef_ or feature_importances_")


def test_rfe_refusals_in_the_door_words():
    x, y, t = _rfe7_data()
    refused(lambda: need("RFE")(need("SVC")(kernel="rbf"), n_features_to_select=3).fit(x, y),
            "coef_ is only available for kernel='linear'", AttributeError)
    refused(lambda: need("RFE")(need("ExtraTreesRegressor")(n_estimators=3), n_features_to_select=3).fit(x, t),
            "RFE needs an estimator with coef_ or feature_importances_")
    refused(lambda: need("RFE")(need("GaussianNB")(), n_features_to_select=3, importance_getter="sigma_").fit(x, y),
            "'GaussianNB' object has no attribute 'sigma_'", AttributeError)
    refused(lambda: need("RFE")(need("BaggingClassifier")(need("LinearDiscriminantAnalysis")(), n_estimators=2),
                                n_features_to_select=3, importance_getter="estimators_.coef_").fit(x, y),
            "is not one fitted estimator RFE can follow natively", TypeError)
    weights = np.ones(len(x), dtype=np.float32)
    refused(lambda: need("RFE")(need("RandomForestRegressor")(n_estimators=4, oob_score=True, random_state=0),
                                n_features_to_select=3).fit(x, t, sample_weight=weights),
            "sample_weight is not implemented together with oob_score", NotImplementedError)
    # no round reads importances: the final fit runs (as scikit-learn's RFE), even for a kind with neither block
    kept = need("RFE")(need("ExtraTreesRegressor")(n_estimators=3, random_state=0),
                       n_features_to_select=x.shape[1]).fit(x, t)
    assert all(bool(v) for v in np.asarray(kept.support_))


# ---- old test_mf_rows8b_search_rows.py

_TESTS8 = [[0, 2, 4], [1, 3, 5], [6, 7, 8]]


def test_stratified_kfold_over_a_multi_output_target_is_sklearns_words():
    X = _x()
    y = np.stack([np.arange(12) % 3, np.arange(12) % 4], axis=1).astype(np.int64)
    refused(lambda: _search(need("KNeighborsClassifier")(), {"n_neighbors": [3]}, X, y, "accuracy",
                            cv=need("StratifiedKFold")(3)),
            "Supported target types are: ('binary', 'multiclass'). Got 'multiclass-multioutput' instead.",
            ValueError)


def test_multi_capable_member_on_a_one_output_target_scores_natively():
    X = _x()
    y = (np.arange(12) % 3).astype(np.int64)
    got = _search(need("KNeighborsClassifier")(), {"n_neighbors": [3]}, X, y, "accuracy", tests=_TESTS8)
    want = []
    for train, test in _folds(len(X), _TESTS8):
        est = need("KNeighborsClassifier")(n_neighbors=3).fit(X[train], y[train])
        want.append(float(METRICS.accuracy_score(y[test], np.asarray(est.predict(X[test])))))
    np.testing.assert_allclose(_split_scores(got), want, rtol=1e-6)


def test_cross_val_predict_of_a_mixture_models_proba_is_its_own_columns():
    X = _x(9)  # nine rows: _TESTS8 is a partition of 0..8
    got = np.asarray(MS.cross_val_predict(need("GaussianMixture")(n_components=2, random_state=0), X, None,
                                          cv=_folds(len(X), _TESTS8), method="predict_proba"))
    assert got.shape == (9, 2)
    for train, test in _folds(len(X), _TESTS8):
        est = need("GaussianMixture")(n_components=2, random_state=0).fit(X[train])
        np.testing.assert_allclose(got[test], np.asarray(est.predict_proba(X[test])), rtol=1e-5, atol=1e-7)


def test_float_predictions_under_a_clustering_scorer_are_the_cluster_doors_words():
    X = _x()
    y = (np.arange(12) % 3).astype(np.int64)
    refused(lambda: need("GridSearchCV")(need("KNeighborsRegressor")(), {"n_neighbors": [3]},
                                         cv=_folds(12, _TESTS8), scoring="adjusted_rand_score", refit=False,
                                         error_score="raise").fit(X, y),
            "labels_pred must be an integer label array")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        got = need("GridSearchCV")(need("KNeighborsRegressor")(), {"n_neighbors": [3]}, cv=_folds(12, _TESTS8),
                                   scoring="adjusted_rand_score", refit=False).fit(X, y)
    assert all(np.isnan(v) for v in _split_scores(got))
    failed = [str(w.message) for w in seen if str(w.message).startswith("Scoring failed.")]
    assert len(failed) == 3 and all("labels_pred must be an integer label array" in m for m in failed), failed


# ---- old test_mf_rows8c_search_rows.py


def _regression(n=40, d=3, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X, (X[:, 0] * 2.0 - X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)


def _classification(n=40, d=3, seed=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X, (X[:, 0] + 0.3 * X[:, 1] > 0).astype(np.int64)


def _none_scores(est, grid, X, y, cv):
    s = need("GridSearchCV")(est, grid, cv=cv, refit=False).fit(X, y)
    folds = len([k for k in s.cv_results_ if k.startswith("split") and k.endswith("_test_score")])
    return np.stack([np.asarray(s.cv_results_["split%d_test_score" % f]) for f in range(folds)], axis=1)


def _own_scores(make, grid, X, y, folds):
    (name, values), = grid.items()
    out = []
    for v in values:
        row = []
        for train, test in folds:
            train, test = np.asarray(train), np.asarray(test)
            row.append(make().set_params(**{name: v}).fit(X[train], y[train]).score(X[test], y[test]))
        out.append(row)
    return np.asarray(out, dtype=np.float64)


@pytest.mark.parametrize("name, kwargs, grid", [
    ("RandomForestRegressor", {"n_estimators": 4, "random_state": 0}, {"max_depth": [2, 3]}),
    ("KNeighborsRegressor", {}, {"n_neighbors": [3, 5]}),
    ("KernelRidge", {}, {"alpha": [0.5, 1.0]}),
])
def test_scoring_none_regressor_is_its_own_score(name, kwargs, grid):
    X, y = _regression()
    make = lambda: need(name)(**kwargs)  # noqa: E731
    folds = [(np.asarray(a), np.asarray(b)) for a, b in need("KFold")(3).split(X, y)]
    same(_none_scores(make(), grid, X, y, 3), _own_scores(make, grid, X, y, folds))


@pytest.mark.parametrize("name, grid", [
    ("KNeighborsClassifier", {"n_neighbors": [3, 5]}),
    ("GaussianNB", {"var_smoothing": [1e-9, 1e-6]}),
])
def test_scoring_none_classifier_is_its_own_score(name, grid):
    X, y = _classification()
    make = lambda: need(name)()  # noqa: E731
    folds = [(np.asarray(a), np.asarray(b)) for a, b in need("StratifiedKFold")(3).split(X, y)]
    same(_none_scores(make(), grid, X, y, 3), _own_scores(make, grid, X, y, folds))


def test_scoring_none_elliptic_envelope_is_its_own_score():
    X, _ = _regression(n=40)
    y = np.where(np.abs(X[:, 0]) < 1.5, 1, -1)
    folds = [(np.arange(14, 40), np.arange(0, 14)), (np.r_[0:14, 27:40], np.arange(14, 27)),
             (np.arange(0, 27), np.arange(27, 40))]
    make = lambda: need("EllipticEnvelope")(random_state=0)  # noqa: E731
    grid = {"contamination": [0.1, 0.2]}
    same(_none_scores(make(), grid, X, y, folds), _own_scores(make, grid, X, y, folds))


def test_scoring_none_class_without_score_raises_sklearn_words():
    X, _ = _regression()
    refused(lambda: need("GridSearchCV")(need("PCA")(), {"n_components": [1, 2]}, cv=3).fit(X),
            "If no scoring is specified, the estimator passed should have a 'score' method", TypeError)


class _Foreign:
    """An estimator that is not one of this package's: a Python object the search refuses before calling it."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def get_params(self, deep=True):
        return {"alpha": self.alpha}

    def set_params(self, **params):
        raise AssertionError("a foreign estimator is never driven")

    def fit(self, X, y=None):
        raise AssertionError("a foreign estimator is never fitted")


def test_foreign_base_is_refused():
    X, y = _regression()
    with pytest.raises(TypeError):
        need("GridSearchCV")(_Foreign(), {"alpha": [0.5, 1.0]}, cv=3, scoring="r2").fit(X, y)


class _UserSplitter:
    """A user's own splitter object: a Python callback the Stacking admission refuses before it is called."""

    def split(self, X, y=None, groups=None):
        raise AssertionError("a user's splitter is never called")

    def get_n_splits(self, X=None, y=None, groups=None):
        return 2


def _nested_stack():
    return need("StackingRegressor")([("r", need("Ridge")())], cv=_UserSplitter())


def test_nested_meta_refusal_raises_its_words():
    X, y = _regression()
    refused(lambda: need("GridSearchCV")(_nested_stack(), {"passthrough": [False, True]}, cv=3, scoring="r2",
                                         error_score="raise").fit(X, y),
            "Python callbacks cannot execute", TypeError)


def test_nested_meta_refusal_every_fit_fails_in_sklearn_words():
    X, y = _regression()
    refused(lambda: need("GridSearchCV")(_nested_stack(), {"passthrough": [False, True]}, cv=3,
                                         scoring="r2").fit(X, y),
            "All the 6 fits failed", ValueError)


# ---- old test_mf_rows8d_search_rows.py


def _multi_labels(n=16):
    return np.stack([np.arange(n) % 2, (np.arange(n) // 2) % 2 + 3], axis=1).astype(np.int64)


def _inner(estimator, grid):
    return need("GridSearchCV")(estimator, grid,
                                cv=need("StratifiedShuffleSplit")(n_splits=2, test_size=8, random_state=0),
                                scoring="r2", refit=True)


def _nested_scores(inner, X, y):
    every = np.arange(len(X))
    outer = need("GridSearchCV")(inner, {"refit": [True]}, cv=[(every, every)], scoring="r2", refit=True).fit(X, y)
    return outer.best_estimator_.cv_results_["mean_test_score"]


def test_stratified_shuffle_over_a_multi_output_classifier_in_the_search_member():
    X = _x(16)
    y = _multi_labels()
    est = need("MultiOutputClassifier")(need("KNeighborsClassifier")())
    own = _inner(est, {"estimator__n_neighbors": [1, 3]}).fit(X, y).cv_results_["mean_test_score"]
    nested = _nested_scores(_inner(est, {"estimator__n_neighbors": [1, 3]}), X, y)
    same(nested, own)


def test_stratified_shuffle_over_a_multi_output_regressor_in_the_search_member():
    X = _x(16)
    y = np.stack([np.arange(16) % 2 * 0.5, (np.arange(16) // 2) % 2 + 1.25], axis=1)
    est = need("KNeighborsRegressor")()
    own = _inner(est, {"n_neighbors": [1, 3]}).fit(X, y).cv_results_["mean_test_score"]
    nested = _nested_scores(_inner(est, {"n_neighbors": [1, 3]}), X, y)
    same(nested, own)


def test_cross_val_predict_of_bool_multi_output_labels():
    X = _x(16)
    y = _multi_labels() % 2 == 1
    folds = [(np.arange(8, 16), np.arange(8)), (np.arange(8), np.arange(8, 16))]
    got = MS.cross_val_predict(need("MultiOutputClassifier")(need("KNeighborsClassifier")(n_neighbors=3)), X, y,
                               cv=folds)
    columns = [np.asarray(MS.cross_val_predict(need("KNeighborsClassifier")(n_neighbors=3), X, y[:, j], cv=folds))
               for j in range(2)]
    want = [[bool(columns[0][r]), bool(columns[1][r])] for r in range(16)]
    assert [[bool(v) for v in row] for row in np.asarray(got)] == want


def test_search_without_an_estimator_is_sklearns_words():
    refused(lambda: need("GridSearchCV")(None, {"n_neighbors": [1]}).fit(_x(16), np.arange(16) % 2),
            "The 'estimator' parameter of GridSearchCV must be an object implementing 'fit'. Got None instead.",
            ValueError)


@pytest.mark.parametrize("state", [np.int64(7), 2 ** 60 + 3])
def test_randomized_search_seed_as_given(state):
    X = _x(16)
    y = np.arange(16) % 2
    draws = {"n_neighbors": [1, 2, 3, 4, 5]}
    first = need("RandomizedSearchCV")(need("KNeighborsClassifier")(), draws, n_iter=3, random_state=state,
                                       cv=2).fit(X, y)
    again = need("RandomizedSearchCV")(need("KNeighborsClassifier")(), draws, n_iter=3, random_state=state,
                                       cv=2).fit(X, y)
    assert list(first.cv_results_["params"]) == list(again.cv_results_["params"])
    assert len(first.cv_results_["params"]) == 3


# ---- old test_rfe_gbdt_fit_params.py


def _gbdt_data(seed=3, n=160, d=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X @ np.arange(1, d + 1, dtype=np.float32) + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _same_fit(rfe, own, X):
    est = rfe.estimator_
    same(est.predict(X), own.predict(X), "predict")
    same(est.loss_curve_, own.loss_curve_, "loss_curve_")
    if own.test_loss_curve_ is None:
        assert est.test_loss_curve_ is None
    else:
        same(est.test_loss_curve_, own.test_loss_curve_, "test_loss_curve_")
    assert est.best_iteration_ == own.best_iteration_
    assert [bool(v) for v in np.asarray(rfe.support_)] == [True] * X.shape[1]


def test_booster_eval_set_equals_its_own_fit():
    X, y = _gbdt_data()
    kw = dict(n_estimators=12, use_best_model=True)
    eval_set = (X[120:], y[120:])
    rfe = need("RFE")(need("GradientBoosting")(**kw), n_features_to_select=X.shape[1]).fit(
        X[:120], y[:120], eval_set=eval_set)
    own = need("GradientBoosting")(**kw).fit(X[:120], y[:120], eval_set=eval_set)
    _same_fit(rfe, own, X)
    assert rfe.estimator_.test_loss_curve_ is not None


def test_booster_sample_weight_equals_its_own_fit():
    X, y = _gbdt_data(5)
    w = np.linspace(0.5, 2.0, X.shape[0]).astype(np.float32)
    rfe = need("RFE")(need("GradientBoosting")(n_estimators=10), n_features_to_select=X.shape[1]).fit(
        X, y, sample_weight=w)
    own = need("GradientBoosting")(n_estimators=10).fit(X, y, sample_weight=w)
    _same_fit(rfe, own, X)


def test_booster_pairs_and_groups_equal_its_own_fit():
    X, y = _gbdt_data(7)
    groups = np.repeat(np.arange(16), 10)
    pairs = np.asarray([[g * 10, g * 10 + 1] for g in range(16)], dtype=np.int64)
    kw = dict(loss="PairLogit", n_estimators=8)
    rfe = need("RFE")(need("GradientBoosting")(**kw), n_features_to_select=X.shape[1]).fit(
        X, y, group_id=groups, pairs=pairs)
    own = need("GradientBoosting")(**kw).fit(X, y, group_id=groups, pairs=pairs)
    _same_fit(rfe, own, X)


def test_regressor_adapter_eval_set_equals_its_own_fit():
    X, y = _gbdt_data(11)
    eval_set = [(X[120:], y[120:])]
    rfe = need("RFE")(need("GradientBoostingRegressor")(n_estimators=12), n_features_to_select=X.shape[1]).fit(
        X[:120], y[:120], eval_set=eval_set)
    own = need("GradientBoostingRegressor")(n_estimators=12).fit(X[:120], y[:120], eval_set=eval_set)
    _same_fit(rfe, own, X)


def test_classifier_adapter_eval_set_equals_its_own_fit():
    X, y = _gbdt_data(13)
    labels = np.where(y > np.median(y), "hi", "lo").astype(object)
    eval_set = (X[120:], labels[120:])
    rfe = need("RFE")(need("GradientBoostingClassifier")(n_estimators=12), n_features_to_select=X.shape[1]).fit(
        X[:120], labels[:120], eval_set=eval_set)
    own = need("GradientBoostingClassifier")(n_estimators=12).fit(X[:120], labels[:120], eval_set=eval_set)
    _same_fit(rfe, own, X)
    same(rfe.predict(X), own.predict(X), "predict")


def test_a_round_over_gbdt_reads_its_feature_importances():
    X, y = _gbdt_data()
    rfe = need("RFE")(need("GradientBoosting")(n_estimators=4), n_features_to_select=2).fit(X, y)
    support = list(range(X.shape[1]))
    ranking = [1] * X.shape[1]
    rank = X.shape[1] - 2 + 1
    while len(support) > 2:
        imp = [float(v) for v in
               np.asarray(need("GradientBoosting")(n_estimators=4).fit(X[:, support], y).feature_importances_)]
        weakest = min(range(len(support)), key=lambda i: (imp[i], i))
        ranking[support[weakest]] = rank
        rank -= 1
        del support[weakest]
    assert [c for c in range(X.shape[1]) if bool(np.asarray(rfe.support_)[c])] == support
    assert [int(v) for v in np.asarray(rfe.ranking_)] == ranking
    refused(lambda: need("RFE")(need("GradientBoosting")(n_estimators=4), n_features_to_select=2,
                                importance_getter="coef_").fit(X, y),
            "'GradientBoosting' object has no attribute 'coef_'", AttributeError)


def test_no_round_needs_no_importances():
    X, y = _gbdt_data()
    codes = (y > np.median(y)).astype(np.int64)
    rfe = need("RFE")(need("GaussianNB")(), n_features_to_select=X.shape[1]).fit(X, codes)
    assert [bool(v) for v in np.asarray(rfe.support_)] == [True] * X.shape[1]
    same(rfe.predict(X), need("GaussianNB")().fit(X, codes).predict(X), "predict")

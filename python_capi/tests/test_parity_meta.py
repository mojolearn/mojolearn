# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the meta-estimator public boundary the old test_meta_boundary.py checked and no current
file checks (search, RFE, voting, bagging and their members): refusals in the core's words, raised as their Python
class, through the public estimators of the package under test. Expected words are the literals the old test
asserted (bindings/mojolearn/tests/test_meta_boundary.py at e8b04101e1^); no reference is computed here.

PARALLEL PLAN: every test is independent (own estimators, own inputs, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402,F401
from mojolearn_capi import _generated_estimators as gen  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402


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


def _clf(n=40, d=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d)).astype(np.float32)
    y = (np.arange(n) % 2).astype(np.int64)
    return x, y


def _reg(n=64, d=6, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d)).astype(np.float32)
    t = rng.random(n).astype(np.float32)
    return x, t


def test_bagging_members_hold_their_own_seeds_and_the_validated_parameters():
    x, y = _clf()
    bag = need("BaggingClassifier")(need("DecisionTreeClassifier")(max_depth=3), n_estimators=5,
                                    random_state=3).fit(x, y)
    members = list(bag.estimators_)
    assert len(members) == 5
    seeds = [m.get_params()["random_state"] for m in members]
    assert len(set(seeds)) == len(seeds)
    for m in members:
        assert m.get_params()["max_depth"] == 3
        assert np.asarray(m.predict(x)).shape == (len(x),)


@pytest.mark.parametrize("cv,words", [
    ([], "cv produced no (train, test) split"),
    ([(np.arange(10), np.arange(10, 20), np.arange(5))], "too many values to unpack (expected 2, got 3)"),
    ([(np.arange(10),)], "not enough values to unpack (expected 2, got 1)"),
])
def test_listed_cv_malformed_keeps_door_words(cv, words):
    x, t = _reg(n=30)
    refused(lambda: need("LassoCV")(cv=cv).fit(x, t), words)


def test_lda_n_components_zero_is_sklearn_refusal():
    x, y = _clf()
    refused(lambda: need("LinearDiscriminantAnalysis")(n_components=0).fit(x, y),
            "The 'n_components' parameter of LinearDiscriminantAnalysis must be an int in the range [1, inf)")


def test_cholesky_refused_in_python_words():
    rng = np.random.default_rng(2)
    m = rng.random((6, 6)).astype(np.float32)
    a = (m @ m.T + 6 * np.eye(6, dtype=np.float32)).astype(np.float32)  # input construction, not a reference
    refused(lambda: need("RFE")(need("Cholesky")(jitter=0.0), n_features_to_select=6).fit(a, np.zeros(6, np.float32)),
            "Cholesky.fit() takes 2 positional arguments but 3 were given", TypeError)


def test_affinity_propagation_precomputed_has_no_centers():
    rng = np.random.default_rng(3)
    s = -rng.random((12, 12)).astype(np.float32)
    y = rng.random(12).astype(np.float32)
    refused(lambda: need("RFE")(need("AffinityPropagation")(affinity="precomputed", random_state=0),
                                n_features_to_select=6, importance_getter="cluster_centers_").fit(s, y),
            "has no attribute 'cluster_centers_'", AttributeError)


@pytest.mark.parametrize("target", ["two_d", "labels"])
def test_no_round_accepts_what_check_X_y_accepts(target):
    x, t = _reg(n=24, d=3)
    yy = np.stack([t, -t], axis=1) if target == "two_d" else np.where(t > 0.5, "pos", "neg")
    rfe = need("RFE")(need("NearestNeighbors")(), n_features_to_select=x.shape[1]).fit(x, yy)
    assert np.asarray(rfe.support_).tolist() == [True] * x.shape[1]
    assert rfe.estimator_ is not None


def test_no_round_y_refusals_in_scikit_learn_words():
    x, t = _reg(n=24, d=3)
    refused(lambda: need("RFE")(need("NearestNeighbors")(), n_features_to_select=3).fit(x, None),
            "requires y to be passed, but the target y is None", ValueError)
    bad = t.copy()
    bad[3] = np.nan
    refused(lambda: need("RFE")(need("OPTICS")(min_samples=4), n_features_to_select=3).fit(x, bad),
            "Input y contains NaN", ValueError)
    refused(lambda: need("RFE")(need("MDS")(random_state=0), n_features_to_select=3).fit(x, t[:-1]),
            "inconsistent numbers of samples", ValueError)


def test_meta_fits_a_target_free_member_and_predict_fails_as_scikit_learn():
    x, y = _clf(n=24, d=3)
    vote = need("VotingClassifier")([("nn", need("NearestNeighbors")(n_neighbors=3))]).fit(x, y)
    refused(lambda: vote.predict(x), "has no attribute 'predict'", AttributeError)


def test_mincovdet_precision_getter_refused_without_store_precision():
    x, t = _reg(n=80, d=6)
    refused(lambda: need("RFE")(need("MinCovDet")(store_precision=False, random_state=0), n_features_to_select=3,
                                importance_getter="precision_").fit(x, t),
            "'NoneType' object has no attribute 'ndim'", AttributeError)


def test_dictionary_learning_callback_refused_in_one_text():
    rng = np.random.default_rng(4)
    x = rng.random((20, 4)).astype(np.float32)
    refused(lambda: need("DictionaryLearning")(n_components=3, callback=lambda *a: None).fit(x),
            "callback is not carried")


def _gm_search(n_components, y, scoring, **kw):
    x = np.linspace(0.0, 1.0, 36, dtype=np.float64).reshape(12, 3)
    return need("GridSearchCV")(need("GaussianMixture")(random_state=0, numeric_mode="identical"),
                                {"n_components": [n_components]}, scoring=scoring, cv=3, refit=False, **kw).fit(x, y)


def test_roc_auc_over_a_mixture_models_columns():
    y = (np.arange(12) % 2).astype(np.float64)
    one = _gm_search(1, y, "roc_auc")
    assert [float(one.cv_results_["split%d_test_score" % i][0]) for i in range(3)] == [0.5, 0.5, 0.5]
    refused(lambda: _gm_search(2, y, "roc_auc", error_score="raise"),
            "y should be a 1d array, got an array of shape (4, 2) instead", ValueError)
    tolerated = _gm_search(2, y, "roc_auc", error_score=-3.0)
    assert [float(tolerated.cv_results_["split%d_test_score" % i][0]) for i in range(3)] == [-3.0, -3.0, -3.0]


def test_log_loss_over_a_mixture_model_with_more_target_values_than_components_is_sklearns_words():
    y = (np.arange(12) % 3).astype(np.float64)
    refused(lambda: _gm_search(2, y, "neg_log_loss", error_score="raise"),
            "contain different number of classes: 3 vs 2", ValueError)


def test_refused_target_raises_the_estimators_own_words():
    x, t = _reg()
    bad = t.copy()
    bad[3] = np.nan
    for make in (lambda: need("Ridge")(alpha=1.0),
                 lambda: need("GradientBoostingRegressor")(n_estimators=3, max_depth=2, random_state=0)):
        with pytest.raises(Exception) as own:
            make().fit(x, bad)
        with pytest.raises(Exception) as rfe:
            need("RFE")(make(), n_features_to_select=3).fit(x, bad)
        assert type(rfe.value) is type(own.value)
        assert rt.core_text(rfe.value) == rt.core_text(own.value)


def test_short_labels_raise_before_any_fit():
    x, _ = _reg()
    y = (np.arange(64) % 2).astype(np.int64)
    refused(lambda: need("RFE")(need("LogisticRegression")(max_iter=50), n_features_to_select=3).fit(x, y[:-1]),
            "inconsistent numbers of samples: [64, 63]", ValueError)


def test_onehot_drop_length_refusal():
    x = (np.arange(30) % 5).astype(np.float64).reshape(10, 3)
    refused(lambda: need("OneHotEncoder")(drop=[0.0, 1.0], sparse_output=False).fit(x),
            "should have length equal to the number of features")

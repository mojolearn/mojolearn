# SPDX-License-Identifier: Apache-2.0
"""Model selection and the statistics functions at the Python boundary (audit parity-tests E, chunk 4): what the old
package's test_msel_device_boundary.py, test_msel_search_repeat_threads.py,
test_public_model_selection_verifier_gaps.py, test_ne2_search_workers.py and test_stats.py
(git e8b04101e1^:bindings/mojolearn/tests/) asserted at the API, on the package under test.

References are never computed with NumPy math here: a search's or a curve's scores are compared with the same
package's estimator fitted on the fold and scored by the same package's metric (two routes of the product); the
statistics' expected values are SciPy's documented examples and hand-computed literals, the same values
src/checks/native_tests/x_prep_stats_tests_check.mojo checks on the kernels. NumPy builds inputs and compares arrays.

PARALLEL PLAN: every test is independent (its own estimators and data, no module state written): `pytest -n <cores>`.
The thread test runs its four threads inside one test."""
import json
import math
import pickle
import threading

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ms = ml.model_selection
metrics = ml.metrics
VENDOR = ml.vendor()
TWO_DEVICES = VENDOR != "cpu"
two_devices = pytest.mark.skipif(not TWO_DEVICES, reason="a CPU-only installation has one device")
IDENTICAL = ml.column()["numeric_mode"] == "identical"

SEARCHES = [
    lambda **kw: ms.GridSearchCV(ml.Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=3, **kw),
    lambda **kw: ms.RandomizedSearchCV(ml.Ridge(), {"alpha": [0.01, 0.1, 1.0, 10.0]}, n_iter=3, cv=3, random_state=0,
                                       **kw),
]
IDS = ["grid", "randomized"]


def data(rows=240, cols=6, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.random((rows, cols), dtype=np.float32)
    y = (x @ np.arange(1, cols + 1, dtype=np.float32) + np.float32(0.25)).astype(np.float32)
    return x, y


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# ================================================================== test_msel_device_boundary


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_search_device_parameter_defaults_to_none(make):
    assert make().get_params()["device"] is None
    assert make(device=None).get_params()["device"] is None
    assert make(device="cpu").get_params()["device"] == "cpu"
    assert type(make())._PARAMS[-1] == "device"  # the last constructor parameter


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_search_refuses_an_unknown_device_in_words(make, bad):
    x, y = data(rows=30)
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        make(device=bad).fit(x, y)  # refused at construction or, at the latest, at the fit


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_search_explicit_gpu_on_a_cpu_only_installation(make):
    if TWO_DEVICES:
        assert make(device="gpu").get_params()["device"] == "gpu"
        return
    x, y = data(rows=30)
    with pytest.raises(ValueError, match="device='gpu' needs a GPU build of mojolearn.*Use device='cpu'"):
        make(device="gpu").fit(x, y)
    search = make()
    with pytest.raises(ValueError, match="Use device='cpu'"):
        search.set_params(device="gpu").fit(x, y)


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_search_set_params_refuses_an_unknown_device_and_keeps_the_search(make):
    search = make(device="cpu")
    before = search.get_params()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        search.set_params(device="metal", refit=False)
    after = search.get_params()
    assert after["device"] == "cpu" and after["refit"] is before["refit"]
    assert search.set_params(device=None).get_params()["device"] is None


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
@pytest.mark.parametrize("device", [None, "cpu"])
def test_search_pickle_carries_the_device(make, device):
    assert pickle.loads(pickle.dumps(make(device=device))).get_params()["device"] == device


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_search_on_the_cpu_selects_the_same_candidate_with_the_same_scores(make):
    x, y = data()
    default = make().fit(x, y)
    on_cpu = make(device="cpu").fit(x, y)
    assert on_cpu.best_params_ == default.best_params_
    assert same_bits(on_cpu.cv_results_["mean_test_score"], default.cv_results_["mean_test_score"])
    assert same_bits(on_cpu.predict(x), default.predict(x))
    assert on_cpu.best_estimator_.get_params()["device"] is None
    assert on_cpu.best_estimator_.vendor_used() == VENDOR


@pytest.mark.parametrize("device", [None, "cpu"])
def test_search_passes_the_members_device_through_unchanged(device):
    x, y = data()
    search = ms.GridSearchCV(ml.Ridge(device=device), {"alpha": [0.1, 1.0]}, cv=3).fit(x, y)
    best = search.best_estimator_
    assert best.get_params()["device"] == device
    assert best.vendor_used() == ("cpu" if device == "cpu" else VENDOR)
    assert search.estimator.get_params()["device"] == device


@two_devices
def test_a_search_over_the_members_device_scores_the_same_bits():
    x, y = data()
    for scoring in (None, "r2"):
        search = ms.GridSearchCV(ml.Ridge(alpha=0.5), {"device": ["gpu", "cpu"]}, cv=3, scoring=scoring).fit(x, y)
        scores = np.asarray(search.cv_results_["mean_test_score"])
        assert scores.shape == (2,)
        if IDENTICAL:
            assert scores[0].tobytes() == scores[1].tobytes()
        best = search.best_estimator_
        assert best.get_params()["device"] in ("gpu", "cpu")
        assert best.vendor_used() == ("cpu" if best.get_params()["device"] == "cpu" else VENDOR)


@two_devices
def test_a_validation_curve_over_the_members_device_matches_across_devices():
    if not IDENTICAL:
        pytest.skip("the same bits across devices are promised in identical mode")
    x, y = data()
    train, test = ms.validation_curve(ml.Ridge(alpha=0.5), x, y, param_name="device", param_range=["gpu", "cpu"],
                                      cv=3)
    train, test = np.asarray(train), np.asarray(test)
    assert train[0].tobytes() == train[1].tobytes() and test[0].tobytes() == test[1].tobytes()


def test_cross_validation_refuses_a_member_with_an_unknown_device():
    x, y = data()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        carried = ml.Ridge()
        carried.device = "tpu"
        ml.cross_val_score(carried, x, y, cv=3)


@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_search_vendor_used_is_the_best_estimators(make):
    x, y = data()
    search = make().fit(x, y)
    assert search.vendor_used() == VENDOR == search.best_estimator_.vendor_used()


@two_devices
def test_search_best_estimator_follows_a_cpu_member():
    x, y = data()
    search = ms.GridSearchCV(ml.Ridge(device="cpu"), {"alpha": [0.1, 1.0]}, cv=3).fit(x, y)
    assert search.best_estimator_.vendor_used() == "cpu"


def _verdict_text(result):
    return json.dumps(result.get("verdict"))


@two_devices
@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_check_of_a_fitted_search_matches_across_columns(make):
    x, y = data()
    result = make().fit(x, y).check(x)
    if not result.get("ran"):
        pytest.skip("check did not run here: %s" % result.get("reason"))
    assert "MATCH" in _verdict_text(result) and "MISMATCH" not in _verdict_text(result)


@two_devices
@pytest.mark.parametrize("make", SEARCHES, ids=IDS)
def test_check_fits_a_search_once_on_each_side(make):
    x, y = data()
    result = ml.check(make(), x, fit=[x, y], fit_both=True)
    result = json.loads(result) if isinstance(result, (str, bytes)) else result
    if not result.get("ran"):
        pytest.skip("check did not run here: %s" % result.get("reason"))
    assert "MATCH" in _verdict_text(result) and "MISMATCH" not in _verdict_text(result)


def test_check_of_a_search_without_a_best_estimator_does_not_run():
    x, y = data()
    search = ms.GridSearchCV(ml.Ridge(), {"alpha": [0.1, 1.0]}, cv=3, refit=False).fit(x, y)
    result = search.check(x)
    assert result["ran"] is False and result.get("reason")


@two_devices
def test_a_multi_gpu_driver_refuses_a_cpu_member_in_words():
    x, y = data()
    member = ml.Ridge(device="cpu")
    with pytest.raises(ValueError, match=r"device='cpu' is not available.*Leave device=None"):
        ml.parallel_classical.fit_gram_estimator(member, x, y, devices=(0,))
    assert not hasattr(member, "coef_")


@two_devices
def test_a_multi_gpu_driver_takes_the_default_and_the_gpu_member():
    x, y = data()
    own = ml.Ridge().fit(x, y)
    for device in (None, "gpu"):
        fitted = ml.parallel_classical.fit_gram_estimator(ml.Ridge(device=device), x, y, devices=(0,))
        if IDENTICAL:
            assert same_bits(fitted.coef_, own.coef_)
        assert fitted.get_params()["device"] == device


# ================================================================== test_msel_search_repeat_threads

_TESTS = [[0, 2, 4], [1, 3, 5], [6, 7, 8]]


def _reg():
    rng = np.random.RandomState(0)
    X = rng.rand(12, 3).astype(np.float32)
    y = (X @ np.array([1.0, 2.0, 0.5], dtype=np.float32) + 1.0).astype(np.float32)
    return X, np.abs(y) + 0.5


def _cls():
    X = np.array([[0.0, 0.1], [0.2, 0.0], [1.0, 1.1], [1.2, 0.9], [2.0, 2.1], [2.2, 1.9],
                  [0.1, 0.3], [1.1, 1.0], [2.1, 2.0], [0.3, 0.2], [1.3, 1.2], [2.3, 2.2]], dtype=np.float32)
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int32)
    return X, y


def _folds(n):
    every = list(range(n))
    return [(np.array([i for i in every if i not in t]), np.array(t)) for t in _TESTS]


def _search_ridge_r2(_):
    X, y = _reg()  # fresh arrays every call
    scorer = ms.make_scorer(metrics.r2_score)
    search = ms.GridSearchCV(ml.Ridge(), {"alpha": [1.0]}, cv=_folds(len(X)), scoring=scorer,
                             error_score="raise", refit=False).fit(X, y)
    return np.array([search.cv_results_["split%d_test_score" % f][0] for f in range(3)])


def _search_logistic_accuracy(_):
    X, y = _cls()
    scorer = ms.make_scorer(metrics.accuracy_score, normalize=False)
    search = ms.GridSearchCV(ml.LogisticRegression(max_iter=50), {"C": [1.0]}, cv=_folds(len(X)),
                             scoring=scorer, error_score="raise", refit=False).fit(X, y)
    return np.array([search.cv_results_["split%d_test_score" % f][0] for f in range(3)])


def _cvs_linear_svc(_):
    X, y = _cls()
    return np.asarray(ml.cross_val_score(ml.LinearSVC(), X, y, cv=3))


def _cvs_ridge_r2(_):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 2)).astype("f4")
    y = (x[:, 0] + x[:, 1]).astype("f4")
    return np.asarray(ml.cross_val_score(ml.Ridge(), x, y, cv=3, scoring="r2"))


CALLS = [_search_ridge_r2, _search_logistic_accuracy, _cvs_linear_svc, _cvs_ridge_r2]


@pytest.mark.parametrize("call", CALLS, ids=[c.__name__ for c in CALLS])
def test_repeated_calls_give_the_first_calls_scores(call):
    first = call(0)
    for i in range(12):
        got = call(i)
        assert np.array_equal(got, first, equal_nan=True), (i, got, first)


@pytest.mark.parametrize("call", CALLS, ids=[c.__name__ for c in CALLS])
def test_concurrent_calls_give_one_calls_scores(call):
    first = call(0)
    barrier = threading.Barrier(4)
    results, errors = [None] * 4, []

    def worker(i):
        try:
            barrier.wait()
            results[i] = [call(i) for _ in range(3)]
        except BaseException as error:  # re-raised below
            errors.append(error)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=600)
        assert not t.is_alive(), "a thread did not finish within 600 s"
    if errors:
        raise errors[0]
    for i, got in enumerate(r for rows in results for r in rows):
        assert np.array_equal(got, first, equal_nan=True), (i, got, first)


def test_ridge_search_scores_are_the_folds_own_fits():
    X, y = _reg()
    want = []
    for train, test in _folds(len(X)):
        est = ml.Ridge(alpha=1.0).fit(X[train], y[train])
        want.append(float(metrics.r2_score(y[test], est.predict(X[test]))))
    np.testing.assert_allclose(_search_ridge_r2(0), want, rtol=1e-5, atol=1e-6)


# ================================================================== test_public_model_selection_verifier_gaps


def gaps_data():
    rng = np.random.default_rng(407)
    x = rng.normal(size=(36, 3)).astype("f4")
    y = (x @ np.array([0.5, -0.25, 0.75], dtype="f4") + np.float32(0.2)).astype("f4")
    return x, y


def neg_mse(model, x, y):
    return -float(metrics.mean_squared_error(y, model.predict(x)))


def test_check_cv_partitions_and_scorers_match_r2():
    x, y = gaps_data()
    folds = [(np.asarray(a), np.asarray(b)) for a, b in ms.check_cv(3, y, classifier=False).split(x, y)]
    assert len(folds) == 3
    assert sorted(int(i) for _, b in folds for i in b) == list(range(len(x)))
    for train, test in folds:
        assert not set(train.tolist()) & set(test.tolist()) and len(train) + len(test) == len(x)
    names = ms.get_scorer_names()
    assert list(names) == sorted(set(names)) and "r2" in names
    model = ml.Ridge(alpha=0.5, numeric_mode="identical").fit(x, y)
    want = float(metrics.r2_score(y, model.predict(x)))
    assert ms.get_scorer("r2")(model, x, y) == pytest.approx(want, rel=2e-5, abs=2e-6)
    made = ms.make_scorer(metrics.r2_score, response_method="predict", numeric_mode="identical")
    assert made(model, x, y) == pytest.approx(want, rel=2e-5, abs=2e-6)
    with pytest.raises(ValueError):
        ms.get_scorer("missing-metric-name")


def test_validation_curve_matches_independently_fit_fold_models():
    x, y = gaps_data()
    alphas = [0.5, 2.0]
    folds = [(np.asarray(a), np.asarray(b)) for a, b in ms.KFold(3).split(x, y)]
    train, test = ms.validation_curve(ml.Ridge(numeric_mode="identical"), x, y, param_name="alpha",
                                      param_range=alphas, cv=folds, scoring="neg_mean_squared_error", n_jobs=1,
                                      error_score="raise")
    want_train = [[neg_mse(ml.Ridge(alpha=a, numeric_mode="identical").fit(x[tr], y[tr]), x[tr], y[tr])
                   for tr, _ in folds] for a in alphas]
    want_test = [[neg_mse(ml.Ridge(alpha=a, numeric_mode="identical").fit(x[tr], y[tr]), x[te], y[te])
                  for tr, te in folds] for a in alphas]
    np.testing.assert_allclose(np.asarray(train), want_train, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(np.asarray(test), want_test, rtol=2e-5, atol=2e-6)


def test_learning_curve_matches_native_models_on_each_training_prefix():
    x, y = gaps_data()
    folds = [(np.asarray(a), np.asarray(b)) for a, b in ms.KFold(3).split(x, y)]
    sizes, train, test = ms.learning_curve(ml.Ridge(numeric_mode="identical"), x, y, cv=folds,
                                           train_sizes=[0.5, 1.0], shuffle=False,
                                           scoring="neg_mean_squared_error", n_jobs=1, error_score="raise")
    assert [int(s) for s in np.asarray(sizes)] == [12, 24]
    want_train, want_test = [], []
    for size in (12, 24):
        fits = [(ml.Ridge(numeric_mode="identical").fit(x[tr[:size]], y[tr[:size]]), tr[:size], te)
                for tr, te in folds]
        want_train.append([neg_mse(m, x[tr], y[tr]) for m, tr, _ in fits])
        want_test.append([neg_mse(m, x[te], y[te]) for m, _, te in fits])
    np.testing.assert_allclose(np.asarray(train), want_train, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(np.asarray(test), want_test, rtol=2e-5, atol=2e-6)


def test_randomized_search_fit_predict_score_and_refit_state():
    x, y = gaps_data()
    search = ms.RandomizedSearchCV(ml.Ridge(numeric_mode="identical"), {"alpha": [0.5, 2.0]}, n_iter=2,
                                   random_state=7, cv=3, n_jobs=1, error_score="raise")
    assert search.fit(x, y) is search
    assert search.best_params_["alpha"] in (0.5, 2.0)
    assert len(search.cv_results_["params"]) == 2
    expected = ml.Ridge(alpha=search.best_params_["alpha"], numeric_mode="identical").fit(x, y)
    np.testing.assert_array_equal(np.asarray(search.predict(x)), np.asarray(expected.predict(x)))
    assert search.score(x, y) == expected.score(x, y)
    unrefitted = ms.RandomizedSearchCV(ml.Ridge(numeric_mode="identical"), {"alpha": [0.5]}, n_iter=1, refit=False,
                                       cv=3, n_jobs=1, error_score="raise").fit(x, y)
    with pytest.raises(AttributeError):
        unrefitted.predict(x)


def test_randomized_search_classification_response_delegations():
    x, _ = gaps_data()
    y = (x[:, 0] > 0).astype("i8")
    search = ms.RandomizedSearchCV(ml.LogisticRegression(max_iter=30), {"C": [0.5, 2.0]}, n_iter=2, random_state=7,
                                   cv=3, n_jobs=1, error_score="raise").fit(x, y)
    probability = np.asarray(search.predict_proba(x))
    decision = np.asarray(search.decision_function(x))
    np.testing.assert_array_equal(probability, np.asarray(search.best_estimator_.predict_proba(x)))
    np.testing.assert_array_equal(decision, np.asarray(search.best_estimator_.decision_function(x)))
    np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=1e-6)
    assert probability.shape == (len(x), 2) and np.isfinite(decision).all()


def test_randomized_search_transform_delegates_to_the_refitted_scaler():
    x, _ = gaps_data()
    reconstruction = ms.make_scorer(metrics.mean_squared_error, greater_is_better=False,
                                    response_method="transform", numeric_mode="identical")
    search = ms.RandomizedSearchCV(ml.StandardScaler(numeric_mode="identical"), {"with_mean": [False, True]},
                                   scoring=reconstruction, n_iter=2, random_state=7, cv=3, n_jobs=1,
                                   error_score="raise").fit(x, x)
    np.testing.assert_array_equal(np.asarray(search.transform(x)), np.asarray(search.best_estimator_.transform(x)))


# ================================================================== test_ne2_search_workers


def _labels(n=60, k=3, seed=5):
    return np.random.default_rng(seed).integers(0, k, size=n).astype("i8")


def _pairs(splits):
    return [(np.asarray(tr).tobytes(), np.asarray(te).tobytes()) for tr, te in splits]


@pytest.mark.parametrize("test_size,n_test", [(0.25, 15), (0.5, 30), (9, 9)])
def test_stratified_shuffle_split_invariants(test_size, n_test):
    y = _labels()
    x = np.zeros((len(y), 2), dtype="f4")
    splitter = ms.StratifiedShuffleSplit(n_splits=4, test_size=test_size, random_state=3)
    first = list(splitter.split(x, y))
    assert _pairs(first) == _pairs(list(splitter.split(x, y)))
    classes = set(y.tolist())
    for train, test in first:
        train, test = np.asarray(train), np.asarray(test)
        assert train.dtype == np.int64 and test.dtype == np.int64
        assert len(test) == n_test and len(train) == len(y) - n_test
        assert not set(train.tolist()) & set(test.tolist())
        assert len(set(train.tolist())) == len(train) and len(set(test.tolist())) == len(test)
        assert set(y[train].tolist()) == classes and set(y[test].tolist()) == classes
    assert _pairs(first[:1]) != _pairs(first[1:2])


def test_permutation_test_score_with_groups_is_deterministic():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(48, 3)).astype("f4")
    y = (x[:, 0] - x[:, 1]).astype("f4")
    groups = np.repeat(np.arange(6), 8).astype("i8")
    args = dict(groups=groups, cv=ms.KFold(3), n_permutations=5, random_state=4)
    one = ms.permutation_test_score(ml.Ridge(alpha=1.0), x, y, **args)
    two = ms.permutation_test_score(ml.Ridge(alpha=1.0), x, y, **args)
    assert one[0] == two[0] and one[2] == two[2]
    assert np.asarray(one[1]).tobytes() == np.asarray(two[1]).tobytes()


SPLITTERS = [
    lambda: ms.KFold(3), lambda: ms.KFold(3, shuffle=True, random_state=1), lambda: ms.StratifiedKFold(3),
    lambda: ms.GroupKFold(3), lambda: ms.StratifiedGroupKFold(3), lambda: ms.TimeSeriesSplit(3),
    lambda: ms.LeaveOneOut(), lambda: ms.LeavePOut(2), lambda: ms.LeaveOneGroupOut(), lambda: ms.LeavePGroupsOut(2),
    lambda: ms.ShuffleSplit(3, random_state=0), lambda: ms.GroupShuffleSplit(3, random_state=0),
    lambda: ms.StratifiedShuffleSplit(3, random_state=0),
    lambda: ms.RepeatedKFold(n_splits=2, n_repeats=2, random_state=0),
    lambda: ms.RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=0),
]


@pytest.mark.parametrize("make", SPLITTERS, ids=[str(i) for i in range(len(SPLITTERS))])
def test_every_splitter_kind_splits_and_counts(make):
    y = np.array([0, 1] * 6, dtype="i8")
    groups = np.repeat(np.arange(4), 3).astype("i8")
    x = np.zeros((len(y), 2), dtype="f4")
    splitter = make()
    splits = list(splitter.split(x, y, groups))
    assert len(splits) == splitter.get_n_splits(x, y, groups)
    assert _pairs(splits) == _pairs(list(make().split(x, y, groups)))


@pytest.mark.parametrize("groups,distinct", [
    (np.array([3, 1, 3, 2, 1, 7], dtype="i8"), 4), (np.array([3, 1, 3, 2, 1, 7], dtype="i4"), 4),
    ([3, 1, 3, 2, 1, 7], 4), (np.array([0.5, 1.0, 0.5, 2.0, 1.0, 1.0]), 3), (["a", "b", "a", "c", "b", "b"], 3),
], ids=["i8", "i4", "list", "f8", "text"])
def test_group_count_matches_the_distinct_labels(groups, distinct):
    x = np.zeros((6, 1), dtype="f4")
    assert ms.LeaveOneGroupOut().get_n_splits(x, None, groups) == distinct
    assert ms.LeavePGroupsOut(2).get_n_splits(x, None, groups) == distinct * (distinct - 1) // 2


# ================================================================== test_stats

MALES = [19, 22, 16, 29, 24]
FEMALES = [20, 11, 17, 12]
D15 = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]
PS = [0.01, 0.04, 0.03, 0.2]
ZEROS = [0, 0, 1, -2, 3, 4, -5, 6]
YUEN_A = (56, 128.6, 12, 123.8, 64.34, 78, 763.3)
YUEN_B = (1.1, 2.9, 4.2)


def test_mannwhitneyu_result_object_and_known_values():
    res = ml.mannwhitneyu(MALES, FEMALES, method="exact")
    assert type(res).__name__ == "MannwhitneyuResult"
    assert isinstance(res.statistic, float) and isinstance(res.pvalue, float)
    u, p = res
    assert u == 17.0 and res[0] == 17.0 and len(res) == 2
    assert math.isclose(p, 1 / 9, rel_tol=1e-6)
    assert not hasattr(res, "zstatistic")
    assert math.isclose(ml.mannwhitneyu(MALES, FEMALES, method="asymptotic").pvalue, 0.11134688653314041,
                        rel_tol=2e-5)
    assert hasattr(ml.mannwhitneyu(MALES, FEMALES, method="asymptotic"), "zstatistic")
    nocc = ml.mannwhitneyu(MALES, FEMALES, use_continuity=False, method="asymptotic")
    assert math.isclose(nocc.pvalue, 0.0864107329737, rel_tol=2e-5)
    less = ml.mannwhitneyu(FEMALES, MALES, alternative="less", method="exact")
    assert less.statistic == 3.0 and math.isclose(less.pvalue, 1 / 18, rel_tol=1e-6)


@pytest.mark.parametrize("needle,call", [
    ("alternative", lambda: ml.mannwhitneyu(MALES, FEMALES, alternative="bigger")),
    ("method", lambda: ml.mannwhitneyu(MALES, FEMALES, method="permutation")),
    ("method", lambda: ml.mannwhitneyu(MALES, FEMALES, method=object())),
    ("use_continuity", lambda: ml.mannwhitneyu(MALES, FEMALES, use_continuity="yes")),
    ("", lambda: ml.mannwhitneyu([], FEMALES)),
    (r"2\*\*62", lambda: ml.mannwhitneyu(np.arange(40.0), np.arange(40.0) + 0.5, method="exact")),
    ("same shape", lambda: ml.mannwhitneyu(np.ones((5, 3)), np.ones((4, 2)))),
], ids=["alternative", "method", "method-object", "use_continuity", "empty", "exact-too-large", "shape"])
def test_mannwhitneyu_refusals(needle, call):
    with pytest.raises(ValueError, match=needle):
        call()


def test_batched_axis_keepdims():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4)).astype(np.float32)
    y = rng.normal(size=(25, 4)).astype(np.float32)
    res = ml.mannwhitneyu(x, y)
    assert np.asarray(res.statistic).shape == (4,) and np.asarray(res.pvalue).dtype == np.float64
    assert np.asarray(res.statistic).dtype == np.float64
    by_rows = ml.mannwhitneyu(np.ascontiguousarray(x.T), np.ascontiguousarray(y.T), axis=1)
    np.testing.assert_array_equal(np.asarray(by_rows.statistic), np.asarray(res.statistic))
    np.testing.assert_array_equal(np.asarray(by_rows.pvalue), np.asarray(res.pvalue))
    assert np.asarray(ml.mannwhitneyu(x, y, keepdims=True).pvalue).shape == (1, 4)
    one = ml.mannwhitneyu(x[:, 1].copy(), y[:, 1].copy())
    assert isinstance(one.pvalue, float) and one.pvalue == float(np.asarray(res.pvalue)[1])
    assert isinstance(ml.mannwhitneyu(x, y, axis=None).statistic, float)


def test_nan_policy():
    x = np.array([19, np.nan, 22, 16, 29, 24], dtype=np.float32)
    prop = ml.mannwhitneyu(x, FEMALES)
    assert math.isnan(prop.statistic) and math.isnan(prop.pvalue)
    assert ml.mannwhitneyu(x, FEMALES, nan_policy="omit", method="exact").statistic == 17.0
    with pytest.raises(ValueError, match="nan"):
        ml.mannwhitneyu(x, FEMALES, nan_policy="raise")
    with pytest.raises(ValueError, match="nan_policy"):
        ml.ttest_ind(x, FEMALES, nan_policy="ignore")


def test_ranksums_result_object():
    res = ml.ranksums(MALES, FEMALES)
    assert type(res).__name__ == "RanksumsResult" and not hasattr(res, "zstatistic")
    assert math.isclose(res.statistic, 1.7146428199482247, rel_tol=2e-6)
    assert math.isclose(res.pvalue, 0.0864107329737, rel_tol=2e-5)


def test_wilcoxon_result_object_values_and_refusals():
    res = ml.wilcoxon(D15)
    assert type(res).__name__ == "WilcoxonResult"
    assert res.statistic == 24.0 and math.isclose(res.pvalue, 0.041259765625, rel_tol=1e-6)
    greater = ml.wilcoxon(D15, alternative="greater")
    assert greater.statistic == 96.0 and math.isclose(greater.pvalue, 0.0206298828125, rel_tol=1e-6)
    assert math.isclose(ml.wilcoxon(D15, method="asymptotic").zstatistic, -2.0446665, rel_tol=2e-6)
    assert ml.wilcoxon(np.array(D15) + 100.0, np.full(15, 100.0)).statistic == 24.0
    assert ml.wilcoxon(ZEROS, zero_method="pratt", alternative="greater").statistic == 22.0
    assert ml.wilcoxon(ZEROS, zero_method="zsplit", alternative="greater").statistic == 23.5
    assert math.isclose(ml.wilcoxon(ZEROS).pvalue, 0.5625, rel_tol=1e-6)
    with pytest.raises(ValueError, match="zero_method"):
        ml.wilcoxon(D15, zero_method="drop")
    with pytest.raises(ValueError, match="same length"):
        ml.wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="60"):
        ml.wilcoxon(np.arange(1.0, 70.0), method="exact")


def test_ttests_result_objects_values_and_refusals():
    res = ml.ttest_ind(FEMALES, MALES, alternative="less")
    assert type(res).__name__ == "TtestResult"
    t, p = res
    assert math.isclose(t, -2.239334696520584, rel_tol=2e-6)
    assert math.isclose(p, 0.030068441095757924, rel_tol=2e-4)
    assert res.df == 7.0 and res.estimate == -7.0
    assert math.isclose(ml.ttest_ind(FEMALES, MALES, equal_var=False).df, 6.9288375, rel_tol=1e-5)
    yuen = ml.ttest_ind(YUEN_A, YUEN_B, trim=0.2)
    assert math.isclose(yuen.statistic, 3.4463884028073513, rel_tol=1e-4) and yuen.df == 6.0
    one = ml.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0)
    assert math.isclose(one.statistic, 2.3040755, rel_tol=1e-5) and one.df == 4.0
    rel = ml.ttest_rel([5.0, 6.0, 7.0, 9.0], [4.0, 6.5, 5.0, 7.0])
    assert math.isclose(rel.statistic, 1.9044331, rel_tol=1e-5) and rel.df == 3.0
    x = np.random.default_rng(1).normal(size=(20, 3)).astype(np.float32)
    assert np.asarray(ml.ttest_1samp(x, np.array([0.0, 0.5, -0.5], dtype=np.float32)).statistic).shape == (3,)
    with pytest.raises(ValueError, match="trim"):
        ml.ttest_ind(YUEN_A, YUEN_B, trim=0.5)
    with pytest.raises(ValueError, match="method"):
        ml.ttest_ind(YUEN_A, YUEN_B, method=object())
    with pytest.raises(ValueError, match="popmean"):
        ml.ttest_1samp(x, [0.0, 1.0])


# Benjamini-Hochberg of PS (sorted 0.01, 0.03, 0.04, 0.2 times 4 / i, the running minimum from the top) and
# Benjamini-Yekutieli = BH times 1 + 1/2 + 1/3 + 1/4 = 25 / 12, capped at 1: literals
BH = [0.04, 0.16 / 3, 0.16 / 3, 0.2]
BY = [0.04 * 25 / 12, 0.16 / 3 * 25 / 12, 0.16 / 3 * 25 / 12, 0.2 * 25 / 12]


def test_false_discovery_control_values_axes_and_refusals():
    np.testing.assert_allclose(np.asarray(ml.false_discovery_control(PS)), BH, rtol=2e-6)
    np.testing.assert_allclose(np.asarray(ml.false_discovery_control(PS, method="by")), BY, rtol=2e-6)
    m = np.array([PS, PS[::-1]], dtype=np.float32)
    rows = np.asarray(ml.false_discovery_control(m, axis=1))
    cols = np.asarray(ml.false_discovery_control(np.ascontiguousarray(m.T), axis=0))
    assert rows.shape == (2, 4) and cols.shape == (4, 2)
    np.testing.assert_array_equal(rows, cols.T)
    assert np.asarray(ml.false_discovery_control(m, axis=None)).shape == (8,)
    for bad in ([0.1, 1.5], [0.1, float("nan")]):
        with pytest.raises(ValueError, match="between 0 and 1"):
            ml.false_discovery_control(bad)
    with pytest.raises(ValueError, match="method"):
        ml.false_discovery_control(PS, method="holm")


def test_multipletests_values_forms_and_refusals():
    reject, corrected, sidak, bonf = ml.multipletests(PS, method="holm")
    np.testing.assert_allclose(np.asarray(corrected), [0.04, 0.09, 0.09, 0.2], rtol=2e-6)
    assert np.asarray(reject).tolist() == [True, False, False, False]
    assert np.asarray(reject).dtype == np.bool_
    assert math.isclose(bonf, 0.0125) and math.isclose(sidak, 1 - 0.95 ** 0.25)
    np.testing.assert_allclose(np.asarray(ml.multipletests(PS)[1]), [0.03940399, 0.087327, 0.087327, 0.2], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ml.multipletests(PS, method="bonferroni")[1]), [0.04, 0.16, 0.12, 0.8],
                               rtol=2e-6)
    np.testing.assert_allclose(np.asarray(ml.multipletests(PS, method="fdr_bh", returnsorted=True)[1]), BH, rtol=2e-6)
    rej_ho, ho, _, _ = ml.multipletests(PS, method="hommel")
    np.testing.assert_allclose(np.asarray(ho), [0.04, 0.08, 0.06, 0.2], rtol=1e-12)
    assert np.asarray(rej_ho).tolist() == [True, False, False, False]
    rej_sh, sh, _, _ = ml.multipletests(PS, method="sh")
    np.testing.assert_allclose(np.asarray(sh), [0.04, 0.08, 0.08, 0.2], rtol=1e-12)
    assert np.asarray(rej_sh).tolist() == [True, False, False, False]
    for method in ("fdr_tsbh", "fdr_tsbky", "fdr_gbs"):
        r, c, _, _ = ml.multipletests(PS, method=method)
        assert np.asarray(c).shape == (4,) and np.asarray(r).shape == (4,)
    with pytest.raises(ValueError, match="not supported"):
        ml.multipletests(PS, method="lfdr")
    empty = ml.multipletests([], method="holm")
    assert np.asarray(empty[0]).shape == (0,) and math.isnan(empty[2]) and math.isnan(empty[3])
    with pytest.raises(ValueError, match="not recognized"):
        ml.multipletests(PS, method="nope")
    with pytest.raises(ValueError, match="1-D"):
        ml.multipletests(np.full((2, 2), 0.1))


def test_device_word_and_cpu_corrections():
    with pytest.raises(ValueError):
        ml.ttest_ind(FEMALES, MALES, device="tpu")
    ps = np.array(PS)
    assert np.asarray(ml.false_discovery_control(ps, device="cpu")).tolist() == \
        np.asarray(ml.false_discovery_control(ps)).tolist()
    assert np.asarray(ml.multipletests(ps, device="cpu")[1]).tolist() == np.asarray(ml.multipletests(ps)[1]).tolist()


def test_float64_pvalues_below_float32():
    x = np.arange(400.0, dtype=np.float32)
    p = ml.ttest_ind(x, x + 190.0).pvalue
    assert isinstance(p, float) and 0.0 < p < 1e-50
    assert 0.0 < ml.mannwhitneyu(x, x + 1000.0, method="asymptotic").pvalue < 1e-60
    adj = np.asarray(ml.false_discovery_control([1e-80, 0.5]))
    assert adj.dtype == np.float64 and 0.0 < adj[0] <= 2e-80


T_975_DF4 = 2.7764451051977987  # Student's t quantile 0.975 at 4 degrees of freedom (SciPy's t.ppf)


def test_confidence_interval():
    res = ml.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0)
    ci = res.confidence_interval()
    assert type(ci).__name__ == "ConfidenceInterval"
    low, high = ci
    half = T_975_DF4 * res.standard_error
    assert math.isclose(low, res.estimate - half, rel_tol=1e-12)
    assert math.isclose(high, res.estimate + half, rel_tol=1e-12)
    less = ml.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0, alternative="less").confidence_interval(0.9)
    assert less.low == -math.inf and less.high > res.estimate
    many = ml.ttest_ind(np.ones((6, 3)) + np.arange(6.0)[:, None], np.zeros((5, 3)) + np.arange(5.0)[:, None])
    band = many.confidence_interval(confidence_level=0.99)
    assert np.asarray(band.low).shape == (3,) and np.asarray(band.low).dtype == np.float64
    with pytest.raises(ValueError, match="confidence_level"):
        res.confidence_interval(confidence_level=1.5)


def test_permutation_method_fields():
    pm = ml.PermutationMethod()
    assert pm.n_resamples == 9999 and pm.batch is None and pm.rng is None and pm.random_state is None
    assert pm._asdict() == {"n_resamples": 9999, "batch": None}
    assert ml.PermutationMethod(5, rng=3)._asdict() == {"n_resamples": 5, "batch": None, "rng": 3}
    assert ml.MonteCarloMethod(n_resamples=99, rng=1)._asdict() == {"n_resamples": 99, "batch": None, "rvs": None,
                                                                     "rng": 1}


def test_permutation_exact_known_values():
    # the hand-enumerated nulls: Mann-Whitney's 126 splits (U >= 17 in 7), D15's 2**15 sign flips (r+ >= 96 in
    # 676), the zeros example's 2**8 flips, Student's t over FEMALES / MALES's 126 splits (5 at most the observed)
    res = ml.mannwhitneyu(MALES, FEMALES, method=ml.PermutationMethod())
    assert res.statistic == 17.0 and math.isclose(res.pvalue, 14 / 126, rel_tol=1e-12)
    assert not hasattr(res, "zstatistic")
    greater = ml.mannwhitneyu(MALES, FEMALES, alternative="greater",
                              method=ml.PermutationMethod(n_resamples=math.inf))
    assert math.isclose(greater.pvalue, 7 / 126, rel_tol=1e-12)
    w = ml.wilcoxon(D15, method=ml.PermutationMethod(n_resamples=40000))
    assert w.statistic == 24.0 and math.isclose(w.pvalue, 2 * 676 / 2 ** 15, rel_tol=1e-12)
    assert not hasattr(w, "zstatistic")
    assert math.isclose(ml.wilcoxon(ZEROS, method=ml.PermutationMethod()).pvalue, 0.5625, rel_tol=1e-12)
    t = ml.ttest_ind(FEMALES, MALES, alternative="less", method=ml.PermutationMethod())
    asy = ml.ttest_ind(FEMALES, MALES, alternative="less")
    assert t.statistic == asy.statistic and t.df == asy.df and t.standard_error == asy.standard_error
    assert math.isclose(t.pvalue, 5 / 126, rel_tol=1e-12)
    two = ml.ttest_ind(FEMALES, MALES, method=ml.PermutationMethod(batch=7))
    assert math.isclose(two.pvalue, 10 / 126, rel_tol=1e-12)


def test_resampled_pvalues_are_counts_and_reproducible():
    pm = ml.PermutationMethod(n_resamples=99, rng=5)
    p = ml.mannwhitneyu(MALES, FEMALES, method=pm).pvalue
    assert 0.0 < p <= 1.0 and abs(p * 100 - round(p * 100)) < 1e-9
    assert ml.mannwhitneyu(MALES, FEMALES, method=pm).pvalue == p
    mc = ml.ttest_ind(FEMALES, MALES, method=ml.MonteCarloMethod(n_resamples=999, rng=3))
    assert 0.0 < mc.pvalue <= 1.0 and abs(mc.pvalue * 1000 - round(mc.pvalue * 1000)) < 1e-9
    assert mc.statistic == ml.ttest_ind(FEMALES, MALES).statistic
    trimmed = ml.ttest_ind(YUEN_A, YUEN_B, trim=0.2, method=ml.MonteCarloMethod(n_resamples=199, rng=2))
    assert 0.0 < trimmed.pvalue <= 1.0 and trimmed.df == 6.0
    w = ml.wilcoxon(D15, method=ml.PermutationMethod(rng=11))
    assert abs(w.pvalue * 10000 - round(w.pvalue * 10000)) < 1e-9
    x = np.random.default_rng(4).normal(size=(12, 3)).astype(np.float32)
    y = np.random.default_rng(5).normal(size=(10, 3)).astype(np.float32)
    batched = ml.ttest_ind(x, y, method=ml.PermutationMethod(n_resamples=199, rng=1))
    one = ml.ttest_ind(x[:, 2].copy(), y[:, 2].copy(), method=ml.PermutationMethod(n_resamples=199, rng=1))
    assert np.asarray(batched.pvalue).shape == (3,)
    assert 0.0 < float(np.asarray(batched.pvalue)[2]) <= 1.0 and 0.0 < one.pvalue <= 1.0


class PermutationMethod:  # another library's object of the same name
    n_resamples = 9999


@pytest.mark.parametrize("kind,needle,call", [
    (TypeError, "rvs", lambda: ml.ttest_ind(FEMALES, MALES, method=ml.MonteCarloMethod(rvs=lambda size: size))),
    (TypeError, "Generator", lambda: ml.mannwhitneyu(MALES, FEMALES,
                                                     method=ml.PermutationMethod(rng=np.random.default_rng(0)))),
    (TypeError, "random_state", lambda: ml.wilcoxon(D15, method=ml.PermutationMethod(random_state=1, rng=2))),
    (ValueError, "n_resamples", lambda: ml.mannwhitneyu(MALES, FEMALES, method=ml.PermutationMethod(n_resamples=0))),
    (ValueError, "n_resamples", lambda: ml.ttest_ind(FEMALES, MALES,
                                                     method=ml.MonteCarloMethod(n_resamples=math.inf))),
    (ValueError, "batch", lambda: ml.ttest_ind(FEMALES, MALES, method=ml.PermutationMethod(batch=0))),
    (ValueError, "MonteCarloMethod", lambda: ml.mannwhitneyu(MALES, FEMALES, method=ml.MonteCarloMethod())),
    (ValueError, "seed", lambda: ml.ttest_ind(FEMALES, MALES, method=ml.PermutationMethod(rng=-1))),
    (ValueError, "another library", lambda: ml.wilcoxon(D15, method=PermutationMethod())),
], ids=["rvs", "generator", "random_state", "n_resamples", "n_resamples-inf", "batch", "montecarlo-mwu", "seed",
        "foreign"])
def test_resampling_refusals(kind, needle, call):
    with pytest.raises(kind, match=needle):
        call()

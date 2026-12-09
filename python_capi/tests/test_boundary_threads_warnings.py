# SPDX-License-Identifier: Apache-2.0
"""Python threads and Python warnings at the adapter boundary (lane mrun-py, 2026-12-09; AGENTS.md part 5: what is
Python's). Threads: concurrent and repeated searches and cross-validations on fresh Python arrays give one call's
scores; two Python threads calling partial_fit on one MLP either both train or one is refused "already training", and
the state equals that many serial calls. Warnings: a feature-names warning is a UserWarning attributed to the
CALLER's line (and an error filter stops the call); DataFrame columns are kept, reordered columns refused; the core's
notice of a weighted BaggingClassifier without bootstrap reaches Python as scikit-learn's UserWarning.

Successor rows: checks-a 124, 180, 181, 235, 259, 260, 266. Every compared value is the library's own answer to the
same call made alone.

PARALLEL PLAN: every test is independent; a thread test starts its own threads (four at most)."""
import threading
import warnings

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

IDENTICAL = ml.column()["numeric_mode"] == "identical"

# ---- repeated and concurrent searches give one call's scores (checks-a 259, 260)

_TESTS = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]


def _folds(n):
    every = list(range(n))
    return [(np.array([i for i in every if i not in t]), np.array(t)) for t in _TESTS]


def _reg():
    X = np.array([[((5 * i + 3 * j) % 13) / 6.5 - 1.0 for j in range(3)] for i in range(12)], dtype=np.float32)
    y = np.array([float(X[i, 0]) * 2.0 - float(X[i, 2]) + ((i % 3) - 1) * 0.1 for i in range(12)], dtype=np.float32)
    return X, y


def _cls():
    X = np.array([[0.0, 0.1], [0.2, 0.0], [1.0, 1.1], [1.2, 0.9], [2.0, 2.1], [2.2, 1.9],
                  [0.1, 0.3], [1.1, 1.0], [2.1, 2.0], [0.3, 0.2], [1.3, 1.2], [2.3, 2.2]], dtype=np.float32)
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int32)
    return X, y


def _search_ridge_r2(_):
    X, y = _reg()  # fresh arrays every call
    scorer = ml.model_selection.make_scorer(ml.metrics.r2_score)
    search = ml.model_selection.GridSearchCV(ml.Ridge(), {"alpha": [1.0]}, cv=_folds(len(X)), scoring=scorer,
                                             error_score="raise", refit=False).fit(X, y)
    return np.array([search.cv_results_["split%d_test_score" % f][0] for f in range(3)])


def _search_logistic_accuracy(_):
    X, y = _cls()
    scorer = ml.model_selection.make_scorer(ml.metrics.accuracy_score, normalize=False)
    search = ml.model_selection.GridSearchCV(ml.LogisticRegression(max_iter=50), {"C": [1.0]}, cv=_folds(len(X)),
                                             scoring=scorer, error_score="raise", refit=False).fit(X, y)
    return np.array([search.cv_results_["split%d_test_score" % f][0] for f in range(3)])


def _cvs_linear_svc(_):
    X, y = _cls()
    return np.asarray(ml.cross_val_score(ml.LinearSVC(), X, y, cv=3))


def _cvs_ridge_r2(_):
    x = np.array([[((7 * i + 2 * j) % 11) / 5.5 - 1.0 for j in range(2)] for i in range(30)], dtype="f4")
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


# ---- two threads' partial_fit on one MLP (checks-a 181)


def _mlp_state(model):
    if IDENTICAL:
        return model.training_digest_
    return tuple(np.asarray(a).tobytes() for a in list(model.coefs_) + list(model.intercepts_))


def test_overlapping_partial_fit_keeps_every_accepted_epoch():
    from concurrent.futures import ThreadPoolExecutor

    x = np.arange(32, dtype=np.float32).reshape(16, 2) / 16
    y = x[:, 0].copy()
    options = dict(hidden_layer_sizes=(3,), batch_size=2, random_state=7)
    model = ml.MLPRegressor(**options).partial_fit(x, y)
    start = threading.Barrier(2)

    def update():
        start.wait()
        try:
            model.partial_fit(x, y)
        except RuntimeError as error:
            assert "already training" in str(error)
            return 0
        return 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(update) for _ in range(2)]
        accepted = sum(f.result() for f in futures)
    assert accepted >= 1
    serial = ml.MLPRegressor(**options)
    for _ in range(accepted + 1):
        serial.partial_fit(x, y)
    assert _mlp_state(model) == _mlp_state(serial)
    assert (model.n_iter_, model.t_) == (serial.n_iter_, serial.t_)


# ---- feature names and warnings (checks-a 124, 180, 235, 266)


def test_partial_fit_keeps_the_first_dataframes_columns():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(np.eye(2, dtype=np.float32), columns=["left", "right"])
    model = ml.MLPRegressor(hidden_layer_sizes=(2,), random_state=2)
    model.partial_fit(frame, [0., 1.])
    with pytest.warns(UserWarning, match="feature names"):
        model.partial_fit(frame.to_numpy(), [0., 1.])
    assert list(model.feature_names_in_) == ["left", "right"]
    with pytest.raises(ValueError, match="feature names"):
        model.partial_fit(frame[["right", "left"]], [0., 1.])


@pytest.mark.parametrize("make", [lambda: ml.Ridge(alpha=1.0), lambda: ml.IsolationForest(n_estimators=4,
                                                                                         random_state=0)],
                         ids=["Ridge", "IsolationForest"])
def test_the_feature_name_warning_is_the_callers_and_an_error_filter_stops_the_call(make):
    pd = pytest.importorskip("pandas")
    x = np.array([[((3 * i + j) % 7) / 7.0 for j in range(3)] for i in range(20)], dtype=np.float32)
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    y = np.array([float(i % 4) for i in range(20)], dtype=np.float32)
    model = make()
    model.fit(frame, y) if isinstance(model, ml.Ridge) else model.fit(frame)
    query = model.predict if hasattr(model, "predict") else model.score_samples
    want = np.asarray(query(frame)).tobytes()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        got = query(x)  # the caller's line
    names = [w for w in seen if issubclass(w.category, UserWarning) and "feature names" in str(w.message)]
    assert names, [str(w.message) for w in seen]
    assert "X does not have valid feature names, but %s was fitted with feature names" % type(model).__name__ in str(
        names[0].message)
    assert names[0].filename == __file__
    assert np.asarray(got).tobytes() == want
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning):
            query(x)


def test_a_weighted_bagging_without_bootstrap_warns_in_scikit_learns_words():
    x = np.array([[((3 * i + j) % 7) / 7.0 for j in range(3)] for i in range(20)], dtype=np.float32)
    y = np.array([i % 2 for i in range(20)], dtype=np.int64)
    with pytest.warns(UserWarning, match="When fitting BaggingClassifier with sample_weight it is recommended to use "
                                         "bootstrap=True, got False."):
        ml.BaggingClassifier(n_estimators=2, bootstrap=False, random_state=0).fit(
            x, y, sample_weight=np.ones(20, dtype=np.float32))

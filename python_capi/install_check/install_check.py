# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Python install check (tools/ops/install_checks.sh): run by the INSTALLED package (`pip install mojolearn` from
the release's wheels in a fresh venv, from a directory outside the checkout, `python -I`), never by the checkout's
tree. One small fit and predict over the real library, the same fit in every language's install check: KMeans with
2 clusters and seed 0 over the 6 rows below. It prints what the library says it is (runtime_report: its version,
vendor and schema hash), the column it runs on and the predicted rows; exit 1 when the prediction is not one label per
row.

Then what only the installed Python package over the real library can show, Python threads calling the library (old
python_capi/tests/test_boundary_threads_warnings.py, in git history, moved here: no stand-in has the real library's
threads, and the forms test's thread case, test_stub_forms.py test_calls_from_threads_keep_their_own_records, shows
only the adapter's records): searches and cross-validations repeated 12 times and run by 4 threads at once give the
first call's scores; two threads' partial_fit on one MLPRegressor either both train or one is refused "already
training", and the state equals that many serial calls; four fitted KMeans each predicted by its own thread at once
answer what each answers alone (old test_runtime.py, with the library's version being the package's, its numeric
mode and vendor its column's, and SGD.step writing the caller's own array in place); on a GPU
column, two threads on the one GPU (old test_boundary_device.py) each get what its call answers alone. A failure
prints `INSTALL_CHECK error: ...` (the reason install_checks.sh shows) and exits 1. Four threads at most, a few seconds."""
import json
import sys
import threading

import numpy as np

import mojolearn as ml

X = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], dtype=np.float32)
model = ml.KMeans(n_clusters=2, random_state=0).fit(X)
labels = np.asarray(model.predict(X))
report = ml.runtime_report()
print("INSTALL_CHECK report " + (report if isinstance(report, str) else json.dumps(report, sort_keys=True, default=str)))
print("INSTALL_CHECK column " + json.dumps(ml.column(), sort_keys=True, default=str))
print("INSTALL_CHECK rows %d" % (labels.shape[0] if labels.ndim == 1 else -1))

# ---- Python threads over the real library (the old test's calls and literals)

_TESTS = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]


def _folds(n):
    every = list(range(n))
    return [(np.array([i for i in every if i not in t]), np.array(t)) for t in _TESTS]


def _reg():
    x = np.array([[((5 * i + 3 * j) % 13) / 6.5 - 1.0 for j in range(3)] for i in range(12)], dtype=np.float32)
    y = np.array([float(x[i, 0]) * 2.0 - float(x[i, 2]) + ((i % 3) - 1) * 0.1 for i in range(12)], dtype=np.float32)
    return x, y


def _cls():
    x = np.array([[0.0, 0.1], [0.2, 0.0], [1.0, 1.1], [1.2, 0.9], [2.0, 2.1], [2.2, 1.9],
                  [0.1, 0.3], [1.1, 1.0], [2.1, 2.0], [0.3, 0.2], [1.3, 1.2], [2.3, 2.2]], dtype=np.float32)
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int32)
    return x, y


def _search_ridge_r2(_):
    x, y = _reg()  # fresh arrays every call
    scorer = ml.metrics.make_scorer(ml.metrics.r2_score)
    search = ml.model_selection.GridSearchCV(ml.Ridge(), {"alpha": [1.0]}, cv=_folds(len(x)), scoring=scorer,
                                             error_score="raise", refit=False).fit(x, y)
    return np.array([search.cv_results_["split%d_test_score" % f][0] for f in range(3)])


def _search_logistic_accuracy(_):
    x, y = _cls()
    scorer = ml.metrics.make_scorer(ml.metrics.accuracy_score, normalize=False)
    search = ml.model_selection.GridSearchCV(ml.LogisticRegression(max_iter=50), {"C": [1.0]}, cv=_folds(len(x)),
                                             scoring=scorer, error_score="raise", refit=False).fit(x, y)
    return np.array([search.cv_results_["split%d_test_score" % f][0] for f in range(3)])


def _cvs_linear_svc(_):
    x, y = _cls()
    return np.asarray(ml.model_selection.cross_val_score(ml.LinearSVC(), x, y, cv=3))


def _cvs_ridge_r2(_):
    x = np.array([[((7 * i + 2 * j) % 11) / 5.5 - 1.0 for j in range(2)] for i in range(30)], dtype="f4")
    y = (x[:, 0] + x[:, 1]).astype("f4")
    return np.asarray(ml.model_selection.cross_val_score(ml.Ridge(), x, y, cv=3, scoring="r2"))


CALLS = [_search_ridge_r2, _search_logistic_accuracy, _cvs_linear_svc, _cvs_ridge_r2]
failures = []


def _repeated_calls_give_the_first_calls_scores(call):
    first = call(0)
    for i in range(12):
        got = call(i)
        if not np.array_equal(got, first, equal_nan=True):
            failures.append("%s: repeat %d answered %r, the first call %r" % (call.__name__, i, got, first))
            return


def _concurrent_calls_give_one_calls_scores(call):
    first = call(0)
    barrier = threading.Barrier(4)
    results, errors = [None] * 4, []

    def worker(i):
        try:
            barrier.wait()
            results[i] = [call(i) for _ in range(3)]
        except BaseException as error:  # reported below
            errors.append(error)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=600)
        if t.is_alive():
            failures.append("%s: a thread did not finish within 600 s" % call.__name__)
            return
    if errors:
        failures.append("%s: a thread raised %r" % (call.__name__, errors[0]))
        return
    for i, got in enumerate(r for rows in results for r in rows):
        if not np.array_equal(got, first, equal_nan=True):
            failures.append("%s: concurrent call %d answered %r, one call %r" % (call.__name__, i, got, first))
            return


def _mlp_state(mlp):
    if ml.column()["numeric_mode"] == "identical":
        return mlp.training_digest_
    return tuple(np.asarray(a).tobytes() for a in list(mlp.coefs_) + list(mlp.intercepts_))


def _overlapping_partial_fit_keeps_every_accepted_epoch():
    from concurrent.futures import ThreadPoolExecutor

    x = np.arange(32, dtype=np.float32).reshape(16, 2) / 16
    y = x[:, 0].copy()
    options = dict(hidden_layer_sizes=(3,), batch_size=2, random_state=7)
    mlp = ml.MLPRegressor(**options).partial_fit(x, y)
    start = threading.Barrier(2)

    def update():
        start.wait()
        try:
            mlp.partial_fit(x, y)
        except RuntimeError as error:
            if "already training" not in str(error):
                raise
            return 0
        return 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(update) for _ in range(2)]
        accepted = sum(f.result() for f in futures)
    if accepted < 1:
        failures.append("partial_fit: neither of two overlapping threads trained")
        return
    serial = ml.MLPRegressor(**options)
    for _ in range(accepted + 1):
        serial.partial_fit(x, y)
    if _mlp_state(mlp) != _mlp_state(serial) or (mlp.n_iter_, mlp.t_) != (serial.n_iter_, serial.t_):
        failures.append("partial_fit: two overlapping threads (%d trained) left another state than %d serial calls"
                        % (accepted, accepted + 1))


def _different_states_on_different_threads():
    # (old python_capi/tests/test_runtime.py, in git history, test_different_states_on_different_threads: four fitted
    # KMeans, each predicted 20 times by its own thread at once, answer what each predicted alone)
    x = np.array([[0.1 * ((3 * i + j) % 5) + (4.0 if i >= 6 else 0.0) for j in range(3)] for i in range(12)])
    models = [ml.KMeans(n_clusters=2, random_state=i).fit(x) for i in range(4)]
    want = [np.asarray(m.predict(x)) for m in models]
    got, errors = [None] * len(models), []

    def run(i):
        try:
            for _ in range(20):
                got[i] = np.asarray(models[i].predict(x))
        except BaseException as error:  # reported below
            errors.append(error)

    workers = [threading.Thread(target=run, args=(i,)) for i in range(len(models))]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=300)
        if t.is_alive():
            failures.append("different states: a thread did not finish within 300 s")
            return
    if errors:
        failures.append("different states: a thread raised %r" % (errors[0],))
        return
    for i, (a, b) in enumerate(zip(got, want)):
        if not np.array_equal(a, b):
            failures.append("different states: model %d's thread answered %r, alone %r" % (i, a, b))
            return


# ---- two Python threads on one GPU (old python_capi/tests/test_boundary_device.py, in git history: a GPU column only,
# as the old test skipped on the CPU column): each thread's calls answer what the same call answers alone

_ROUNDS = 6
_GX = np.array([[((7 * i + 3 * j) % 97) / 97.0 for j in range(16)] for i in range(4096)], dtype=np.float32)
_GW = np.linspace(-1.0, 1.0, 16).astype(np.float32)
_GY = (_GX @ _GW + 1.0).astype(np.float32)  # fixture data, not an expected value
_GLABELS = (_GX[:, 0] + _GX[:, 1] > 1.0).astype(np.int32)


def _ridge():
    return np.asarray(ml.Ridge(alpha=1.0).fit(_GX, _GY).predict(_GX))


def _logistic():
    return np.asarray(ml.LogisticRegression(max_iter=50).fit(_GX, _GLABELS).predict_proba(_GX))


def _kmeans():
    return np.asarray(ml.KMeans(n_clusters=3, n_init=1, random_state=0).fit(_GX).predict(_GX))


def _two_threads_on_one_gpu_give_one_calls_answers(pair):
    alone = [call() for call in pair]
    barrier = threading.Barrier(len(pair))
    results, errors = [None] * len(pair), []

    def worker(i):
        try:
            barrier.wait()
            results[i] = [pair[i]() for _ in range(_ROUNDS)]
        except BaseException as error:  # reported below
            errors.append(error)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(len(pair))]
    for t in workers:
        t.start()
    names = "+".join(call.__name__ for call in pair)
    for t in workers:
        t.join(timeout=300)
        if t.is_alive():
            failures.append("%s: a thread did not finish within 300 s (deadlock on the device lock?)" % names)
            return
    if errors:
        failures.append("%s: a thread raised %r" % (names, errors[0]))
        return
    for i, rows in enumerate(results):
        for r, got in enumerate(rows):
            if got.tobytes() != alone[i].tobytes():
                failures.append("%s: %s round %d differs from its call alone" % (names, pair[i].__name__, r))
                return


# the installed library is the package's own release (old python_capi/tests/test_runtime.py, in git history,
# test_core_version_is_the_packages: only an installed wheel pairs the two)
if ml.core_version() != ml.__version__:
    failures.append("version: the library says %r, the package %r" % (ml.core_version(), ml.__version__))
# (the same file's test_a_json_output_is_the_value_it_encodes: the library's json answers read as the values they
# encode, its numeric mode and vendor those of its column)
if ml.numeric_mode() != ml.column()["numeric_mode"] or ml.vendor() != ml.column()["vendor"]:
    failures.append("column: numeric_mode() %r and vendor() %r, the column %r" % (
        ml.numeric_mode(), ml.vendor(), ml.column()))
# (the same file's test_an_optimizer_steps_its_held_params_in_place: SGD(lr=0.5).step writes the caller's own float32
# array in place, p - 0.5 g, with momentum 0.0; only the installed library writes the caller's NumPy memory)
_p = np.asarray([0.5, -1.0, 0.25], np.float32)
_opt = ml.SGD([_p], lr=0.5)
_opt.step([np.asarray([0.25, 0.5, -0.5], np.float32)])
if _p.tolist() != [0.375, -1.25, 0.5] or _opt.momentum != 0.0:
    failures.append("SGD.step: the held params are %r (want [0.375, -1.25, 0.5] in place), momentum %r" % (
        _p.tolist(), _opt.momentum))
for _call in CALLS:
    _repeated_calls_give_the_first_calls_scores(_call)
    _concurrent_calls_give_one_calls_scores(_call)
_overlapping_partial_fit_keeps_every_accepted_epoch()
_different_states_on_different_threads()
if ml.column()["device"] != "cpu":
    for _pair in [(_ridge, _kmeans), (_logistic, _ridge), (_ridge, _ridge), (_kmeans, _logistic)]:
        _two_threads_on_one_gpu_give_one_calls_answers(_pair)
for _failure in failures:
    print("INSTALL_CHECK error: " + _failure)
if not failures:
    print("INSTALL_CHECK threads: 4 calls repeated 12 times and run by 4 threads at once, overlapping partial_fit, "
          "4 fitted states on 4 threads")
sys.exit(0 if labels.shape == (6,) and not failures else 1)

# SPDX-License-Identifier: Apache-2.0
"""Two Python threads doing GPU work on one device both finish with the results of one call alone (lane device-lock,
2026-12-06).

Every public GPU operation holds its device's lock for the whole of its device work (core/device_work_lock.mojo), so
two threads never submit to, wait on or read back from one device context at once (before: Metal crashed in the
command-buffer completion, test_msel_search_repeat_threads / test_causal_dr). The fits here are different families
(their own images and contexts on the one GPU) and the same family twice, started together from a barrier; each
thread's answers must be bit-for-bit the answers of the same call made alone. Small arrays: a few seconds in all.
"""
import threading

import numpy as np
import pytest

import mojolearn as ml

pytestmark = pytest.mark.skipif(ml.vendor() == "cpu", reason="needs a GPU installation")

THREADS = 2
# audit-device-lock: the threads must actually overlap on the device. The data is built once (no Python work between
# the barrier and the first device call), large enough that each fit spends milliseconds in device work, and every
# thread repeats its call, so without the lock their submissions interleave on one context; the whole test stays a few
# seconds.
ROUNDS = 6
_ROWS = 4096
_FEATURES = 16


def _make_data():
    rng = np.random.RandomState(0)
    X = rng.rand(_ROWS, _FEATURES).astype(np.float32)
    w = np.linspace(-1.0, 1.0, _FEATURES).astype(np.float32)
    y = (X @ w + 1.0).astype(np.float32)
    labels = (X[:, 0] + X[:, 1] > 1.0).astype(np.int32)
    return X, y, labels


_DATA = _make_data()


def _data():
    return _DATA


def _ridge(_):
    X, y, _labels = _data()
    return ml.Ridge(alpha=1.0).fit(X, y).predict(X)


def _logistic(_):
    X, _y, labels = _data()
    return ml.LogisticRegression(max_iter=50).fit(X, labels).predict_proba(X)


def _kmeans(_):
    X, _y, _labels = _data()
    return ml.KMeans(n_clusters=3, n_init=1, random_state=0).fit(X).predict(X)


def _together(calls):
    """Run calls[i] ROUNDS times on thread i, all threads released together; answers per thread."""
    barrier = threading.Barrier(len(calls))
    results = [None] * len(calls)
    errors = []

    def worker(i):
        try:
            barrier.wait()
            results[i] = [calls[i](r) for r in range(ROUNDS)]
        except BaseException as error:  # re-raised below
            errors.append(error)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(len(calls))]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=300)
        assert not t.is_alive(), "a thread did not finish within 300 s (deadlock on the device lock?)"
    if errors:
        raise errors[0]
    return results


PAIRS = [(_ridge, _kmeans), (_logistic, _ridge), (_ridge, _ridge), (_kmeans, _logistic)]


@pytest.mark.parametrize('pair', PAIRS, ids=[f'{a.__name__}+{b.__name__}' for a, b in PAIRS])
def test_two_threads_on_one_gpu_give_one_calls_answers(pair):
    alone = [call(0) for call in pair]
    for i, rows in enumerate(_together(list(pair))):
        for r, got in enumerate(rows):
            assert np.array_equal(got, alone[i]), (pair[i].__name__, r)

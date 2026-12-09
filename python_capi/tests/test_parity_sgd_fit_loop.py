# SPDX-License-Identifier: Apache-2.0
"""The SGD family's `fit_loop_` at the Python boundary: what the old package's bindings/mojolearn/tests/
test_sgd_fit_loop.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 7):
after a fit capped at K epochs with stopping off, `fit_loop_` is a tuple (int, float) of (K, milliseconds >= 0) whose
first item equals `n_iter_`, for all six classes; before a fit it raises the class `n_iter_` raises.

K == n_iter and a loop time >= 0 on both columns are also the native check src/checks/native_tests/sgd_fit_loop.mojo
(regression and one-vs-rest). PARALLEL PLAN: every case is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_K = 3

# (class name, constructor options, classification targets)
_CASES = (
    ("SGDClassifier", {"tol": None, "early_stopping": False}, True),
    ("SGDRegressor", {"tol": None, "early_stopping": False}, False),
    ("Perceptron", {"tol": None, "early_stopping": False}, True),
    ("PassiveAggressiveClassifier", {"tol": None, "early_stopping": False}, True),
    ("PassiveAggressiveRegressor", {"tol": None, "early_stopping": False}, False),
    ("SGDOneClassSVM", {"tol": None}, None),
)


def _data():
    """64 x 4 rows, labels and a linear target (input layout only)."""
    rng = np.random.default_rng(0)
    X = rng.random((64, 4), dtype=np.float32)
    labels = (X[:, 0] > 0.5).astype(np.int32)
    targets = (X[:, 0] + 2 * X[:, 1] + 3 * X[:, 2] + 4 * X[:, 3]).astype(np.float32)
    return X, labels, targets


@pytest.mark.parametrize("name, options, classes", _CASES, ids=[case[0] for case in _CASES])
def test_fit_loop_after_fit(name, options, classes):
    X, labels, targets = _data()
    model = getattr(ml, name)(max_iter=_K, random_state=0, **options)
    if classes is None:
        model.fit(X)
    else:
        model.fit(X, labels if classes else targets)
    loop = model.fit_loop_
    assert type(loop) is tuple and len(loop) == 2
    assert type(loop[0]) is int and type(loop[1]) is float
    assert loop[0] == _K == model.n_iter_
    assert loop[1] >= 0.0


@pytest.mark.parametrize("name, options, classes", _CASES, ids=[case[0] for case in _CASES])
def test_fit_loop_before_fit(name, options, classes):
    model = getattr(ml, name)(max_iter=_K, **options)
    with pytest.raises(Exception) as other:
        model.n_iter_
    with pytest.raises(type(other.value)):
        model.fit_loop_

# SPDX-License-Identifier: Apache-2.0
"""Every x_linear estimator (21 of them) fitted, predicted and scored TWICE in one process through the C library:
the second pass returns the same bytes as the first and does not hang (the regression: a device context made per
call whose buffers outlived it hung the second GPU call of a process).

Moved from the old package's test (audit parity-tests E, 2026-12-09): bindings/mojolearn/tests/
test_x_linear_repeat.py at e8b04101e1^ (same estimators, settings and LCG data). Not moved: its pinning of the old
`_expansion_linear` binding modules (`_pin`, `_backend.load_host_module`) and its GPU-equals-host comparison, which
is the release's one verification (the core verify).

The passes run in a subprocess with a timeout, so a hang fails the test instead of stalling the run; it imports the
very package this process imported (`ml.__name__`, on this process's sys.path).

PARALLEL PLAN: one subprocess; the two passes are deliberately sequential in one process (the property tested), so
this file is one unit of `pytest -n <cores>`.
"""
import os
import subprocess
import sys

import pytest

import mojolearn_capi as ml

_SCRIPT = r'''
import array
import importlib
import sys
lm = importlib.import_module(sys.argv[1])


def _data(n=96, d=5, seed=3):
    x = seed * 2654435761 + 1
    X, y, yc = [], [], []
    for i in range(n):
        row = []
        for _ in range(d):
            x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            row.append(-1.0 + 2.0 * ((x >> 40) / float(1 << 24)))
        X.append(row)
        t = 0.8 * row[0] - 0.5 * row[1] + 0.25 * row[2] + 0.05 * row[3]
        y.append(t)
        yc.append(i % 3 if d > 4 and row[4] > 0.3 else int(t > 0))
    return X, y, yc, [int(v > 0) for v in y], [1.0 + abs(v) for v in y]


def _cases():
    X, y, y3, y2, yp = _data()
    x1 = [r[0] for r in X]
    return [
        ("sgd-clf", lm.SGDClassifier(max_iter=20, tol=None, random_state=0), X, y2),
        ("sgd-reg", lm.SGDRegressor(max_iter=20, tol=None, random_state=0), X, y),
        ("poisson", lm.PoissonRegressor(), X, yp),
        ("gamma", lm.GammaRegressor(), X, yp),
        ("tweedie", lm.TweedieRegressor(power=1.5), X, yp),
        ("huber", lm.HuberRegressor(), X, y),
        ("bayes-ridge", lm.BayesianRidge(), X, y),
        ("ard", lm.ARDRegression(), X, y),
        ("lars", lm.Lars(), X, y),
        ("lasso-lars", lm.LassoLars(alpha=0.01), X, y),
        ("quantile", lm.QuantileRegressor(alpha=0.0), X, y),
        ("perceptron", lm.Perceptron(max_iter=20, random_state=0), X, y3),
        ("pa-clf", lm.PassiveAggressiveClassifier(max_iter=20, random_state=0), X, y2),
        ("pa-reg", lm.PassiveAggressiveRegressor(max_iter=20, random_state=0), X, y),
        ("sgd-ocsvm", lm.SGDOneClassSVM(max_iter=20, tol=None, random_state=0), X, None),
        ("ridge-clf", lm.RidgeClassifier(), X, y3),
        ("ridge-cv", lm.RidgeCV(), X, y),
        ("lasso-cv", lm.LassoCV(cv=3, n_alphas=5), X, y),
        ("enet-cv", lm.ElasticNetCV(cv=3, n_alphas=5, l1_ratio=[0.5, 0.9]), X, y),
        ("logistic-cv", lm.LogisticRegressionCV(Cs=3, cv=3, max_iter=30), X, y2),
        ("isotonic", lm.IsotonicRegression(), x1, y),
    ]


def _bytes(v):
    if hasattr(v, "tolist"):
        v = v.tolist()
    flat = []

    def walk(o):
        if isinstance(o, (list, tuple)):
            for e in o:
                walk(e)
        else:
            flat.append(float(o))

    walk(v)
    return bytes(array.array("d", flat))


def _run():
    out = []
    for name, est, X, y in _cases():
        est.fit(X) if y is None else est.fit(X, y)
        parts = [_bytes(est.predict(X))]
        for attr in ("coef_", "intercept_"):
            try:
                parts.append(_bytes(getattr(est, attr)))
            except AttributeError:
                pass
        if hasattr(type(est), "decision_function"):
            parts.append(_bytes(est.decision_function(X)))
        out.append((name, b"".join(parts)))
    return out


first, second = _run(), _run()
moved = [n for (n, a), (_, b) in zip(first, second) if a != b]
print("PASSES", len(first), len(second))
assert not moved, "a second call in the same process moved the bytes: %r" % moved
'''


def test_every_x_linear_estimator_twice_in_one_process():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _SCRIPT, ml.__name__], env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert "PASSES 21 21" in proc.stdout

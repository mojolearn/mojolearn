#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 7): scikit-learn's SVC answers on the old tests' data, pinned as a fixture so
python_capi/tests/test_parity_svc.py compares the public SVC with stored numbers and never computes one (AGENTS.md
"Testing is in Mojo": a reference is a stored fixture).

    python3 -I tools/oracle/gen_parity_svc.py [--write]

Without --write it reports whether src/checks/native_tests/fixtures/parity_svc/sklearn.json differs from what it
would write (exit 1 when it does); with --write it rewrites it. Nothing here is imported by a test or by the product.

Reference (the old tests bindings/mojolearn/tests/test_svc_multiclass.py, test_svc_poly.py and
test_svc_probability.py at e8b04101e1^, their scikit-learn arms):
- "multiclass": 240 rows, 4 classes (seed 5); SVC(rbf, gamma 0.1, tol 1e-4, ovo): n_support_, dual_coef_ shape,
  intercept_, decision_function (ovo and ovr), predict; SVC(..., ovr, break_ties=True).predict. Tolerances in the
  test: atol 5e-2 on intercepts and decisions, >= 0.99 of the predictions equal.
- "linear": 240 rows, 3 classes; SVC(linear, C 0.5, tol 1e-4).coef_ (atol 5e-2).
- "poly": 300 rows (seed 11); SVC(C 1, poly, degree 3, gamma 0.25, coef0 1, tol 1e-3).predict (>= 0.97 equal).
- "proba2", "proba3": 180 rows, 2 / 3 classes; SVC(rbf, gamma 0.1, probability, random_state 3).predict_proba
  (argmax equal on > 0.95 of the rows, max |difference| < 0.25).
The inputs are written into the fixture (the test reads them; no random stream is shared).

Parallel plan: five independent fits of a few hundred rows; one process (the cost is well under a second, under the
size where splitting pays). Serial by nature at this size, so it gets no rented host.
"""
import json
import os
import sys

import numpy as np
from sklearn.svm import SVC

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_svc", "sklearn.json")


def _blobs(n, k, seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.5, size=(k, 5))
    y = np.arange(n) % k
    x = (centers[y] + rng.normal(size=(n, 5))).astype(np.float32)
    return x, y.astype(np.int64)


def _poly_data():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(300, 4)).astype(np.float32)
    y = ((x[:, 0] * x[:, 1] + 0.5 * x[:, 2]) > 0).astype(np.float32)
    return x, y


def _l(a):
    return np.asarray(a).tolist()


def build():
    out = {}
    x, y = _blobs(240, 4, 5)
    r = SVC(kernel="rbf", gamma=0.1, tol=1e-4, decision_function_shape="ovo").fit(x, y)
    case = {"x": _l(x), "y": _l(y), "n_support": _l(r.n_support_), "dual_coef_shape": list(r.dual_coef_.shape),
            "intercept": _l(r.intercept_), "decision_ovo": _l(r.decision_function(x)), "predict": _l(r.predict(x))}
    r.decision_function_shape = "ovr"
    case["decision_ovr"] = _l(r.decision_function(x))
    t = SVC(kernel="rbf", gamma=0.1, tol=1e-4, decision_function_shape="ovr", break_ties=True).fit(x, y)
    case["predict_break_ties"] = _l(t.predict(x))
    out["multiclass"] = case
    x, y = _blobs(240, 3, 5)
    r = SVC(kernel="linear", C=0.5, tol=1e-4).fit(x, y)
    out["linear"] = {"x": _l(x), "y": _l(y), "coef": _l(r.coef_)}
    x, y = _poly_data()
    r = SVC(C=1.0, kernel="poly", degree=3, gamma=0.25, coef0=1.0, tol=1e-3).fit(x, y)
    out["poly"] = {"x": _l(x), "y": _l(y), "predict": _l(r.predict(x))}
    for k in (2, 3):
        x, y = _blobs(180, k, 5)
        r = SVC(kernel="rbf", gamma=0.1, probability=True, random_state=3).fit(x, y)
        out["proba%d" % k] = {"x": _l(x), "y": _l(y), "proba": _l(r.predict_proba(x))}
    return out


def main(argv):
    text = json.dumps(build(), sort_keys=True) + "\n"
    old = open(OUT).read() if os.path.exists(OUT) else None
    if "--write" in argv:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as f:
            f.write(text)
        print("wrote", OUT)
        return 0
    same = old == text
    print("fixture", "up to date" if same else "differs (run with --write)", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

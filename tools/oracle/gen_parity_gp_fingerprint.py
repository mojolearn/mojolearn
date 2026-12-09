#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the reference posterior of a Gaussian-process regressor over the fingerprint kernels,
pinned as a fixture so python_capi/tests/test_parity_gp_fingerprint.py compares the public GaussianProcessRegressor
with a stored number and never computes one (AGENTS.md "Testing is in Mojo": a reference is a stored fixture).

    python3 -I tools/oracle/gen_parity_gp_fingerprint.py [--write]

Without --write it reports whether src/checks/native_tests/fixtures/parity_gp_fingerprint/posterior.json differs
from what it would write (exit 1 when it does); with --write it rewrites it. Nothing here is imported by a test or by
the product.

Reference (the old test bindings/mojolearn/tests/test_gp_fingerprint.py at e8b04101e1^, its NumPy oracle):
- Tanimoto on 0/1 float rows, xy / (|x|^2 + |y|^2 - xy), 1 where the denominator is 0; MinMax on counts,
  sum min / sum max, 1 where sum max is 0.
- case "tanimoto": K = 2 T(X, X), Ks = 2 T(Q, X), alpha 0.05: mean = Ks (K + alpha I)^-1 y, std =
  sqrt(max(2 - diag(Ks (K + alpha I)^-1 Ks^T), 0)); tolerances rtol 2e-3 atol 2e-3 (mean), atol 5e-3 (std).
- case "minmax": kernel ConstantKernel(1.5) * MinMaxKernel(2.0) + WhiteKernel(0.1), alpha 2^-20:
  K = 3 M(X, X) + 0.1 I, Ks = 3 M(Q, X); mean = Ks (K + alpha I)^-1 y; rtol 2e-3 atol 2e-3.
All in float64. The inputs are written into the fixture (the test reads them; no random stream is shared).

Parallel plan: two independent cases, each a few hundred cells; one process (the cost is milliseconds, under the
size where splitting pays). Serial by nature at this size, so it gets no rented host.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_gp_fingerprint", "posterior.json")


def _bits(n, d=128, rate=0.1, seed=0):
    bits = (np.random.default_rng(seed).random((n, d)) < rate).astype(np.float32)
    bits[1] = 0.0
    return bits


def _counts(n, d=64, seed=1):
    c = np.random.default_rng(seed).poisson(0.5, size=(n, d)).astype(np.float32)
    c[2] = 0.0
    return c


def _tanimoto(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    xy = a @ b.T
    den = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - xy
    return np.where(den > 0, xy / np.where(den > 0, den, 1.0), 1.0)


def _minmax(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    lo = np.minimum(a[:, None, :], b[None, :, :]).sum(-1)
    hi = np.maximum(a[:, None, :], b[None, :, :]).sum(-1)
    return np.where(hi > 0, lo / np.where(hi > 0, hi, 1.0), 1.0)


def build():
    X = _bits(48)
    y = X[:, :12].sum(1).astype(np.float32)
    Q = _bits(10, seed=3)
    alpha = 0.05
    K = 2.0 * _tanimoto(X, X) + alpha * np.eye(len(X))
    Ks = 2.0 * _tanimoto(Q, X)
    mean = Ks @ np.linalg.solve(K, y.astype(np.float64))
    var = 2.0 - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T))
    tanimoto = {"X": X.tolist(), "y": y.tolist(), "Q": Q.tolist(), "variance": 2.0, "alpha": alpha,
                "mean": mean.tolist(), "std": np.sqrt(np.maximum(var, 0.0)).tolist()}
    Xc = _counts(40)
    yc = Xc[:, :6].sum(1).astype(np.float32)
    Qc = _counts(8, seed=5)
    a2 = 2.0 ** -20
    Kc = 3.0 * _minmax(Xc, Xc) + 0.1 * np.eye(len(Xc)) + a2 * np.eye(len(Xc))
    Ksc = 3.0 * _minmax(Qc, Xc)
    minmax = {"X": Xc.tolist(), "y": yc.tolist(), "Q": Qc.tolist(), "constant": 1.5, "variance": 2.0, "white": 0.1,
              "alpha": a2, "mean": (Ksc @ np.linalg.solve(Kc, yc.astype(np.float64))).tolist()}
    return {"reference": "NumPy float64 posterior of the old test_gp_fingerprint.py oracle (see the generator)",
            "tanimoto": tanimoto, "minmax": minmax}


def main(argv):
    text = json.dumps(build(), indent=1, sort_keys=True) + "\n"
    if "--write" in argv:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as f:
            f.write(text)
        return 0
    try:
        with open(OUT) as f:
            same = f.read() == text
    except FileNotFoundError:
        same = False
    print("same" if same else "differs: " + OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

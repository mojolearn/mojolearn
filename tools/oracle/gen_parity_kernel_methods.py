#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): scikit-learn's KernelRidge predictions for the two kernel settings the old
test_km_kernels.py `test_kernel_ridge_matches_scikit_learn` compared and no pinned fixture holds yet (chi2 with
gamma=None, additive_chi2 with alpha=400; cosine and chi2 gamma 0.5 are in tools/oracle/gen_kernel_methods.py), pinned
as src/checks/native_tests/fixtures/parity_kernel_methods/krr.json for python_capi/tests/test_parity_kernel_methods.py.

    python3 -I tools/oracle/gen_parity_kernel_methods.py [--write]

Without --write it reports whether the fixture differs from what it would write (exit 1 when it does); with --write
it rewrites it. Nothing here is imported by a test or by the product.

Reference: scikit-learn (the version installed, recorded in the fixture) KernelRidge(alpha, kernel, gamma) fitted on
the float64 copy of the float32 inputs, predict on the same rows. scikit-learn's KernelRidge passes gamma=None through
to chi2_kernel, whose `K *= gamma` fails on None; chi2_kernel's own default (what gamma=None means) is 1.0, so the
reference is computed with gamma 1.0 there (as the old test did). Tolerance rtol 2e-3, atol 2e-3 (the old test's).
The inputs: |N(0, 1)| float32 rows (80 x 6, seed 4) with every seventh row's column 2 set to 0; y = x @ N(0, 1)
weights (seed 4 stream), as the old test drew them; they are written into the fixture.

Parallel plan: two independent fits of 80 rows; one process (milliseconds, under the size where splitting pays).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_kernel_methods", "krr.json")
CASES = [("chi2", None, 1.0), ("additive_chi2", None, 400.0)]


def build():
    from sklearn import __version__ as sk_version
    from sklearn.kernel_ridge import KernelRidge
    rng = np.random.default_rng(4)
    x = np.abs(rng.normal(size=(80, 6))).astype(np.float32)
    x[::7, 2] = 0.0
    y = (x @ rng.normal(size=6)).astype(np.float32)
    cases = []
    for kernel, gamma, alpha in CASES:
        sk_gamma = 1.0 if (kernel == "chi2" and gamma is None) else gamma
        r = KernelRidge(alpha=alpha, kernel=kernel, gamma=sk_gamma).fit(x.astype(np.float64), y)
        cases.append({"kernel": kernel, "gamma": gamma, "alpha": alpha,
                      "predict": r.predict(x.astype(np.float64)).tolist()})
    return {"reference": "scikit-learn " + sk_version + " KernelRidge", "x": x.tolist(), "y": y.tolist(),
            "cases": cases}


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

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 6): the scikit-learn and NumPy references of the old preprocessing coverage test, pinned as a
fixture so python_capi/tests/test_parity_prep_c6.py compares the public estimators with stored numbers and never
computes one (AGENTS.md "Testing is in Mojo": a reference is a stored fixture; moving a library comparison stores its
expected values).

    python3 -I tools/oracle/gen_parity_prep_c6.py [--write]

Without --write it reports whether src/checks/native_tests/fixtures/parity_prep_c6/reference.json differs from what
it would write (exit 1 when it does); with --write it rewrites it. Nothing here is imported by a test or by the product.

Reference (the old test bindings/mojolearn/tests/test_prep_public_coverage_p1.py at e8b04101e1^, its inputs and
oracles): X = default_rng(0).normal(size=(30, 3)) as float32, Y = (X[:, 0] > 0) as int32, X_CAT =
the same generator's integers(0, 3, (30, 3)) as float32; scikit-learn's MaxAbsScaler().fit_transform(X) (rtol 1e-6);
KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform'): bin_edges_ (rtol 1e-5, atol 1e-6), transform codes
(exact) and inverse_transform of the codes (rtol 1e-5, atol 1e-6); GaussianNB's theta_ as the per-class means of X
in float64 (rtol 1e-4, atol 1e-5); Binarizer(threshold=0.5): X > 0.5 as 0/1. The inputs are written into the fixture
(the test reads them; no random stream is shared).

Parallel plan: one fixture of a few hundred numbers, milliseconds in one process (under the size where splitting
pays); serial by nature at this size, so it gets no rented host.
"""
import json
import os
import sys

import numpy as np
from sklearn import preprocessing as reference_prep

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_prep_c6", "reference.json")


def _reference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3)).astype(np.float32)
    Y = (X[:, 0] > 0).astype(np.int32)
    X_CAT = rng.integers(0, 3, (30, 3)).astype(np.float32)
    kb = reference_prep.KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform").fit(X)
    codes = kb.transform(X)
    return {
        "X": X.astype(np.float64).tolist(),
        "Y": Y.tolist(),
        "X_CAT": X_CAT.astype(np.float64).tolist(),
        "maxabs": reference_prep.MaxAbsScaler().fit_transform(X).astype(np.float64).tolist(),
        "kbins_edges": [np.asarray(e, dtype=np.float64).tolist() for e in kb.bin_edges_],
        "kbins_codes": codes.astype(np.float64).tolist(),
        "kbins_inverse": kb.inverse_transform(codes).astype(np.float64).tolist(),
        "gnb_theta": [X[Y == c].astype(np.float64).mean(0).tolist() for c in (0, 1)],
        "binarized": (X > 0.5).astype(np.float64).tolist(),
    }


def main():
    text = json.dumps(_reference(), indent=1, sort_keys=True) + "\n"
    old = open(OUT).read() if os.path.exists(OUT) else None
    if old == text:
        print("gen_parity_prep_c6: up to date")
        return 0
    if "--write" not in sys.argv[1:]:
        print("gen_parity_prep_c6: differs: " + OUT)
        return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(text)
    print("gen_parity_prep_c6: wrote " + OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 6): the ranks of the old rankdata sweep, pinned as a fixture so
python_capi/tests/test_parity_rankdata_c6.py compares mojolearn.rankdata with stored numbers and never computes one
(AGENTS.md "Testing is in Mojo": a reference is a stored fixture).

    python3 -I tools/oracle/gen_parity_rankdata_c6.py [--write]

Without --write it reports whether src/checks/native_tests/fixtures/parity_rankdata_c6/ranks.json differs from what it
would write (exit 1 when it does); with --write it rewrites it. Nothing here is imported by a test or by the product.

Reference (the old test bindings/mojolearn/tests/test_rankdata.py at e8b04101e1^, `_oracle` and
`test_methods_against_the_oracle`): A = round(default_rng(1).normal(size=(300, 7)), 1) as float32 and big = round(the
same generator's normal(size=5000), 1) as float32; for each method (average, min, max, dense, ordinal) the ranks of
A flattened, of each row (axis -1), of each column (axis 0) and of big, by scipy.stats.rankdata's definition through
a stable sort (ordinal: the stable order; min / max: the first / last position of the value; average: their mean;
dense: the position among the distinct values). The inputs are written into the fixture.

Parallel plan: five methods over 7,100 values, well under a second in one process (under the size where splitting
pays); serial by nature at this size, so it gets no rented host.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_rankdata_c6", "ranks.json")
METHODS = ("average", "min", "max", "dense", "ordinal")


def _oracle(v, method):
    v = np.asarray(v, dtype=np.float32).astype(np.float64)
    order = np.argsort(v, kind="stable")
    ordinal = np.empty(len(v), dtype=np.float64)
    ordinal[order] = np.arange(1, len(v) + 1)
    if method == "ordinal":
        return ordinal
    sv = v[order]
    lo = np.searchsorted(sv, v, side="left") + 1
    hi = np.searchsorted(sv, v, side="right")
    if method == "min":
        return lo.astype(np.float64)
    if method == "max":
        return hi.astype(np.float64)
    if method == "average":
        return (lo + hi) / 2.0
    return np.searchsorted(np.unique(sv), v) + 1.0


def _reference():
    rng = np.random.default_rng(1)
    A = np.round(rng.normal(size=(300, 7)), 1).astype(np.float32)
    big = np.round(rng.normal(size=5000), 1).astype(np.float32)
    out = {"A": A.astype(np.float64).tolist(), "big": big.astype(np.float64).tolist(), "methods": {}}
    for m in METHODS:
        out["methods"][m] = {
            "flat": _oracle(A.ravel(), m).tolist(),
            "rows": np.stack([_oracle(r, m) for r in A]).tolist(),
            "cols": np.stack([_oracle(c, m) for c in A.T]).T.tolist(),
            "big": _oracle(big, m).tolist(),
        }
    return out


def main():
    text = json.dumps(_reference(), sort_keys=True) + "\n"
    old = open(OUT).read() if os.path.exists(OUT) else None
    if old == text:
        print("gen_parity_rankdata_c6: up to date")
        return 0
    if "--write" not in sys.argv[1:]:
        print("gen_parity_rankdata_c6: differs: " + OUT)
        return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(text)
    print("gen_parity_rankdata_c6: wrote " + OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 6): SciPy's permutation_test p-values of the old resample option test, pinned as a fixture so
python_capi/tests/test_parity_resample_c6.py compares mojolearn.resample.permutation_test with a stored number and
never computes one (AGENTS.md "Testing is in Mojo": a reference is a stored fixture).

    python3 -I tools/oracle/gen_parity_resample_c6.py [--write]

Without --write it reports whether src/checks/native_tests/fixtures/parity_resample_c6/reference.json differs from
what it would write (exit 1 when it does); with --write it rewrites it. Nothing here is imported by a test or by the
product.

Reference (the old test bindings/mojolearn/tests/test_resample_options.py at e8b04101e1^): rng = default_rng(11);
x = rng.gamma(2, 1, 700), y = rng.normal(1, 2, 450) (drawn first, as the old test did, so a and b are its draws);
a = rng.normal(0, 1, 300), b = a + rng.normal(0.08, 0.5, 300), all float32; d = a - b. scipy.stats.permutation_test
with permutation_type='samples', vectorized, n_resamples=9999, rng=3: the paired difference of means of (a, b), and the
one-sample sign flip of d's mean. The old test compared within 0.02 (Monte Carlo, different draws) and the statistic
to 1e-5. The inputs are written into the fixture.

Parallel plan: two permutation tests of 300 values, about a second in one process (under the size where splitting
pays); serial by nature at this size, so it gets no rented host.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_resample_c6", "reference.json")


def _reference():
    rng = np.random.default_rng(11)
    rng.gamma(2.0, 1.0, 700)
    rng.normal(1.0, 2.0, 450)
    a = rng.normal(0.0, 1.0, 300).astype(np.float32)
    b = (a + rng.normal(0.08, 0.5, 300)).astype(np.float32)
    d = (a - b).astype(np.float32)
    paired = stats.permutation_test((a, b), lambda u, v, axis: u.mean(axis) - v.mean(axis),
                                    permutation_type="samples", vectorized=True, n_resamples=9999, rng=3)
    flip = stats.permutation_test((d,), lambda u, axis: u.mean(axis), permutation_type="samples",
                                  vectorized=True, n_resamples=9999, rng=3)
    return {
        "a": a.astype(np.float64).tolist(),
        "b": b.astype(np.float64).tolist(),
        "d": d.astype(np.float64).tolist(),
        "paired_pvalue": float(paired.pvalue),
        "paired_statistic": float(paired.statistic),
        "flip_pvalue": float(flip.pvalue),
    }


def main():
    text = json.dumps(_reference(), indent=1, sort_keys=True) + "\n"
    old = open(OUT).read() if os.path.exists(OUT) else None
    if old == text:
        print("gen_parity_resample_c6: up to date")
        return 0
    if "--write" not in sys.argv[1:]:
        print("gen_parity_resample_c6: differs: " + OUT)
        return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(text)
    print("gen_parity_resample_c6: wrote " + OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

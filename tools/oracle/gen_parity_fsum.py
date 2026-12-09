#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 6): the exact sums of the old fsum sweep, pinned as fixtures so
src/checks/native_tests/parity_a_fsum_check.mojo holds the core's `fsum_f64` (core/array_helpers_impl.mojo) to the definition
and never computes a reference (AGENTS.md "Testing is in Mojo": a reference is a stored fixture).

    python3 -I tools/oracle/gen_parity_fsum.py [--write]

Without --write it reports whether the fixtures differ from what it would write (exit 1 when they do); with --write
it rewrites them. Nothing here is imported by a test or by the product.

Reference (the old test bindings/mojolearn/tests/test_portable_math_fast.py at e8b04101e1^, `_fsum_exact` and the
random part of `_cases`, seed 20260928, 4000 lists of 0 to 48 terms; a list of no terms is left out, the core helper
takes count >= 1): the exact sum of the float64 terms (Python's arbitrary-precision integers), rounded once to
nearest-even binary64 (fractions.Fraction -> float); the last NaN if any; one kind of infinity; +inf with -inf, or
a finite exact sum outside the binary64 range, is status 1 (fsum's ValueError / OverflowError). A zero sum is +0.0.

Files, all little-endian, under src/checks/native_tests/fixtures/parity_fsum/:
    counts.i32   the number of terms of each case
    terms.f64    every case's terms, concatenated
    want.f64     each case's sum (0.0 for a status-1 case)
    status.i32   0, or 1 for the refused cases

Parallel plan: 4000 independent sums of at most 48 terms, a fraction of a second in one process (under the size where
splitting pays); serial by nature at this size, so it gets no rented host.
"""
import fractions
import math
import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_fsum")


def _cases():
    rng = random.Random(20260928)
    out = []
    for _ in range(4000):
        k = rng.randint(0, 48)
        out.append([rng.choice([
            rng.uniform(-1, 1) * 10.0 ** rng.randint(-320, 308),
            rng.gauss(0.0, 1.0),
            5e-324 * rng.randint(-9, 9),
            float(rng.randint(-5, 5)),
            rng.choice([1.0, -1.0]) * 2.0 ** rng.randint(-1074, 1023),
        ]) for _ in range(k)])
    return [c for c in out if c]


def _exact(values):
    total = 0
    pos = neg = False
    nan_value = None
    for value in values:
        if math.isnan(value):
            nan_value = value
        elif math.isinf(value):
            pos |= value > 0
            neg |= value < 0
        else:
            numerator, denominator = value.as_integer_ratio()
            total += numerator << (1074 - (denominator.bit_length() - 1))
    if pos and neg:
        return 1, 0.0
    if nan_value is not None:
        return 0, nan_value
    if pos or neg:
        return 0, math.inf if pos else -math.inf
    try:
        return 0, float(fractions.Fraction(total, 1 << 1074))
    except OverflowError:
        return 1, 0.0


def _files():
    cases = _cases()
    counts, terms, want, status = [], [], [], []
    for values in cases:
        counts.append(len(values))
        terms.extend(values)
        s, v = _exact(values)
        status.append(s)
        want.append(v)
    return {
        "counts.i32": struct.pack("<%di" % len(counts), *counts),
        "terms.f64": struct.pack("<%dd" % len(terms), *terms),
        "want.f64": struct.pack("<%dd" % len(want), *want),
        "status.i32": struct.pack("<%di" % len(status), *status),
    }


def main():
    write = "--write" in sys.argv[1:]
    differ = []
    for name, data in _files().items():
        path = os.path.join(OUT, name)
        old = open(path, "rb").read() if os.path.exists(path) else None
        if old != data:
            differ.append(name)
            if write:
                os.makedirs(OUT, exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
    if differ and not write:
        print("gen_parity_fsum: differs: " + ", ".join(differ))
        return 1
    print("gen_parity_fsum: " + ("wrote " + ", ".join(differ) if differ else "up to date"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

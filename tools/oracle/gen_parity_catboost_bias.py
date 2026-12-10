#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (lane checks-a run 4): the inputs of the old `test_boost_from_average_bias_is_catboost_cpu_bits`
(python_capi/tests/test_parity_gbdt_options.py on origin/archive/python-tests-disaster-20261209), pinned as fixtures so
src/checks/native_tests/parity_a_tail4_check_suite.mojo case 26 compares GradientBoosting's bias_ with CatBoost
1.2.10 CPU's stored float64 bits without drawing NumPy numbers in Mojo.

    python3 -I tools/oracle/gen_parity_catboost_bias.py [--write]

Without --write it reports whether the fixtures differ from what it would write (exit 1 when they do); with --write
it rewrites them. Nothing here is imported by a test or by the product, and CatBoost is not run: the expected bits are
the old test's literals (CATBOOST_CPU_BIAS_BITS, `get_scale_and_bias()[1]` of CatBoost 1.2.10 CPU, iterations=1,
depth=2, boost_from_average=True, thread_count=1), copied below.

The draw (the old `_bias_cases`, in its order): rng = numpy.random.default_rng(3); for n in (37, 99, 100, 1000, 5003),
for kind in ("cont", "ties"): X = rng.normal(size=(n, 4)) as float32, y = rng.normal(size=n) as float32 * 3 + 1,
rounded for "ties"; each (n, kind) serves the four losses MAE, Quantile 0.25, Quantile 0.5, MAPE.

Files, little-endian, under src/checks/native_tests/fixtures/parity_catboost_bias/:
    x.f32     the ten X draws, concatenated (n x 4 each, row-major)
    y.f32     the ten y draws, concatenated
    want.u64  the 40 stored bit patterns, in case order

Parallel plan: ten small draws from one sequential generator stream (serial by nature: each draw continues the
stream); a fraction of a second, so it gets no rented host.
"""
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_catboost_bias")

CATBOOST_CPU_BIAS_BITS = [
    '000000c01677f63f', '000000602b1bc3bf', '000000c01677f63f', '000000803a77e23f',
    '000000e0fdffef3f', '000000e0fdffefbf', '000000e0fdffef3f', '0000000000000080',
    '000000c035d4eb3f', '00000000f496fcbf', '000000c035d4eb3f', '00000000076ad83f',
    '000000000100f03f', '000000e0fdffefbf', '000000000100f03f', '000000000000f03f',
    '00000060b24ce13f', '00000000b650f5bf', '00000060b24ce13f', '00000000166cb13f',
    '000000a0f7c6b0be', '00000000ffffffbf', '000000a0f7c6b0be', '000000000000e039',
    '000000c0593def3f', '000000c08956f2bf', '000000c0593def3f', '000000803bd1d23f',
    '000000000100f03f', '000000e0fdffefbf', '000000000100f03f', '0000000000000000',
    '000000c0f63af03f', '0000008012e6f0bf', '000000c0f63af03f', '0000008058e5d73f',
    '000000e0fdffef3f', '000000e0fdffefbf', '000000e0fdffef3f', '000000000000c839',
]


def build():
    import numpy as np

    rng = np.random.default_rng(3)
    xs, ys = [], []
    for n in (37, 99, 100, 1000, 5003):
        for kind in ("cont", "ties"):
            x = rng.normal(size=(n, 4)).astype(np.float32)
            y = rng.normal(size=n).astype(np.float32) * 3 + 1
            if kind == "ties":
                y = np.round(y).astype(np.float32)
            xs.append(x.astype("<f4").tobytes())
            ys.append(y.astype("<f4").tobytes())
    # each literal is the hex of the float64's little-endian bytes (np.float64(b).tobytes().hex())
    want = b"".join(bytes.fromhex(h) for h in CATBOOST_CPU_BIAS_BITS)
    assert len(want) == 40 * 8 and struct.calcsize("<d") == 8
    return {"x.f32": b"".join(xs), "y.f32": b"".join(ys), "want.u64": want}


def main(argv):
    files = build()
    if "--write" in argv:
        os.makedirs(OUT, exist_ok=True)
        for name, data in files.items():
            with open(os.path.join(OUT, name), "wb") as f:
                f.write(data)
        return 0
    differ = []
    for name, data in files.items():
        try:
            with open(os.path.join(OUT, name), "rb") as f:
                if f.read() != data:
                    differ.append(name)
        except FileNotFoundError:
            differ.append(name)
    if differ:
        print("parity_catboost_bias fixtures differ: " + ", ".join(differ))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

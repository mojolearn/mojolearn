# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SVC's predict_log_proba is the logarithm of its predict_proba (audit parity-tests E, chunk 7).

Ported from the old package's bindings/mojolearn/tests/test_svc_probability.py (last at e8b04101e1^)
`test_probabilities_agree_with_sklearn_and_repeat`, which asserted with NumPy at test time
`allclose(exp(predict_log_proba(x)), predict_proba(x), atol=1e-12)` and `allclose(predict_proba(x).sum(1), 1, atol=1e-6)`.
Here the same two relations are asserted on the core's epilogue (svm/host/svc_proba.mojo `host_pair_epilogue`, the
rows `predict_proba` (EPI_PROBA) and `predict_log_proba` (EPI_LOG_PROBA) of the host column), on hand-made pair
decisions and Platt parameters; no value a kernel computed is stored as a reference:

    unit 0  three classes (pairs (0, 1), (0, 2), (1, 2): the pairwise coupling), five rows
    unit 1  two classes (one pair: m[0][1], m[1][0] read directly), five rows

Each row: exp(log proba) == proba (atol 1e-12, the old tolerance) and the row sums to one (atol 1e-6).
PARALLEL PLAN: the two units are independent (each owns its buffers), run across the host cores with `check_cases`.
Host column only: the device epilogue's equality to these words is the core verify's.
"""
from std.math import exp
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from svm.host.svc_proba import host_pair_epilogue
from svm.impl.svc_rows import EPI_PROBA, EPI_LOG_PROBA

comptime PARITY_SVC_UNITS = 2
comptime _ROWS = 5


def _decisions(n_pairs: Int) -> List[UInt32]:
    """n_pairs x rows float32 bits, pair-major: small signed decisions on both sides of zero."""
    var values: List[Float32] = [
        -1.25, -0.5, 0.0, 0.75, 1.5,
        0.25, -1.0, 1.25, -0.25, 0.5,
        1.0, 0.125, -0.75, 0.5, -1.5,
    ]
    var words = List[UInt32](length=n_pairs * _ROWS, fill=UInt32(0))
    for t in range(n_pairs * _ROWS):  # small-loop(pairs x rows: fixture words)
        words[t] = bitcast[DType.uint32](values[t])
    return words^


def _platt(n_pairs: Int) -> List[UInt64]:
    """Each pair's Platt (A, B) as binary64 words."""
    var ab: List[Float64] = [-1.75, 0.125, -2.25, -0.375, -1.5, 0.25]
    var words = List[UInt64](length=2 * n_pairs, fill=UInt64(0))
    for t in range(2 * n_pairs):  # small-loop(pairs: fixture words)
        words[t] = bitcast[DType.uint64](ab[t])
    return words^


def _rows(mode: Int, k: Int) raises -> List[Float64]:
    var n_pairs = k * (k - 1) // 2
    var dec = _decisions(n_pairs)
    var ab = _platt(n_pairs)
    var pairs = List[Int32](capacity=2 * n_pairs)
    for i in range(k):  # small-loop(classes: the pairs in libsvm's order)
        for j in range(i + 1, k):
            pairs.append(Int32(i))
            pairs.append(Int32(j))
    var dst = List[UInt64](length=_ROWS * k, fill=UInt64(0))
    host_pair_epilogue(mode, Int(dec.unsafe_ptr()), _ROWS, n_pairs, k, Int(pairs.unsafe_ptr()),
                       Int(ab.unsafe_ptr()), UInt64(0), Int(dst.unsafe_ptr()))
    # the buffers the epilogue read stay alive through the call
    _ = len(dec)
    _ = len(ab)
    _ = len(pairs)
    var values = List[Float64](length=_ROWS * k, fill=0.0)
    for t in range(_ROWS * k):  # small-loop(rows x classes: words to values)
        values[t] = bitcast[DType.float64](dst[t])
    return values^


def _unit(unit: Int) raises:
    var k = 3 if unit == 0 else 2
    var proba = _rows(EPI_PROBA, k)
    var log_proba = _rows(EPI_LOG_PROBA, k)
    for r in range(_ROWS):  # small-loop(rows)
        var total = Float64(0)
        for c in range(k):  # small-loop(classes)
            var p = proba[r * k + c]
            require(p >= 0.0 and p <= 1.0, "k " + String(k) + " row " + String(r) + ": a probability outside [0, 1]")
            require(abs(exp(log_proba[r * k + c]) - p) <= 1e-12,
                    "k " + String(k) + " row " + String(r) + " class " + String(c) + ": exp(log proba) "
                    + String(exp(log_proba[r * k + c])) + " vs proba " + String(p))
            total += p
        require(abs(total - 1.0) <= 1e-6, "k " + String(k) + " row " + String(r) + " sums to " + String(total))


def test_parity_svc_log_proba_is_the_log_of_proba() raises:
    check_cases("parity svc proba", PARITY_SVC_UNITS, _unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

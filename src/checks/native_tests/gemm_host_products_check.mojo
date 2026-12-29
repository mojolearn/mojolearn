# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST COLUMN'S FAST PRODUCTS AGAINST THE ORACLE (lane w1084c, 2026-12-28; the two programs that did this,
gemm_host_rows_check and host_gemm_simd_check, are gone, and the fault arms of the code they held had no driver).

  test_products           `host_gemm_identical` (gemm/host_gemm_simd.mojo) and `gemm_host_rows` (gemm/host/gemm_host_rows.mojo)
                          against `gemm_oracle` word for word: the three operations, k of 1, 127, 129 and 700 (one leaf, a
                          short last leaf, six leaves of the fold), shapes on both sides of every lane width
  test_subnormal_step     a chain that passes through 2^-140 and ends at 2^-126: by hand the first product is flushed to 0,
                          so the answer is 2^-126 itself and not 2^-126 + 2^-140
  test_zero_suffix        `gemm_oracle_right_zero_padded` against `gemm_oracle` of the operands with the zeros written out
  test_exp_lanes          `expf_v` against `portable_expf` at values across its range

About a million scalar steps: no file, no device."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, portable_expf
from core.host_simd_identical import expf_v
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.host.gemm_host_rows import gemm_host_rows
from gemm.host.gemm_oracle import gemm_oracle, gemm_oracle_right_zero_padded
from gemm.host_gemm_simd import host_gemm_identical


def _values(count: Int, seed: UInt32) -> List[Float32]:
    """Values of magnitude 2^-1 to 2 with 23 arbitrary mantissa bits and either sign: their products and sums round."""
    var v = List[Float32](length=max(count, 1), fill=Float32(0.0))
    var state = seed
    for i in range(count):
        state = state * 1664525 + 1013904223
        var word = state ^ (state >> 13)
        v[i] = bitcast[DType.float32]((word & UInt32(0x80FFFFFF)) | UInt32(0x3F000000))
    return v^


def _same(a: List[Float32], b: List[Float32], count: Int, what: String) raises:
    require(len(a) >= count and len(b) >= count, what + ": too few values")
    for i in range(count):
        var x = bitcast[DType.uint32](a[i])
        var y = bitcast[DType.uint32](b[i])
        if x != y:
            raise Error(what + ": cell " + String(i) + " is word " + String(x) + ", the oracle's is " + String(y))


def test_products() raises:
    var ops: List[Int] = [OP_NN, OP_NT, OP_TN]
    var depths: List[Int] = [1, 127, 129, 700]
    var rows: List[Int] = [3, 9, 17]
    var cols: List[Int] = [1, 7, 37]
    for oi in range(len(ops)):
        for ki in range(len(depths)):
            for s in range(len(rows)):
                var op = ops[oi]
                var k = depths[ki]
                var m = rows[s]
                var n = cols[s]
                var a = _values(m * k, UInt32(11 + 7 * ki + s))
                var b = _values(n * k, UInt32(90 + 5 * ki + s))
                var want = gemm_oracle(a, b, op, m, n, k)
                var at = " op " + String(op) + " m " + String(m) + " n " + String(n) + " k " + String(k)
                _same(host_gemm_identical(a, b, op, m, n, k), want, m * n, "host_gemm_identical" + at)
                _same(gemm_host_rows(a, b, op, m, n, k), want, m * n, "gemm_host_rows" + at)


def test_subnormal_step() raises:
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        # 2^-70 is word (127 - 70) << 23 and 2^-63 is word (127 - 63) << 23; 2^-126, the smallest normal number, is 1 << 23
        var small = bitcast[DType.float32](UInt32(57) << 23)
        var large = bitcast[DType.float32](UInt32(64) << 23)
        var want = UInt32(1) << 23
        var m = 16
        var n = 40
        var a = List[Float32]()
        for _ in range(m):
            a.append(small)
            a.append(large)
        var b = List[Float32](length=2 * n, fill=small)
        for j in range(n):
            b[n + j] = large
        var rows = gemm_host_rows(a, b, OP_NN, m, n, 2)
        var lanes = host_gemm_identical(a, b, OP_NN, m, n, 2)
        for i in range(m * n):
            require(bitcast[DType.uint32](rows[i]) == want, "gemm_host_rows kept a subnormal partial sum")
            require(bitcast[DType.uint32](lanes[i]) == want, "host_gemm_identical kept a subnormal partial sum")


def test_zero_suffix() raises:
    var m = 2
    var n = 3
    var k = 300
    var real_k = 200
    var a = _values(m * k, UInt32(3))
    var b = _values(k * n, UInt32(4))
    for i in range(m):
        for p in range(real_k, k):
            a[i * k + p] = Float32(0.0)
    for p in range(real_k, k):
        for j in range(n):
            b[p * n + j] = Float32(0.0)
    _same(gemm_oracle_right_zero_padded(a, b, OP_NN, m, n, k, real_k), gemm_oracle(a, b, OP_NN, m, n, k), m * n,
          "gemm_oracle_right_zero_padded")


def test_exp_lanes() raises:
    for i in range(400):
        var x = SIMD[DType.float32, 4](0.0)
        for l in range(4):
            x[l] = Float32(-90.0) + Float32(4 * i + l) * Float32(0.1123)
        var y = expf_v[4](x)
        for l in range(4):
            require(bitcast[DType.uint32](y[l]) == bitcast[DType.uint32](portable_expf(x[l])),
                    "expf_v differs from portable_expf at " + String(x[l]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

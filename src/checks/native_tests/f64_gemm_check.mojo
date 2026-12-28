# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BINARY64 MATRIX PRODUCT on the host column (lane w970, 2026-12-27; gemm/f64_cells.mojo has the definition).

  the contract             product(a, b) == the chain of IEEE fused multiply-adds, in the order of the contracted index,
                           computed HERE in software binary64 (core/soft_f64.mojo `sf64_fma`: integer arithmetic, the
                           words a device without doubles computes): the host's native double unit gives the soft words,
                           bit for bit, on shapes of every orientation and doubles whose products do not fit a double
                           and whose sums cancel
  by hand                  1e16 + 1 + 1 in the chain's order is 1e16; a product is added exactly, one rounding a step
                           (core/schema/verify_lanes.d/linalg_w970.json has the working); subnormal doubles are kept
  the strides              `f64_strides` gives what the reduced formats' `operand_strides` gives, the float32 contract's
                           four cases
  the refusals             a request's extents and operation, in words

The device's words against these are checks/native_tests/operand_formats_gpu.mojo. This file holds no kernel."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.soft_f64 import SF64_NAN, SF64_ZERO, sf64_fma, sf64_is_nan
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.f64_cells import f64_strides
from gemm.operand_cells import operand_strides
from gemm.host.f64_host import f64_gemm_native


def _next(mut state: UInt32) -> UInt32:
    state = state * 1664525 + 1013904223
    return state ^ (state >> 13)


def _doubles(count: Int, mut state: UInt32) -> List[Float64]:
    """`count` doubles of 53 significant bits and of exponents 2^-20 .. 2^20; every ninth one 0."""
    var v = List[Float64](length=max(count, 1), fill=Float64(0.0))
    for i in range(count):  # small-loop(a fixture)
        var high = UInt64(_next(state))
        var low = UInt64(_next(state))
        var exponent = UInt64(1003 + Int(_next(state) % 41))
        var sign = UInt64(_next(state) & 1) << 63
        if i % 9 != 4:
            v[i] = bitcast[DType.float64](sign | (exponent << 52) | (((high << 32) | low) & UInt64(0x000FFFFFFFFFFFFF)))
    return v^


def _product(a: List[Float64], b: List[Float64], m: Int, n: Int, k: Int, op: Int) raises -> List[Float64]:
    var out = List[Float64](length=m * n, fill=Float64(0.0))
    _ = f64_gemm_native([Int(out.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, op])
    _ = len(a)  # read through their addresses above
    _ = len(b)
    return out^


def _soft_chain(a: List[Float64], b: List[Float64], m: Int, n: Int, k: Int, op: Int) -> List[UInt64]:
    """The chain in software binary64, the strides written out here (a stored (m, k), or (k, m) for OP_TN; b stored
    (k, n), or (n, k) for OP_NT)."""
    var out = List[UInt64](length=m * n, fill=UInt64(0))
    for i in range(m):  # small-loop(a fixture's product)
        for j in range(n):
            var acc = SF64_ZERO
            for p in range(k):
                var left = a[p * m + i] if op == OP_TN else a[i * k + p]
                var right = b[j * k + p] if op == OP_NT else b[p * n + j]
                acc = sf64_fma(bitcast[DType.uint64](left), bitcast[DType.uint64](right), acc)
            out[i * n + j] = SF64_NAN if sf64_is_nan(acc) else acc
    return out^


def test_native_doubles_are_the_soft_words() raises:
    var state = UInt32(6464)
    var shapes: List[Int] = [1, 1, 1, 3, 5, 130, 7, 3, 3, 16, 16, 2, 2, 1, 257]
    var ops: List[Int] = [OP_NN, OP_TN, OP_NT]
    for s in range(len(shapes) // 3):  # small-loop(the shapes)
        var m = shapes[3 * s]
        var n = shapes[3 * s + 1]
        var k = shapes[3 * s + 2]
        for o in range(3):  # small-loop(the three orientations)
            var a = _doubles(m * k, state)
            var b = _doubles(n * k, state)
            var got = _product(a, b, m, n, k, ops[o])
            var want = _soft_chain(a, b, m, n, k, ops[o])
            for i in range(m * n):  # small-loop(a fixture's product)
                require(bitcast[DType.uint64](got[i]) == want[i],
                        String(m) + " x " + String(n) + " over " + String(k) + ", op " + String(ops[o]) + ": cell "
                        + String(i) + " is the word " + String(bitcast[DType.uint64](got[i])) + ", the soft chain's is "
                        + String(want[i]))


def test_by_hand() raises:
    # the chain's order: 1e16 + 1 is a tie that goes to 1e16 (5e15 is even), twice; the other order gives 1e16 + 2
    var row: List[Float64] = [1e16, 1.0, 1.0]
    var ones: List[Float64] = [1.0, 1.0, 1.0]
    var chain = _product(row, ones, 1, 1, 3, OP_NN)
    require(chain[0] == Float64(1e16), "1e16 + 1 + 1 in the chain's order is " + String(chain[0]) + ", by hand 1e16")
    # a product is added exactly: (1 + 2^-52)(1 + 2^-51) = 1 + 3 * 2^-52 + 2^-103, and -1 + that is 3 * 2^-52 + 2^-103,
    # a double (its last place is 2^-103): the word after 3 * 2^-52 = 0x3CC8000000000000 (a product rounded first loses
    # the 2^-103)
    var next_one = bitcast[DType.float64](UInt64(0x3FF0000000000001))
    var next_two = bitcast[DType.float64](UInt64(0x3FF0000000000002))
    var left: List[Float64] = [-1.0, next_one]
    var right: List[Float64] = [1.0, next_two]
    var fused = _product(left, right, 1, 1, 2, OP_NN)
    require(bitcast[DType.uint64](fused[0]) == UInt64(0x3CC8000000000001),
            "-1 + (1 + 2^-52)(1 + 2^-51) is the word " + String(bitcast[DType.uint64](fused[0]))
            + ", by hand 3 * 2^-52 + 2^-103 = 0x3CC8000000000001")
    # subnormals are kept: 2^-1040 * 2^-30 = 2^-1070, a subnormal double (word 2^(1074 - 1070) = 16); twice is 2^-1069
    var tiny: List[Float64] = [bitcast[DType.float64](UInt64(0x0000000400000000)),
                               bitcast[DType.float64](UInt64(0x0000000400000000))]
    var scale: List[Float64] = [bitcast[DType.float64](UInt64(0x3E10000000000000)),
                                bitcast[DType.float64](UInt64(0x3E10000000000000))]
    var small = _product(tiny, scale, 1, 1, 2, OP_NN)
    require(bitcast[DType.uint64](small[0]) == UInt64(32),
            "2 * (2^-1040 * 2^-30) is the word " + String(bitcast[DType.uint64](small[0])) + ", by hand 32 (2^-1069)")
    # [[1, 2], [3, 4]] @ [[1], [1]] and the same with a read transposed
    var square: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var two: List[Float64] = [1.0, 1.0]
    var plain = _product(square, two, 2, 1, 2, OP_NN)
    require(plain[0] == Float64(3.0) and plain[1] == Float64(7.0), "[[1, 2], [3, 4]] @ [[1], [1]] is not [[3], [7]]")
    var turned = _product(square, two, 2, 1, 2, OP_TN)
    require(turned[0] == Float64(4.0) and turned[1] == Float64(6.0), "[[1, 3], [2, 4]] @ [[1], [1]] is not [[4], [6]]")


def test_strides() raises:
    var ops: List[Int] = [OP_NN, OP_TN, OP_NT]
    for o in range(3):  # small-loop(the three orientations)
        var got = f64_strides(ops[o], 3, 5, 7)
        var want = operand_strides(ops[o], 3, 5, 7)
        require(got[0] == want[0] and got[1] == want[1] and got[2] == want[2] and got[3] == want[3],
                "f64_strides of op " + String(ops[o]) + " differs from operand_strides")


def test_refusals() raises:
    var a: List[Float64] = [1.0]
    var at = Int(a.unsafe_ptr())
    var refused = 0
    try:
        _ = f64_gemm_native([at, at, at], [1, 1, 0, OP_NN])
    except problem:
        if "must all be positive" in String(problem):
            refused += 1
    try:
        _ = f64_gemm_native([at, at, at], [1, 1, 1, 3])
    except problem:
        if "op must be 0" in String(problem):
            refused += 1
    try:
        _ = f64_gemm_native([at, at, at], [65536, 65536, 1, OP_NN])
    except problem:
        if "at most 2^30 elements" in String(problem):
            refused += 1
    require(refused == 3, String(refused) + " of 3 bad requests were refused in words")
    _ = len(a)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

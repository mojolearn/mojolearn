# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PRODUCTS OF ARRAYS ROUNDED TO AN OPERAND FORMAT, AND THE BINARY64 PRODUCT, on a GPU column (lane w970, 2026-12-27;
gemm/operand_device.mojo `operand_product_native`, gemm/f64_device.mojo `f64_gemm_native`): for each fixture the device's
words are the host column's (gemm/host/operand_host.mojo, gemm/host/f64_host.mojo), bit for bit, for every format
(bfloat16, float16, fp4, int8, int15) and the three orientations. The host column's words against the widened operands'
product, and the answers by hand, are checks/native_tests/operand_formats_check.mojo and f64_gemm_check.mojo.

THE SHAPES cross what the launches are cut by: products of 255, 256 and 257 cells (a block of a launch is FP8_TPB = 256
threads, gemm/operand_device.mojo) with k of 1, 3 and 130 (the float32 profile's leaf of 128 steps); tensors of 31, 32 and 33
elements (a thread of the pack writes FP8_PACK_RUN = 32: sixteen bytes of 4-bit codes), and one of 1048575 (more than
1024 runs of FP8_RUN = 1024 words: the second level of the largest magnitude folds two words), its largest magnitude in
the last run. For binary64 the device's doubles are computed by its own unit (NVIDIA, AMD) or in integers (Apple) and
the host's by the processor's: the same words is the claim of gemm/f64_cells.mojo. This file holds no kernel."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import pow2_f32
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.f64_device import f64_gemm_native as f64_gemm_gpu
from gemm.operand_cells import OPERAND_BF16, OPERAND_I15, OPERAND_I4, OPERAND_I8
from gemm.operand_device import (
    int4_rows_gemm_native as rows_gpu, int4_rows_pack_native as pack_gpu, int4_rows_unpack_native as unpack_gpu,
    operand_product_native as product_gpu,
)
from gemm.host.f64_host import f64_gemm_native as f64_gemm_host
from gemm.host.operand_host import (
    int4_rows_gemm_native as rows_host, int4_rows_pack_native as pack_host, int4_rows_unpack_native as unpack_host,
    operand_product_native as product_host,
)
from gemm.mx_cells import MX_E2M1, MX_F16


def _next(mut state: UInt32) -> UInt32:
    state = state * 1664525 + 1013904223
    return state ^ (state >> 13)


def _values(count: Int, mut state: UInt32, size: Float32) -> List[Float32]:
    """`count` float32 numbers in [-size, size), every seventh one 0."""
    var v = List[Float32](length=max(count, 1), fill=Float32(0.0))
    for i in range(count):  # small-loop(a fixture)
        var unit = Float32(Int(_next(state) >> 8)) / Float32(8388608.0) - Float32(1.0)
        if i % 7 != 3:
            v[i] = unit * size
    return v^


def _doubles(count: Int, mut state: UInt32) -> List[Float64]:
    """`count` doubles of 53 significant bits and of exponents 2^-20 .. 2^20, so that the products round and the sums
    cancel."""
    var v = List[Float64](length=max(count, 1), fill=Float64(0.0))
    for i in range(count):  # small-loop(a fixture)
        var high = UInt64(_next(state))
        var low = UInt64(_next(state))
        var exponent = UInt64(1003 + Int(_next(state) % 41))
        var sign = UInt64(_next(state) & 1) << 63
        v[i] = bitcast[DType.float64](sign | (exponent << 52) | (((high << 32) | low) & UInt64(0x000FFFFFFFFFFFFF)))
    return v^


def _one(kind: Int, name: String, m: Int, n: Int, k: Int, op: Int, mut state: UInt32, peak_last: Bool) raises:
    var a = _values(m * k, state, Float32(3.0))
    var b = _values(n * k, state, Float32(0.5))
    if peak_last:
        a[m * k - 1] = Float32(1000.0)
    var want = List[Float32](length=m * n, fill=Float32(0.0))
    var got = List[Float32](length=m * n, fill=Float32(0.0))
    _ = product_host([Int(want.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, op, kind])
    _ = product_gpu([Int(got.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, op, kind])
    for i in range(m * n):  # small-loop(a fixture's product)
        require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]),
                name + " " + String(m) + " x " + String(n) + " over " + String(k) + ", op " + String(op) + ": cell "
                + String(i) + " is " + String(got[i]) + " on the device, " + String(want[i]) + " on the host")
    _ = len(a)  # read through their addresses above
    _ = len(b)


def _kind(kind: Int, name: String) raises:
    var state = UInt32(9710 + kind)
    # (m, n, k): 255, 256 and 257 cells; tensors of 31, 32 and 33 elements; a sum past one leaf
    var shapes: List[Int] = [255, 1, 1, 16, 16, 3, 257, 1, 3, 31, 1, 1, 1, 32, 1, 33, 1, 1, 3, 5, 130, 7, 3, 3]
    for s in range(len(shapes) // 3):  # small-loop(the shapes)
        var m = shapes[3 * s]
        var n = shapes[3 * s + 1]
        var k = shapes[3 * s + 2]
        _one(kind, name, m, n, k, OP_NN, state, False)
        _one(kind, name, m, n, k, OP_TN, state, False)
        _one(kind, name, m, n, k, OP_NT, state, False)
    # a tensor of 1025 x 1023 = 1048575 elements: three levels of the largest magnitude, the peak in the last run
    _one(kind, name, 1025, 1, 1023, OP_NN, state, True)


def test_the_integer_ends_on_the_device() raises:
    """The fixtures of operand_formats_check.mojo `_integer_ends`, worked there by hand: a NaN in a tensor, a product
    whose power of two is below the least normal float32 and one above the largest."""
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var rows: List[Float32] = [1.0, nan, pow2_f32(-120), Float32(1.5) * pow2_f32(-120), pow2_f32(100), 0.0]
    var columns: List[Float32] = [1.0, 1.0, 1.0, 1.0, pow2_f32(100), 0.0]
    var kinds: List[Int] = [OPERAND_I8, OPERAND_I15, OPERAND_I4]
    for t in range(3):  # small-loop(the three integer formats)
        for f in range(3):  # small-loop(the fixtures)
            var a: List[Float32] = [rows[2 * f], rows[2 * f + 1]]
            var b: List[Float32] = [columns[2 * f], columns[2 * f + 1]]
            var m = 2 if f == 2 else 1  # the last is a column by one number, whose second cell is a zero
            var want = List[Float32](length=2, fill=Float32(0.0))
            var got = List[Float32](length=2, fill=Float32(0.0))
            _ = product_host([Int(want.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())],
                             [m, 1, 3 - m, OP_NN, kinds[t]])
            _ = product_gpu([Int(got.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())],
                            [m, 1, 3 - m, OP_NN, kinds[t]])
            for i in range(m):  # small-loop(the cells)
                require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]),
                        "kind " + String(kinds[t]) + ", fixture " + String(f) + ": cell " + String(i) + " is "
                        + String(got[i]) + " on the device, " + String(want[i]) + " on the host")
            _ = len(a)  # read through their addresses above
            _ = len(b)


def test_bfloat16_products_on_the_device() raises:
    _kind(OPERAND_BF16, "bfloat16")


def test_float16_products_on_the_device() raises:
    _kind(MX_F16, "float16")


def test_fp4_products_on_the_device() raises:
    _kind(MX_E2M1, "fp4")


def test_int8_products_on_the_device() raises:
    _kind(OPERAND_I8, "int8")


def test_int15_products_on_the_device() raises:
    _kind(OPERAND_I15, "int15")


def test_int4_products_on_the_device() raises:
    _kind(OPERAND_I4, "int4")


def _rows_of_int4(m: Int, n: Int, k: Int, mut state: UInt32) raises:
    """Rows packed, read back and multiplied on the device: the host column's bytes, exponents and words."""
    var what = "int4 rows, " + String(m) + " and " + String(n) + " of " + String(k)
    var bytes = (k + 1) // 2
    var a = _values(m * k, state, Float32(3.0))
    var b = _values(n * k, state, Float32(0.5))
    a[m * k - 1] = Float32(1000.0)  # the last row's largest magnitude in its last run
    var codes = List[UInt8](length=2 * m * bytes, fill=UInt8(0))
    var exponents = List[Int32](length=2 * m, fill=Int32(0))
    var codes_at = Int(codes.unsafe_ptr())
    var exponents_at = Int(exponents.unsafe_ptr())
    _ = pack_host([codes_at, exponents_at, Int(a.unsafe_ptr())], [m, k])
    _ = pack_gpu([codes_at + m * bytes, exponents_at + 4 * m, Int(a.unsafe_ptr())], [m, k])
    for i in range(m * bytes):  # small-loop(a fixture's codes)
        require(codes[m * bytes + i] == codes[i], what + ": code byte " + String(i) + " differs")
    for i in range(m):  # small-loop(a fixture's rows)
        require(exponents[m + i] == exponents[i], what + ": the exponent of row " + String(i) + " differs")
    var values = List[Float32](length=2 * m * k, fill=Float32(0.0))
    _ = unpack_host([Int(values.unsafe_ptr()), codes_at, exponents_at], [m, k])
    _ = unpack_gpu([Int(values.unsafe_ptr()) + 4 * m * k, codes_at, exponents_at], [m, k])
    for i in range(m * k):  # small-loop(a fixture's values)
        require(bitcast[DType.uint32](values[m * k + i]) == bitcast[DType.uint32](values[i]),
                what + ": value " + String(i) + " differs")
    var want = List[Float32](length=m * n, fill=Float32(0.0))
    var got = List[Float32](length=2 * m * n, fill=Float32(0.0))
    var got_at = Int(got.unsafe_ptr())
    _ = rows_host([Int(want.unsafe_ptr()), Int(a.unsafe_ptr()), 0, Int(b.unsafe_ptr()), 0], [m, n, bytes, k, k])
    _ = rows_gpu([got_at, Int(a.unsafe_ptr()), 0, Int(b.unsafe_ptr()), 0], [m, n, bytes, k, k])
    _ = rows_gpu([got_at + 4 * m * n, codes_at, exponents_at, Int(b.unsafe_ptr()), 0], [m, n, bytes, 0, k])
    for i in range(2 * m * n):  # small-loop(two products of a fixture: of numbers, of codes)
        require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i % (m * n)]),
                what + ": cell " + String(i) + " is " + String(got[i]) + " on the device, " + String(want[i % (m * n)])
                + " on the host")
    _ = len(a)  # read through their addresses above
    _ = len(b)
    _ = len(codes)
    _ = len(exponents)
    _ = len(values)


def test_rows_of_int4_on_the_device() raises:
    """Rows of 1, 31, 33 (a run of the pack is 32) and 1025 numbers (a run of the largest magnitude is 1024), and more rows
    than a block has threads."""
    var state = UInt32(13190)
    _rows_of_int4(3, 5, 1, state)
    _rows_of_int4(5, 3, 31, state)
    _rows_of_int4(257, 2, 33, state)
    _rows_of_int4(2, 3, 1025, state)


def test_binary64_products_on_the_device() raises:
    var state = UInt32(9764)
    var shapes: List[Int] = [255, 1, 1, 16, 16, 3, 257, 1, 3, 3, 5, 130, 7, 3, 3]
    var ops: List[Int] = [OP_NN, OP_TN, OP_NT]
    for s in range(len(shapes) // 3):  # small-loop(the shapes)
        var m = shapes[3 * s]
        var n = shapes[3 * s + 1]
        var k = shapes[3 * s + 2]
        for o in range(3):  # small-loop(the three orientations)
            var a = _doubles(m * k, state)
            var b = _doubles(n * k, state)
            var want = List[Float64](length=m * n, fill=Float64(0.0))
            var got = List[Float64](length=m * n, fill=Float64(0.0))
            _ = f64_gemm_host([Int(want.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, ops[o]])
            _ = f64_gemm_gpu([Int(got.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, ops[o]])
            for i in range(m * n):  # small-loop(a fixture's product)
                require(bitcast[DType.uint64](got[i]) == bitcast[DType.uint64](want[i]),
                        "binary64 " + String(m) + " x " + String(n) + " over " + String(k) + ", op " + String(ops[o])
                        + ": cell " + String(i) + " is " + String(got[i]) + " on the device, " + String(want[i])
                        + " on the host")
            _ = len(a)  # read through their addresses above
            _ = len(b)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

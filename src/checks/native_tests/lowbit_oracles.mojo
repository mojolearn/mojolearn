# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Independent low-bit oracles shared by the bf16_conversion, int8_linalg, bf16_linalg, lowbit_weights and
gemm_matrix_units checks: integer BF16 rounding, the deterministic INT8 fixture values, the INT8 quantizer's
expected codes and exponents, and the quantizer/dequantizer comparisons. A helper module: no `main()` and no
`test_*` (docs/plans/TESTSUITE_CONVERSION.md)."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from checks.native_tests.testsuite_cases import require


def expected_narrow(word: UInt32) -> UInt16:
    # Integer quotient/remainder rounding, independent of the product's
    # add-bias implementation. As torch's x.to(torch.bfloat16): binary32
    # subnormals round like every other value (d1c42edfaf; they were flushed
    # first) and every NaN is the one word 0x7FC0 (25cb0461ba).
    var exponent = (word >> 23) & 255
    var fraction = word & 0x007FFFFF
    var upper = word >> 16
    if exponent == 255 and fraction != 0:
        return UInt16(0x7FC0)
    var remainder = word & 0xFFFF
    if remainder > 0x8000 or (remainder == 0x8000 and (upper & 1) != 0):
        upper += 1
    return UInt16(upper)


def expected_widen(word: UInt16) -> UInt32:
    return UInt32(word) << 16


def _power2(exponent: Int) -> Float64:
    # Test fixtures' powers are small normal values. This is an exact IEEE
    # encoding, independent of the product's power-of-two helper.
    return bitcast[DType.float64](UInt64(exponent + 1023) << 52)


def make_values(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    var values = List[Float32](length=rows * cols, fill=0)
    var vp = values.unsafe_ptr()
    def row_task(row: Int) {imm vp, imm cols, imm seed}:
        for col in range(cols):
            var h = UInt64(row * cols + col + 1) * UInt64(0x9E3779B97F4A7C15) + UInt64(seed)
            h ^= h >> 30
            h *= UInt64(0xBF58476D1CE4E5B9)
            h ^= h >> 27
            var bits = (UInt32((h >> 19) & 1) << 31) | ((UInt32((h >> 12) & 7) + 123) << 23) | (UInt32(h & 0xFFF) << 11)
            vp.unsafe_store(row * cols + col, bitcast[DType.float32](bits))
    host_parallelize(row_task, rows)
    return values^


def expected_quantized(values: List[Float32], rows: Int, cols: Int) -> Tuple[List[Int8], List[Int32]]:
    var codes = List[Int8](length=rows * cols, fill=0)
    var exponents = List[Int32](length=rows, fill=0)
    var vp = values.unsafe_ptr()
    var qp = codes.unsafe_ptr()
    var ep = exponents.unsafe_ptr()
    def row_task(row: Int) {imm vp, imm qp, imm ep, imm cols}:
        var largest = UInt32(0)
        for col in range(cols):
            var word = bitcast[DType.uint32](vp.unsafe_load(row * cols + col)) & UInt32(0x7FFFFFFF)
            largest = max(largest, word)
        if largest > UInt32(0x7F800000):  # a NaN: its row's exponent is 2^31 - 1 and its codes stay 0 (contract L-3)
            ep.unsafe_store(row, Int32(2147483647))
            return
        var exponent = Int(largest >> 23) - 133 if largest != 0 else 0
        ep.unsafe_store(row, Int32(exponent))
        var scale = _power2(-exponent)
        for col in range(cols):
            var x = Float64(vp.unsafe_load(row * cols + col)) * scale
            var magnitude = abs(x)
            var rounded = Int(magnitude)
            var remainder = magnitude - Float64(rounded)
            if remainder > 0.5 or (remainder == 0.5 and rounded % 2 != 0):
                rounded += 1
            rounded = min(127, rounded)
            if x < 0.0:
                rounded = -rounded
            qp.unsafe_store(row * cols + col, Int8(rounded))
    host_parallelize(row_task, rows)
    _ = values
    return (codes^, exponents^)


def check_quantized(codes: List[Int8], exponents: List[Int32], expected_codes: List[Int8], expected_exponents: List[Int32], rows: Int, cols: Int) raises:
    var failures = List[Int](length=rows, fill=0)
    var fp = failures.unsafe_ptr()
    var qp = codes.unsafe_ptr()
    var ep = exponents.unsafe_ptr()
    var eqp = expected_codes.unsafe_ptr()
    var eep = expected_exponents.unsafe_ptr()
    def row_task(row: Int) {imm fp, imm qp, imm ep, imm eqp, imm eep, imm cols}:
        if ep.unsafe_load(row) != eep.unsafe_load(row):
            fp.unsafe_store(row, 1)
        for col in range(cols):
            var i = row * cols + col
            if qp.unsafe_load(i) != eqp.unsafe_load(i) or abs(Int(qp.unsafe_load(i))) > 127:
                fp.unsafe_store(row, 1)
    host_parallelize(row_task, rows)
    for row in range(rows):
        require(failures[row] == 0, "quantizer code/exponent row " + String(row))
    _ = codes
    _ = exponents
    _ = expected_codes
    _ = expected_exponents


def check_dequantized(actual: List[Float32], codes: List[Int8], exponents: List[Int32], rows: Int, cols: Int) raises:
    var failures = List[Int](length=rows, fill=0)
    var fp = failures.unsafe_ptr()
    var yp = actual.unsafe_ptr()
    var qp = codes.unsafe_ptr()
    var ep = exponents.unsafe_ptr()
    def row_task(row: Int) {imm fp, imm yp, imm qp, imm ep, imm cols}:
        if ep.unsafe_load(row) == Int32(2147483647):  # (the row of a NaN reads back as the one quiet NaN)
            for col in range(cols):
                if bitcast[DType.uint32](yp.unsafe_load(row * cols + col)) != UInt32(0x7FC00000):
                    fp.unsafe_store(row, 1)
            return
        var scale = _power2(Int(ep.unsafe_load(row)))
        for col in range(cols):
            var i = row * cols + col
            var expected = Float32(Float64(qp.unsafe_load(i)) * scale)
            if bitcast[DType.uint32](yp.unsafe_load(i)) != bitcast[DType.uint32](expected):
                fp.unsafe_store(row, 1)
    host_parallelize(row_task, rows)
    for row in range(rows):
        require(failures[row] == 0, "INT8 dequantization row " + String(row))
    _ = actual
    _ = codes
    _ = exponents

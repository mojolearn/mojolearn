# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The int8 profile's code and dequantization seams (contract L-4 and L-6 of gemm/IDENTICAL_LOWBIT_CONTRACT.md),
lane oracle-G3, 2026-12-04.

They were `quantize_int8_value` and `dequant_int8_pinned` of checks/numerics.mojo, which every int8 path imports;
they live in the gemm area now, with the out-of-range fix below, so the fix rebuilds the low-bit bindings only
(checks/numerics.mojo is reached by 166 build scripts; its two old copies were deleted by lane oracle-G3b,
2026-12-04). Every int8 path (the host oracle, the device flat, parallel,
matrix-unit and Apple chunk plans) calls these two functions, so every column changes together.

THE FIX (checks/oracle_fixtures/linalg/quantize_int8.oracle, dequantize_int8.oracle, matmul_int8.oracle):
  - a row whose absmax is below 2^-121 has e in [-132, -128] and 2^-e is not a float32: `pow2_f32(-e)` was the
    infinity, so every nonzero code of the row clamped to +-127 and a zero scaled to 0 * inf = NaN, whose conversion
    to Int8 is not defined on any backend. The scaled value is below 128, so it is formed exactly in two
    power-of-two steps.
  - a dequantization exponent ea + eb below -126 made every cell +0.0 although f 2^(ea + eb) is a normal float32
    down to -157 for an Int32 sum; above 127 a zero sum became NaN. Out of range the product is now exact (or the
    zero, or the infinity of its sign).
In range both are the one multiply they were: bits change only for those rows and cells. The rule is every integer format's now
(checks/integer_codes.mojo, lane w1332, 2026-12-31): int15's public functions had the first form of both until then.

A NaN, THE ONE RULE OF THE NUMBER FORMATS (audit w1331, 2026-12-31). A format whose codes have a NaN keeps it as an element
(bfloat16, binary16, E4M3, E5M2). A format whose codes have none makes the smallest group that shares a scale NaN: the row of
int8, int15 and int4, the block of 32 of MXFP4, the array of the one-scale forms. For the integers that is the exponent
INTEGER_ROW_NAN with the codes 0, written by every quantizer and read as NaN by every dequantization and every product. (Until
then a NaN of an int8 or int15 row was the code 0, a number: a diverged weight went on as 0.) The scan costs nothing more: a
row's largest magnitude is taken on the words, where a NaN is above the infinity (`row_magnitude`).
"""
from std.memory import bitcast

from checks.integer_codes import INTEGER_ROW_NAN, code_quotient, code_sum_value
from checks.numerics import f32_round_half_even, i32_to_f32_pinned


@always_inline
def row_magnitude(best: Float32, x: Float32) -> Float32:
    """The larger of the running magnitude `best` (from +0.0) and |x|, on their words, so a NaN wins and stays: a maximum,
    exact and the same under every grouping. A subnormal is flushed by the row's exponent (`int8_row_exponent`,
    `int15_row_exponent`), which every quantizer asks next: the magnitude of a row of nothing larger is zero there. It takes a
    value of the row or another run's answer alike."""
    var magnitude = bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF)
    return bitcast[DType.float32](max(bitcast[DType.uint32](best), magnitude))


@always_inline
def row_exponent_or_nan(magnitude: Float32, exponent: Int) -> Int:
    """The exponent a row keeps: its profile's `exponent` of the row's `row_magnitude`, or INTEGER_ROW_NAN."""
    return INTEGER_ROW_NAN if magnitude != magnitude else exponent


def quantize_int8_value[LIMIT: Int = 127](x: Float32, e: Int) -> Int8:
    """DEVIATION 2905: `q = clamp(rne(x * 2^-e), -127, 127)`, contract L-4.
    LIMIT is the clamp: 127 is int8's, 7 the 4-bit codes' (gemm/operand_cells.mojo OPERAND_I4), the same rounding.
    The scaling is `code_quotient` (checks/integer_codes.mojo), exact unless
    it lands below the smallest normal, where the flush makes it zero; the
    rounding is `f32_round_half_even`; the clamp is symmetric so `-q` is
    always representable. Every code of a row that holds a NaN is 0."""
    var s = code_quotient(x, e)
    if s != s:  # (a NaN of x is one of s)
        return Int8(0)
    comptime TOP = Float32(LIMIT)
    var r = f32_round_half_even(s)
    if r > TOP:
        r = TOP
    if r < -TOP:
        r = -TOP
    return Int8(Int(r))


def dequant_int8_pinned(acc: Int32, e_sum: Int) -> Float32:
    """DEVIATION 2904: the dequantization seam, contract L-5 and L-6.
    `ftz(acc_f32 * 2^(ea + eb))`, exact at every exponent
    (checks/integer_codes.mojo `code_sum_value`); the NaN 0x7FC00000 where
    a row holds a NaN (its exponent INTEGER_ROW_NAN)."""
    return code_sum_value(i32_to_f32_pinned(acc), e_sum)

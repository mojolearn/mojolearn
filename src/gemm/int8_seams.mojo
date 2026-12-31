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
In range both are the one multiply they were: bits change only for those rows and cells.

A NaN, THE ONE RULE OF THE NUMBER FORMATS (audit w1331, 2026-12-31). A format whose codes have a NaN keeps it as an element
(bfloat16, binary16, E4M3, E5M2). A format whose codes have none makes the smallest group that shares a scale NaN: the row of
int8, int15 and int4, the block of 32 of MXFP4, the array of the one-scale forms. For the integers that is the exponent
INTEGER_ROW_NAN with the codes 0, written by every quantizer and read as NaN by every dequantization and every product. (Until
then a NaN of an int8 or int15 row was the code 0, a number: a diverged weight went on as 0.) The scan costs nothing more: a
row's largest magnitude is taken on the words, where a NaN is above the infinity (`row_magnitude`).
"""
from std.memory import bitcast

from checks.numerics import ftz, identical_mul, pow2_f32, f32_round_half_even, i32_to_f32_pinned

#: the exponent of a row of integer codes that holds a NaN (int8, int15 and int4: the largest Int32; no row of numbers has
#: it, an exponent lies in -139 .. 126)
comptime INTEGER_ROW_NAN = 2147483647
#: a sum of two rows' exponents from here on has a NaN row in it (the other exponent is above -1024)
comptime _NAN_SUM = INTEGER_ROW_NAN - 1024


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


@always_inline
def row_value(value: Float32, exponent: Int) -> Float32:
    """An int15 code read back: `value`, or the one quiet NaN in a row that holds one (0 times 2^e past float32 is a NaN too,
    whose sign is the processor's; int8's and int4's rescale answers this word itself)."""
    if exponent == INTEGER_ROW_NAN:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    return value


def quantize_int8_value[LIMIT: Int = 127](x: Float32, e: Int) -> Int8:
    """DEVIATION 2905: `q = clamp(rne(x * 2^-e), -127, 127)`, contract L-4.
    LIMIT is the clamp: 127 is int8's, 7 the 4-bit codes' (gemm/operand_cells.mojo OPERAND_I4), the same rounding.
    The scaling is one multiply by a power of two, exact unless it lands
    below the smallest normal, where the flush makes it zero; the rounding
    is `f32_round_half_even`; the clamp is symmetric so `-q` is always
    representable. In a row that holds a NaN (e = INTEGER_ROW_NAN) every
    code is 0: 2^-e is +0.0 there, and a NaN or an infinity times it is a
    NaN, whose code is 0. For e below -127 (a row below 2^-121) the product is
    (x 2^64) 2^(-e - 64), each step exact on a normal x (module note)."""
    var s: Float32
    if e < -127:
        # e is one per row, so this branch is uniform across a row's lanes
        s = ftz(identical_mul(identical_mul(ftz(x), pow2_f32(64)), pow2_f32(-e - 64)))
    else:
        s = ftz(identical_mul(ftz(x), pow2_f32(-e)))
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
    `ftz(acc_f32 * 2^(ea + eb))`: one multiply by a power of two, exact
    unless it overflows or lands below the smallest normal, then the flush.
    The multiply is `identical_mul` so that FAST and IDENTICAL builds spell
    it the same way and only the pins differ. Outside e_sum in [-126, 127]
    (module note): NaN where a row holds one (its exponent INTEGER_ROW_NAN); a
    zero sum is zero, above the infinity of its sign, below
    f 2^max(e_sum + 64, -126) 2^-64 (under 2^-159 the true value flushes to
    zero either way)."""
    var f = i32_to_f32_pinned(acc)
    if e_sum >= -126 and e_sum <= 127:
        return ftz(identical_mul(f, pow2_f32(e_sum)))
    if e_sum >= _NAN_SUM:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    if f == Float32(0.0):
        return f
    if e_sum > 127:
        return ftz(identical_mul(f, pow2_f32(128)))
    return ftz(identical_mul(identical_mul(f, pow2_f32(max(e_sum + 64, -126))), pow2_f32(-64)))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The power of two of a row of integer codes, applied: the one rule of int8, int15 and int4, in the public functions and in
training, on both columns (lane w1332, 2026-12-31). A code q stands for q 2^e, and 2^e or 2^-e need not be a float32: the least
normal row of int15 has e = -139, and the sum of two rows' exponents goes from -278 to 252. In the range where the power is a
normal float32 both functions are the one multiply they always were; outside it the product is still the exact one.

int8 had this since lane oracle-G3 (2026-12-04) in gemm/int8_seams.mojo and int15's training since lane w970a in
gemm/operand_cells.mojo; linalg.quantize_int15, dequantize_int15 and matmul_int15 did not, and a row below 2^-113 came back
as 0. The callers: gemm/int8_seams.mojo and checks/numerics_int15.mojo. A leaf of checks/: it imports checks/numerics.mojo alone.
"""
from std.memory import bitcast

from checks.numerics import ftz, identical_mul, pow2_f32

#: the exponent of a row of integer codes that holds a NaN (int8, int15 and int4: the largest Int32; no row of numbers has
#: it, an exponent lies in -139 .. 126)
comptime INTEGER_ROW_NAN = 2147483647
#: a sum of two rows' exponents from here on has a NaN row in it (the other exponent is above -1024)
comptime INTEGER_SUM_NAN = INTEGER_ROW_NAN - 1024


@always_inline
def code_quotient(x: Float32, e: Int) -> Float32:
    """x 2^-e, flushed: what a code is rounded from. For e below -127, where 2^-e is no float32, in two steps, each exact on a
    normal x. In a row that holds a NaN (e = INTEGER_ROW_NAN) 2^-e is +0.0: a NaN or an infinity gives a NaN, whose code is 0."""
    if e < -127:  # e is one per row, so this branch is uniform across a row's lanes
        return ftz(identical_mul(identical_mul(ftz(x), pow2_f32(64)), pow2_f32(-e - 64)))
    return ftz(identical_mul(ftz(x), pow2_f32(-e)))


@always_inline
def code_sum_value(f: Float32, e_sum: Int) -> Float32:
    """f 2^e_sum, flushed, f the float32 of an integer (a code, or a sum of products of two rows' codes, below 2^64). Outside
    e_sum in [-126, 127]: the NaN 0x7FC00000 where a row holds one; a zero is zero; above, the infinity of the sign; below, two
    steps. The first is exact, and a product under 2^-126 is made zero by comparing it there, so no processor is asked to round
    a subnormal number (one just under 2^-126 would round up to it on some and flush on others)."""
    if e_sum >= -126 and e_sum <= 127:
        return ftz(identical_mul(f, pow2_f32(e_sum)))
    if e_sum >= INTEGER_SUM_NAN:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    if f == Float32(0.0):
        return f
    if e_sum > 127:
        return identical_mul(f, pow2_f32(128))
    var high = identical_mul(f, pow2_f32(max(e_sum + 64, -126)))
    if abs(high) < pow2_f32(-62):
        return identical_mul(f, Float32(0.0))
    return identical_mul(high, pow2_f32(-64))

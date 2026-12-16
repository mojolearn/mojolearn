# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one rounding point of half-precision (fp16 autocast) inference (lane fp16-infer-1, 2026-11-29).

`half_round_bits(b)` is the float32 (bits) of the IEEE binary16 value nearest to the float32 `b`, ties to even:
the value a float32 -> float16 conversion gives, held in a float32 word. Every binary16 value is a float32
(normal, never a float32 subnormal: the smallest half 2^-24 is far above 2^-126), so nothing is lost by
holding the half in float32 storage, and a later packed-half store of the same values has the same bits.

INTEGER STATEMENTS ONLY (as core/cast_in.mojo's conversions): no float16 type, no hardware conversion
instruction, no flush-to-zero or fast-math setting can change a word, so the host, Metal, PTX and HIP give the
same bits by construction. The one float operation, the subnormal-half branch's `Float32(q) * 2^-24`, is exact
on every backend (q <= 1024 is an exact float32 and the product is a normal float32).

Semantics (IEEE 754 binary16, round to nearest, ties to even):
  NaN -> the quiet NaN 0x7FC00000 (as core/cast_in.mojo f16_to_f32_bits widens every half NaN);
  +-inf -> +-inf; |x| >= 65520 -> +-inf (65504 is the largest half; torch's float16 overflows the same way);
  2^-14 <= |x| < 65520 -> 11 significant bits; 2^-25 < |x| < 2^-14 -> a multiple of 2^-24 (half subnormals);
  |x| <= 2^-25 -> a zero of x's sign (2^-25 itself is the tie between 0 and 2^-24 and goes to the even 0).
"""
from std.memory import bitcast

#: 2^-24, the smallest positive half (the quantum of the half subnormals)
comptime HALF_QUANTUM = Float32(5.9604644775390625e-08)
#: float32 bits of 65504, the largest finite half
comptime HALF_MAX_BITS = UInt32(0x477FE000)


@always_inline
def half_round_bits(b: UInt32) -> UInt32:
    """The float32 bits of the binary16 value nearest to float32 bits `b` (ties to even)."""
    var s = b & UInt32(0x80000000)
    var a = b & UInt32(0x7FFFFFFF)
    if a >= UInt32(0x7F800000):
        if a > UInt32(0x7F800000):
            return UInt32(0x7FC00000)
        return b
    if a >= UInt32(0x38800000):
        # a normal half (|x| >= 2^-14): keep 10 of the 23 fraction bits, ties to even; the carry of a round up
        # moves into the exponent by itself
        var r = (a + UInt32(0xFFF) + ((a >> UInt32(13)) & UInt32(1))) & ~UInt32(0x1FFF)
        if r > HALF_MAX_BITS:
            return s | UInt32(0x7F800000)
        return s | r
    if a <= UInt32(0x33000000):
        # |x| <= 2^-25 (float32 subnormals included): a zero of x's sign
        return s
    # 2^-25 < |x| < 2^-14: q = |x| / 2^-24 rounded to the nearest integer, ties to even (q in 1..1024; 1024 is
    # the smallest normal half 2^-14). |x| = m * 2^(e - 150) with the 24-bit significand m, so q = m >> (126 - e)
    var e = Int(a >> UInt32(23))
    var m = (a & UInt32(0x7FFFFF)) | UInt32(0x800000)
    var sh = UInt32(126 - e)
    var q = m >> sh
    var rem = m & ((UInt32(1) << sh) - UInt32(1))
    var halfway = UInt32(1) << (sh - UInt32(1))
    if rem > halfway or (rem == halfway and (q & UInt32(1)) != UInt32(0)):
        q += UInt32(1)
    return s | bitcast[DType.uint32](Float32(Int(q)) * HALF_QUANTUM)


@always_inline
def half_round(x: Float32) -> Float32:
    """`x` rounded to the nearest binary16 value, as a float32 (see `half_round_bits`)."""
    return bitcast[DType.float32](half_round_bits(bitcast[DType.uint32](x)))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A float32 word made of its bits, and a whole number kept in a float32 word by its int32 bits. A leaf, no state."""
from std.memory import bitcast


@always_inline
def f32_from_bits(u: UInt32) -> Float32:
    """The float32 word whose bits are `u`."""
    return bitcast[DType.float32](u)


@always_inline
def f32_of_int(v: Int) -> Float32:
    """The float32 word that holds `v`'s int32 bits."""
    return bitcast[DType.float32](Int32(v))


@always_inline
def int_of_f32(v: Float32) -> Int:
    """The whole number `f32_of_int` put in a word."""
    return Int(bitcast[DType.int32](v))

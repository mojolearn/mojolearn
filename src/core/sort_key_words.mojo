# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A float32's radix sort key and back, the one body: read by the segmented sorts of core/ and of gbdt/ on a device
and by the gradient boosting's CPU column. A leaf without device imports."""
from std.memory import bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL


# The order keys of a comparison: the unsigned order of the answer is the float order of the word (negative: every bit
# flipped; else the sign bit set). They differ in the zeros and in NaN, and in nothing else.


@always_inline
def order_key_raw(v: Float32) -> UInt32:
    """-0.0 below +0.0; a NaN where its own bits fall. checks/numerics.mojo `_total_order_key` is the same map, kept there
    for that file's own maximum and clamp: this file imports that one."""
    var bits = bitcast[DType.uint32](v)
    if (bits & UInt32(0x80000000)) != UInt32(0):
        return ~bits
    return bits | UInt32(0x80000000)


@always_inline
def order_key_of_bits(bits: UInt32) -> UInt32:
    """The two zeros one key (neither is above the other, as IEEE `>` says); a NaN where its own bits fall."""
    if (bits & UInt32(0x7FFFFFFF)) == UInt32(0):
        return UInt32(0x80000000)
    if (bits & UInt32(0x80000000)) != UInt32(0):
        return ~bits
    return bits | UInt32(0x80000000)


@always_inline
def order_key_zeros_one(v: Float32) -> UInt32:
    """`order_key_of_bits` of a float32 word."""
    return order_key_of_bits(bitcast[DType.uint32](v))


@always_inline
def order_key_nan_last(v: Float32) -> UInt32:
    """-0.0 below +0.0; every NaN one key, the last."""
    if v != v:
        return UInt32(0xFFFFFFFF)
    return order_key_raw(v)


@always_inline
def float_to_sortable(bits: UInt32) -> UInt32:
    """`cub::NumericTraits<float>::TwiddleIn`. In `identical` a NaN is keyed BY VALUE: every NaN word (NVIDIA's
    0x7FFFFFFF, x86-64's and AMD's 0xFFC00000, a caller's payload) is read as the one quiet NaN 0x7FC00000 first, so a
    NaN sorts after +inf in one place on every column and `sortable_to_float` gives back that one word (a payload or
    sign bit decided where a negative NaN landed: below -inf on one vendor, above +inf on another). One compare a key;
    `fast` keeps CUB's raw bits."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if (bits & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
            return UInt32(0x7FC00000) | UInt32(0x80000000)
    if (bits & UInt32(0x80000000)) != UInt32(0):
        return ~bits
    return bits | UInt32(0x80000000)


@always_inline
def float_sort_key(v: Float32) -> UInt32:
    """`float_to_sortable` of a float32 word: the key of a distance (`twiddle_in` of the selectors)."""
    return float_to_sortable(bitcast[DType.uint32](v))


@always_inline
def sortable_to_float(key: UInt32) -> UInt32:
    """`cub::NumericTraits<float>::TwiddleOut`."""
    if (key & UInt32(0x80000000)) != UInt32(0):
        return key & UInt32(0x7FFFFFFF)
    return ~key

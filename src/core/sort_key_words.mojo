# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A float32's radix sort key and back, the one body: read by the segmented sorts of core/ and of gbdt/ on a device
and by the gradient boosting's CPU column. A leaf without device imports."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL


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
def sortable_to_float(key: UInt32) -> UInt32:
    """`cub::NumericTraits<float>::TwiddleOut`."""
    if (key & UInt32(0x80000000)) != UInt32(0):
        return key & UInt32(0x7FFFFFFF)
    return ~key

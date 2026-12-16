# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""CatBoost numerical branch predicate for raw trees and categorical projections."""


@always_inline
def _ordered(bits: UInt32) -> UInt32:
    if (bits << 1) == 0:
        return UInt32(0x80000000)
    return ~bits if (bits >> 31) != 0 else bits ^ UInt32(0x80000000)


@always_inline
def catboost_gt(value: UInt32, border: UInt32, nan_right: Bool) -> Bool:
    # Compare the stored float32 bits in numeric order, preserving
    # subnormals on devices that flush arithmetic inputs to zero.
    if (value & UInt32(0x7fffffff)) > UInt32(0x7f800000):
        return nan_right and border != UInt32(0x7f800000)
    return _ordered(value) > _ordered(border)

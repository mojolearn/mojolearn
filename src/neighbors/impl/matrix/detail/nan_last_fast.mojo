# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST: a distance's selection key with every NaN after +inf, for the selectors of the brute-force and the inverted-list
searches (select_radix.mojo, select_warpsort.mojo) and for the CPU column's (neighbors/knn_host_predict.mojo). The key of
core/sort_key_words.mojo `float_to_sortable` keeps a NaN's own bits in a fast library: AMD's and x86-64's NaN (0xFFC00000, the
sign bit set) then stood below every distance and was selected as the nearest, and NVIDIA's (0x7FFFFFFF) had the key of the
warpsort's empty place, so its row was lost. A leaf."""
from std.memory import bitcast


@always_inline
def nan_last_key_fast(v: Float32) -> UInt32:
    """`v`'s key: the unsigned order is the float order (-0.0 below +0.0), a NaN of either sign after +inf and below the
    empty place's 0xFFFFFFFF. A distance of zero or more pays one minimum; the second compare is a negative word's alone."""
    var bits = bitcast[DType.uint32](v)
    if (bits & UInt32(0x80000000)) == UInt32(0):
        return min(bits | UInt32(0x80000000), UInt32(0xFFFFFFFE))
    if bits > UInt32(0xFF800000):
        return min(bits, UInt32(0xFFFFFFFE))
    return ~bits

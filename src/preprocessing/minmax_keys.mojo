# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""The total-order keys of the MinMaxScaler extrema and the row-tile height, moved unchanged from
preprocessing/minmax.mojo. A leaf: preprocessing/minmax.mojo and the fast-only preprocessing/minmax_fast.mojo
both import it, so the fast-only module does not import the module it was cut from."""

from std.memory import bitcast


def ordered_key(value: Float32) -> UInt32:
    var bits = bitcast[DType.uint32](value)
    return ~bits if (bits & UInt32(0x80000000)) != 0 else bits | UInt32(0x80000000)


def key_value(key: UInt32) -> Float32:
    var bits = key & UInt32(0x7fffffff) if (key & UInt32(0x80000000)) != 0 else ~key
    return bitcast[DType.float32](bits)


#: rows per block of `extrema_rows_fast_kernel`: `extrema_chunks_kernel`'s
#: chunk of 256 rows, so `extrema_finalize_kernel` folds the same partials
comptime FAST_ROWS = 256

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT'S UNIFORM (out of core/special_tails_eval.mojo unchanged, lane w969, 2026-12-27, which imports it back). The exact tests'
draws (x_prep/stats_exact.mojo) and a drawn density (optimize/density_cells.mojo) take this one function and evaluate no law; while
it stood in the laws' table, every edit of a law rebuilt what compiles them. A leaf: no law, no state."""
from core.d64_words import D64, dfrom_int, dmul
from core.philox import philox4x32_10

comptime _TWO_M53 = UInt64(0x3CA0000000000000)       # 2^-53


@always_inline
def _uniform_midpoint(seed: UInt64, i: Int) -> D64:
    """Element i's uniform: 52 bits k of Philox block i (key: the seed; stream 0: randstreams/stream.mojo's layout),
    (2 k + 1) / 2^53, exact."""
    var block = SIMD[DType.uint32, 4](UInt32(UInt64(i) & 0xFFFFFFFF), UInt32(UInt64(i) >> 32), UInt32(0), UInt32(0))
    var w = philox4x32_10(block, SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32(seed >> 32)))
    var k = (UInt64(w[0]) << 20) | (UInt64(w[1]) >> 12)
    return dmul(dfrom_int(Int(2 * k + 1)), _TWO_M53)

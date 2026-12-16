# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""The row-tiled extrema kernel of the `fast` MinMaxScaler fit, moved unchanged from preprocessing/minmax.mojo.
`minmax_fit_fast_dev` there imports it inside its `PREP_FAST_MINMAX` branch."""

from max.gpu import block_idx, block_dim, thread_idx

from preprocessing.minmax_keys import FAST_ROWS, ordered_key


def extrema_rows_fast_kernel(
    x: MutPointer[Float32, MutAnyOrigin], n: Int32, d: Int32, tpb: Int32,
    lows: MutPointer[UInt32, MutAnyOrigin], highs: MutPointer[UInt32, MutAnyOrigin],
):
    """lane/apple-fast-prep (2026-10-02), `PREP_FAST_MINMAX` (FAST on Apple,
    default) only, from `minmax_fit_fast`. Block
    (chunk, column group): thread t owns column group*tpb + t over the
    chunk's FAST_ROWS rows, so a simdgroup reads consecutive words of one
    row. `extrema_chunks_kernel` (above) gives
    a block one column: its 256 threads read 256 words d apart, a cache line
    each, for every row of the 220-column Istella block (board minmax-scaler
    Istella 5.7x behind scikit-learn). The same ordered keys folded by the
    same min / max into the same (chunk, column) partials: the same words."""
    var column = Int(block_idx.y) * Int(tpb) + Int(thread_idx.x)
    var chunk = Int(block_idx.x)
    var dd = Int(d)
    if column >= dd:
        return
    var row0 = chunk * FAST_ROWS
    var row1 = min(row0 + FAST_ROWS, Int(n))
    var lo = UInt32(0xffffffff)
    var hi = UInt32(0)
    for row in range(row0, row1):
        var k = ordered_key(x.unsafe_load(row * dd + column))
        lo = min(lo, k)
        hi = max(hi, k)
    var index = chunk * dd + column
    lows.unsafe_store(index, lo)
    highs.unsafe_store(index, hi)

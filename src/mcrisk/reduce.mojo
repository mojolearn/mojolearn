# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two reductions of the Monte Carlo family (lane nf-montecarlo, 2026-12-01): the fixed-order tree sum and the
radix selection of an order statistic. Both are written as unit bodies; the device (one thread per unit) and the host
column (unit ranges across the cores) run the same bodies level by level, so the order of every addition and every
count is the same on every column.

THE TREE SUM (the payoff mean, the regression sums, the expected-shortfall tail). Rows x[i, c] of a (rows, cols)
block are summed per column in PAIRWISE LEVELS: level L writes y[i, c] = x[2i, c] + x[2i + 1, c] for every
i < ceil(rows / 2); an odd last row is carried UNCHANGED (never added to a zero, so a -0 stays -0); levels repeat
until one row is left. The order of every add is a function of the row count only: never of the thread, block or
core count. It is the parallel-friendly order (ceil(log2 rows) levels of independent adds), not a serial chain.

THE SELECTION (value at risk). The k-th smallest of a column, k >= 1, under the total order of `mc_key` (the word's
order-preserving key; ties between equal words are equal keys, so the k-th word is unique). Four passes of eight
bits, most significant first: each pass histograms the keys that match the prefix found so far (per chunk of
MC_SELECT_CHUNK rows: a unit owns its chunk's 256 counters, no atomics), sums the chunk histograms per bin (integer
adds: any order gives the same count) and picks, in ascending bin order, the first bin whose running count reaches
the remaining rank. The pick also accumulates the count of keys STRICTLY below the answer, which the expected
shortfall needs (its tie rule: the tail is the k smallest words, so tied words at the answer count k - less times).
Integer work only: the answer is exact and the same on every column.
"""
from mcrisk.arith import FPtr, IPtr, UPtr, mc_a, mc_key

#: Rows per histogram unit of the selection (cost reasoning, every vendor: 256 counters per unit; 4096 rows per
#: unit keeps the histogram block at one sixteenth of the data).
comptime MC_SELECT_CHUNK = 4096
comptime MC_SELECT_BINS = 256


@always_inline
def tree_rows_next(rows: Int) -> Int:
    """The row count of the next level."""
    return (rows + 1) // 2


@always_inline
def tree_scratch_words(rows: Int, cols: Int) -> Int:
    """The words of the one scratch block a tree sum of (rows, cols) needs: region A (the first level, ceil(rows / 2)
    rows) then region B (the second level, ceil(rows / 4) rows); the levels alternate A, B, A, ... and each fits its
    region because the row count only falls."""
    var h1 = tree_rows_next(rows)
    var h2 = tree_rows_next(h1)
    return (h1 + h2) * cols


@always_inline
def tree_region_b(rows: Int, cols: Int) -> Int:
    """The word offset of region B in the scratch block."""
    return tree_rows_next(rows) * cols


@always_inline
def tree_level_unit(src: FPtr, sb: Int, dst: FPtr, db: Int, rows: Int, cols: Int, unit: Int):
    """Unit = (i, c), i < ceil(rows / 2): dst[i, c] = src[2i, c] + src[2i + 1, c], or src[2i, c] for the odd last
    row."""
    var i = unit // cols
    var c = unit - i * cols
    var a = src[unsafe_offset=sb + (2 * i) * cols + c]
    if 2 * i + 1 < rows:
        dst[unsafe_offset=db + i * cols + c] = mc_a(a, src[unsafe_offset=sb + (2 * i + 1) * cols + c])
    else:
        dst[unsafe_offset=db + i * cols + c] = a


@always_inline
def select_chunks(rows: Int) -> Int:
    return (rows + MC_SELECT_CHUNK - 1) // MC_SELECT_CHUNK


@always_inline
def select_init_unit(state: UPtr, less: IPtr, kk: IPtr, k: Int, c: Int):
    """Column c's selection state: prefix 0, mask 0, remaining rank k, nothing below yet. state = [prefix, mask]."""
    state[unsafe_offset=2 * c] = UInt32(0)
    state[unsafe_offset=2 * c + 1] = UInt32(0)
    less[unsafe_offset=c] = Int32(0)
    kk[unsafe_offset=c] = Int32(k)


@always_inline
def select_hist_unit(x: FPtr, rows: Int, cols: Int, state: UPtr, hist: IPtr, shift: Int, unit: Int):
    """Unit = (c, chunk): the 256-bin histogram of the chunk's keys of column c that match the column's prefix."""
    var chunks = select_chunks(rows)
    var c = unit // chunks
    var ch = unit - c * chunks
    var hb = unit * MC_SELECT_BINS
    for b in range(MC_SELECT_BINS):  # the unit's own counters
        hist[unsafe_offset=hb + b] = Int32(0)
    var prefix = state[unsafe_offset=2 * c]
    var mask = state[unsafe_offset=2 * c + 1]
    var r1 = min(rows, (ch + 1) * MC_SELECT_CHUNK)
    for i in range(ch * MC_SELECT_CHUNK, r1):  # the chunk's rows
        var key = mc_key(x[unsafe_offset=i * cols + c])
        if (key & mask) == prefix:
            var slot = Int((key >> UInt32(shift)) & UInt32(0xFF))
            hist[unsafe_offset=hb + slot] = hist[unsafe_offset=hb + slot] + Int32(1)


@always_inline
def select_merge_unit(hist: IPtr, rows: Int, total: IPtr, unit: Int):
    """Unit = (c, bin): the column's count in the bin over its chunks (integer adds)."""
    var chunks = select_chunks(rows)
    var c = unit // MC_SELECT_BINS
    var b = unit - c * MC_SELECT_BINS
    var acc = Int32(0)
    for ch in range(chunks):  # the column's chunks
        acc = acc + hist[unsafe_offset=((c * chunks) + ch) * MC_SELECT_BINS + b]
    total[unsafe_offset=unit] = acc


@always_inline
def select_pick_unit(total: IPtr, state: UPtr, less: IPtr, kk: IPtr, shift: Int, c: Int):
    """Column c: the first bin (ascending) whose running count reaches the remaining rank; the prefix grows by that
    bin, the rank drops by the count below it, and `less` gains that count."""
    var need = kk[unsafe_offset=c]
    var cum = Int32(0)
    var chosen = MC_SELECT_BINS - 1
    for b in range(MC_SELECT_BINS):  # the 256 bins, ascending
        var t = total[unsafe_offset=c * MC_SELECT_BINS + b]
        if cum + t >= need:
            chosen = b
            break
        cum = cum + t
    kk[unsafe_offset=c] = need - cum
    less[unsafe_offset=c] = less[unsafe_offset=c] + cum
    state[unsafe_offset=2 * c] = state[unsafe_offset=2 * c] | (UInt32(chosen) << UInt32(shift))
    state[unsafe_offset=2 * c + 1] = state[unsafe_offset=2 * c + 1] | (UInt32(0xFF) << UInt32(shift))


@always_inline
def select_tail_unit(x: FPtr, cols: Int, state: UPtr, dst: FPtr, unit: Int):
    """Unit = (i, c): x[i, c] when its key is strictly below the column's selected key, else +0 (the tail block the
    tree sum then folds)."""
    var c = unit % cols
    var v = x[unsafe_offset=unit]
    dst[unsafe_offset=unit] = v if mc_key(v) < state[unsafe_offset=2 * c] else Float32(0)

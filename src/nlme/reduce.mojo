# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SUM OVER SUBJECTS (lane nlme-1): one fixed pairwise tree, the same on
every vendor and on the host column. A pass sums each chunk of RED_CHUNK
consecutive rows of every column pairwise (`red_chunk_sum`: neighbours at
distance 1, 2, 4, ... within the chunk); passes repeat over the partial sums
until one row is left. The device runs a pass as one launch of one thread per
(chunk, column); the host runs the same body one task per chunk. The order of
every addition is fixed by the row count alone, never by the launch shape or
the number of cores.

Float32: the pairwise tree bounds the rounding error of an n-term sum by
O(log n) units in the last place of the largest partial sum, where a running
sum grows as O(n); that is what keeps the OFV of a large population to a few
float32 ulps on every column.

THE OFV'S LOW WORD (lane nlme-2). The objective's pass passes `lo_col`
(nlme/layout.mojo OUT_LO): that column's cell sums the subjects' low words AND
the exact rounding error (TwoSum) of every addition of column 0's tree in the
chunk, redoing column 0's additions in the same order (`red_chunk_lo`). Column
0's own cell is unchanged. So sum[0] + sum[lo_col] (added in float64 by the
driver) is the sum over subjects with no rounding of the tree itself. Every
other sum passes lo_col = -1."""
from nlme.arith import ad, ml, two_sum_err
from nlme.spec import NF

comptime RED_CHUNK = 64


@always_inline
def red_chunk_sum(src: NF, stride: Int, col: Int, lo: Int, hi: Int) -> Float32:
    """Pairwise sum of src[i * stride + col] over rows lo <= i < hi
    (hi - lo <= RED_CHUNK)."""
    var buf = Array[Float32, RED_CHUNK](fill=Float32(0.0))
    var n = hi - lo
    for i in range(n):
        buf[i] = src[unsafe_offset=(lo + i) * stride + col]
    var width = 1
    while width < n:
        var i = 0
        while i + width < n:
            buf[i] = ad(buf[i], buf[i + width])
            i += 2 * width
        width *= 2
    return buf[0]


@always_inline
def red_chunk_lo(src: NF, stride: Int, lo_col: Int, lo: Int, hi: Int) -> Float32:
    """The low word of column 0's chunk sum: the pairwise sum of column
    `lo_col` plus the exact rounding error of each addition of column 0's
    pairwise tree (`red_chunk_sum` over column 0, the same additions in the
    same order), each error added at its pair in the same tree."""
    var buf = Array[Float32, RED_CHUNK](fill=Float32(0.0))
    var low = Array[Float32, RED_CHUNK](fill=Float32(0.0))
    var n = hi - lo
    for i in range(n):
        buf[i] = src[unsafe_offset=(lo + i) * stride]
        low[i] = src[unsafe_offset=(lo + i) * stride + lo_col]
    var width = 1
    while width < n:
        var i = 0
        while i + width < n:
            var s = ad(buf[i], buf[i + width])
            var e = two_sum_err(buf[i], buf[i + width], s)
            buf[i] = s
            low[i] = ad(ad(low[i], low[i + width]), e)
            i += 2 * width
        width *= 2
    return low[0]


@always_inline
def red_chunks(n: Int) -> Int:
    return (n + RED_CHUNK - 1) // RED_CHUNK


@always_inline
def red_pass_cell(src: NF, stride: Int, n: Int, cols: Int, dst: NF, cell: Int, lo_col: Int):
    """One cell of a pass: chunk cell // cols, column cell % cols, into
    dst[chunk * cols + column]. Column `lo_col` (-1: none) is the low word of
    column 0 (`red_chunk_lo`)."""
    var ch = cell // cols
    var col = cell % cols
    var lo = ch * RED_CHUNK
    var hi = min(n, lo + RED_CHUNK)
    if col == lo_col:
        dst[unsafe_offset=ch * cols + col] = red_chunk_lo(src, stride, col, lo, hi)
    else:
        dst[unsafe_offset=ch * cols + col] = red_chunk_sum(src, stride, col, lo, hi)


@always_inline
def cross_row(words: NF, s: Int, p: Int, out_stride: Int, dst: NF):
    """Subject s's g g' (p x p) into dst row s: g = words[s][1 .. 1 + p)."""
    for i in range(p):
        var gi = words[unsafe_offset=s * out_stride + 1 + i]
        for j in range(p):
            dst[unsafe_offset=s * p * p + i * p + j] = ml(gi, words[unsafe_offset=s * out_stride + 1 + j])

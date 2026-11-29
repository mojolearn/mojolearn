# SPDX-License-Identifier: Apache-2.0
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
float32 ulps on every column."""
from nlme.arith import ad, ml
from nlme.spec import NF

comptime RED_CHUNK = 64


@always_inline
def red_chunk_sum(src: NF, stride: Int, col: Int, lo: Int, hi: Int) -> Float32:
    """Pairwise sum of src[i * stride + col] over rows lo <= i < hi
    (hi - lo <= RED_CHUNK)."""
    var buf = InlineArray[Float32, RED_CHUNK](fill=Float32(0.0))
    var n = hi - lo
    for i in range(n):
        buf[i] = src[(lo + i) * stride + col]
    var width = 1
    while width < n:
        var i = 0
        while i + width < n:
            buf[i] = ad(buf[i], buf[i + width])
            i += 2 * width
        width *= 2
    return buf[0]


@always_inline
def red_chunks(n: Int) -> Int:
    return (n + RED_CHUNK - 1) // RED_CHUNK


@always_inline
def red_pass_cell(src: NF, stride: Int, n: Int, cols: Int, dst: NF, cell: Int):
    """One cell of a pass: chunk cell // cols, column cell % cols, into
    dst[chunk * cols + column]."""
    var ch = cell // cols
    var col = cell % cols
    var lo = ch * RED_CHUNK
    var hi = min(n, lo + RED_CHUNK)
    dst[ch * cols + col] = red_chunk_sum(src, stride, col, lo, hi)


@always_inline
def cross_row(out: NF, s: Int, p: Int, out_stride: Int, dst: NF):
    """Subject s's g g' (p x p) into dst row s: g = out[s][1 .. 1 + p)."""
    for i in range(p):
        var gi = out[s * out_stride + 1 + i]
        for j in range(p):
            dst[s * p * p + i * p + j] = ml(gi, out[s * out_stride + 1 + j])

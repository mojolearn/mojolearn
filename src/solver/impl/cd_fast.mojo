# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The grid kernels of coordinate descent's Gram path (CD_FAST_GRAM), cut unchanged from solver/impl/cd.mojo:
the column sums and means of [X ; y], the centered Gram by tile pairs and chunks, and its reduction. They are
launched only inside `cd_fit_traced`'s `comptime if CD_FAST_GRAM` branch, which imports this module there.
CD_FAST_GRAM is `GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU` (solver/impl/cd.mojo), False in
every identical build. The switch, its reasoning and its TOMBSTONE lines stay in solver/impl/cd.mojo."""
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

comptime CD_GG_TPB = 256
comptime CD_GG_CH = 8192
comptime CD_GG_TS = 32
comptime CD_GG_RB = 32


@always_inline
def _cd_gg_pair(pr: Int, nt: Int) -> Tuple[Int, Int]:
    """The pr-th upper tile pair (tj <= tk), row-major."""
    var q = pr
    var tj = 0
    while q >= nt - tj:
        q -= nt - tj
        tj += 1
    return (tj, tj + q)


@always_inline
def _cd_gg_cell(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n: Int,
    p: Int,
    i: Int,
    c: Int,
    rowmajor: Bool,
) -> Float32:
    """[X ; y] at (row i, column c): X column-major (c * n + i) or row-major
    (i * p + c); column p is y."""
    if c < p:
        if rowmajor:
            return x[i * p + c]
        return x[c * n + i]
    return y[i]


def cd_grid_sums_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    n_in: Int32,
    rowmajor_in: Int32,
):
    """Chunk block_idx.x: the column sums of [X ; y] over its rows, a thread
    per column (MOJOLEARN_CD_FAST_ROWMAJOR's means)."""
    var p = Int(p_in)
    var m = p + 1
    var n = Int(n_in)
    var rowmajor = rowmajor_in != 0
    var ch = Int(block_idx.x)
    var lo = ch * CD_GG_CH
    var cnt = n - lo
    if cnt > CD_GG_CH:
        cnt = CD_GG_CH
    var c = Int(thread_idx.x)
    while c < m:
        var acc = Float32(0)
        for r in range(cnt):
            acc += _cd_gg_cell(x, y, n, p, lo + r, c, rowmajor)
        part_s[ch * m + c] = acc
        c += CD_GG_TPB


def cd_grid_means_kernel(
    part_s: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    nch_in: Int32,
    n_in: Int32,
):
    """Thread c: the mean of column c of [X ; y] from the chunk sums."""
    var m = Int(m_in)
    var c = Int(block_idx.x) * CD_GG_TPB + Int(thread_idx.x)
    if c < m:
        var s = Float32(0)
        for ch in range(Int(nch_in)):
            s += part_s[ch * m + c]
        mu[c] = s / Float32(Int(n_in))


def cd_grid_gram_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    n_in: Int32,
    rowmajor_in: Int32,
    npairs_in: Int32,
    nt_in: Int32,
):
    """Block b: tile pair b % npairs of chunk b // npairs of
    ([X ; y] - mu)^T ([X ; y] - mu) over the chunk's rows; 4 cells a thread.
    `mu` is zero where the columns are centered already."""
    var p = Int(p_in)
    var m = p + 1
    var n = Int(n_in)
    var rowmajor = rowmajor_in != 0
    var npairs = Int(npairs_in)
    var b = Int(block_idx.x)
    var pr = b % npairs
    var ch = b // npairs
    var tjk = _cd_gg_pair(pr, Int(nt_in))
    var j0 = tjk[0] * CD_GG_TS
    var k0 = tjk[1] * CD_GG_TS
    var lo = ch * CD_GG_CH
    var cnt = n - lo
    if cnt > CD_GG_CH:
        cnt = CD_GG_CH
    var tid = Int(thread_idx.x)
    var sa = stack_allocation[
        CD_GG_RB * CD_GG_TS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var sb = stack_allocation[
        CD_GG_RB * CD_GG_TS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var r = tid // 8
    var c0 = (tid % 8) * 4
    var acc = SIMD[DType.float32, 4](0)
    var rb = 0
    while rb < cnt:
        comptime for u in range((CD_GG_RB * CD_GG_TS) // CD_GG_TPB):
            var e = tid + u * CD_GG_TPB
            # row-major X: neighbouring threads read neighbouring columns of
            # one row; column-major X: neighbouring rows of one column
            var rr = e // CD_GG_TS if rowmajor else e % CD_GG_RB
            var cc = e % CD_GG_TS if rowmajor else e // CD_GG_RB
            var row = rb + rr
            var va = Float32(0)
            var vb = Float32(0)
            if row < cnt:
                var i = lo + row
                var ja = j0 + cc
                var kb = k0 + cc
                if ja < m:
                    va = _cd_gg_cell(x, y, n, p, i, ja, rowmajor) - mu[ja]
                if kb < m:
                    vb = _cd_gg_cell(x, y, n, p, i, kb, rowmajor) - mu[kb]
            sa[rr * CD_GG_TS + cc] = va
            sb[rr * CD_GG_TS + cc] = vb
        barrier()
        comptime for rr in range(CD_GG_RB):
            var a = sa[rr * CD_GG_TS + r]
            var bv = (sb + rr * CD_GG_TS + c0).load[width=4]()
            acc += a * bv
        barrier()
        rb += CD_GG_RB
    var o = b * (CD_GG_TS * CD_GG_TS) + r * CD_GG_TS + c0
    comptime for e in range(4):
        part[o + e] = acc[e]


def cd_grid_gram_red_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    gram: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    nch_in: Int32,
    npairs_in: Int32,
    nt_in: Int32,
):
    """Thread (pair, cell): the Gram cell summed over the chunks, both
    triangles of the m x m result."""
    var m = Int(m_in)
    var npairs = Int(npairs_in)
    comptime TT = CD_GG_TS * CD_GG_TS
    var t = Int(block_idx.x) * CD_GG_TPB + Int(thread_idx.x)
    if t < npairs * TT:
        var pr = t // TT
        var cell = t - pr * TT
        var tjk = _cd_gg_pair(pr, Int(nt_in))
        var j = tjk[0] * CD_GG_TS + cell // CD_GG_TS
        var k = tjk[1] * CD_GG_TS + cell % CD_GG_TS
        if j < m and k < m:
            var s = Float32(0)
            for ch in range(Int(nch_in)):
                s += part[(ch * npairs + pr) * TT + cell]
            gram[j * m + k] = s
            gram[k * m + j] = s

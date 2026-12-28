# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The exact k-NN graph's chunked arm for rows wider than 64 features
(`knn_tiled_bigd_kernel`), cut unchanged from `x_ann/knn_device.mojo`.
`knn_enqueue` imports it inside `comptime if FAST_KNN_BIGD` (FAST on Apple,
x_ann/fast_env.mojo).
"""

from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.numerics import ftz, identical_mul_add
from x_ann.tsne_core import F32P, I32P, ts_knn_beats, ts_knn_offer
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core  # the one distance body (audit w530-t3a)
from x_ann.knn_device_tile import KTB


#: the chunked arm (rows wider than 64 features): candidate rows per tile
#: and features per staged chunk
comptime KBJ = 32
comptime KBC = 32


def knn_tiled_bigd_kernel(n: Int32, x: F32P, d: Int32, nn: Int32, nn_d: F32P, nn_i: I32P):
    """FAST on Apple default (lane/apple-fast-ann,
    2026-10-02): the tiled k-NN for rows wider than 64 features. One thread
    per row i (KTB per threadgroup); the candidate rows arrive in tiles of
    KBJ rows, each tile staged KBC features at a time (a KBJ x KBC slab of
    ftz(x) in threadgroup memory), and thread i keeps KBJ running sums, one
    per candidate, folding feature c ascending across the chunks: the
    cell's ascending fused fold on the same words, then the cell's own
    `ts_knn_offer` per candidate in j order. Cause: rows wider than 64
    features took `knn_cell_kernel` (`knn_enqueue`), one thread per row
    reading every candidate row from device memory with nothing staged,
    400,000 x 400,000 x 220 loads at CAGRA's Istella build. Same bits
    expected (the same statements in the same order)."""
    var t = Int(thread_idx.x)
    var nr = Int(n)
    var dd = Int(d)
    var k = Int(nn)
    var i = Int(block_idx.x) * KTB + t
    var slab = stack_allocation[KBJ * KBC, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var live = i < nr
    var base = i * k
    var filled = 0
    var ld = Float32(0.0)
    var li = 0
    var acc = Array[Float32, KBJ](fill=Float32(0.0))
    var j0 = 0
    while j0 < nr:
        var jn = KBJ if nr - j0 > KBJ else nr - j0
        comptime for r in range(KBJ):
            acc[r] = Float32(0.0)
        var c0 = 0
        while c0 < dd:
            var cn = KBC if dd - c0 > KBC else dd - c0
            for e in range(t, KBJ * KBC, KTB):
                var r = e // KBC
                var c = e % KBC
                var v = Float32(0.0)
                if r < jn and c < cn:
                    v = ftz(x.unsafe_load((j0 + r) * dd + c0 + c))
                slab[unsafe_offset=e] = v
            barrier()
            if live:
                for c in range(cn):
                    var xi = ftz(x.unsafe_load(i * dd + c0 + c))
                    comptime for r in range(KBJ):
                        acc[r] = l2_unexp_core[NONNEG=True](  # the one distance body (audit w530-t3a)
                            acc[r], xi, slab[unsafe_offset=r * KBC + c])
            barrier()
            c0 += KBC
        if live:
            for r in range(jn):
                var j = j0 + r
                if j == i:
                    continue
                var a = acc[r]
                if filled == k and not ts_knn_beats(a, j, ld, li):
                    continue
                filled = ts_knn_offer(a, j, base, k, filled, nn_d, nn_i)
                if filled == k:
                    ld = nn_d.unsafe_load(base + k - 1)
                    li = Int(nn_i.unsafe_load(base + k - 1))
        j0 += KBJ

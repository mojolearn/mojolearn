# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST: no search answers its empty place. The searches that select while they compute (fused_l2_knn.mojo on NVIDIA,
fast_mma_knn.mojo and fast_topk_knn.mojo on Apple) admit a row by a compare that a distance past float32's range, or one that
is a NaN, does not pass, so a query with fewer than k rows in range kept the queue's empty place, the row number 0xFFFFFFFF.
Such rows are all equally far, after every distance in range: the places left go to the lowest row numbers the answer does not
hold yet, in order, at the distance +inf. The order of nan_last_fast.mojo's selectors, where every distance is present.

WHERE. Inside the kernel that writes a query's answer, at that write: no launch, wait or pass of its own. Each caller compares
one value it already holds in a register, once a query, and calls these only when a place is empty (k is at most the fitted
rows: the search refuses more, so a row is always left to take)."""
from std.math import inf

from neighbors.impl.topk.logical_warp32 import queue_any, queue_lane_id
from neighbors.impl.topk.warp_topk import WarpSelect

comptime _NO_ROW = UInt32(0xFFFFFFFF)


@always_inline
def rows_filled(dist: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], base: Int, k: Int):
    """The answer at [base, base + k), just written by the calling thread, its empty places last."""
    var real = k
    while real > 0 and ids.unsafe_load(base + real - 1) == _NO_ROW:
        real -= 1
    var row = UInt32(0)
    for p in range(real, k):
        var held = True
        while held:
            held = False
            for t in range(real):
                if ids.unsafe_load(base + t) == row:
                    held = True
            if held:
                row += 1
        ids.unsafe_store(base + p, row)
        dist.unsafe_store(base + p, inf[DType.float32]())
        row += 1


@always_inline
def warp_rows_filled[N: Int, T: Int](mut heap: WarpSelect[N, T, False], k: Int):
    """The same in a warp's reduced queue (neighbors/impl/topk/warp_topk.mojo: place r x 32 + lane in register r), before it is
    written. Every lane of the warp calls it, and every loop below turns the same number of times on each: its bounds and
    its exits are votes."""
    comptime R = N // 32
    var lane = Int(queue_lane_id())
    var empty = Int32(0)
    comptime for r in range(R):
        if r * 32 + lane == k - 1 and heap.warp_v[r] == _NO_ROW:
            empty = Int32(1)
    if queue_any(empty) == Int32(0):
        return  # (the empty places lie past the k-th: a queue is wider than k)
    var row = UInt32(0)
    for p in range(k):
        var mine = Int32(0)
        comptime for r in range(R):
            if r * 32 + lane == p and heap.warp_v[r] == _NO_ROW:
                mine = Int32(1)
        if queue_any(mine) == Int32(0):
            continue
        while True:
            var held = Int32(0)
            comptime for r in range(R):
                if heap.warp_v[r] == row:
                    held = Int32(1)
            if queue_any(held) == Int32(0):
                break
            row += 1
        comptime for r in range(R):
            if r * 32 + lane == p:
                heap.warp_v[r] = row
                heap.warp_k[r] = inf[DType.float32]()
        row += 1

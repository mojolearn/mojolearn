# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST: the rule of rows_filled_fast.mojo (no search answers its empty place) in a warp's queue, for fused_l2_knn.mojo. A file
of its own because it reads the queue: rows_filled_fast.mojo is a leaf the Apple arms import."""
from std.math import inf

from neighbors.impl.topk.logical_warp32 import queue_any, queue_lane_id
from neighbors.impl.topk.warp_topk import WarpSelect

comptime _NO_ROW = UInt32(0xFFFFFFFF)


@always_inline
def warp_rows_filled[N: Int, T: Int](mut heap: WarpSelect[N, T, False], k: Int):
    """`rows_filled` in a warp's reduced queue (neighbors/impl/topk/warp_topk.mojo: place r x 32 + lane in register r), before
    it is written. Every lane of the warp calls it, and every loop below turns the same number of times on each: its bounds
    and its exits are votes."""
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

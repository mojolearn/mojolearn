# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The two forms of one rule, neighbors/impl/detail/rows_filled_fast.mojo and warp_rows_filled_fast.mojo, each inside
a kernel of its own for checks/native_tests/knn_overflow_rows.mojo (a driver whose tests are discovered holds no kernel): the
thread's, which fills an answer it wrote, and the warp's, which fills a queue before it is written."""
from max.gpu import block_idx, thread_idx

from checks.kernel_matrix import TARGET_COLUMN, lib_lane_width_for
from neighbors.impl.detail.rows_filled_fast import rows_filled
from neighbors.impl.detail.warp_rows_filled_fast import warp_rows_filled
from neighbors.impl.topk.logical_warp32 import LOGICAL32_ON64, queue_lane_id
from neighbors.impl.topk.warp_topk import WarpSelect

comptime KO_BLOCK = 256
#: the queue is a 32-lane network (neighbors/impl/detail/fused_l2_knn.mojo refuses another width)
comptime KO_WARP = lib_lane_width_for[TARGET_COLUMN]() == 32 or LOGICAL32_ON64


def thread_filled_kernel(
    dist: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], n_queries: Int32, k_in: Int32,
):
    var q = Int(block_idx.x) * KO_BLOCK + Int(thread_idx.x)
    if q < Int(n_queries):
        rows_filled(dist, ids, q * Int(k_in), Int(k_in))


def warp_filled_kernel(
    dist: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], n_queries: Int32, k_in: Int32,
):
    """One warp of 32 a query, its queue set to the query's places."""
    var q = Int(block_idx.x) * (KO_BLOCK // 32) + Int(thread_idx.x) // 32
    if q >= Int(n_queries):
        return
    var k = Int(k_in)
    var lane = Int(queue_lane_id())
    var heap = WarpSelect[64, 3, False](Float32(3.0e38), UInt32(0xFFFFFFFF), k)
    comptime for r in range(2):
        var p = r * 32 + lane
        if p < k:
            heap.warp_k[r] = dist.unsafe_load(q * k + p)
            heap.warp_v[r] = ids.unsafe_load(q * k + p)
    warp_rows_filled(heap, k)
    heap.write_out(dist.unsafe_offset(q * k), ids.unsafe_offset(q * k), k)

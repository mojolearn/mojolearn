# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` only (lane fast-3-trees, 2026-12-02; fast default by reasoning, Andrew 2026-12-02, no A/B): DART's
per-tree leaf g/h sums in ONE pass over the rows on NVIDIA and AMD.

Reached only from `dart_add` (xtrees/dart_device.mojo) under `comptime if FAST_DART_LEAF_ATOMIC`
(xtrees/fast_pass_switches.mojo), so no identical build and no Apple build instantiates anything here.

Before (`fast` NVIDIA/AMD): `dart_leaf_sum_kernel` ran one unit per (chunk q, node k), each scanning the
chunk's 8192 rows and keeping those that reached k: every row was read n_nodes = 2 num_leaves - 1 times per
class tree, on n_nodes x n_chunks threads. Now: one zero fill of the n_chunks x n_nodes x 2 cells and one
launch with one thread per row (or bag-list position), each adding -target and h into ITS (chunk, leaf) cell
with relaxed float32 atomics. `part` keeps the old layout, `(q * n_nodes + k) * 2 + {0, 1}` with q the row's
(or the bag position's) chunk, so `dart_newton_kernel` folds the chunks exactly as before.

Same rows per leaf (the bag rule included: the bagged fit sums the bag list only), FP32 accumulation, the same
Newton step and shrinkage. Only the add order inside a chunk cell (`fast` bits) moves. A bag row outside
[0, n) sets bad[0] and is skipped, as `dart_leaf_sum_rows_unit` does; the caller raises at close.
NOT COMPILED (lane rule)."""

from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from std.atomic import Atomic, Ordering
from core.device_zero import enqueue_fill_addr
from xtrees.dart_units import DART_CHUNK, F32P, I32P, U16P

comptime _TPB = 256
comptime _GRID_MAX = 65535 * 16


def dart_leaf_sum_atomic_kernel(
    units: Int64, n: Int64, n_nodes: Int32, row_off: Int64, class_off: Int64, use_rows: Int32, rows: I32P,
    nodes: U16P, target: F32P, h: F32P, part: F32P, bad: I32P,
):
    """Unit e = a row (use_rows 0) or a bag-list position (use_rows 1): add g = -target and h of its row into
    part[(chunk(e) * n_nodes + leaf) * 2 + {0, 1}]. Grid-stride."""
    var nk = Int(n_nodes)
    var nn = Int(n)
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while e < Int(units):
        var i = e
        var ok = True
        if use_rows != Int32(0):
            i = Int(rows[unsafe_offset=e])
            if i < 0 or i >= nn:
                bad[unsafe_offset=0] = Int32(1)
                ok = False
        if ok:
            var k = Int(nodes[unsafe_offset=Int(row_off) + i])
            if k < nk:
                var cell = ((e // DART_CHUNK) * nk + k) * 2
                _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                    part.unsafe_offset(cell), Float32(0.0) - target[unsafe_offset=Int(class_off) + i]
                )
                _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                    part.unsafe_offset(cell + 1), h[unsafe_offset=Int(class_off) + i]
                )
        e += stride


def dart_leaf_sums_fast(
    ctx: DeviceContext, part: F32P, n: Int, m: Int, n_nodes: Int, n_chunks: Int,
    row_off: Int64, class_off: Int64, rows: I32P, nodes: U16P, target: F32P, h: F32P, bad: I32P,
) raises:
    """Zero the round's n_chunks x n_nodes cell pairs of `part` and add every row (m == 0) or every bag
    position (m > 0; `n_chunks` is then the bag list's) into them: two launches per class tree."""
    # `part` is the session's cell buffer (dart_open sizes it n_chunks(n) x node_cap x 2, which covers
    # the bag list's n_chunks(m <= n) x n_nodes x 2); one fill launch, the zero kernel
    enqueue_fill_addr[DType.float32](ctx, Int(part), n_chunks * n_nodes * 2, Float32(0.0))
    var units = m if m > 0 else n
    if units <= 0:
        return
    var blocks = min((units + _TPB - 1) // _TPB, _GRID_MAX)
    ctx.enqueue_function[dart_leaf_sum_atomic_kernel](
        Int64(units), Int64(n), Int32(n_nodes), row_off, class_off, Int32(1) if m > 0 else Int32(0), rows,
        nodes, target, h, part, bad,
        grid_dim=(blocks, 1, 1), block_dim=(_TPB, 1, 1),
    )

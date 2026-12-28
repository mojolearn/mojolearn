# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRAWN ROWS OF A LEAF (lane w707b): how many of a leaf's rows the tree's sample holds. The searcher keeps every row
in the partition, a row the draw left out with a zero weight (gbdt/gpu_util/kernel/bootstrap.mojo, DEVIATION 69), so a
leaf's size is the count of all of them; `min_leaf_size` counts the sample's alone in both references:

- scikit-learn's trees hold the rows of nonzero weight (sklearn/tree/_splitter.pyx `Splitter.init`: "Only work with
  positively weighted samples"), so `min_samples_split` counts the rows whose sample weight times draw is not 0: the
  searcher's weight plane (`GbdtStageOptions.drawn_rows`, gbdt/methods/stage_boosting.mojo);
- CatBoost's partition holds the rows whose draw is not 0, whatever their own weight (cuda/gpu_data/bootstrap.h
  `BootstrapAndFilter` filters by the draws), so the booster's `min_data_in_leaf` under Bernoulli or Poisson sampling
  counts those (lane w707c): the plane of the draws behind the searcher's own planes, which the bootstrap wrote
  (`BOOTSTRAP_KEEP_DRAWS`), in row order throughout the tree.

Asked by the NS_VARIANT_DRAWN* fits only (structure_searcher_options.mojo); the host twin is `_leaf_drawn_rows` of
gbdt/host/gbdt_oracle_depthwise.mojo. Integer counts: the same in any order."""
from std.atomic import Atomic
from max.gpu import block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_zero import enqueue_fill
from gbdt.methods.greedy_subsets_searcher.kernel.split_points import split_points_grid_x

comptime DRAWN_ROWS_BLOCK = 256


def drawn_rows_kernel(
    weights: MutPointer[Float32, MutAnyOrigin],
    plane_start: Int64,
    row_index: MutPointer[UInt32, MutAnyOrigin],
    through_index: Int32,
    p_off: MutPointer[UInt32, MutAnyOrigin],
    p_sz: MutPointer[UInt32, MutAnyOrigin],
    drawn: MutPointer[UInt32, MutAnyOrigin],
):
    """Block (x, y): leaf y's positions x * 256 + t, grid-stride; each thread adds the nonzero words it met to
    `drawn[y]` once. The words are the plane of `weights` that starts at `plane_start`: by position, or by row through
    `row_index` where the plane stays put and only the index is permuted."""
    var leaf = Int(block_idx.y)
    var first = Int(p_off[unsafe_offset=leaf])
    var size = Int(p_sz[unsafe_offset=leaf])
    var stride = Int(grid_dim.x) * DRAWN_ROWS_BLOCK
    var i = Int(block_idx.x) * DRAWN_ROWS_BLOCK + Int(thread_idx.x)
    var mine = UInt32(0)
    while i < size:
        var at = first + i
        if through_index != Int32(0):
            at = Int(row_index[unsafe_offset=at])
        if weights[unsafe_offset=Int(plane_start) + at] != Float32(0.0):
            mine += UInt32(1)
        i += stride
    if mine != UInt32(0):
        _ = Atomic.fetch_add(drawn.unsafe_offset(leaf), mine)


struct TDrawnRows(Movable):
    """The counts' device words and their host copy, made once per fit for `leaves` leaves; and the one-leaf partition
    of all `n_rows` rows, for a tree's root."""

    var counts: DeviceBuffer[DType.uint32]
    var home: HostBuffer[DType.uint32]
    var root_offset: DeviceBuffer[DType.uint32]
    var root_size: DeviceBuffer[DType.uint32]

    def __init__(out self, ctx: DeviceContext, leaves: Int, n_rows: Int) raises:
        self.counts = ctx.enqueue_create_buffer[DType.uint32](max(leaves, 1))
        self.home = ctx.enqueue_create_host_buffer[DType.uint32](max(leaves, 1))
        self.root_offset = ctx.enqueue_create_buffer[DType.uint32](1)
        self.root_size = ctx.enqueue_create_buffer[DType.uint32](1)
        enqueue_fill(ctx, self.root_offset, UInt32(0))
        enqueue_fill(ctx, self.root_size, UInt32(n_rows))

    def enqueue(
        mut self,
        ctx: DeviceContext,
        n_leaves: Int,
        sm_count: Int,
        mut stats: DeviceBuffer[DType.float32],
        own_planes: Int,
        mut row_index: DeviceBuffer[DType.uint32],
        through_index: Bool,
        mut p_off: DeviceBuffer[DType.uint32],
        mut p_sz: DeviceBuffer[DType.uint32],
    ) raises:
        """The counts of leaves 0 .. n_leaves - 1 into `home`, enqueued: `rows` reads them after the caller's next
        wait. `own_planes`: the words of the searcher's own planes in `stats`; where more follow, they are the draws,
        in row order, and are what is counted, else the weight plane (`through_index`: it is in row order too)."""
        var kept = len(stats) > own_planes
        enqueue_fill(ctx, self.counts, UInt32(0))
        ctx.enqueue_function[drawn_rows_kernel](
            stats.unsafe_ptr(), Int64(own_planes if kept else 0), row_index.unsafe_ptr(),
            Int32(1) if (kept or through_index) else Int32(0), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
            self.counts.unsafe_ptr(),
            grid_dim=(split_points_grid_x(n_leaves, sm_count), n_leaves, 1), block_dim=(DRAWN_ROWS_BLOCK, 1, 1),
        )
        ctx.enqueue_copy(dst_buf=self.home, src_buf=self.counts)

    def enqueue_root(
        mut self,
        ctx: DeviceContext,
        sm_count: Int,
        mut weights: DeviceBuffer[DType.float32],
        mut row_index: DeviceBuffer[DType.uint32],
    ) raises:
        """`enqueue` of a tree's root: every row, the weights in row order (the row index is not read)."""
        enqueue_fill(ctx, self.counts, UInt32(0))
        ctx.enqueue_function[drawn_rows_kernel](
            weights.unsafe_ptr(), Int64(0), row_index.unsafe_ptr(), Int32(0), self.root_offset.unsafe_ptr(),
            self.root_size.unsafe_ptr(), self.counts.unsafe_ptr(),
            grid_dim=(split_points_grid_x(1, sm_count), 1, 1), block_dim=(DRAWN_ROWS_BLOCK, 1, 1),
        )
        ctx.enqueue_copy(dst_buf=self.home, src_buf=self.counts)

    def rows(self, leaf: Int) -> Int:
        """Leaf `leaf`'s drawn rows, after the wait."""
        return Int(self.home[leaf])

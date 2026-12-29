# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN THE BINNED BUILDER (lane w1101): the kernels of a fit whose X holds a NaN.

SEPARATE KERNELS, selected ONCE per fit by `Builder[..., MISSING=True]` (builder.mojo; the fit entry chooses it from
the one device scan of X it already made). No kernel of kernels/builder_kernels_impl.mojo is touched: a fit without a
NaN launches the kernels it launched before, with the statements and bits it had. The rule and the split record's
column word are ensemble/missing_side.mojo's.

WHAT A MISSING-AWARE FIT CHANGES, and what it leaves alone:

  1. THE BINS (once per forest; quantiles_missing.mojo makes the table). Every column's last bin is the MISSING BIN:
     `bin_dataset_missing_kernel` bins a NaN there and every other value among the bins before it. The last of those
     takes every value above the edge before it (its own edge is the largest finite float32), so its cumulative cell is
     "every non-missing row".
  2. THE HISTOGRAMS: nothing. The histogram kernels read the bin index, so the missing rows' statistics land in the
     last bin of each (node, column) cell by the same integer atomics.
  3. THE SPLIT SEARCH (`find_best_splits_missing_kernel`). After the cumulative scan a cell's last bin holds the
     node's totals and the one before it the non-missing rows': their difference is the column's missing-row
     statistics, made once per (node, column). The objective's own `Gain` then scores every bin with the missing rows
     on the RIGHT (the cumulative cells as they are: the candidate at the last non-missing bin is "every non-missing
     row left, the missing rows right"). When the node holds missing rows in the column, the missing statistics are
     added to every non-missing cumulative cell in place (integer and fixed-point adds: exact) and the same `Gain`
     scores every bin again with the missing rows on the LEFT. Both passes write the column word of
     ensemble/missing_side.mojo; the thread keeps the better of its two by the split record's own order and the
     block reduction, the candidate slot and the fold are the unconstrained kernels'.
  4. THE PARTITION (`count_local_left_missing_kernel`, `NodeSplitPartitionOpsMissing*`): `missing_goes_left`, one
     body for the count pass and the scan's load. The reset, publish, scan and copy-back kernels are the builder's.

No objective is changed: `Gain` reads the cumulative cells it is given. The host column
(ensemble/host/rf_oracle.mojo) runs the same bodies in the same order."""
from max.gpu import WARP_SIZE, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys.info import size_of

from ensemble.block_reduce import block_flush_count_i32, block_reduce_sum
from ensemble.block_scan import pdf_to_cdf
from ensemble.launch_clock import log_launch_ctx
from ensemble.missing_side import (
    MISSING_ALL_LEFT, MISSING_SIDE_LEFT, MISSING_SIDE_NONE, MISSING_SIDE_RIGHT, missing_alone_right, missing_column,
    missing_goes_left, missing_is, missing_side, missing_word,
)
from ensemble.decisiontree.batched_levelalgo.bins import Bin
from ensemble.scan_by_key import ScanByKeyOps, launch_inclusive_scan_by_key
from ensemble.decisiontree.batched_levelalgo.dataset import DatasetView
from ensemble.decisiontree.batched_levelalgo.objectives import ObjectiveLike
from ensemble.decisiontree.batched_levelalgo.split import PINNED_SPLIT_REDUCE_LANES, Split, count_left
from ensemble.decisiontree.batched_levelalgo.kernels.builder_kernels import NodeWorkItem, WorkloadInfo
from ensemble.decisiontree.batched_levelalgo.kernels.builder_kernels_impl import (
    FindBestSplitsArgs,
    NodeSplitArgs,
    NodeSplitPartitionOps,
    NodeSplitPartitionOpsSampled,
    NodeSplitPartitionState,
    NodeSplitScratch,
    ScanBin,
    SPLIT_REDUCE_PINNED_DEFAULT,
    TPB_DEFAULT,
    lower_bound_aspace,
    node_split_copy_back_kernel,
    node_split_copy_back_sampled_kernel,
    publish_local_left_counts_kernel,
    reset_local_left_counts_kernel,
)


# ===========================================================================
# 1. THE BINS
# ===========================================================================


def bin_dataset_missing_kernel[dtype: DType](
    data: MutPointer[Scalar[dtype], MutAnyOrigin],
    bins: MutPointer[UInt8, MutAnyOrigin],
    quantiles_array: MutPointer[Scalar[dtype], MutAnyOrigin],
    n_bins_array: MutPointer[Int32, MutAnyOrigin],
    max_n_bins: Int32,
    n_rows: Int32,
    n_cols: Int32,
    row_stride: Int64,
    col_stride: Int64,
    bins_row_major: Int32,
):
    """`bin_dataset_kernel` (kernels/builder_kernels_impl.mojo, DEVIATION 314) for a table whose last bin of every
    column is the missing bin: a NaN's index is `n_bins - 1`, every other value's the lower bound among the
    `n_bins - 1` edges before it (their last edge is the largest finite float32: nothing is clamped). The same grid,
    the same offsets, one more compare a cell of this fit only."""
    var col = Int32(Int(block_idx.y))
    var n_bins = n_bins_array[unsafe_offset = Int(col)]
    var q = quantiles_array.unsafe_offset(Int(max_n_bins) * Int(col))
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n_rows):
        var off = Int(
            Int64(i) * row_stride + Int64(Int(col)) * col_stride
        )
        var value = data[unsafe_offset=off]
        var b = n_bins - Int32(1)
        if not missing_is(value):
            b = lower_bound_aspace(q, n_bins - Int32(1), value)
        if bins_row_major != 0:
            bins[unsafe_offset = i * Int(n_cols) + Int(col)] = UInt8(Int(b))
        else:
            bins[unsafe_offset=off] = UInt8(Int(b))
        i += stride


def launch_bin_dataset_missing[dtype: DType](
    ctx: DeviceContext,
    data: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    mut bins_buf: DeviceBuffer[DType.uint8],
    quantiles_array: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    n_bins_array: MutPointer[Int32, MutUntrackedOrigin],
    max_n_bins: Int,
    n_rows: Int,
    n_cols: Int,
    row_stride: Int,
    col_stride: Int,
    bins_row_major: Bool = False,
) raises:
    """`launch_bin_dataset`'s one launch, once per forest, for a missing-aware fit. The caller guards
    `max_n_bins <= 256`."""
    if n_rows <= 0 or n_cols <= 0:
        return
    var blocks_x = ceildiv(n_rows, 256)
    log_launch_ctx(ctx, "bin_dataset_missing")
    ctx.enqueue_function[bin_dataset_missing_kernel[dtype]](
        data.unsafe_origin_cast[MutAnyOrigin](),
        bins_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        quantiles_array.unsafe_origin_cast[MutAnyOrigin](),
        n_bins_array.unsafe_origin_cast[MutAnyOrigin](),
        Int32(max_n_bins),
        Int32(n_rows),
        Int32(n_cols),
        Int64(row_stride),
        Int64(col_stride),
        Int32(1) if bins_row_major else Int32(0),
        grid_dim=(blocks_x, n_cols),
        block_dim=256,
    )
    _ = bins_buf.unsafe_ptr()


# ===========================================================================
# 3. THE SPLIT SEARCH
# ===========================================================================


@always_inline
def _first_known_bin[
    BinT: Bin, ho: MutOrigin, //
](histogram: MutPointer[BinT, ho], last: Int32, n_bins: Int32, n_classes: Int32) -> Int:
    """The first bin before `last` whose cumulative cells hold a row (`last` when none does): a binary search of the
    nondecreasing counts, the same answer on every thread."""
    var lo = 0
    var hi = Int(last)
    while lo < hi:
        var mid = (lo + hi) // 2
        if count_left(histogram, Int32(mid), n_bins, n_classes) > Int64(0):
            hi = mid
        else:
            lo = mid + 1
    return lo


@always_inline
def _find_best_splits_missing_body[
    O: ObjectiveLike,
    TPB: Int,
    pinned_reduce: Bool,
    zero_after: Bool,
    MONO: Bool,
](
    argsp: MutPointer[FindBestSplitsArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    splits: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand_vals: MutPointer[Float32, MutAnyOrigin],
    mono_cst: MutPointer[Int32, MutAnyOrigin],
    mono_bounds: MutPointer[Float32, MutAnyOrigin],
):
    """`find_best_splits_kernel` in its CANDIDATES form (one slot per (node, column) block, folded after the kernel by
    the builder's own candidate fold) for a fit with missing values. The same scans, the same purity word, the same
    reduction and the same hand-back of the cells; the difference is the module note's item 3: the column's bins are
    scored with the missing rows on the right and, when the node holds any in the column, again with them on the left,
    and the candidate's column word says which (ensemble/missing_side.mojo). The one body of the two kernels below.

    WHAT THE SECOND PASS LEAVES OUT: a threshold under every number the node holds, the missing rows alone on the
    left. It parts the rows as the first pass's last candidate does (they alone on the right), so scikit-learn never
    scores it (`_splitter.pyx:449-452`): its cells keep their zero, which no leaf rule admits.

    THE SECOND PASS IS UNIFORM ACROSS THE BLOCK: whether the node holds missing rows in the column is read from two
    cumulative cells every thread reads alike, so every thread takes the branch, and its barriers, or none does. Each
    class's missing cell is read by every thread before the barrier and each cumulative cell is then rewritten by the
    one thread that owns it (cell `z` by thread `z mod TPB`, the thread `pdf_to_cdf` wrote it with), so no thread
    reads a cell another is writing.

    MONO (a fit with monotonic_cst too, a compile-time variant): `find_best_splits_mono_kernel`'s two differences in
    both passes: a constrained column's candidates pass the constraint and the node's bounds, and thread 0 writes the
    winner's children values, read from the cells of the winner's own pass. Its three pointers are read by it alone."""
    comptime assert (not pinned_reduce) or (
        TPB % PINNED_SPLIT_REDUCE_LANES == 0
    ), "pinned split reduce needs TPB % 32 == 0 (DEVIATION 404)"
    comptime N_SPLIT_SCRATCH = TPB if pinned_reduce else ceildiv(
        TPB, WARP_SIZE
    )
    var split_scratch = stack_allocation[
        N_SPLIT_SCRATCH,
        Split[O.DataT],
        address_space = AddressSpace.SHARED,
    ]()
    ref args = argsp[unsafe_offset=0]
    var objective = args.objective.copy()
    var nid = Int32(Int(block_idx.x))
    var col_index = col_start + Int32(Int(block_idx.y))
    var col = column_samples[
        unsafe_offset = Int(nid) * Int(args.dataset.n_sampled_cols)
        + Int(col_index)
    ]
    var n_bins = args.quantiles.n_bins_array[unsafe_offset = Int(col)]
    var n_classes = objective.NumClasses()
    var slot = Int(nid) * Int(grid_dim.y) + Int(block_idx.y)
    var histogram = histograms.unsafe_offset(
        slot * Int(max_n_bins) * Int(n_classes)
    )
    var quantiles_for_split = args.quantiles.quantiles_array.unsafe_offset(
        Int(max_n_bins) * Int(col)
    )
    # the scans of `find_best_splits_kernel` (every thread reaches every `pdf_to_cdf`: it holds barriers)
    var scan_histogram = histogram.unsafe_bitcast[ScanBin[O.BinT]]()
    var global_sample_count = Int64(0)
    var max_class_count = Int64(0)
    var node_units = Int64(0)
    for c in range(Int(n_classes)):
        var total = pdf_to_cdf[
            ScanBin[O.BinT],
            TPB,
            address_space = AddressSpace.GENERIC,
        ](scan_histogram.unsafe_offset(Int(n_bins) * c), n_bins)
        var class_count = Int64(Int(total.b.Count()))
        comptime if O.BinT.weighted:
            node_units += Int64(Int(total.b.WeightUnits()))
        if class_count > max_class_count:
            max_class_count = class_count
        global_sample_count += class_count
    barrier()
    # THE MISSING ROWS OF THIS (node, column): the totals (the last cumulative bin) less the non-missing rows (the bin
    # before it). Two cells a class, the same on every thread. A missing-aware table gives every column at least two
    # bins (one for its non-missing values, the missing bin).
    var last = n_bins - Int32(1)
    var seen = False
    if n_bins >= Int32(2):
        seen = count_left(histogram, last - Int32(1), n_bins, n_classes) != global_sample_count
    # ONE `Gain` SITE, run once (no missing row here) or twice (AGENTS.md part 6: a Metal kernel holds every call
    # inlined, so the two passes are a loop over the one call, never two calls). Pass 0: the missing rows on the
    # right, the cumulative cells as the scan left them. Pass 1: on the left.
    # (The constrained variant holds one site of each search, in the same loop.)
    var sp = Split[O.DataT]()
    var passes = 2 if seen else 1
    var first = Int(last)
    if seen:
        first = _first_known_bin(histogram, last, n_bins, n_classes)
    var cst = Int32(0)
    var lower = Float32(0)
    var upper = Float32(0)
    # the missing rows' cells the second pass added, kept to read a first-pass winner's children (a constrained fit
    # holds one regression plane or two classes)
    var gone_first = O.BinT()
    var gone_second = O.BinT()
    comptime if MONO:
        cst = mono_cst[unsafe_offset = Int(col)]
        lower = mono_bounds[unsafe_offset = 2 * Int(nid)]
        upper = mono_bounds[unsafe_offset = 2 * Int(nid) + 1]
    for side_pass in range(passes):
        var word = missing_word(col, Int32(MISSING_SIDE_RIGHT) if seen else Int32(MISSING_SIDE_NONE))
        if side_pass == 1:
            word = missing_word(col, Int32(MISSING_SIDE_LEFT))
            # the missing rows' statistics added, class by class, to every cumulative cell before the missing bin that
            # holds a row
            for c in range(Int(n_classes)):
                var base = c * Int(n_bins)
                var gone = histogram[unsafe_offset = base + Int(last)].Minus(
                    histogram[unsafe_offset = base + Int(last) - 1]
                )
                comptime if MONO:
                    if c == 0:
                        gone_first = gone
                    elif c == 1:
                        gone_second = gone
                barrier()
                var z = Int(thread_idx.x)
                while z < Int(last):
                    if z >= first:
                        histogram[unsafe_offset = base + z] = histogram[unsafe_offset = base + z] + gone
                    z += TPB
                barrier()
        var found: Split[O.DataT]
        comptime if MONO:
            if cst == Int32(0):
                found = objective.Gain(
                    histogram, quantiles_for_split, word, global_sample_count, n_bins
                )
            else:
                found = objective.GainStridedMono(
                    histogram,
                    quantiles_for_split,
                    word,
                    global_sample_count,
                    n_bins,
                    Int32(Int(thread_idx.x)),
                    Int32(Int(block_dim.x)),
                    cst,
                    lower,
                    upper,
                )
        else:
            found = objective.Gain(
                histogram, quantiles_for_split, word, global_sample_count, n_bins
            )
        if side_pass == 0:
            sp = found
        elif found.IsValid():
            # the thread's better of its two sides, by the split record's own order (a tie: the right pass's, whose
            # column word is the higher)
            _ = sp.update(
                found.quesval,
                found.colid,
                found.best_metric_val,
                found.global_nLeft,
                found.split_start,
                found.split_end,
            )
    var node_pure = (
        n_classes > Int32(1)
        and global_sample_count > Int64(0)
        and max_class_count == global_sample_count
        and objective.PureNodeIsTerminal()
    )
    sp.pure = Int32(1) if node_pure else Int32(0)
    comptime if O.BinT.weighted:
        sp.node_units = node_units
    barrier()
    comptime if pinned_reduce:
        sp.eval_best_split_pinned_to_candidate(
            split_scratch, cand.unsafe_offset(slot), quantiles_for_split, n_bins
        )
    else:
        sp.eval_best_split_to_candidate(
            split_scratch, cand.unsafe_offset(slot), quantiles_for_split, n_bins
        )
    # thread 0 holds the block's winner (the middle threshold of its range applied) and its candidate slot
    if Int(thread_idx.x) == 0:
        if seen and sp.IsValid():
            # "every number left, the missing rows right" stores the threshold no number is above. Read from the cells
            # as the second pass left them: that candidate's cell then holds the whole node
            if missing_alone_right(
                sp.colid, count_left(histogram, sp.split_start, n_bins, n_classes), global_sample_count
            ):
                sp.quesval = MISSING_ALL_LEFT.cast[O.DataT]()
                sp.split_start = last - Int32(1)
                sp.split_end = last - Int32(1)
                cand[unsafe_offset=slot] = sp.copy()
        comptime if MONO:
            var values = SIMD[DType.float32, 2](0.0, 0.0)
            if sp.IsValid():
                if seen and missing_side(sp.colid) == Int32(MISSING_SIDE_RIGHT):
                    # a first-pass winner: its cells as that pass read them (no other thread reads a cell any more)
                    var at = Int(sp.split_start)
                    histogram[unsafe_offset=at] = histogram[unsafe_offset=at].Minus(gone_first)
                    if n_classes > Int32(1):
                        at += Int(n_bins)
                        histogram[unsafe_offset=at] = histogram[unsafe_offset=at].Minus(gone_second)
                values = objective.MonoChildValues(histogram, sp.split_start, n_bins)
            cand_vals[unsafe_offset = 2 * slot] = values[0]
            cand_vals[unsafe_offset = 2 * slot + 1] = values[1]
    if Int(block_idx.y) == 0 and Int(thread_idx.x) == 0:
        Split[O.DataT].pure_flag_ptr(splits.unsafe_offset(Int(nid)))[
            unsafe_offset=0
        ] = sp.pure
    comptime if zero_after:
        # `find_best_splits_kernel`'s hand-back (its note: a write after reads, each cell by the thread that scanned it)
        barrier()
        for c in range(Int(n_classes)):
            var z = Int(thread_idx.x)
            while z < Int(n_bins):
                histogram[unsafe_offset = c * Int(n_bins) + z] = O.BinT()
                z += TPB


def find_best_splits_missing_kernel[
    O: ObjectiveLike,
    TPB: Int,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
](
    argsp: MutPointer[FindBestSplitsArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    splits: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand: MutPointer[Split[O.DataT], MutAnyOrigin],
):
    """The missing-aware search of an unconstrained fit (`_find_best_splits_missing_body`), its candidates folded by
    `merge_split_candidates_kernel`. The body's three constraint pointers are not read; two of its own stand there."""
    _find_best_splits_missing_body[O, TPB, pinned_reduce, zero_after, False](
        argsp, histograms, max_n_bins, col_start, column_samples, splits, cand,
        cand.unsafe_bitcast[Float32](), column_samples, cand.unsafe_bitcast[Float32](),
    )


def find_best_splits_missing_mono_kernel[
    O: ObjectiveLike,
    TPB: Int,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
](
    argsp: MutPointer[FindBestSplitsArgs[O], MutAnyOrigin],
    histograms: MutPointer[O.BinT, MutAnyOrigin],
    max_n_bins: Int32,
    col_start: Int32,
    column_samples: MutPointer[Int32, MutAnyOrigin],
    splits: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand: MutPointer[Split[O.DataT], MutAnyOrigin],
    cand_vals: MutPointer[Float32, MutAnyOrigin],
    mono_cst: MutPointer[Int32, MutAnyOrigin],
    mono_bounds: MutPointer[Float32, MutAnyOrigin],
):
    """The missing-aware search of a fit with monotonic constraints (`_find_best_splits_missing_body`, MONO), its
    candidates folded by `merge_split_candidates_mono_kernel`."""
    _find_best_splits_missing_body[O, TPB, pinned_reduce, zero_after, True](
        argsp, histograms, max_n_bins, col_start, column_samples, splits, cand, cand_vals, mono_cst, mono_bounds,
    )


def launch_find_best_splits_missing_mono_kernel[
    O: ObjectiveLike,
    TPB: Int = TPB_DEFAULT,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
](
    ctx: DeviceContext,
    histograms: MutPointer[O.BinT, MutUntrackedOrigin],
    max_n_bins: Int,
    col_start: Int,
    column_samples: MutPointer[Int32, MutUntrackedOrigin],
    splits: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    split_grid_x: Int,
    split_grid_y: Int,
    argsp: MutPointer[FindBestSplitsArgs[O], MutUntrackedOrigin],
    cand: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    cand_vals: MutPointer[Float32, MutUntrackedOrigin],
    mono_cst: MutPointer[Int32, MutUntrackedOrigin],
    mono_bounds: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """One launch of `find_best_splits_missing_mono_kernel` over (nodes, this chunk's columns), as
    `launch_find_best_splits_mono_kernel` launches its block kernel."""
    if split_grid_x <= 0 or split_grid_y <= 0:
        return
    comptime k = find_best_splits_missing_mono_kernel[O, TPB, pinned_reduce, zero_after]
    log_launch_ctx(ctx, "find_best_splits_missing_mono")
    ctx.enqueue_function[k](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        histograms.unsafe_origin_cast[MutAnyOrigin](),
        Int32(max_n_bins),
        Int32(col_start),
        column_samples.unsafe_origin_cast[MutAnyOrigin](),
        splits.unsafe_origin_cast[MutAnyOrigin](),
        cand.unsafe_origin_cast[MutAnyOrigin](),
        cand_vals.unsafe_origin_cast[MutAnyOrigin](),
        mono_cst.unsafe_origin_cast[MutAnyOrigin](),
        mono_bounds.unsafe_origin_cast[MutAnyOrigin](),
        grid_dim=(split_grid_x, split_grid_y),
        block_dim=TPB,
    )


def launch_find_best_splits_missing_kernel[
    O: ObjectiveLike,
    TPB: Int = TPB_DEFAULT,
    pinned_reduce: Bool = SPLIT_REDUCE_PINNED_DEFAULT,
    zero_after: Bool = False,
](
    ctx: DeviceContext,
    histograms: MutPointer[O.BinT, MutUntrackedOrigin],
    max_n_bins: Int,
    col_start: Int,
    column_samples: MutPointer[Int32, MutUntrackedOrigin],
    splits: MutPointer[Split[O.DataT], MutUntrackedOrigin],
    split_grid_x: Int,
    split_grid_y: Int,
    argsp: MutPointer[FindBestSplitsArgs[O], MutUntrackedOrigin],
    cand: MutPointer[Split[O.DataT], MutUntrackedOrigin],
) raises:
    """One launch of `find_best_splits_missing_kernel` over (nodes, this chunk's columns), as
    `launch_find_best_splits_kernel` launches its block kernel."""
    if split_grid_x <= 0 or split_grid_y <= 0:
        return
    comptime k = find_best_splits_missing_kernel[O, TPB, pinned_reduce, zero_after]
    log_launch_ctx(ctx, "find_best_splits_missing")
    ctx.enqueue_function[k](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        histograms.unsafe_origin_cast[MutAnyOrigin](),
        Int32(max_n_bins),
        Int32(col_start),
        column_samples.unsafe_origin_cast[MutAnyOrigin](),
        splits.unsafe_origin_cast[MutAnyOrigin](),
        cand.unsafe_origin_cast[MutAnyOrigin](),
        grid_dim=(split_grid_x, split_grid_y),
        block_dim=TPB,
    )


# ===========================================================================
# 4. THE PARTITION
# ===========================================================================


def count_local_left_missing_kernel[
    dtype: DType, label_dtype: DType, TPB: Int
](
    argsp: MutPointer[NodeSplitArgs[dtype, label_dtype], MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    splits: MutPointer[Split[dtype], MutAnyOrigin],
    workload_info: MutPointer[WorkloadInfo, MutAnyOrigin],
    local_nleft: MutPointer[Int32, MutAnyOrigin],
):
    """`count_local_left_kernel` with the missing-aware rule (`missing_goes_left`): the split's column word is
    ensemble/missing_side.mojo's, so the value is read at its true column."""
    ref args = argsp[unsafe_offset=0]
    ref dataset = args.dataset
    ref workload_info_cta = workload_info[unsafe_offset = Int(block_idx.x)]
    var nid = workload_info_cta.nodeid
    ref work_item = work_items[unsafe_offset = Int(nid)]
    var split = splits[unsafe_offset = Int(nid)]
    var thread_count = Int32(0)
    var range_pos = (
        Int(workload_info_cta.offset_blockid) * Int(block_dim.x)
        + Int(thread_idx.x)
    )
    var split_ok = split.IsValid()
    if split_ok and range_pos < work_item.instances.count:
        var row = dataset.row_ids[
            unsafe_offset = work_item.instances.begin + range_pos
        ]
        thread_count = Int32(1) if missing_goes_left(
            dataset.value(row, missing_column(split.colid)), split.quesval, split.colid
        ) else Int32(0)
    var block_count = block_reduce_sum[DType.int32, TPB](thread_count)
    block_flush_count_i32(local_nleft, Int(nid), Int64(Int(block_count)))


@always_inline
def _missing_load[dtype: DType, TPB: Int](
    ops: NodeSplitPartitionOps[dtype, TPB], slot: Int
) -> NodeSplitPartitionState:
    """`NodeSplitPartitionOps.load` (the `partition_state` lambda, `:193-204`) with the missing-aware rule: the one
    body both functors below load through."""
    ref workload_info_cta = ops.workload_info[unsafe_offset = slot // TPB]
    var nid = workload_info_cta.nodeid
    ref work_item = ops.work_items[unsafe_offset = Int(nid)]
    var split = ops.splits[unsafe_offset = Int(nid)]
    if not split.IsValid():
        return NodeSplitPartitionState(Int64(0), False, False)
    var range_pos = (
        Int(workload_info_cta.offset_blockid) * TPB
        + slot % TPB
    )
    if range_pos >= work_item.instances.count:
        return NodeSplitPartitionState(Int64(0), False, False)
    var row = ops.row_ids[
        unsafe_offset = work_item.instances.begin + range_pos
    ]
    var goes_left = missing_goes_left(ops.value(row, missing_column(split.colid)), split.quesval, split.colid)
    return NodeSplitPartitionState(
        Int64(1) if goes_left else Int64(0), True, goes_left
    )


struct NodeSplitPartitionOpsMissing[dtype: DType, TPB: Int](
    ScanByKeyOps
):
    """`NodeSplitPartitionOps` for a missing-aware fit: its key and its writer, and a load by `_missing_load`. One
    field, the base functor, so the staged bytes are the base's (`NodeSplitScratch` is sized for them)."""

    comptime Elem = NodeSplitPartitionState

    var base: NodeSplitPartitionOps[Self.dtype, Self.TPB]

    @always_inline
    def __init__[
        label_dtype: DType, //
    ](
        out self,
        dataset: DatasetView[Self.dtype, label_dtype],
        work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
        splits: MutPointer[Split[Self.dtype], MutUntrackedOrigin],
        workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
        partition_row_ids: MutPointer[Int32, MutUntrackedOrigin],
    ):
        self.base = NodeSplitPartitionOps[
            Self.dtype, Self.TPB
        ](dataset, work_items, splits, workload_info, partition_row_ids)

    @always_inline
    def key(self, slot: Int) -> Int32:
        return self.base.key(slot)

    @always_inline
    def load(self, slot: Int) -> Self.Elem:
        return _missing_load[Self.dtype, Self.TPB](self.base, slot)

    @always_inline
    def store(self, slot: Int, state: Self.Elem):
        self.base.store(slot, state)


struct NodeSplitPartitionOpsMissingSampled[
    dtype: DType, label_dtype: DType, TPB: Int
](ScanByKeyOps):
    """`NodeSplitPartitionOpsSampled` (DEVIATION 2001: the sampled-order label and weight streams move with the row)
    for a missing-aware fit: its key and its writer, and a load by `_missing_load`. One field, the sampled functor."""

    comptime Elem = NodeSplitPartitionState

    var base: NodeSplitPartitionOpsSampled[Self.dtype, Self.label_dtype, Self.TPB]

    @always_inline
    def __init__(
        out self,
        dataset: DatasetView[Self.dtype, Self.label_dtype],
        work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
        splits: MutPointer[Split[Self.dtype], MutUntrackedOrigin],
        workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
        partition_row_ids: MutPointer[Int32, MutUntrackedOrigin],
        partition_labels: MutPointer[
            Scalar[Self.label_dtype], MutUntrackedOrigin
        ],
        partition_sample_weight: MutPointer[Float32, MutUntrackedOrigin],
    ):
        self.base = NodeSplitPartitionOpsSampled[
            Self.dtype, Self.label_dtype, Self.TPB
        ](
            dataset,
            work_items,
            splits,
            workload_info,
            partition_row_ids,
            partition_labels,
            partition_sample_weight,
        )

    @always_inline
    def key(self, slot: Int) -> Int32:
        return self.base.key(slot)

    @always_inline
    def load(self, slot: Int) -> Self.Elem:
        return _missing_load[Self.dtype, Self.TPB](self.base.base, slot)

    @always_inline
    def store(self, slot: Int, state: Self.Elem):
        self.base.store(slot, state)


def launch_node_split_missing_kernel[
    dtype: DType,
    label_dtype: DType,
    scratch_label_dtype: DType,
    sampled_labels: Bool, //,
    TPB: Int = TPB_DEFAULT,
](
    ctx: DeviceContext,
    dataset: DatasetView[dtype, label_dtype],
    work_items: MutPointer[NodeWorkItem, MutUntrackedOrigin],
    splits: MutPointer[Split[dtype], MutUntrackedOrigin],
    workload_info: MutPointer[WorkloadInfo, MutUntrackedOrigin],
    n_blocks_dimx: Int,
    n_work_items: Int,
    partition_row_ids: MutPointer[Int32, MutUntrackedOrigin],
    mut scratch: NodeSplitScratch[
        dtype, TPB, scratch_label_dtype, sampled_labels
    ],
    argsp: MutPointer[NodeSplitArgs[dtype, label_dtype], MutUntrackedOrigin],
) raises:
    """`launch_node_split_kernel` for a missing-aware fit, launch for launch: the reset, the count (the
    missing-aware kernel), the publish, the scan (the missing-aware functor of the builder's flag) and the copy-back.
    The scratch is the builder's own: the functors here hold the builder's functor as their one field."""
    if n_blocks_dimx == 0:
        return
    comptime RESET_TPB = 128
    var reset_grid = ceildiv(n_work_items, RESET_TPB)
    comptime k_reset = reset_local_left_counts_kernel[dtype]
    log_launch_ctx(ctx, "nodesplit_reset")
    ctx.enqueue_function[k_reset](
        splits.unsafe_origin_cast[MutAnyOrigin](),
        scratch.local_nleft.unsafe_ptr(),
        Int32(n_work_items),
        grid_dim=reset_grid if reset_grid > 0 else 1,
        block_dim=RESET_TPB,
    )
    comptime k_count = count_local_left_missing_kernel[
        dtype, label_dtype, TPB
    ]
    log_launch_ctx(ctx, "nodesplit_count_left_missing")
    ctx.enqueue_function[k_count](
        argsp.unsafe_origin_cast[MutAnyOrigin](),
        work_items.unsafe_origin_cast[MutAnyOrigin](),
        splits.unsafe_origin_cast[MutAnyOrigin](),
        workload_info.unsafe_origin_cast[MutAnyOrigin](),
        scratch.local_nleft.unsafe_ptr(),
        grid_dim=n_blocks_dimx,
        block_dim=TPB,
    )
    comptime k_pub = publish_local_left_counts_kernel[dtype]
    log_launch_ctx(ctx, "nodesplit_publish")
    ctx.enqueue_function[k_pub](
        splits.unsafe_origin_cast[MutAnyOrigin](),
        scratch.local_nleft.unsafe_ptr(),
        Int32(n_work_items),
        grid_dim=reset_grid if reset_grid > 0 else 1,
        block_dim=RESET_TPB,
    )
    var n_slots = n_blocks_dimx * TPB
    comptime if sampled_labels:
        comptime assert scratch_label_dtype == label_dtype, (
            "NodeSplitScratch label_dtype must match the dataset's under"
            " sampled_labels (DEVIATION 2001)"
        )
        comptime OpsST = NodeSplitPartitionOpsMissingSampled[
            dtype, label_dtype, TPB
        ]
        var partition_labels = rebind[
            MutPointer[Scalar[label_dtype], MutUntrackedOrigin]
        ](scratch.partition_labels_ptr())
        var partition_sample_weight = scratch.partition_sample_weight_ptr()
        var ops = OpsST(
            dataset,
            work_items,
            splits,
            workload_info,
            partition_row_ids,
            partition_labels,
            partition_sample_weight,
        )
        scratch.ops_cmp.unsafe_ptr().unsafe_bitcast[OpsST]()[
            unsafe_offset=0
        ] = ops
        scratch.stage_ops(ctx, size_of[OpsST]())
        var ops_ptr = (
            scratch.ops_dev.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[OpsST]()
        )
        launch_inclusive_scan_by_key[OpsST, TPB](
            ctx,
            ops_ptr,
            n_slots,
            scratch.states,
            scratch.heads,
            scratch.block_agg,
            scratch.block_head,
        )
        comptime k_copy_s = node_split_copy_back_sampled_kernel[
            dtype, label_dtype, TPB
        ]
        log_launch_ctx(ctx, "nodesplit_copy_back")
        ctx.enqueue_function[k_copy_s](
            argsp.unsafe_origin_cast[MutAnyOrigin](),
            work_items.unsafe_origin_cast[MutAnyOrigin](),
            splits.unsafe_origin_cast[MutAnyOrigin](),
            workload_info.unsafe_origin_cast[MutAnyOrigin](),
            partition_row_ids.unsafe_origin_cast[MutAnyOrigin](),
            partition_labels.unsafe_origin_cast[MutAnyOrigin](),
            partition_sample_weight.unsafe_origin_cast[MutAnyOrigin](),
            grid_dim=n_blocks_dimx,
            block_dim=TPB,
        )
    else:
        comptime OpsT = NodeSplitPartitionOpsMissing[dtype, TPB]
        var ops = OpsT(
            dataset, work_items, splits, workload_info, partition_row_ids
        )
        scratch.ops_cmp.unsafe_ptr().unsafe_bitcast[OpsT]()[
            unsafe_offset=0
        ] = ops
        scratch.stage_ops(ctx, size_of[OpsT]())
        var ops_ptr = (
            scratch.ops_dev.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[OpsT]()
        )
        launch_inclusive_scan_by_key[OpsT, TPB](
            ctx,
            ops_ptr,
            n_slots,
            scratch.states,
            scratch.heads,
            scratch.block_agg,
            scratch.block_head,
        )
        comptime k_copy = node_split_copy_back_kernel[
            dtype, label_dtype, TPB
        ]
        log_launch_ctx(ctx, "nodesplit_copy_back")
        ctx.enqueue_function[k_copy](
            argsp.unsafe_origin_cast[MutAnyOrigin](),
            work_items.unsafe_origin_cast[MutAnyOrigin](),
            splits.unsafe_origin_cast[MutAnyOrigin](),
            workload_info.unsafe_origin_cast[MutAnyOrigin](),
            partition_row_ids.unsafe_origin_cast[MutAnyOrigin](),
            grid_dim=n_blocks_dimx,
            block_dim=TPB,
        )

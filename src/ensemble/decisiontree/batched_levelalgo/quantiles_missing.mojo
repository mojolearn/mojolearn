# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE QUANTILE TABLE OF A FIT WITH MISSING VALUES (lane w1101; ensemble/missing_side.mojo states the rule).

`compute_quantiles` (quantiles.mojo) draws one shared row sample, sorts each column's sample and reads the bin edges
out of it. A NaN in the sample would be read as an edge (and a NaN of negative sign sorts first), so a fit whose X
holds a NaN makes its table here instead, once per forest, from the same sample and the same sort:

  1. the sample (quantiles.mojo `sample_owned_columns_kernel`, the same rows for the same seed);
  2. every NaN of the sample rewritten as the one positive quiet NaN (`canonical_missing_kernel`), so the sort's
     integer keys put the missing values after every number, +infinity's key included;
  3. the segmented sort (core/segmented_sort.mojo, as before);
  4. `compute_quantiles_missing_kernel`: a column's edges are read from its NON-MISSING samples alone (their count
     found by a binary search of the sorted segment), into at most `max_n_bins - 1` bins; consecutive duplicates
     collapse as before; then the LAST non-missing edge becomes the largest finite float32 (that bin takes every value
     above the edge before it: nothing is clamped into it by the binning, and "every non-missing row left" is a
     threshold every finite value meets) and ONE MORE BIN follows it, the missing bin. `n_bins[col]` counts both.

Every column gets the missing bin, whether or not its sample (or the column) holds a NaN: a column without one has an
empty last bin and its search finds what it would without it, at one bin fewer when the asked bins are fewer than the
rows (the fit's bins are capped at the rows and one more, so a small data set loses no distinct value). So no column list travels with the
table and the builder's kernels read one layout.

The bin index of an edge is quantiles.mojo `quantile_bin_index_exact` on the non-missing count, exact integers on
every column and in both numeric modes: one table rule, restated by the host column
(ensemble/host/rf_oracle.mojo `host_compute_quantiles_missing`)."""
from std.math import ceildiv
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from max.gpu import block_dim, block_idx, thread_idx

from core.segmented_sort import segmented_sort_keys_f32
from checks.numerics import ftz
from ensemble.launch_clock import log_launch_ctx
from ensemble.missing_side import MISSING_ALL_LEFT, missing_is
from ensemble.decisiontree.batched_levelalgo.quantiles import (
    QUANTILE_BLOCK_CAP, QuantileResult, SAMPLE_BLOCK, quantile_bin_index_exact, sample_owned_columns_kernel,
)


def canonical_missing_kernel(
    samples: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
):
    """Every NaN of the sampled values becomes the positive quiet NaN (bits 0x7FC00000): the segmented sort orders
    integer keys, and that word's key is above every number's. One thread a value."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        if missing_is(samples.unsafe_load(i)):
            samples.unsafe_store(i, bitcast[DType.float32](UInt32(0x7FC00000)))


def compute_quantiles_missing_kernel(
    quantiles: MutPointer[Float32, MutAnyOrigin],
    n_bins: MutPointer[Int32, MutAnyOrigin],
    sorted_data: MutPointer[Float32, MutAnyOrigin],
    max_n_bins: Int32,
    sample_count: Int32,
):
    """`compute_quantiles_batched_kernel` for a table with the missing bin (the module note's step 4). One block a
    column; the block's threads fill the edges, thread 0 collapses the duplicates and writes the two closing edges."""
    var col = Int(block_idx.x)
    var col_q = col * Int(max_n_bins)
    var col_d = col * Int(sample_count)
    # the column's non-missing samples: the head of its sorted segment (every thread finds the same count)
    var lo = 0
    var hi = Int(sample_count)
    while lo < hi:
        var mid = (lo + hi) // 2
        if missing_is(sorted_data.unsafe_load(col_d + mid)):
            hi = mid
        else:
            lo = mid + 1
    var known = lo
    var real = Int(max_n_bins) - 1
    var bin = Int(thread_idx.x)
    while bin < real:
        var edge = MISSING_ALL_LEFT
        if known > 0:
            edge = sorted_data.unsafe_load(col_d + quantile_bin_index_exact(bin, known, real))
        quantiles.unsafe_store(col_q + bin, edge)
        bin += Int(block_dim.x)
    barrier()
    if Int(thread_idx.x) == 0:
        # `thrust::unique` over the non-missing edges, as `compute_quantiles_batched_kernel` (DEVIATION 403's `ftz`)
        var w = 1
        for r in range(1, real):
            var prev = quantiles.unsafe_load(col_q + w - 1)
            var cur = quantiles.unsafe_load(col_q + r)
            if ftz(cur) != ftz(prev):
                quantiles.unsafe_store(col_q + w, cur)
                w += 1
        # the last non-missing bin takes every larger value; the bin after it is the missing rows'
        quantiles.unsafe_store(col_q + w - 1, MISSING_ALL_LEFT)
        quantiles.unsafe_store(col_q + w, MISSING_ALL_LEFT)
        n_bins.unsafe_store(col, Int32(w + 1))
    barrier()


def compute_quantiles_missing(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    max_n_bins: Int,
    n_rows: Int,
    n_cols: Int,
    oversampling_factor: Int = 4,
    seed: UInt64 = UInt64(0),
    row_major: Bool = False,
) raises -> QuantileResult:
    """`compute_quantiles` for a fit whose X holds a NaN (the module note): the same sample, the same sort, the
    missing-aware edges. `max_n_bins` is the fit's bin count, at least 2: one bin of every column is the missing bin.
    Once per forest."""
    if max_n_bins < 2:
        raise Error("max_n_bins must be at least 2 for a fit with missing values (one bin is the missing rows')")
    if n_rows <= 0:
        raise Error("n_rows must be positive")
    if n_cols <= 0:
        raise Error("n_cols must be positive")
    if oversampling_factor <= 0:
        raise Error("oversampling_factor must be positive")
    # one process, one rank (quantiles.mojo DEVIATION 108): offsets [0, n_rows]
    var h_offsets = ctx.enqueue_create_host_buffer[DType.uint64](2)
    h_offsets.unsafe_ptr().unsafe_store(0, UInt64(0))
    h_offsets.unsafe_ptr().unsafe_store(1, UInt64(n_rows))
    var global_rows = UInt64(n_rows)
    var d_offsets = ctx.enqueue_create_buffer[DType.uint64](2)
    log_launch_ctx(ctx, "xfer_quantiles_offsets")
    ctx.enqueue_copy(dst_buf=d_offsets, src_ptr=h_offsets.unsafe_ptr())

    var budget = UInt64(max_n_bins) * UInt64(oversampling_factor)
    if budget // UInt64(oversampling_factor) != UInt64(max_n_bins):
        raise Error("max_n_bins * oversampling_factor overflows")
    var sample_count_u = global_rows if global_rows < budget else budget
    if sample_count_u > UInt64(2147483647):
        raise Error("sample_count does not narrow to int")
    var sample_count = Int(sample_count_u)
    var total_sample_values = sample_count * n_cols
    if total_sample_values // n_cols != sample_count:
        raise Error("sample_count * n_cols overflows")
    var sampled_columns = ctx.enqueue_create_buffer[DType.float32](
        total_sample_values
    )
    var sorted_samples = ctx.enqueue_create_buffer[DType.float32](
        total_sample_values
    )
    var quantiles_array = ctx.enqueue_create_buffer[DType.float32](
        n_cols * max_n_bins
    )
    var n_bins_array = ctx.enqueue_create_buffer[DType.int32](n_cols)
    sampled_columns.enqueue_fill(Float32(0.0))

    var h_u64 = ctx.enqueue_create_host_buffer[DType.uint64](2)
    h_u64.unsafe_ptr().unsafe_store(0, global_rows)
    h_u64.unsafe_ptr().unsafe_store(1, seed)
    var d_u64 = ctx.enqueue_create_buffer[DType.uint64](2)
    log_launch_ctx(ctx, "xfer_quantiles_seed")
    ctx.enqueue_copy(dst_buf=d_u64, src_ptr=h_u64.unsafe_ptr())

    log_launch_ctx(ctx, "quantiles_sample_columns")
    ctx.enqueue_function[sample_owned_columns_kernel](
        sampled_columns.unsafe_ptr(),
        data.unsafe_ptr(),
        d_offsets.unsafe_ptr(),
        d_u64.unsafe_ptr(),
        Int32(1),
        Int32(sample_count),
        Int32(0),
        Int32(n_rows),
        Int32(n_cols),
        Int32(1) if row_major else Int32(0),
        grid_dim=(n_cols, ceildiv(sample_count, SAMPLE_BLOCK), 1),
        block_dim=(SAMPLE_BLOCK, 1, 1),
    )
    log_launch_ctx(ctx, "quantiles_canonical_missing")
    ctx.enqueue_function[canonical_missing_kernel](
        sampled_columns.unsafe_ptr(),
        Int32(total_sample_values),
        grid_dim=(ceildiv(total_sample_values, 256), 1, 1),
        block_dim=(256, 1, 1),
    )

    var sort_a = ctx.enqueue_create_buffer[DType.uint32](total_sample_values)
    var sort_b = ctx.enqueue_create_buffer[DType.uint32](total_sample_values)
    var sort_off = ctx.enqueue_create_buffer[DType.int32](total_sample_values)
    var blocks_wide = ceildiv(sample_count, 512)
    var sort_bsum = ctx.enqueue_create_buffer[DType.int32](
        n_cols * blocks_wide
    )
    segmented_sort_keys_f32(
        ctx,
        n_cols,
        sample_count,
        sampled_columns,
        sorted_samples,
        sort_a,
        sort_b,
        sort_off,
        sort_bsum,
    )

    var quantile_block = max_n_bins
    if quantile_block > QUANTILE_BLOCK_CAP:
        quantile_block = QUANTILE_BLOCK_CAP
    log_launch_ctx(ctx, "quantiles_batched_missing")
    ctx.enqueue_function[compute_quantiles_missing_kernel](
        quantiles_array.unsafe_ptr(),
        n_bins_array.unsafe_ptr(),
        sorted_samples.unsafe_ptr(),
        Int32(max_n_bins),
        Int32(sample_count),
        grid_dim=(n_cols, 1, 1),
        block_dim=(quantile_block, 1, 1),
    )
    ctx.synchronize()

    # the scratch buffers outlive the launches that read them (quantiles.mojo's note: a buffer handed to a kernel as
    # a pointer is dead at that `unsafe_ptr()` unless it is named again after the synchronize)
    _ = h_offsets^
    _ = d_offsets^
    _ = h_u64^
    _ = d_u64^
    _ = sampled_columns^
    _ = sorted_samples^
    _ = sort_a^
    _ = sort_b^
    _ = sort_off^
    _ = sort_bsum^
    return QuantileResult(quantiles_array^, n_bins_array^)

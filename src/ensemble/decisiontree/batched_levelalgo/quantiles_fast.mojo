# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The forest's split candidates in a `fast` build: one fused kernel per forest (lane fast-4-trees, 2026-12-03).

FAST ONLY. Callers reach `compute_quantiles_fast` under `comptime if FAST_BUILD`; an `identical` build compiles
`quantiles.mojo: compute_quantiles` and never instantiates anything here, so identical code, bits and bytes do not move.
Default by reasoning (Andrew 2026-12-02/03: fast takes its own faster form, no A/B). Row: docs/apple-fast/EXPERIMENTS.md
`MOJOLEARN_RF_FAST_QUANTILES_FUSED`.

WAS. `identical` and `fast` both ran `compute_quantiles`: a zero fill of the sample matrix, two host-to-device uploads
(rank offsets, the 64-bit seed), the sampler kernel, the segmented LSD radix sort (`core/segmented_sort.mojo`: a
twiddle in, four 8-bit passes of count / scan / scatter, a twiddle out), the quantile kernel whose `unique` is ONE
thread's serial loop per column, then `ctx.synchronize()`. In `fast` the bin-index table was also filled on the host
in Float64 and uploaded per fit (DEVIATION 110), the slow form `identical` had already left.

NOW, when a column's sample fits a threadgroup tile (`sample_count <= FQ_CAP`, which every `max_n_bins <= 512` fit
meets: `sample_count = min(n_rows, 4 * max_n_bins)`): ONE launch, grid `n_cols`, block `FQ_BLOCK`. Each block
draws its column's sample with the same PCG row draw, keys it with CUB's float twiddle into shared memory, sorts it
with a shared-memory bitonic network, gathers the `max_n_bins` quantiles at the exact integer bin index, and
collapses duplicates with a block-wide scan (every thread a contiguous run of bins) instead of one thread's loop.
No fill, no upload (seed and row count travel as Int32 kernel arguments), no global sort scratch, no synchronize.
Larger samples (`max_n_bins > 512` on more than 2048 rows) keep the device sort but drop the fill, the host bin
table, its upload and the serial `unique` (`fast_quantiles_gather_kernel`).

NUMERICS AND QUALITY. Nothing is approximated: the sample (same rows), the sort order (the same 32-bit twiddled keys,
sorted completely), the bin index (`quantile_bin_index_exact`, the exact rational rounded half away from zero) and the
`unique` relation (float `!=` on adjacent sorted candidates: `-0.0 == +0.0` collapse, NaN never does) are those of
the reference function, so the candidate set equals `identical`'s up to `identical`'s subnormal flush (`ftz`, an
identity-only alignment) and the forests, their accuracy and R^2 are those splits'. Bits change in `fast` only where
the old Float64 host index crossed an exact half (the exact index is the mathematically correct one).
NOT COMPILED.
"""

from std.math import ceildiv
from std.memory import bitcast, stack_allocation
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.segmented_sort import (
    float_to_sortable,
    segmented_sort_keys_f32,
    sortable_to_float,
)
from ensemble.launch_clock import log_launch_ctx
from ensemble.pcg_body import PCGenerator, custom_next_uniform_int_u64
from ensemble.decisiontree.batched_levelalgo.quantiles import (
    QuantileResult,
    SAMPLE_BLOCK,
    quantile_bin_index_exact,
    sample_owned_columns_kernel,
)

#: The largest per-column sample the fused kernel sorts in shared memory (a power of two): 2048 UInt32 keys = 8 KB,
#: with the 2 KB scan array inside every vendor's threadgroup budget (Apple 32 KB). Covers `max_n_bins <= 512`
#: at the forest's oversampling factor 4, i.e. every default (128; 256 for a fast DecisionTree).
comptime FQ_CAP = 2048
#: Threads per column block (fused and gather kernels). A bitonic step has FQ_CAP / 2 = 1024 compare-exchanges,
#: two per thread; the bin scan gives each thread a contiguous run of ceil(max_n_bins / FQ_BLOCK) bins.
comptime FQ_BLOCK = 512
#: The twiddled key that sorts after every real key (it is also the key of the all-ones NaN, which a padded slot
#: can tie with harmlessly: padding sits at positions >= sample_count, which no bin index reaches).
comptime FQ_PAD = UInt32(0xFFFFFFFF)


def fast_quantiles_fused_kernel(
    quantiles: MutPointer[Float32, MutAnyOrigin],
    n_bins: MutPointer[Int32, MutAnyOrigin],
    data: MutPointer[Float32, MutAnyOrigin],
    seed_lo: Int32,
    seed_hi: Int32,
    n_rows: Int32,
    n_cols: Int32,
    row_major: Int32,
    sample_count: Int32,
    max_n_bins: Int32,
    p2: Int32,
):
    """One column per block: sample, key, sort, gather, unique. `p2` is the power of two >= `sample_count` (<= FQ_CAP).
    Every loop bound is uniform across the block, so every thread reaches every barrier."""
    var keys = stack_allocation[FQ_CAP, Scalar[DType.uint32], address_space = AddressSpace.SHARED]()
    var sums = stack_allocation[FQ_BLOCK, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var sc = Int(sample_count)
    var nb = Int(max_n_bins)
    var p = Int(p2)
    var nr = Int(n_rows)
    var nc = Int(n_cols)
    var global_rows = UInt64(nr)
    var seed = UInt64(bitcast[DType.uint32](seed_lo)) | (
        UInt64(bitcast[DType.uint32](seed_hi)) << 32
    )

    # 1. The shared row sample (`sampleOwnedColumnsKernel`'s draw: every row in order when the budget covers the
    #    data, else one PCG draw per sample index, with replacement), keyed into shared memory.
    var i = tid
    while i < p:
        var key = FQ_PAD
        if i < sc:
            var row = UInt64(i)
            if UInt64(sc) != global_rows:
                var gen = PCGenerator.init_pcg(seed, UInt64(i), UInt64(0))
                row = custom_next_uniform_int_u64(gen, UInt64(0), global_rows)
            var r = Int(row)
            var v: Float32
            if row_major != Int32(0):
                v = data.unsafe_load(r * nc + col)
            else:
                v = data.unsafe_load(col * nr + r)
            key = float_to_sortable(bitcast[DType.uint32](v))
        keys[unsafe_offset=i] = key
        i += nt
    barrier()

    # 2. Bitonic sort of the p keys, ascending (compare-exchange of whole words: the order is the radix sort's).
    var k = 2
    while k <= p:
        var j = k // 2
        while j >= 1:
            var t = tid
            while t < p // 2:
                var a_i = 2 * j * (t // j) + (t % j)
                var a = keys[unsafe_offset=a_i]
                var b = keys[unsafe_offset=a_i + j]
                if (a > b) == ((a_i & k) == 0):
                    keys[unsafe_offset=a_i] = b
                    keys[unsafe_offset=a_i + j] = a
                t += nt
            barrier()
            j //= 2
        k *= 2

    # 3. Gather + unique. Thread `tid` owns bins [b0, b1); it counts the bins that start a run (bin 0, or a value
    #    `!=` the previous bin's), the block scans the counts, and each run start is written at its rank. Bins at
    #    or past the distinct count keep their gathered value, as the reference's in-place `unique` leaves them.
    var per = ceildiv(nb, nt)
    var b0 = tid * per
    var b1 = b0 + per
    if b1 > nb:
        b1 = nb
    var cnt = 0
    var prev = Float32(0.0)
    if b0 > 0 and b0 < nb:
        prev = bitcast[DType.float32](
            sortable_to_float(keys[unsafe_offset=quantile_bin_index_exact(b0 - 1, sc, nb)])
        )
    var bb = b0
    while bb < b1:
        var v = bitcast[DType.float32](
            sortable_to_float(keys[unsafe_offset=quantile_bin_index_exact(bb, sc, nb)])
        )
        if bb == 0 or v != prev:
            cnt += 1
        prev = v
        bb += 1
    sums[unsafe_offset=tid] = Int32(cnt)
    barrier()
    var off = 1
    while off < nt:
        var add = Int32(0)
        if tid >= off:
            add = sums[unsafe_offset=tid - off]
        barrier()
        sums[unsafe_offset=tid] = sums[unsafe_offset=tid] + add
        barrier()
        off *= 2
    var w = Int(sums[unsafe_offset=tid]) - cnt
    var total = Int(sums[unsafe_offset=nt - 1])
    var col_q = col * nb
    if b0 > 0 and b0 < nb:
        prev = bitcast[DType.float32](
            sortable_to_float(keys[unsafe_offset=quantile_bin_index_exact(b0 - 1, sc, nb)])
        )
    bb = b0
    while bb < b1:
        var v = bitcast[DType.float32](
            sortable_to_float(keys[unsafe_offset=quantile_bin_index_exact(bb, sc, nb)])
        )
        if bb == 0 or v != prev:
            quantiles.unsafe_store(col_q + w, v)
            w += 1
        if bb >= total:
            quantiles.unsafe_store(col_q + bb, v)
        prev = v
        bb += 1
    if tid == 0:
        n_bins.unsafe_store(col, Int32(total))


def fast_quantiles_gather_kernel(
    quantiles: MutPointer[Float32, MutAnyOrigin],
    n_bins: MutPointer[Int32, MutAnyOrigin],
    sorted_data: MutPointer[Float32, MutAnyOrigin],
    max_n_bins: Int32,
    sample_count: Int32,
):
    """Step 3 of the fused kernel over a device-sorted sample (`sample_count > FQ_CAP`): exact bin index, block-wide
    scan in place of the reference's one-thread `unique`."""
    var sums = stack_allocation[FQ_BLOCK, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var col = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var sc = Int(sample_count)
    var nb = Int(max_n_bins)
    var col_d = col * sc
    var per = ceildiv(nb, nt)
    var b0 = tid * per
    var b1 = b0 + per
    if b1 > nb:
        b1 = nb
    var cnt = 0
    var prev = Float32(0.0)
    if b0 > 0 and b0 < nb:
        prev = sorted_data.unsafe_load(col_d + quantile_bin_index_exact(b0 - 1, sc, nb))
    var bb = b0
    while bb < b1:
        var v = sorted_data.unsafe_load(col_d + quantile_bin_index_exact(bb, sc, nb))
        if bb == 0 or v != prev:
            cnt += 1
        prev = v
        bb += 1
    sums[unsafe_offset=tid] = Int32(cnt)
    barrier()
    var off = 1
    while off < nt:
        var add = Int32(0)
        if tid >= off:
            add = sums[unsafe_offset=tid - off]
        barrier()
        sums[unsafe_offset=tid] = sums[unsafe_offset=tid] + add
        barrier()
        off *= 2
    var w = Int(sums[unsafe_offset=tid]) - cnt
    var total = Int(sums[unsafe_offset=nt - 1])
    var col_q = col * nb
    if b0 > 0 and b0 < nb:
        prev = sorted_data.unsafe_load(col_d + quantile_bin_index_exact(b0 - 1, sc, nb))
    bb = b0
    while bb < b1:
        var v = sorted_data.unsafe_load(col_d + quantile_bin_index_exact(bb, sc, nb))
        if bb == 0 or v != prev:
            quantiles.unsafe_store(col_q + w, v)
            w += 1
        if bb >= total:
            quantiles.unsafe_store(col_q + bb, v)
        prev = v
        bb += 1
    if tid == 0:
        n_bins.unsafe_store(col, Int32(total))


def compute_quantiles_fast(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    max_n_bins: Int,
    n_rows: Int,
    n_cols: Int,
    oversampling_factor: Int = 4,
    seed: UInt64 = UInt64(0),
    row_major: Bool = False,
) raises -> QuantileResult:
    """`compute_quantiles` for a `fast` build (single process: the reference's distributed arm is absent here as
    there). Same arguments, same `QuantileResult`."""
    if max_n_bins <= 0:
        raise Error("max_n_bins must be positive")
    if n_rows <= 0:
        raise Error("n_rows must be positive")
    if n_cols <= 0:
        raise Error("n_cols must be positive")
    if oversampling_factor <= 0:
        raise Error("oversampling_factor must be positive")
    var budget = UInt64(max_n_bins) * UInt64(oversampling_factor)
    if budget // UInt64(oversampling_factor) != UInt64(max_n_bins):
        raise Error("max_n_bins * oversampling_factor overflows")
    var global_rows = UInt64(n_rows)
    var sample_count_u = global_rows if global_rows < budget else budget
    if sample_count_u > UInt64(2147483647):
        raise Error("sample_count does not narrow to int")
    var sample_count = Int(sample_count_u)
    var total_sample_values = sample_count * n_cols
    if total_sample_values // n_cols != sample_count:
        raise Error("sample_count * n_cols overflows")
    if n_cols * max_n_bins // n_cols != max_n_bins:
        raise Error("n_cols * max_n_bins overflows")

    var quantiles_array = ctx.enqueue_create_buffer[DType.float32](n_cols * max_n_bins)
    var n_bins_array = ctx.enqueue_create_buffer[DType.int32](n_cols)
    var seed_lo = bitcast[DType.int32](UInt32(seed & UInt64(0xFFFFFFFF)))
    var seed_hi = bitcast[DType.int32](UInt32(seed >> 32))

    if sample_count <= FQ_CAP:
        var p2 = 1
        while p2 < sample_count:  # small-loop(log2 sample_count <= 11): the power of two the bitonic network needs
            p2 *= 2
        log_launch_ctx(ctx, "quantiles_fast_fused")
        ctx.enqueue_function[fast_quantiles_fused_kernel](
            quantiles_array.unsafe_ptr(),
            n_bins_array.unsafe_ptr(),
            data.unsafe_ptr(),
            seed_lo,
            seed_hi,
            Int32(n_rows),
            Int32(n_cols),
            Int32(1) if row_major else Int32(0),
            Int32(sample_count),
            Int32(max_n_bins),
            Int32(p2),
            grid_dim=(n_cols, 1, 1),
            block_dim=(FQ_BLOCK, 1, 1),
        )
        # No scratch buffer to keep alive: the launch reads the caller's `data` and writes the two returned
        # buffers, all stream-ordered on `ctx`, so no synchronize.
        return QuantileResult(quantiles_array^, n_bins_array^)

    # Large samples: the sampler and the device radix sort, no fill (every slot is written at comm_size 1), then
    # the parallel gather. The sampler's two 64-bit scalars stay buffers (its signature is the reference's).
    var h_offsets = ctx.enqueue_create_host_buffer[DType.uint64](2)
    h_offsets.unsafe_ptr().unsafe_store(0, UInt64(0))
    h_offsets.unsafe_ptr().unsafe_store(1, global_rows)
    var d_offsets = ctx.enqueue_create_buffer[DType.uint64](2)
    log_launch_ctx(ctx, "xfer_quantiles_offsets")
    ctx.enqueue_copy(dst_buf=d_offsets, src_ptr=h_offsets.unsafe_ptr())
    var h_u64 = ctx.enqueue_create_host_buffer[DType.uint64](2)
    h_u64.unsafe_ptr().unsafe_store(0, global_rows)
    h_u64.unsafe_ptr().unsafe_store(1, seed)
    var d_u64 = ctx.enqueue_create_buffer[DType.uint64](2)
    log_launch_ctx(ctx, "xfer_quantiles_seed")
    ctx.enqueue_copy(dst_buf=d_u64, src_ptr=h_u64.unsafe_ptr())

    var sampled_columns = ctx.enqueue_create_buffer[DType.float32](total_sample_values)
    var sorted_samples = ctx.enqueue_create_buffer[DType.float32](total_sample_values)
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
    var sort_a = ctx.enqueue_create_buffer[DType.uint32](total_sample_values)
    var sort_b = ctx.enqueue_create_buffer[DType.uint32](total_sample_values)
    var sort_off = ctx.enqueue_create_buffer[DType.int32](total_sample_values)
    var sort_bsum = ctx.enqueue_create_buffer[DType.int32](n_cols * ceildiv(sample_count, 512))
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
    log_launch_ctx(ctx, "quantiles_fast_gather")
    ctx.enqueue_function[fast_quantiles_gather_kernel](
        quantiles_array.unsafe_ptr(),
        n_bins_array.unsafe_ptr(),
        sorted_samples.unsafe_ptr(),
        Int32(max_n_bins),
        Int32(sample_count),
        grid_dim=(n_cols, 1, 1),
        block_dim=(FQ_BLOCK, 1, 1),
    )
    # The scratch buffers are dead at their last named use; keep them alive past the queued launches (AGENTS.md
    # part 6), after the synchronize, as `compute_quantiles` does.
    ctx.synchronize()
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

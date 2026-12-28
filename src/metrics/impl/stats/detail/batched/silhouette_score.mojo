# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT `cpp/include/raft/stats/detail/batched/silhouette_score.cuh`
(ebf9268; cuVS `cpp/src/stats/detail/batched/silhouette_score.cuh` is the
same text and is what cuML 26.08 links). THIS IS THE PATH cuML's Python
takes: `silhouette_score.pyx::_silhouette_coeff` calls the batched entry
with `chunksize = 40000` for every `silhouette_score` / `silhouette_samples`
call (CONTRIBUTING.md (Algorithms and references)), with `metric = L2SqrtUnexpanded` for the default
`'euclidean'`.

THEIRS (:167-266):

    ASSERT(n_labels >= 2 && n_labels <= n_rows - 1)
    cluster_counts = countLabels(y)                                    int[n_labels]
    a = 0 (n_rows);  b = fill_b_kernel (n_rows x n_labels):             (:35-64)
        b[i, c] = (c == y[i] || counts[c] == 0) ? (counts[y[i]] == 1 ? 0 : MAX) : 0
    for every (chunk_i, chunk_j) tile of rows:
        distances = pairwise_distance(X[chunk_i], X[chunk_j], metric)   cuVS, L2SqrtUnexpanded
        compute_chunked_a_b_kernel (:74-107), one thread per (i, j), i != j:
            if counts[y[i]] == 1: return
            if y[j] == y[i]: atomicAdd(&a[i],            d(i,j) / (counts[y[j]] - 1))
            else:            atomicAdd(&b[i * L + y[j]], d(i,j) /  counts[y[j]])
    b[i] = reduce<min_op>(b[i, :], init MAX)                           (:248-260)
    a[i] = SilOp(a[i], b[i])                                           (:262-263)
    return thrust::reduce(a) / n_rows                                  (:265)

sklearn `silhouette_samples`: a(i) = mean distance to the other members of
its cluster, b(i) = min over other clusters of the mean distance, s =
(b - a) / max(a, b), singleton clusters score 0; `silhouette_score` is the
mean. The same numbers (RAFT divides each term before summing; sklearn
sums then divides -- last bits differ).

=========================================================================
DEVIATION 654 (metrics lane, 2026-08-23): THE FLOAT `atomicAdd` INTO a AND
b IS REPLACED BY ONE FIXED TREE PER (ROW, CLUSTER), AND THE DISTANCE TILE
BY THE ONE-THREAD UNEXPANDED FORMULA.
=========================================================================
THEIRS lands `d(i,j)/count` into `a[i]` and `b[i, c]` by float atomicAdd
from every (i, j) thread of every tile: an ARRIVAL order, a different sum
run to run and vendor to vendor, and `chunksize` changes which threads
race. OURS is row-owned: one block per row `i` walks `j` ascending in
`PINNED_SUM_W` chunks, each thread computes `d(i,j)` through
`metrics/checks/pinned_distance.mojo` (one thread per cell, ascending
features, `identical_mul_add`, `ftz`, `identical_sqrt`) and, per cluster
`c`, the terms `d/denom_c` (0 where `y[j] != c` or `j == i`) are folded by
`virtual_block_sum` (DEVIATION 653's slab tree, independent of the
block) and the chunk totals are added ascending, in binary64, by thread 0
into `a` (for `c == y[i]`) or `b[i, c]`. The sum for (i, c) is therefore a pure
function of `n_rows` and of which rows carry label c -- "n and the
cluster sizes" -- never of the grid, the block, or `chunksize`. The min
over clusters and `SilOp` run in the same thread (a selection and an
elementwise op: no numeric change from RAFT's separate `reduce` and
`binaryOp`), the mean is a binary64 tree over the scores. Under FAST
the per-chunk fold is `block.sum` and the distance helpers are the naive
chain; FAST is a report.

THE MIN OVER CLUSTERS has no tie-break to state for the VALUE (a min is
a selection; two equal b's give the same b) and the `+0.0/-0.0` and NaN
hazards are absent (silhouette_score.mojo's header; IDENTITY_PATHS row
39); it is written ascending with first-index-wins, a strict `<` compare
and never a hardware `min`, so a future per-sample `argmin` output would
be pinned too. The `SilOp` that follows carries DEVIATION 656 (a NaN
quotient from an `inf` distance is +0.0, sklearn's `nan_to_num`).

`chunk` (cuML's `chunksize`) is ACCEPTED and validated (`1 <= chunk`) and
changes no bit: ours materializes no distance tile, so there is nothing
for it to size; it is recorded in NOT_IMPLEMENTED.tsv as honored-as-scheduling.
`metric` other than `L2SqrtUnexpanded` (cuML 'euclidean' / 'l2') runs the
same body over another distance, one kernel a metric (scikit-learn's
metrics; metrics/silhouette_cells.mojo).
"""

from core.classical_fast_nvamd import CF_IDN_SIL_NO_WAIT
from max.gpu import thread_idx
from std.math import ceildiv
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from metrics.checks.device_io import download_i32
from metrics.silhouette_cells import (
    SIL_DIAGONAL, SIL_FLAGS, SIL_NEGATIVE, SIL_OURS, sil_cell, sil_check_said, sil_check_shape, sil_has_kernel, sil_marks,
)
from neighbors.impl.distance.detail.distance_cells import (
    PD_EUCLIDEAN, PD_METRIC_COUNT, PD_MINKOWSKI, PD_PRECOMPUTED,
)
from metrics.checks.pinned_sum import (
    PINNED_SUM_TPB,
    PINNED_SUM_W,
    chunk_count,
    device_fold_partials,
    linear_block_id,
    physical_block_count,
    virtual_block_sum,
)
from metrics.impl.regression_errors import value_sum64
from metrics.impl.stats.detail.scores import sum_chunks_kernel
from metrics.regression_sums import METRIC_SUMS_FLOAT32, regression_mean
from metrics.impl.stats.detail.silhouette_score import count_labels, sil_op
from metrics.impl.stats.detail.histogram import HIST_TPB, gmem_hist_kernel
from checks.numerics import ftz, GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.d64_words import D64_NAN, D64_ZERO, dadd, dfrom_f32, dto_f32

#: lane fix-c1-cluster (2026-10-04), IDENTICAL, ON by default: `countLabels`
#: is enqueued (memset + `gmem_hist_kernel`, the kernel `histogram` launches)
#: without `histogram`'s trailing host wait, and the wait between the row
#: kernel and the score sum goes too; the stream orders all of it and the one
#: wait left is the mean's readback. Integer counts, the same kernels on the
#: same bytes: no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_SIL_NO_WAIT_OFF, MOJOLEARN_IDN_ALL_OFF (old paths, no A/B recorded; umbrella EXP:2438) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at d8a165cb14.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SIL_NO_WAIT_OFF.patch and experiments/removed/MOJOLEARN_IDN_ALL_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_SIL_NO_WAIT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_SIL_NO_WAIT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_SIL_NO_WAIT


#: The default metric's word: the unexpanded Euclidean distance cuML's default takes (every other word:
#: metrics/silhouette_cells.mojo).
comptime DISTANCE_L2_SQRT_UNEXPANDED = PD_EUCLIDEAN

#: `std::numeric_limits<value_t>::max()` for Float32 (:59, :253).
comptime FLOAT32_MAX_BITS: UInt32 = 0x7F7FFFFF


@always_inline
def _float32_max() -> Float32:
    return bitcast[DType.float32](FLOAT32_MAX_BITS)


def silhouette_rows_kernel[
    block_size: Int
](
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Int32, MutAnyOrigin],
    cluster_counts: MutPointer[Int32, MutAnyOrigin],
    n_rows_in: Int32,
    n_cols_in: Int32,
    n_labels_in: Int32,
    a: MutPointer[UInt64, MutAnyOrigin],
    b: MutPointer[UInt64, MutAnyOrigin],
    scores: MutPointer[Float32, MutAnyOrigin],
):
    """The default metric's rows (`_rows_body`); it has no flags, and writes none."""
    _rows_body[block_size, PD_EUCLIDEAN](x, y, cluster_counts, n_rows_in, n_cols_in, n_labels_in, a, b, scores,
                                         cluster_counts, Float32(0.0))


def silhouette_metric_rows_kernel[
    block_size: Int, METRIC: Int
](
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Int32, MutAnyOrigin],
    cluster_counts: MutPointer[Int32, MutAnyOrigin],
    n_rows_in: Int32,
    n_cols_in: Int32,
    n_labels_in: Int32,
    a: MutPointer[UInt64, MutAnyOrigin],
    b: MutPointer[UInt64, MutAnyOrigin],
    scores: MutPointer[Float32, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
    p: Float32,
):
    """Another metric's rows: one kernel a metric (metrics/silhouette_cells.mojo; `flags` SIL_FLAGS words, `p` Minkowski's)."""
    _rows_body[block_size, METRIC](x, y, cluster_counts, n_rows_in, n_cols_in, n_labels_in, a, b, scores, flags, p)


@always_inline
def _rows_body[
    block_size: Int, METRIC: Int
](
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Int32, MutAnyOrigin],
    cluster_counts: MutPointer[Int32, MutAnyOrigin],
    n_rows_in: Int32,
    n_cols_in: Int32,
    n_labels_in: Int32,
    a: MutPointer[UInt64, MutAnyOrigin],
    b: MutPointer[UInt64, MutAnyOrigin],
    scores: MutPointer[Float32, MutAnyOrigin],
    flags: MutPointer[Int32, MutAnyOrigin],
    p: Float32,
):
    """`fill_b_kernel` + `compute_chunked_a_b_kernel` + the min `reduce` +
    the `SilOp` `binaryOp`, row-owned (DEVIATION 654). One block serves
    rows `linear_block_id(), += physical_block_count()`. `a` and `b` hold the
    chunks' totals summed in binary64, rounded to Float32 once, where the row
    is scored (a Float32 sum loses with every chunk). PD_PRECOMPUTED: a
    cell that breaks a rule of a caller's matrix (`sil_marks`) stores the
    constant 1 in that rule's flag, so the threads' order does not matter."""
    comptime R = PINNED_SUM_W // block_size
    var tid = Int(thread_idx.x)
    var n_rows = Int(n_rows_in)
    var n_cols = Int(n_cols_in)
    var n_labels = Int(n_labels_in)
    var chunks = chunk_count(n_rows)
    var row = linear_block_id()
    while row < n_rows:
        var row_cluster = Int(y.unsafe_load(row))
        var row_count = Int(cluster_counts.unsafe_load(row_cluster))
        var singleton = row_count == 1
        # fill_b_kernel (:35-64) and `thrust::fill(a, 0)` (:202), this row
        if tid == 0:
            a.unsafe_store(row, D64_ZERO)
            for c in range(n_labels):
                var cc = Int(cluster_counts.unsafe_load(c))
                var v = Float32(0.0)
                if c == row_cluster or cc == 0:
                    v = Float32(0.0) if singleton else _float32_max()
                b.unsafe_store(row * n_labels + c, dfrom_f32(v))
        comptime if METRIC == PD_PRECOMPUTED:
            var marks = Int32(0)
            for j in range(tid, n_rows, block_size):  # this thread's cells of the row
                marks |= sil_marks(sil_cell[METRIC](x, row, j, n_cols, p), j == row)
            if (marks & SIL_NEGATIVE) != 0:
                flags.unsafe_store(0, Int32(1))
            if (marks & SIL_DIAGONAL) != 0:
                flags.unsafe_store(1, Int32(1))
        # compute_chunked_a_b_kernel (:74-107): `if counts[y[i]] == 1 return`
        if not singleton:
            for chunk in range(chunks):
                var d = SIMD[DType.float32, R](0.0)
                var lab = SIMD[DType.int32, R](-1)
                comptime for r in range(R):
                    var j = chunk * PINNED_SUM_W + tid + r * block_size
                    if j < n_rows and j != row:
                        d[r] = sil_cell[METRIC](x, row, j, n_cols, p)
                        lab[r] = y.unsafe_load(j)
                for c in range(n_labels):
                    var cc = Int(cluster_counts.unsafe_load(c))
                    # `/ (col_cluster_counts - 1)` for the own cluster (:102),
                    # `/ col_cluster_counts` otherwise (:105)
                    var denom = Float32(cc - 1) if c == row_cluster else Float32(cc)
                    var vals = SIMD[DType.float32, R](0.0)
                    comptime for r in range(R):
                        if lab[r] == Int32(c):
                            vals[r] = ftz(d[r] / denom)
                    var part = virtual_block_sum[block_size](vals)
                    if tid == 0:
                        if c == row_cluster:
                            a.unsafe_store(row, dadd(a.unsafe_load(row), dfrom_f32(ftz(part))))
                        else:
                            var idx = row * n_labels + c
                            b.unsafe_store(idx, dadd(b.unsafe_load(idx), dfrom_f32(ftz(part))))
                            comptime if METRIC != PD_EUCLIDEAN:
                                if part != part:  # an undefined distance: the row's score is 0 (`sil_op` of a NaN)
                                    a.unsafe_store(row, D64_NAN)
        # reduce<min_op>(b[i, :], init MAX) (:248-260), then SilOp (:262-263)
        # IDENTITY_PATHS row 39: a POSITIONAL fold (strict `<`, ascending c,
        # first index wins), never a hardware `min`. Its candidates are
        # `FLT_MAX` (own / empty slot), `+0.0`, or a `+0.0`-seeded sum of
        # nonnegative terms: no `-0.0` (x + y is -0.0 only when both are),
        # no NaN (no `inf - inf` in an all-nonnegative sum), so the winner's
        # VALUE is the same whichever vendor runs it. silhouette_score.mojo's
        # header carries the proof.
        if tid == 0:
            var bmin = _float32_max()
            for c in range(n_labels):
                var v = ftz(dto_f32(b.unsafe_load(row * n_labels + c)))
                if v < bmin:
                    bmin = v
            scores.unsafe_store(row, sil_op(ftz(dto_f32(a.unsafe_load(row))), bmin))
        row += physical_block_count()


def silhouette_score(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut y: DeviceBuffer[DType.int32],
    n_labels: Int,
    mut scores: DeviceBuffer[DType.float32],
    chunk: Int,
    metric: Int,
    aux: Int = 0,
) raises -> Float64:
    """`batched::detail::silhouette_score(X, n_rows, n_cols, y, n_labels,
    scores, chunk, metric)` (:167-266) at the default launch. `scores`
    receives the per-sample coefficients (cuML's `silhouette_samples`).
    `aux`: the metric's number (metrics/silhouette_cells.mojo)."""
    return silhouette_score_launch[PINNED_SUM_TPB](
        ctx, x, n_rows, n_cols, y, n_labels, scores, chunk, metric, 0, aux
    )


def _launch_metric[block_size: Int, METRIC: Int](
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.int32],
    mut counts: DeviceBuffer[DType.int32], n_rows: Int, n_cols: Int, n_labels: Int, mut a: DeviceBuffer[DType.uint64],
    mut b: DeviceBuffer[DType.uint64], mut scores: DeviceBuffer[DType.float32], mut flags: DeviceBuffer[DType.int32],
    p: Float32, gx: Int, gy: Int,
) raises:
    ctx.enqueue_function[silhouette_metric_rows_kernel[block_size, METRIC]](
        x.unsafe_ptr(), y.unsafe_ptr(), counts.unsafe_ptr(), Int32(n_rows), Int32(n_cols), Int32(n_labels),
        a.unsafe_ptr(), b.unsafe_ptr(), scores.unsafe_ptr(), flags.unsafe_ptr(), p,
        grid_dim=(gx, gy, 1), block_dim=(block_size, 1, 1))


def _launch_by_metric[block_size: Int](
    metric: Int, ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.int32],
    mut counts: DeviceBuffer[DType.int32], n_rows: Int, n_cols: Int, n_labels: Int, mut a: DeviceBuffer[DType.uint64],
    mut b: DeviceBuffer[DType.uint64], mut scores: DeviceBuffer[DType.float32], mut flags: DeviceBuffer[DType.int32],
    p: Float32, gx: Int, gy: Int,
) raises:
    """The kernel of `metric`, chosen once per call: every word `sil_has_kernel` answers for but the default's. They are compiled
    at the library's block size alone: the block is no part of an answer, and the invariance gate proves it on the default
    metric's kernel, whose body is theirs."""
    comptime if block_size == PINNED_SUM_TPB:
        comptime for m in range(PD_PRECOMPUTED, PD_METRIC_COUNT):
            comptime if sil_has_kernel(m) and m != PD_EUCLIDEAN:
                if metric == m:
                    _launch_metric[block_size, m](ctx, x, y, counts, n_rows, n_cols, n_labels, a, b, scores, flags, p, gx, gy)
                    return
    raise Error("ValueError: silhouette_score: metric word " + String(metric) + " has no kernel of block size " + String(block_size))


def silhouette_score_launch[
    block_size: Int
](
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut y: DeviceBuffer[DType.int32],
    n_labels: Int,
    mut scores: DeviceBuffer[DType.float32],
    chunk: Int,
    metric: Int,
    grid_x_override: Int,
    aux: Int = 0,
) raises -> Float64:
    """The launch-parameterized form for the invariance gate (block size,
    and a 2-D grid of `grid_x_override` columns when nonzero)."""
    # ASSERT(n_labels >= 2 && n_labels <= (n_rows - 1)) (:178-179)
    if not (n_labels >= 2 and n_labels <= n_rows - 1):
        raise Error(
            "ValueError: silhouette_score: silhouette Score not defined for the given"
            " number of labels (n_labels="
            + String(n_labels)
            + ", n_rows="
            + String(n_rows)
            + ")"
        )
    if n_cols <= 0:
        raise Error("ValueError: silhouette_score: n_cols must be positive")
    if not sil_has_kernel(metric):
        raise Error("ValueError: silhouette_score: metric word " + String(metric) + " has no kernel")
    sil_check_shape(metric, n_rows, n_cols)
    if chunk < 1:
        raise Error(
            "ValueError: silhouette_score: chunk (cuML chunksize) must be >= 1, got "
            + String(chunk)
        )
    if len(scores) < n_rows:
        raise Error("ValueError: silhouette_score: scores holds fewer than n_rows floats")
    # get_cluster_counts (:109-124) -> countLabels
    var cluster_counts = ctx.enqueue_create_buffer[DType.int32](n_labels)
    comptime if IDN_SIL_NO_WAIT:
        # MOJOLEARN_IDN_SIL_NO_WAIT: `histogram`'s statements, no host wait
        var hist_grid = ceildiv(n_rows, HIST_TPB)
        if hist_grid < 1:
            hist_grid = 1
        ctx.enqueue_memset(cluster_counts, Int32(0))
        ctx.enqueue_function[gmem_hist_kernel](
            cluster_counts.unsafe_ptr(),
            y.unsafe_ptr(),
            Int32(n_rows),
            Int32(0),
            grid_dim=(hist_grid, 1, 1),
            block_dim=(HIST_TPB, 1, 1),
        )
    else:
        count_labels(ctx, y, cluster_counts, n_rows, n_labels)
    var a = ctx.enqueue_create_buffer[DType.uint64](n_rows)
    var b = ctx.enqueue_create_buffer[DType.uint64](n_rows * n_labels)
    var gx = n_rows if grid_x_override <= 0 else grid_x_override
    var gy = ceildiv(n_rows, gx)
    var flags = Optional[DeviceBuffer[DType.int32]]()  # the rules a precomputed matrix breaks (`_rows_body`)
    if metric == PD_EUCLIDEAN:
        ctx.enqueue_function[silhouette_rows_kernel[block_size]](
            x.unsafe_ptr(),
            y.unsafe_ptr(),
            cluster_counts.unsafe_ptr(),
            Int32(n_rows),
            Int32(n_cols),
            Int32(n_labels),
            a.unsafe_ptr(),
            b.unsafe_ptr(),
            scores.unsafe_ptr(),
            grid_dim=(gx, gy, 1),
            block_dim=(block_size, 1, 1),
        )
    else:
        var said = ctx.enqueue_create_buffer[DType.int32](SIL_FLAGS)
        ctx.enqueue_memset(said, Int32(0))
        var p = bitcast[DType.float32](UInt32(aux)) if metric == PD_MINKOWSKI else Float32(0.0)
        _launch_by_metric[block_size](metric, ctx, x, y, cluster_counts, n_rows, n_cols, n_labels, a, b, scores, said, p, gx, gy)
        flags = said^
    comptime if not IDN_SIL_NO_WAIT:
        ctx.synchronize()
    # `thrust::reduce(a_ptr, a_ptr + n_rows, 0) / n_rows` (:265): the
    # samples' scores summed in binary64 over one tree of the number of rows
    # (metrics/regression_sums.mojo, the host column's too), then the host's
    # one division.
    var mean: Float64
    comptime if METRIC_SUMS_FLOAT32:
        # the old arm: the Float32 tree of DEVIATION 653
        var chunks = chunk_count(n_rows)
        var sgx = chunks if grid_x_override <= 0 else grid_x_override
        var sgy = ceildiv(chunks, sgx)
        var partials = ctx.enqueue_create_buffer[DType.float32](chunks)
        ctx.enqueue_function[sum_chunks_kernel[block_size]](
            scores.unsafe_ptr(),
            Int32(n_rows),
            partials.unsafe_ptr(),
            grid_dim=(sgx, sgy, 1),
            block_dim=(block_size, 1, 1),
        )
        mean = Float64(ftz(device_fold_partials(ctx, partials, chunks) / Float32(n_rows)))
        _ = partials^
    else:
        mean = regression_mean(value_sum64[block_size](ctx, scores, n_rows, max(grid_x_override, 0)), Float64(n_rows), False)
    if metric == PD_PRECOMPUTED and aux != SIL_OURS:
        var said = download_i32(ctx, flags.value(), SIL_FLAGS)
        sil_check_said((SIL_NEGATIVE if said[0] != 0 else Int32(0)) | (SIL_DIAGONAL if said[1] != 0 else Int32(0)))
    _ = flags^
    _ = a^
    _ = b^
    _ = cluster_counts^
    return mean

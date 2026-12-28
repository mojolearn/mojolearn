# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT `cpp/include/raft/stats/detail/scores.cuh` (ebf9268): `accuracy_score`
(:84-101), and the chunk sum of its `mean` that the batched silhouette takes.
`r2_score` and the regression errors are metrics/impl/regression_errors.mojo.
`regression_metrics` (:146-206, mean/median absolute error) is NOT implemented
(NOT_IMPLEMENTED.tsv).

accuracy_score, THEIRS (:90-100):

    eltwiseSub(diffs, predictions, ref_predictions, n)
    correctly_predicted = thrust::count(diffs, diffs + n, 0)
    return correctly_predicted * 1.0f / n

An INTEGER count and ONE float division. Ours fuses the subtraction and the
count into one kernel -- `diffs[i] == 0` is `predictions[i] == ref[i]`, and
a materialized difference array is a RAFT convenience, not arithmetic --
and lands the count through an integer atomic (order-free; contingency_
matrix.mojo's header). The division is binary64, on the host, as
scikit-learn's: `accuracy_score(y_true, y_pred) = mean(y_true == y_pred)`;
RAFT's Float32 division rounds the count itself above 2^24 rows.

`accuracy_score` with `n == 0` is `0 / 0` in theirs; ours REFUSES `n <= 0`
by name (a NaN must not reach the recorded scalar, IDENTITY_PATHS row 39,
and there is no accuracy of nothing to report).
"""

from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext

from metrics.checks.pinned_sum import (
    PINNED_SUM_W,
    chunk_count,
    linear_block_id,
    physical_block_count,
    virtual_block_sum,
)
from checks.numerics import ftz


#: `N_THREADS 512` (:26) is the file's elementwise width. SCHEDULING.
comptime SCORES_TPB = 512


# ===========================================================================
# accuracy_score
# ===========================================================================


def count_equal_kernel(
    predictions: MutPointer[Int32, MutAnyOrigin],
    ref_predictions: MutPointer[Int32, MutAnyOrigin],
    n: Int32,
    counter: MutPointer[Int32, MutAnyOrigin],
):
    """`eltwiseSub` + `thrust::count(== 0)` fused: one integer atomic per
    agreeing sample."""
    var i = Int(thread_idx.x) + Int(block_dim.x) * Int(block_idx.x)
    if i < Int(n):
        if predictions.unsafe_load(i) == ref_predictions.unsafe_load(i):
            _ = Atomic.fetch_add(counter.unsafe_offset(0), Int32(1))


def accuracy_score(
    ctx: DeviceContext,
    mut predictions: DeviceBuffer[DType.int32],
    mut ref_predictions: DeviceBuffer[DType.int32],
    n: Int,
) raises -> Float64:
    """`accuracy_score(predictions, ref_predictions, n, stream)` (:84-101)."""
    if n <= 0:
        raise Error(
            "ValueError: accuracy_score: n must be positive, got "
            + String(n)
            + " (0 / 0 is refused by name)"
        )
    return Float64(count_correct(ctx, predictions, ref_predictions, n)) / Float64(n)


def count_correct(
    ctx: DeviceContext,
    mut predictions: DeviceBuffer[DType.int32],
    mut ref_predictions: DeviceBuffer[DType.int32],
    n: Int,
) raises -> Int:
    """The integer half, exposed so the check can gate it EXACTLY."""
    var counter = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(counter, Int32(0))
    var grid = ceildiv(n, SCORES_TPB)
    if grid < 1:
        grid = 1
    ctx.enqueue_function[count_equal_kernel](
        predictions.unsafe_ptr(),
        ref_predictions.unsafe_ptr(),
        Int32(n),
        counter.unsafe_ptr(),
        grid_dim=(grid, 1, 1),
        block_dim=(SCORES_TPB, 1, 1),
    )
    var h = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=counter)
    ctx.synchronize()
    var c = Int(h.unsafe_ptr().unsafe_load(0))
    _ = h^
    _ = counter^
    return c


# ===========================================================================
# stats::mean's chunk sum (the batched silhouette's)
# ===========================================================================


def sum_chunks_kernel[
    block_size: Int
](
    y: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    partials: MutPointer[Float32, MutAnyOrigin],
):
    """`stats::mean`'s sum: `partials[chunk] = tree(y[chunk*W : chunk*W+W])`.
    A physical block serves chunks `linear_block_id(), += physical_block_
    count()` so any grid shape covers `chunk_count(n)` chunks in the same
    tree."""
    comptime R = PINNED_SUM_W // block_size
    var tid = Int(thread_idx.x)
    var chunks = chunk_count(Int(n))
    var chunk = linear_block_id()
    while chunk < chunks:
        var vals = SIMD[DType.float32, R](0.0)
        comptime for r in range(R):
            var i = chunk * PINNED_SUM_W + tid + r * block_size
            if i < Int(n):
                vals[r] = y.unsafe_load(i)
        var total = virtual_block_sum[block_size](vals)
        if tid == 0:
            partials.unsafe_store(chunk, ftz(total))
        chunk += physical_block_count()

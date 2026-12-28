# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn.
"""The kernels of the default regression metrics (r2_score, weighted or not, mean_squared_error, mean_absolute_error,
root_mean_squared_error) over Float32 rows on the device.

The terms and the tree of additions are metrics/regression_sums.mojo's, the host column's too: Float32 terms, sums in
binary64 (core/d64_words.mojo: the double unit on NVIDIA and AMD, correctly rounded integer arithmetic on an Apple GPU),
one tree of the number of rows. One block of threads folds a chunk's slab by halving, whatever its size; the chunks'
totals fold on the device level by level. One binary64 comes home a sum, and the quotient and the root are the host's,
the same on every column. R^2's errors and spread are one pass over the rows.

A residual or a square past Float32's range is infinite and so is the mean."""
from max.gpu import thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.math import ceildiv
from std.memory import stack_allocation
from core.d64_words import D64, dadd, dv
from metrics.checks.pinned_sum import (
    PINNED_SUM_TPB, PINNED_SUM_W, chunk_count, fold_scratch_len, linear_block_id, physical_block_count,
)
from metrics.regression_sums import (
    SLAB_W, SUM_ABSOLUTE, SUM_SQUARED, SUM_VALUES, r2_ratio, regression_centre, regression_mean, regression_term,
    regression_weighed,
)

comptime _F32 = MutPointer[Float32, MutAnyOrigin]
comptime _D64 = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def slab_sum64[block_size: Int](values: SIMD[DType.uint64, PINNED_SUM_W // block_size]) -> D64:
    """`virtual_block_sum` (metrics/checks/pinned_sum.mojo) over binary64 words: every thread of the block calls it with
    the words of slots tid + r * block_size; thread 0's return is the chunk's total."""
    comptime R = PINNED_SUM_W // block_size
    comptime assert R * block_size == PINNED_SUM_W and SLAB_W == PINNED_SUM_W, "slab_sum64: block_size must divide the slab"
    var tid = Int(thread_idx.x)
    var slab = stack_allocation[PINNED_SUM_W, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    comptime for r in range(R):
        slab[unsafe_offset = tid + r * block_size] = values[r]
    barrier()
    var step = PINNED_SUM_W // 2
    while step > 0:
        var t = tid
        while t < step:
            slab[unsafe_offset = t] = dadd(slab[unsafe_offset = t], slab[unsafe_offset = t + step])
            t += block_size
        barrier()
        step //= 2
    var total = slab[unsafe_offset = 0]
    barrier()
    return total


def fold_level64_kernel[block_size: Int](src: _D64, m: Int32, dst: _D64):
    """One level above the chunks: block c folds src[c * W, (c + 1) * W) (0.0 past m) into dst[c]."""
    comptime R = PINNED_SUM_W // block_size
    var tid = Int(thread_idx.x)
    var chunk = linear_block_id()
    while chunk < chunk_count(Int(m)):
        var values = SIMD[DType.uint64, R](0)
        comptime for r in range(R):
            var i = chunk * PINNED_SUM_W + tid + r * block_size
            if i < Int(m):
                values[r] = src.unsafe_load(i)
        var total = slab_sum64[block_size](values)
        if tid == 0:
            dst.unsafe_store(chunk, total)
        chunk += physical_block_count()


def fold_total64(ctx: DeviceContext, mut partials: DeviceBuffer[DType.uint64], chunks: Int) raises -> Float64:
    """The chunks' totals folded on the device level by level, then the one total read home."""
    var s0 = ctx.enqueue_create_buffer[DType.uint64](fold_scratch_len(chunks))
    var s1 = ctx.enqueue_create_buffer[DType.uint64](fold_scratch_len(chunks))
    var src = rebind[_D64](partials.unsafe_ptr())
    var p0 = rebind[_D64](s0.unsafe_ptr())
    var p1 = rebind[_D64](s1.unsafe_ptr())
    var m = chunks
    var flip = False
    while True:  # driver-loop: over the tree's levels
        var fewer = chunk_count(m)
        var dst = p1 if flip else p0
        ctx.enqueue_function[fold_level64_kernel[PINNED_SUM_TPB]](
            src, Int32(m), dst, grid_dim=fewer, block_dim=PINNED_SUM_TPB,
        )
        if fewer == 1:
            break
        src = dst
        m = fewer
        flip = not flip
    var home = ctx.enqueue_create_host_buffer[DType.uint64](1)
    var head = s0.create_sub_buffer[DType.uint64](0, 1)
    if flip:
        head = s1.create_sub_buffer[DType.uint64](0, 1)
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=head)
    ctx.synchronize()
    var total = dv(home.unsafe_ptr()[unsafe_offset=0])
    _ = head^
    _ = home^
    _ = s0^
    _ = s1^
    return total


def term_chunks_kernel[KIND: Int, CENTRED: Bool, WEIGHTED: Bool, block_size: Int](
    a: _F32, b: _F32, w: _F32, n: Int32, centre: Float32, errors: _D64, spreads: _D64,
):
    """Each chunk's total of the rows' terms of `a` against `b` in `errors` and, CENTRED, of their squares about `centre` in
    `spreads`; WEIGHTED: each term times its row's weight. An operand the kind does not read is not touched."""
    comptime R = PINNED_SUM_W // block_size
    var tid = Int(thread_idx.x)
    var chunk = linear_block_id()
    while chunk < chunk_count(Int(n)):
        var first = SIMD[DType.uint64, R](0)
        var second = SIMD[DType.uint64, R](0)
        comptime for r in range(R):
            var i = chunk * PINNED_SUM_W + tid + r * block_size
            if i < Int(n):
                var value = a.unsafe_load(i)
                var other = centre
                comptime if KIND != SUM_VALUES:
                    other = b.unsafe_load(i)
                var term = regression_term[KIND](value, other)
                comptime if WEIGHTED:
                    term = regression_weighed(term, w.unsafe_load(i))
                first[r] = term
                comptime if CENTRED:
                    var about = regression_term[SUM_SQUARED](value, centre)
                    comptime if WEIGHTED:
                        about = regression_weighed(about, w.unsafe_load(i))
                    second[r] = about
        var total = slab_sum64[block_size](first)
        if tid == 0:
            errors.unsafe_store(chunk, total)
        comptime if CENTRED:
            var spread = slab_sum64[block_size](second)
            if tid == 0:
                spreads.unsafe_store(chunk, spread)
        chunk += physical_block_count()


@always_inline
def _at(mut rows: DeviceBuffer[DType.float32]) -> _F32:
    """The rows' device address; the caller keeps the buffer past the launch that reads it."""
    return rebind[_F32](rows.unsafe_ptr())


def _sums[KIND: Int, CENTRED: Bool, WEIGHTED: Bool, block_size: Int](
    ctx: DeviceContext, a: _F32, b: _F32, w: _F32, n: Int, centre: Float32, gx: Int,
) raises -> Tuple[Float64, Float64]:
    """The sum of `term_chunks_kernel`'s errors and, CENTRED, of its spreads (else 0.0). The caller keeps the operands. One
    block a chunk, or a grid of `gx` columns (the launch-invariance check's)."""
    var chunks = chunk_count(n)
    var errors = ctx.enqueue_create_buffer[DType.uint64](chunks)
    var spreads = ctx.enqueue_create_buffer[DType.uint64](chunks if CENTRED else 1)
    var columns = gx if gx > 0 else chunks
    ctx.enqueue_function[term_chunks_kernel[KIND, CENTRED, WEIGHTED, block_size]](
        a, b, w, Int32(n), centre, errors.unsafe_ptr(), spreads.unsafe_ptr(),
        grid_dim=(columns, ceildiv(chunks, columns), 1), block_dim=(block_size, 1, 1),
    )
    var first = fold_total64(ctx, errors, chunks)
    var second = Float64(0.0)
    comptime if CENTRED:
        second = fold_total64(ctx, spreads, chunks)
    _ = errors^
    _ = spreads^
    return (first, second)


def value_sum64[block_size: Int](ctx: DeviceContext, mut rows: DeviceBuffer[DType.float32], n: Int, gx: Int = 0) raises -> Float64:
    """The sum of n Float32 rows (n at least 1): silhouette_score's over its samples' scores."""
    var none = ctx.enqueue_create_buffer[DType.float32](1)
    var other = ctx.enqueue_create_buffer[DType.float32](1)
    var got = _sums[SUM_VALUES, False, False, block_size](ctx, _at(rows), _at(other), _at(none), n, Float32(0.0), gx)
    _ = none^
    _ = other^
    return got[0]


def regression_error[absolute: Bool = False, root: Bool = False, block_size: Int = 256](
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut prediction: DeviceBuffer[DType.float32],
    n: Int,
    gx: Int = 0,
) raises -> Float64:
    """mean_squared_error, mean_absolute_error (`absolute`) or root_mean_squared_error (`root`) of n rows."""
    comptime assert not (absolute and root), "root MAE is not a regression metric"
    if n <= 0 or n > 2147483647 or n > len(y) or n > len(prediction):
        raise Error("ValueError: regression_error: invalid input length")
    var none = ctx.enqueue_create_buffer[DType.float32](1)
    var got = _sums[SUM_ABSOLUTE if absolute else SUM_SQUARED, False, False, block_size](
        ctx, _at(y), _at(prediction), _at(none), n, Float32(0.0), gx,
    )
    _ = none^
    return regression_mean(got[0], Float64(n), root)


def r2_score_parts[block_size: Int](
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut y_hat: DeviceBuffer[DType.float32],
    n: Int,
    gx: Int = 0,
) raises -> Tuple[Float32, Float64, Float64, Float64]:
    """(the targets' mean, the sum of squared errors, the spread about that mean, R^2)."""
    if n <= 0 or n > 2147483647:
        raise Error("ValueError: r2_score: n must be in [1, 2^31 - 1], got " + String(n))
    var none = ctx.enqueue_create_buffer[DType.float32](1)
    var other = ctx.enqueue_create_buffer[DType.float32](1)
    var total = _sums[SUM_VALUES, False, False, block_size](
        ctx, _at(y), _at(other), _at(none), n, Float32(0.0), gx,
    )
    var centre = regression_centre(total[0], Float64(n))
    var got = _sums[SUM_SQUARED, True, False, block_size](
        ctx, _at(y), _at(y_hat), _at(none), n, centre, gx,
    )
    _ = none^
    _ = other^
    return (centre, got[0], got[1], r2_ratio(got[0], got[1]))


def r2_score(
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut y_hat: DeviceBuffer[DType.float32],
    n: Int,
) raises -> Float64:
    """scikit-learn's `r2_score` of one output with `force_finite=True`."""
    return r2_score_parts[PINNED_SUM_TPB](ctx, y, y_hat, n)[3]


def weighted_r2_score(
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut y_hat: DeviceBuffer[DType.float32],
    mut w: DeviceBuffer[DType.float32],
    n: Int,
) raises -> Float64:
    """`r2_score` with `sample_weight`."""
    if n <= 0 or n > 2147483647:
        raise Error("ValueError: weighted r2_score: n must be in [1, 2^31 - 1], got " + String(n))
    var none = ctx.enqueue_create_buffer[DType.float32](1)
    var other = ctx.enqueue_create_buffer[DType.float32](1)
    var over = _sums[SUM_VALUES, False, False, PINNED_SUM_TPB](
        ctx, _at(w), _at(other), _at(none), n, Float32(0.0), 0,
    )[0]
    if not over > 0.0:
        raise Error("ValueError: weighted r2_score: the weights must have positive total")
    var total = _sums[SUM_VALUES, False, True, PINNED_SUM_TPB](
        ctx, _at(y), _at(other), _at(w), n, Float32(0.0), 0,
    )[0]
    var got = _sums[SUM_SQUARED, True, True, PINNED_SUM_TPB](
        ctx, _at(y), _at(y_hat), _at(w), n, regression_centre(total, over), 0,
    )
    _ = none^
    _ = other^
    return r2_ratio(got[0], got[1])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""XG_RESIDENT_OOB's curve (lane w520-s4a; gbdt/gb_oob_body.mojo). The staged raw predictions lie on the device, where
the fitted model made them (gbdt/resident_model.mojo `oob_curve`; audit w1072a: they came home and went up again); y and
the weights go up once; each stage's subsample is the fit's own launch (gbdt/gpu_util/kernel/bootstrap.mojo
`launch_bootstrap`, Bernoulli, over a plane of ones, the seed buffer `create_bootstrap_seeds` made from the fit's seed
carried from stage to stage: the plane holds the stage's in-bag flags); each stage's terms by `gb_oob_term`, their
weighted sums exact (xtrees/oob.mojo's limb kernels); the stages + 1 means come down once. gbdt/gb_oob_host.mojo
is the host column."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_fill
from core.soft_f64 import sf64_mul, sf64_from_f32
from xtrees.exact_oob_sum import E64_LIMBS, E64_FLAGS, e64_add
from xtrees.oob import E64_THREADS, limb_reduce_kernel, round_kernel
from gbdt.gpu_util.kernel.bootstrap import (
    create_bootstrap_seeds, launch_bootstrap, bootstrap_grid_blocks, BOOTSTRAP_KERNEL_BERNOULLI,
)
from gbdt.gb_oob_body import (
    GB_OOB_HUBER, GB_OOB_HUBER_FIRST, gb_oob_carry, gb_oob_mean, gb_oob_place, gb_oob_residual, gb_oob_term,
)
from gbdt.metrics.optimal_const_device import BfaScratch, percentile_lower_device

comptime _TPB = 256


def _gb_oob_stage_kernel(staged: MutPointer[Float32, MutAnyOrigin], y: MutPointer[Float32, MutAnyOrigin],
                         w: MutPointer[Float32, MutAnyOrigin], inbag: MutPointer[Float32, MutAnyOrigin],
                         part_l: MutPointer[Int64, MutAnyOrigin], part_w: MutPointer[Int64, MutAnyOrigin],
                         flags: MutPointer[Int32, MutAnyOrigin], n: Int32, first: Int64, step: Int32, dim: Int32,
                         loss: Int32, alpha: UInt64, has_w: Int32):
    """Thread t's limb rows over rows t, t + E64_THREADS, ... out of the stage's bag, its scores at `gb_oob_place`'s
    `first` and `step`: sum w * term and sum w (the host column's `_stage_mean`, word for word)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= E64_THREADS:
        return
    var lo = part_l.unsafe_offset(t * E64_LIMBS)
    var lw = part_w.unsafe_offset(t * E64_LIMBS)
    for k in range(E64_LIMBS):
        lo.unsafe_store(k, Int64(0))
        lw.unsafe_store(k, Int64(0))
    var i = t
    while i < Int(n):
        if inbag.unsafe_load(i) == Float32(0.0):
            var wi = w.unsafe_load(i) if has_w != Int32(0) else Float32(1.0)
            if wi > Float32(0.0):
                var raw = staged.unsafe_offset((Int(first) + i * Int(step)) * Int(dim))
                var term = gb_oob_term(Int(loss), alpha, y.unsafe_load(i), raw, Int(dim))
                var wv = sf64_from_f32(wi)
                e64_add(lo, sf64_mul(wv, term), flags)
                e64_add(lw, wv, flags)
        i += E64_THREADS


def _gb_oob_residual_kernel(staged: MutPointer[Float32, MutAnyOrigin], y: MutPointer[Float32, MutAnyOrigin],
                            residuals: MutPointer[Float32, MutAnyOrigin], n: Int32, first: Int64, step: Int32):
    """(audit w1049a) Every row's absolute residual at the scores a Huber fit's stage started from
    (`gb_oob_residual`), what its threshold is a percentile of. One row a thread."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        residuals.unsafe_store(i, gb_oob_residual(staged, y.unsafe_load(i), i, Int(first), Int(step)))


def gb_oob_curve_device(ctx: DeviceContext, mut d_staged: DeviceBuffer[DType.float32], y: Int, w: Int, n: Int,
                        stages: Int, dim: Int, seed: UInt64, loss: Int, subsample: Float32, alpha: UInt64, dst: Int,
                        initial_step: Int) raises:
    """`gb_oob_curve_host` on the device: `dst` the stages + 1 float64 means. `d_staged`, a buffer of `ctx`: the stages'
    n x stages x dim raw scores and the initial prediction's behind them, one for every row or (`initial_step` 1) each
    row's own. Waits for its own work: past it the caller may release `d_staged`."""
    var d_y = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var d_w = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var d_bag = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var d_mags = ctx.enqueue_create_buffer[DType.float32](2 * bootstrap_grid_blocks(n))
    var seeds = create_bootstrap_seeds(ctx, seed)
    var part_l = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
    var part_w = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
    var tot_l = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
    var tot_w = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
    var flags = ctx.enqueue_create_buffer[DType.int32](E64_FLAGS)
    var words = ctx.enqueue_create_buffer[DType.uint64](2 * (stages + 1))
    flags.enqueue_fill(Int32(0))
    fold_x_fill(ctx, d_y, y, n)  # (lane w1090d: a host address, or the fit's targets in a slot)
    if w != 0:
        ctx.enqueue_copy(dst_buf=d_w, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=w))
    # a Huber fit's residuals and its quantile's work lists (one word and none for any other loss)
    var huber = loss == GB_OOB_HUBER
    var residuals = ctx.enqueue_create_buffer[DType.float32](n if huber else 1)
    var quantile_ws = List[BfaScratch]()
    if huber:
        quantile_ws.append(BfaScratch(ctx, n))
    var grid = E64_THREADS // _TPB
    for s in range(stages):  # driver-loop: over the stages (each draw continues the previous stage's seeds)
        d_bag.enqueue_fill(Float32(1.0))
        launch_bootstrap(ctx, BOOTSTRAP_KERNEL_BERNOULLI, seeds, d_bag, n, subsample, d_mags, False, 1)
        var own = alpha  # the loss's parameter of this stage: a Huber fit's own threshold, one read a stage
        if huber:
            var before = gb_oob_place(n, stages, s - 1, initial_step)
            ctx.enqueue_function[_gb_oob_residual_kernel](d_staged.unsafe_ptr(), d_y.unsafe_ptr(),
                residuals.unsafe_ptr(), Int32(n), Int64(before[0]), Int32(before[1]), grid_dim=(n + _TPB - 1) // _TPB,
                block_dim=_TPB)
            own = sf64_from_f32(percentile_lower_device(ctx, quantile_ws[0], residuals, d_w, w != 0, n,
                bitcast[DType.float64](alpha)))
        var first = -1 if s == 0 else s
        for which in range(first, s + 1):  # small-loop(stage 0 also scores the initial prediction)
            var place = gb_oob_place(n, stages, which, initial_step)
            ctx.enqueue_function[_gb_oob_stage_kernel](d_staged.unsafe_ptr(), d_y.unsafe_ptr(), d_w.unsafe_ptr(),
                d_bag.unsafe_ptr(), part_l.unsafe_ptr(), part_w.unsafe_ptr(), flags.unsafe_ptr(), Int32(n),
                Int64(place[0]), Int32(place[1]), Int32(dim), Int32(loss), GB_OOB_HUBER_FIRST if huber and which < 0 else own,
                Int32(1) if w != 0 else Int32(0), grid_dim=grid, block_dim=_TPB)
            ctx.enqueue_function[limb_reduce_kernel](part_l.unsafe_ptr(), tot_l.unsafe_ptr(), grid_dim=1,
                block_dim=E64_LIMBS)
            ctx.enqueue_function[limb_reduce_kernel](part_w.unsafe_ptr(), tot_w.unsafe_ptr(), grid_dim=1,
                block_dim=E64_LIMBS)
            var slot = 2 * (which + 1)
            ctx.enqueue_function[round_kernel](tot_l.unsafe_ptr(), words.unsafe_ptr(), Int64(slot), flags.unsafe_ptr(),
                grid_dim=1, block_dim=1)
            ctx.enqueue_function[round_kernel](tot_w.unsafe_ptr(), words.unsafe_ptr(), Int64(slot + 1),
                flags.unsafe_ptr(), grid_dim=1, block_dim=1)
    var h_words = List[UInt64](length=2 * (stages + 1), fill=UInt64(0))
    var h_flags = List[Int32](length=E64_FLAGS, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=h_words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=words)
    ctx.enqueue_copy(dst_ptr=h_flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=flags)
    ctx.synchronize()
    if h_flags[0] != 0 or h_flags[1] != 0:
        raise Error("ValueError: the out-of-bag loss is not finite")
    var op = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=dst)
    for k in range(stages + 1):  # small-loop(the curve's words: one division each)
        op[unsafe_offset=k] = gb_oob_mean(h_words[2 * k], h_words[2 * k + 1])
    gb_oob_carry(op, stages + 1)
    _ = residuals^
    _ = quantile_ws^
    _ = d_y^
    _ = d_w^
    _ = d_bag^
    _ = d_mags^
    _ = seeds^
    _ = part_l^
    _ = part_w^
    _ = tot_l^
    _ = tot_w^
    _ = flags^
    _ = words^

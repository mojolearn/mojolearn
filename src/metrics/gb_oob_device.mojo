# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MR_GB_OOB on the device (lane w520-s4a): metrics/gb_oob_body.mojo's curve. The staged raw predictions, y and the
weights go up once; each stage's subsample is the fit's own launch (gbdt/gpu_util/kernel/bootstrap.mojo
`launch_bootstrap`, Bernoulli, over a plane of ones, the seed buffer `create_bootstrap_seeds` made from the fit's seed
carried from stage to stage: the plane holds the stage's in-bag flags); each stage's terms by `gb_oob_term`, their
weighted sums exact (xtrees/oob.mojo's limb kernels); the stages + 1 means come down once. metrics/gb_oob_host.mojo
is the host column."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from core.soft_f64 import sf64_div, sf64_mul, sf64_from_f32
from xtrees.exact_oob_sum import E64_LIMBS, E64_FLAGS, e64_add
from xtrees.oob import E64_THREADS, limb_reduce_kernel, round_kernel
from gbdt.gpu_util.kernel.bootstrap import (
    create_bootstrap_seeds, launch_bootstrap, bootstrap_grid_blocks, BOOTSTRAP_KERNEL_BERNOULLI,
)
from metrics.gb_oob_body import gb_oob_term

comptime _TPB = 256


def _gb_oob_stage_kernel(staged: MutPointer[Float32, MutAnyOrigin], y: MutPointer[Float32, MutAnyOrigin],
                         w: MutPointer[Float32, MutAnyOrigin], inbag: MutPointer[Float32, MutAnyOrigin],
                         part_l: MutPointer[Int64, MutAnyOrigin], part_w: MutPointer[Int64, MutAnyOrigin],
                         flags: MutPointer[Int32, MutAnyOrigin], n: Int32, stages: Int32, dim: Int32, stage: Int32,
                         loss: Int32, alpha: UInt64, baseline: Float32, has_w: Int32):
    """Thread t's limb rows over rows t, t + E64_THREADS, ... out of the stage's bag (`stage` -1: the initial
    prediction): sum w * term and sum w (the host column's `_stage_mean`, word for word)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= E64_THREADS:
        return
    var lo = part_l + t * E64_LIMBS
    var lw = part_w + t * E64_LIMBS
    for k in range(E64_LIMBS):
        lo.unsafe_store(k, Int64(0))
        lw.unsafe_store(k, Int64(0))
    var initial = stage < Int32(0)
    var i = t
    while i < Int(n):
        if inbag.unsafe_load(i) == Float32(0.0):
            var wi = w.unsafe_load(i) if has_w != Int32(0) else Float32(1.0)
            if wi > Float32(0.0):
                var raw = staged + ((i * Int(stages) + (0 if initial else Int(stage))) * Int(dim))
                var term = gb_oob_term(Int(loss), alpha, y.unsafe_load(i), raw, Int(dim), baseline, initial)
                var wv = sf64_from_f32(wi)
                e64_add(lo, sf64_mul(wv, term), flags)
                e64_add(lw, wv, flags)
        i += E64_THREADS


def gb_oob_curve_device(staged: Int, y: Int, w: Int, n: Int, stages: Int, dim: Int, seed: UInt64, loss: Int,
                        subsample: Float32, alpha: UInt64, baseline: Float32, dst: Int) raises:
    """`gb_oob_curve_host` on the device: `out` the stages + 1 float64 means."""
    var ctx = process_ctx["MojolearnMetricsGbOobV1"]()
    var d_staged = ctx.enqueue_create_buffer[DType.float32](max(n * stages * dim, 1))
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
    ctx.enqueue_copy(dst_buf=d_staged, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=staged))
    ctx.enqueue_copy(dst_buf=d_y, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y))
    if w != 0:
        ctx.enqueue_copy(dst_buf=d_w, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=w))
    var grid = E64_THREADS // _TPB
    for s in range(stages):  # driver-loop: over the stages (each draw continues the previous stage's seeds)
        d_bag.enqueue_fill(Float32(1.0))
        launch_bootstrap(ctx, BOOTSTRAP_KERNEL_BERNOULLI, seeds, d_bag, n, subsample, d_mags, False, 1)
        var first = -1 if s == 0 else s
        for which in range(first, s + 1):  # small-loop(stage 0 also scores the initial prediction)
            ctx.enqueue_function[_gb_oob_stage_kernel](d_staged.unsafe_ptr(), d_y.unsafe_ptr(), d_w.unsafe_ptr(),
                d_bag.unsafe_ptr(), part_l.unsafe_ptr(), part_w.unsafe_ptr(), flags.unsafe_ptr(), Int32(n),
                Int32(stages), Int32(dim), Int32(which), Int32(loss), alpha, baseline,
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
        if h_words[2 * k + 1] == UInt64(0):
            raise Error("ValueError: a stage left no row out of its subsample, so it has no out-of-bag loss")
        op[k] = sf64_div(h_words[2 * k], h_words[2 * k + 1])
    _ = d_staged^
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

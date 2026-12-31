# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Image registration and transforms on the device (lane nf-medimg, 2026-12-01): the launches of the table's
operations 9 to 13 (medimg/plan.mojo). Every voxel's arithmetic is a body of medimg/reg_body.mojo (which calls the
image family's gather and correlate bodies), the same body the host column (medimg/host/reg_host.mojo) calls; the
step algebra is medimg/reg_finish.mojo on the host for both columns.

  pyramid       per level, the image family's zoom operation (image/resample_device.mojo `image_zoom_device`: the
                Gaussian, then the linear gather) makes the fixed and the moving level images from the two images,
                uploaded once (or read where they are lent); a level's images never leave the device
  register      per step, one thread per fixed voxel maps its coordinate; one block per chunk adds the voxels'
                sums lane by lane and folds the lanes in the fixed tree; one thread per sum folds the chunks; the
                host reads the 2 + R (or 6 + 3 R) sums and moves the parameters (a driver loop over the fixed
                schedule: levels times iterations, the survival Cox model's form)
  demons        per iteration, one thread per voxel maps, updates and writes the field; then one thread per voxel
                per (plane, axis) for the Gaussian; nothing is read back until the end
  affine, warp, compose   one thread per output voxel maps, one thread per output voxel gathers
Module state: the binding's DeviceContext slot (medimg/seg_device.mojo `MI_CTX_SLOT`).
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.device_lent import answer_words, device_view
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_f32_list
from core.hostptr import f32_ptr
from image.resample_body import (
    ImgF32Ptr, ImgI32Ptr, IMG_MODE_NEAREST, IMG_FMODE_NEAREST, img_add, img_gather_point, img_correlate_point,
)
from image.resample_device import image_gather_at_device, image_zoom_device, img_there, img_up
from medimg.body import MiF32Ptr, MiI32Ptr, MI_TPB, mi_tree_add
from medimg.reg_body import (
    MI_REG_MAX_TERMS, MI_REG_TPB, MI_REG_CHUNK, RC_LEN, mi_reg_terms, mi_affine_coord_point, mi_field_coord_point,
    mi_grad_point, mi_reg_lane, mi_demons_point, mi_compose_point,
)
from medimg.reg_finish import (
    mi_param_count, mi_transform_matrix, mi_level_coef, mi_metric_grad, mi_linear_scale, mi_param_step,
    mi_scipy_pair,
)
from medimg.reg_plan import (
    MiSmoothing,
    mi_real_dims, mi_pad_front, mi_count, mi_level_dims, mi_zoom_words, mi_gather_stage, mi_map_words,
)
from medimg.plan import (
    GR_RANK, GR_FIX, GR_MOV, GR_TRANSFORM, GR_METRIC, GR_LEVELS, GR_ITERATIONS, GR_SHRINK, GF_LR, GF_SIGMA,
    RA_FIXED, RA_MOVING, RA_INIT, RA_RESULT, RA_VALUES, RA_HISTORY,
    DW_RANK, DW_DIMS, DW_ITERATIONS, DW_HAS_INIT, AW_RANK, AW_IN, AW_OUT, AW_ORDER, AW_MODE, AF_CVAL,
    AW_PREFILTER, CW_RANK, CW_DIMS, mi_check_dims,
)
from medimg.seg_device import MI_CTX_SLOT, _MI_POOL, mi_land_f32


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), MI_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def mi_grad_kernel(src: MiF32Ptr, dst: MiF32Ptr, n_in: Int32, rank_in: Int32, d0_in: Int32, d1_in: Int32,
                   d2_in: Int32):
    """dst[r n + t]: the derivative along real axis r at voxel t (medimg/reg_body.mojo `mi_grad_point`)."""
    var t = _gid()
    var n = Int(n_in)
    if t >= n:
        return
    var rank = Int(rank_in)
    for r in range(rank):  # small-loop(rank <= 3)
        dst[unsafe_offset=r * n + t] = mi_grad_point(src, t, r, rank, Int(d0_in), Int(d1_in), Int(d2_in))


def mi_affine_coef_kernel(words: MiF32Ptr, coef: MiF32Ptr, rank_in: Int32):
    """affine_transform's matrix and offset, `words`, in the places of a coefficient table (`medimg_affine_device`)."""
    if _gid() != 0:
        return
    var rank = Int(rank_in)
    for i in range(rank):  # small-loop(rank <= 3)
        for j in range(rank):  # small-loop(rank <= 3)
            coef[unsafe_offset=3 * i + j] = words[unsafe_offset=i * rank + j]
        coef[unsafe_offset=9 + i] = words[unsafe_offset=rank * rank + i]


def mi_affine_coords_kernel(coef: MiF32Ptr, coords: MiF32Ptr, n_in: Int32, rank_in: Int32, d0_in: Int32,
                            d1_in: Int32, d2_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    mi_affine_coord_point(coef, coords, t, Int(n_in), Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in))


def mi_field_coords_kernel(field: MiF32Ptr, coords: MiF32Ptr, n_in: Int32, rank_in: Int32, d0_in: Int32,
                           d1_in: Int32, d2_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    mi_field_coord_point(field, coords, t, Int(n_in), Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in))


def mi_reg_part_kernel(fix: MiF32Ptr, mov: ImgF32Ptr, grad: ImgF32Ptr, n_mov_in: Int32, coords: ImgF32Ptr,
                       pi: ImgI32Ptr, pf: ImgF32Ptr, coef: MiF32Ptr, part: MiF32Ptr, metric_in: Int32,
                       terms_in: Int32, rank_in: Int32, d0_in: Int32, d1_in: Int32, d2_in: Int32, n_in: Int32):
    """Block k: the registration sums of chunk k (medimg/reg_body.mojo `mi_reg_lane` per lane), each sum's lanes
    folded in the fixed tree; part[k T + q] = sum q."""
    comptime assert MI_REG_TPB * MI_REG_MAX_TERMS * 4 <= 32768, "mi_reg_part_kernel: shared pages exceed 32 KiB"
    var sh = stack_allocation[MI_REG_TPB * MI_REG_MAX_TERMS, Scalar[DType.float32],
                              address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var k = Int(block_idx.x)
    var n = Int(n_in)
    var terms = Int(terms_in)
    var start = k * MI_REG_CHUNK
    var stop = min(n, start + MI_REG_CHUNK)
    var acc = Array[Float32, MI_REG_MAX_TERMS](fill=Float32(0))
    mi_reg_lane(fix, mov, grad, Int(n_mov_in), coords, pi, pf, coef, Int(metric_in), Int(rank_in), Int(d0_in),
                Int(d1_in), Int(d2_in), n, start, stop, t, acc)
    for q in range(terms):  # small-loop(at most MI_REG_MAX_TERMS sums)
        sh[unsafe_offset=q * MI_REG_TPB + t] = acc[q]
    barrier()
    var w = MI_REG_TPB // 2
    while w >= 1:
        if t < w:
            for q in range(terms):  # small-loop(at most MI_REG_MAX_TERMS sums)
                sh[unsafe_offset=q * MI_REG_TPB + t] = mi_tree_add(sh[unsafe_offset=q * MI_REG_TPB + t], sh[unsafe_offset=q * MI_REG_TPB + t + w])
        barrier()
        w = w // 2
    if t < terms:
        part[unsafe_offset=k * terms + t] = sh[unsafe_offset=t * MI_REG_TPB]


def mi_reg_fold_kernel(part: MiF32Ptr, y_out: MiF32Ptr, k_in: Int32, terms_in: Int32):
    """One thread per sum: its chunk words folded in chunk order (medimg/body.mojo `mi_fold_f32` on a stride)."""
    var q = _gid()
    var terms = Int(terms_in)
    if q >= terms:
        return
    var acc = part[unsafe_offset=q]
    for k in range(1, Int(k_in)):  # small-loop(the chunks of the fixed level image)
        acc = mi_tree_add(acc, part[unsafe_offset=k * terms + q])
    y_out[unsafe_offset=q] = acc


def mi_demons_kernel(fix: MiF32Ptr, fgrad: MiF32Ptr, mov: ImgF32Ptr, coords: ImgF32Ptr, pi: ImgI32Ptr,
                     pf: ImgF32Ptr, field: MiF32Ptr, dst: MiF32Ptr, normalizer: Float32, n_in: Int32,
                     rank_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    mi_demons_point(fix, fgrad, mov, coords, pi, pf, field, dst, normalizer, t, Int(n_in), Int(rank_in))


def mi_correlate_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, w: ImgF32Ptr, radius_in: Int32, axis_in: Int32,
                        pi: ImgI32Ptr, n_in: Int32):
    """One plane of a field smoothed along one axis (image/resample_body.mojo `img_correlate_point`, 'nearest')."""
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = img_correlate_point(src, w, Int(radius_in), Int(axis_in), pi, IMG_FMODE_NEAREST, Float32(0), t)


def mi_gather_kernel(src: ImgF32Ptr, coords: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, dst: MiF32Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = img_gather_point(src, coords, pi, pf, t, Int(n_in))


def mi_compose_kernel(first: ImgF32Ptr, second: MiF32Ptr, coords: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr,
                      dst: MiF32Ptr, n_in: Int32, rank_in: Int32):
    """c_i(x) = b_i(x) + a_i(x + b(x)): the second field plus the first read where the second points."""
    var t = _gid()
    var n = Int(n_in)
    if t >= n:
        return
    mi_compose_point(first, second, coords, pi, pf, dst, t, n, Int(rank_in))


# ---------------------------------------------------------------------------------------------------- helpers


def _up_f32(ctx: DeviceContext, words: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(words)
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, max(n, 1))


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, max(n, 1))


def _level_image(ctx: DeviceContext, src: DeviceBuffer[DType.float32], in_real: List[Int], out_real: List[Int],
                 sigma: Float64) raises -> DeviceBuffer[DType.float32]:
    """One pyramid level of the image `src` through the image family's zoom operation (medimg/reg_plan.mojo), which runs on
    this context: device words to device words (lane w912: each level's image came to the host and went back)."""
    var level = ctx.enqueue_create_buffer[DType.float32](max(mi_count(out_real), 1))
    var ints = List[Int]()
    var floats = List[Float64]()
    mi_zoom_words(in_real, out_real, sigma, ints, floats)
    image_zoom_device([Int(src.unsafe_ptr()), Int(level.unsafe_ptr())], ints, floats, 3)
    return level^


def _spline_read(mut coords: DeviceBuffer[DType.float32], n: Int, src: Int, dst: Int, in_real: List[Int], p: List[Int],
                 cval: Float64, lent: Bool, stays: Bool) raises:
    """Orders 2 to 5: the mapped coordinates go, where they lie, to the image family's map_coordinates operation (its
    prefilter, then its gather), once per call."""
    image_gather_at_device(src, coords, mi_map_words(in_real, p[AW_MODE], p[AW_ORDER], p[AW_PREFILTER] != 0, n),
                           Float32(cval), dst, lent, stays)


# ---------------------------------------------------------------------------------------------------- operations


def medimg_register_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 9: rigid or affine registration over a pyramid, a fixed schedule of gradient steps per level. The matrix,
    the offset and the metrics are a few numbers the host's step algebra makes: host words whatever the images are."""
    var rank = p[GR_RANK]
    mi_check_dims(rank, p[GR_FIX], p[GR_FIX + 1], p[GR_FIX + 2])
    mi_check_dims(rank, p[GR_MOV], p[GR_MOV + 1], p[GR_MOV + 2])
    var nf = mi_real_dims(rank, p[GR_FIX], p[GR_FIX + 1], p[GR_FIX + 2])
    var nm = mi_real_dims(rank, p[GR_MOV], p[GR_MOV + 1], p[GR_MOV + 2])
    var transform = p[GR_TRANSFORM]
    var metric = p[GR_METRIC]
    var levels = p[GR_LEVELS]
    var iterations = p[GR_ITERATIONS]
    var lr = Float32(f[GF_LR])
    var np_ = mi_param_count(transform, rank)
    var params = List[Float32](length=np_, fill=Float32(0))
    var init = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[RA_INIT])
    for k in range(np_):  # small-loop(at most 12 parameters)
        params[k] = init[unsafe_offset=k]
    var scale = mi_linear_scale(rank, nf)
    var terms = mi_reg_terms(metric, rank)
    var values = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[RA_VALUES])
    # task T17 (return_history=True): every step's metric into the host words at a[RA_HISTORY] (levels x
    # iterations), the value the step already downloads for its gradient; address 0 when not asked (nothing written)
    var history = a[RA_HISTORY]
    var ctx = process_ctx[MI_CTX_SLOT]()
    var fixed = img_up(ctx, a[RA_FIXED], mi_count(nf), img_there(there, RA_FIXED))
    var moving = img_up(ctx, a[RA_MOVING], mi_count(nm), img_there(there, RA_MOVING))
    for level in range(levels):  # driver-loop: over the pyramid levels (at most MI_MAX_LEVELS)
        var shrink = p[GR_SHRINK + level]
        var sigma = f[GF_SIGMA + level]
        var nfl = mi_level_dims(nf, shrink)
        var nml = mi_level_dims(nm, shrink)
        var fixb = _level_image(ctx, fixed, nf, nfl, sigma)
        var movb = _level_image(ctx, moving, nm, nml, sigma)
        var n = mi_count(nfl)
        var n_mov = mi_count(nml)
        var pf3 = mi_pad_front(nfl)
        var pm3 = mi_pad_front(nml)
        var grad = ctx.enqueue_create_buffer[DType.float32](max(rank * n_mov, 1))
        ctx.enqueue_function[mi_grad_kernel](
            movb.unsafe_ptr(), grad.unsafe_ptr(), Int32(n_mov), Int32(rank), Int32(pm3[0]), Int32(pm3[1]),
            Int32(pm3[2]), grid_dim=(_grid(n_mov), 1, 1), block_dim=(MI_TPB, 1, 1))
        var stage = mi_gather_stage(nml, nfl, 1, IMG_MODE_NEAREST, Float32(0))
        var pib = _up_i32(ctx, stage.pi)
        var pfb = _up_f32(ctx, stage.pf)
        var coords = ctx.enqueue_create_buffer[DType.float32](max(rank * n, 1))
        var kk = max(1, ceildiv(n, MI_REG_CHUNK))
        var part = ctx.enqueue_create_buffer[DType.float32](kk * terms)
        var sums_b = ctx.enqueue_create_buffer[DType.float32](terms)
        var coefb = ctx.enqueue_create_buffer[DType.float32](RC_LEN)
        var value = Float32(0)
        for it in range(iterations):  # driver-loop: over the fixed schedule's steps (number_of_iterations)
            var am = List[Float32]()
            var bv = List[Float32]()
            var da = List[List[Float32]]()
            mi_transform_matrix(transform, rank, params, am, bv, da)
            var coef = mi_level_coef(am, bv, rank, nf, nfl, nm, nml)
            var coef_src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(coef.unsafe_ptr()))
            ctx.enqueue_copy(dst_buf=coefb, src_ptr=coef_src)
            ctx.enqueue_function[mi_affine_coords_kernel](
                coefb.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(rank), Int32(pf3[0]), Int32(pf3[1]),
                Int32(pf3[2]), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
            ctx.enqueue_function[mi_reg_part_kernel](
                fixb.unsafe_ptr(), movb.unsafe_ptr(), grad.unsafe_ptr(), Int32(n_mov), coords.unsafe_ptr(),
                pib.unsafe_ptr(), pfb.unsafe_ptr(), coefb.unsafe_ptr(), part.unsafe_ptr(), Int32(metric),
                Int32(terms), Int32(rank), Int32(pf3[0]), Int32(pf3[1]), Int32(pf3[2]), Int32(n),
                grid_dim=(kk, 1, 1), block_dim=(MI_REG_TPB, 1, 1))
            ctx.enqueue_function[mi_reg_fold_kernel](
                part.unsafe_ptr(), sums_b.unsafe_ptr(), Int32(kk), Int32(terms), grid_dim=(1, 1, 1),
                block_dim=(MI_REG_MAX_TERMS, 1, 1))
            var sums = transfer_download_f32_list[_MI_POOL](ctx, sums_b, terms)
            _ = len(coef)  # read by the copy above; drained by the download
            var g = List[Float32]()
            value = mi_metric_grad(sums, metric, rank, g)
            if history != 0:
                # task T17: this step's metric (return_history), a host word the step already holds
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=history)[unsafe_offset=level * iterations + it] = value
            if value == value:
                mi_param_step(transform, rank, params, g, da, lr, scale)
        values[unsafe_offset=level] = value
        _ = fixb^
        _ = movb^
        _ = grad^
        _ = pib^
        _ = pfb^
        _ = coords^
        _ = part^
        _ = sums_b^
        _ = coefb^
    _ = fixed^  # read by every level's zoom above; drained
    _ = moving^
    var am = List[Float32]()
    var bv = List[Float32]()
    var da = List[List[Float32]]()
    mi_transform_matrix(transform, rank, params, am, bv, da)
    var matrix = List[Float32]()
    var offset = List[Float32]()
    mi_scipy_pair(am, bv, rank, nf, matrix, offset)
    var y_out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[RA_RESULT])
    for k in range(rank * rank):  # small-loop(rank^2 words)
        y_out[unsafe_offset=k] = matrix[k]
    for i in range(rank):  # small-loop(rank words)
        y_out[unsafe_offset=rank * rank + i] = offset[i]


def _smooth_field(ctx: DeviceContext, mut fa: DeviceBuffer[DType.float32], mut fb: DeviceBuffer[DType.float32],
                  in_b: Bool, mut taps: List[DeviceBuffer[DType.float32]], smoothing: MiSmoothing,
                  mut pib: DeviceBuffer[DType.int32], rank: Int, n: Int) raises -> Bool:
    """Every plane of the field smoothed along every axis that has a sigma (ascending), the whole field ping-ponging per
    axis; returns where the result is."""
    var cur = in_b
    for ax in range(rank):  # driver-loop: over the axes (rank <= 3)
        var k = smoothing.of(ax)
        var radius = smoothing.radius[k]
        if radius < 0:
            continue
        for comp in range(rank):  # driver-loop: over the field's planes (rank <= 3)
            if cur:
                ctx.enqueue_function[mi_correlate_kernel](
                    fb.unsafe_ptr().unsafe_offset(comp * n), fa.unsafe_ptr().unsafe_offset(comp * n), taps[k].unsafe_ptr(), Int32(radius),
                    Int32(ax), pib.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
            else:
                ctx.enqueue_function[mi_correlate_kernel](
                    fa.unsafe_ptr().unsafe_offset(comp * n), fb.unsafe_ptr().unsafe_offset(comp * n), taps[k].unsafe_ptr(), Int32(radius),
                    Int32(ax), pib.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
        cur = not cur
    return cur


def medimg_demons_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 10: Thirion's demons with the field smoothed by a Gaussian every iteration."""
    var rank = p[DW_RANK]
    var d0 = p[DW_DIMS]
    var d1 = p[DW_DIMS + 1]
    var d2 = p[DW_DIMS + 2]
    mi_check_dims(rank, d0, d1, d2)
    var real = mi_real_dims(rank, d0, d1, d2)
    var n = d0 * d1 * d2
    var iterations = p[DW_ITERATIONS]
    var smoothing = MiSmoothing(f)
    var ctx = process_ctx[MI_CTX_SLOT]()
    var fixb = img_up(ctx, a[0], n, img_there(there, 0))
    var movb = img_up(ctx, a[1], n, img_there(there, 1))
    var fa = ctx.enqueue_create_buffer[DType.float32](rank * n)
    var fb = ctx.enqueue_create_buffer[DType.float32](rank * n)
    if p[DW_HAS_INIT] != 0 and img_there(there, 2):
        var init = device_view[DType.float32](ctx, a[2], rank * n)
        ctx.enqueue_copy(dst_buf=fa, src_buf=init)
        _ = init^  # a view: the caller holds the words
    elif p[DW_HAS_INIT] != 0:
        ctx.enqueue_copy(dst_buf=fa, src_ptr=f32_ptr(a[2]))
    else:
        ctx.enqueue_memset(fa, Float32(0))
    var fgrad = ctx.enqueue_create_buffer[DType.float32](rank * n)
    ctx.enqueue_function[mi_grad_kernel](
        fixb.unsafe_ptr(), fgrad.unsafe_ptr(), Int32(n), Int32(rank), Int32(d0), Int32(d1), Int32(d2),
        grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    var stage = mi_gather_stage(real, real, 1, IMG_MODE_NEAREST, Float32(0))
    var pib = _up_i32(ctx, stage.pi)
    var pfb = _up_f32(ctx, stage.pf)
    var taps = List[DeviceBuffer[DType.float32]]()
    for k in range(len(smoothing.taps)):  # driver-loop: over the sigmas (one, or one an axis)
        taps.append(_up_f32(ctx, smoothing.taps[k]))
    var coords = ctx.enqueue_create_buffer[DType.float32](rank * n)
    var cur = False
    for _ in range(iterations):  # driver-loop: over the fixed schedule's iterations (number_of_iterations)
        # The ping-pong pair is chosen by an if/else with its own pointer expressions per launch: a conditional
        # expression between two device pointers reads zeros on Metal (trap sub-lane E, 2026-12-01).
        if cur:
            ctx.enqueue_function[mi_field_coords_kernel](
                fb.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(rank), Int32(d0), Int32(d1), Int32(d2),
                grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
            ctx.enqueue_function[mi_demons_kernel](
                fixb.unsafe_ptr(), fgrad.unsafe_ptr(), movb.unsafe_ptr(), coords.unsafe_ptr(), pib.unsafe_ptr(),
                pfb.unsafe_ptr(), fb.unsafe_ptr(), fa.unsafe_ptr(), Float32(1), Int32(n), Int32(rank),
                grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
        else:
            ctx.enqueue_function[mi_field_coords_kernel](
                fa.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(rank), Int32(d0), Int32(d1), Int32(d2),
                grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
            ctx.enqueue_function[mi_demons_kernel](
                fixb.unsafe_ptr(), fgrad.unsafe_ptr(), movb.unsafe_ptr(), coords.unsafe_ptr(), pib.unsafe_ptr(),
                pfb.unsafe_ptr(), fa.unsafe_ptr(), fb.unsafe_ptr(), Float32(1), Int32(n), Int32(rank),
                grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
        cur = not cur
        if smoothing.widest >= 0:
            cur = _smooth_field(ctx, fa, fb, cur, taps, smoothing, pib, rank, n)
    if cur:
        mi_land_f32(ctx, fb, rank * n, a[3], img_there(there, 3))
    else:
        mi_land_f32(ctx, fa, rank * n, a[3], img_there(there, 3))
    _ = fixb^  # read by every step above; drained by the download
    _ = movb^
    _ = fgrad^
    _ = pib^
    _ = pfb^
    _ = taps^
    _ = coords^
    _ = len(smoothing.taps)


def medimg_affine_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 11: scipy affine_transform (order 0 or 1): input coordinate = matrix @ o + offset."""
    var rank = p[AW_RANK]
    mi_check_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    mi_check_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var in_real = mi_real_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    var out_real = mi_real_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var n_in = mi_count(in_real)
    var n = mi_count(out_real)
    var coef = List[Float32](length=RC_LEN, fill=Float32(0))
    if not img_there(there, 1):
        var mo = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[1])
        for i in range(rank):  # small-loop(rank <= 3)
            for j in range(rank):  # small-loop(rank <= 3)
                coef[3 * i + j] = mo[unsafe_offset=i * rank + j]
            coef[9 + i] = mo[unsafe_offset=rank * rank + i]
    var ctx = process_ctx[MI_CTX_SLOT]()
    var coefb = _up_f32(ctx, coef)
    if img_there(there, 1):  # the matrix' words were made on the device (medimg/affine_lent.mojo)
        var given = device_view[DType.float32](ctx, a[1], rank * rank + rank)
        ctx.enqueue_function[mi_affine_coef_kernel](
            given.unsafe_ptr(), coefb.unsafe_ptr(), Int32(rank), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        _ = given^  # a view: the caller holds the words
    var coords = ctx.enqueue_create_buffer[DType.float32](rank * n)
    ctx.enqueue_function[mi_affine_coords_kernel](
        coefb.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(rank), Int32(p[AW_OUT]), Int32(p[AW_OUT + 1]),
        Int32(p[AW_OUT + 2]), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    var stays = img_there(there, 2)
    if p[AW_ORDER] >= 2:
        _spline_read(coords, n, a[0], a[2], in_real, p, f[AF_CVAL], img_there(there, 0), stays)
        _ = coefb^
        _ = coords^
        return
    var stage = mi_gather_stage(in_real, out_real, p[AW_ORDER], p[AW_MODE], Float32(f[AF_CVAL]))
    var src = img_up(ctx, a[0], n_in, img_there(there, 0))
    var pib = _up_i32(ctx, stage.pi)
    var pfb = _up_f32(ctx, stage.pf)
    var y_out = answer_words[DType.float32](ctx, a[2], n, stays)
    ctx.enqueue_function[mi_gather_kernel](
        src.unsafe_ptr(), coords.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), y_out.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    mi_land_f32(ctx, y_out, n, a[2], stays)
    _ = src^  # read by the gather above; drained by the download
    _ = coefb^
    _ = pib^
    _ = pfb^
    _ = coords^


def medimg_warp_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 12: the input read at x + field(x) for every voxel x of the field's grid (order 0 or 1)."""
    var rank = p[AW_RANK]
    mi_check_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    mi_check_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var in_real = mi_real_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    var out_real = mi_real_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var n_in = mi_count(in_real)
    var n = mi_count(out_real)
    var ctx = process_ctx[MI_CTX_SLOT]()
    var field = img_up(ctx, a[1], rank * n, img_there(there, 1))
    var coords = ctx.enqueue_create_buffer[DType.float32](rank * n)
    ctx.enqueue_function[mi_field_coords_kernel](
        field.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(rank), Int32(p[AW_OUT]), Int32(p[AW_OUT + 1]),
        Int32(p[AW_OUT + 2]), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    var stays = img_there(there, 2)
    if p[AW_ORDER] >= 2:
        _spline_read(coords, n, a[0], a[2], in_real, p, f[AF_CVAL], img_there(there, 0), stays)
        _ = field^
        _ = coords^
        return
    var stage = mi_gather_stage(in_real, out_real, p[AW_ORDER], p[AW_MODE], Float32(f[AF_CVAL]))
    var src = img_up(ctx, a[0], n_in, img_there(there, 0))
    var pib = _up_i32(ctx, stage.pi)
    var pfb = _up_f32(ctx, stage.pf)
    var y_out = answer_words[DType.float32](ctx, a[2], n, stays)
    ctx.enqueue_function[mi_gather_kernel](
        src.unsafe_ptr(), coords.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), y_out.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    mi_land_f32(ctx, y_out, n, a[2], stays)
    _ = src^  # read by the gather above; drained by the download
    _ = field^
    _ = pib^
    _ = pfb^
    _ = coords^


def medimg_compose_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 13: c(x) = b(x) + a(x + b(x)) (the first field read linearly, 'nearest', where the second
    points), so warping by c is warping by a, then by b."""
    var rank = p[CW_RANK]
    mi_check_dims(rank, p[CW_DIMS], p[CW_DIMS + 1], p[CW_DIMS + 2])
    var real = mi_real_dims(rank, p[CW_DIMS], p[CW_DIMS + 1], p[CW_DIMS + 2])
    var n = mi_count(real)
    var stage = mi_gather_stage(real, real, 1, IMG_MODE_NEAREST, Float32(0))
    var ctx = process_ctx[MI_CTX_SLOT]()
    var first = img_up(ctx, a[0], rank * n, img_there(there, 0))
    var second = img_up(ctx, a[1], rank * n, img_there(there, 1))
    var stays = img_there(there, 2)
    var pib = _up_i32(ctx, stage.pi)
    var pfb = _up_f32(ctx, stage.pf)
    var coords = ctx.enqueue_create_buffer[DType.float32](rank * n)
    var y_out = answer_words[DType.float32](ctx, a[2], rank * n, stays)
    ctx.enqueue_function[mi_field_coords_kernel](
        second.unsafe_ptr(), coords.unsafe_ptr(), Int32(n), Int32(rank), Int32(p[CW_DIMS]), Int32(p[CW_DIMS + 1]),
        Int32(p[CW_DIMS + 2]), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    ctx.enqueue_function[mi_compose_kernel](
        first.unsafe_ptr(), second.unsafe_ptr(), coords.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(),
        y_out.unsafe_ptr(), Int32(n), Int32(rank), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    mi_land_f32(ctx, y_out, rank * n, a[2], stays)
    _ = first^  # read by the kernels above; drained by the download
    _ = second^
    _ = pib^
    _ = pfb^
    _ = coords^

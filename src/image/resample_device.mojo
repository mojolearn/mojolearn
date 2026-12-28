# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image resampling family on the device (lane image-resample, 2026-11-29): the launches of the table's
operations (image/image_plan.mojo), every element's arithmetic the body of image/resample_body.mojo, the same body
the host column (image/host/resample_host.mojo) calls.

One upload of the input (and of the coordinates), the launches, one download of the output: no host step between
them. An array lent on the device is read where it lies and its answer stays there (`there`, lane w912): neither transfer.
Independent units run in one launch: one thread per output element (the gather, the label vote, the
correlate, the Pillow and area passes, the pad, the clip), one thread per line for the recursive prefilter (serial
along a line by nature, every line at once), one block for each min / max (exact in any grouping). The small plan
words (lengths, scales, the Gaussian taps) are formed on the host from the parameters and uploaded once per call.
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.device_lent import answer_words, device_answer_end, device_view
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_queue import IMAGE_CTX_SLOT
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from image.resample_body import (
    ImgF32Ptr, ImgI32Ptr, IMG_MAX_RANK, IMG_RULE_GRID, IMG_RULE_COORDS, IMG_MODE_NEAREST, IMG_PIL_NEAREST,
    IW_RANK, IW_IN, IW_OUT, IW_CDIM, IW_PIL, IW_ORD, IW_ACT, IW_LEN,
    img_add, img_mul, img_pad_value, img_prefilter_line, img_line_base, img_axis_stride, img_gather_point,
    img_vote_point, img_correlate_point, img_pil_coeffs, img_pass_point, img_area_point,
    img_min_step, img_max_step, img_clip_value, img_clip_bounds, img_nan, img_pil_support, img_group_count,
    img_group_of, img_group_flat, img_label_ok, img_onehot_value, img_label_pick, img_reduce_point,
)
from image.image_plan import (
    ImgStage, img_stage, img_dims, img_count, img_check_rank, img_gauss_weights, img_gauss_radius, img_pil_ksize,
    img_label_stack_stage, img_label_count, img_label_chunk, RW_RED, RW_FAC, RW_START, RW_STOP,
    ZW_RANK, ZW_MODE, ZW_RULE, ZW_PREFILTER, ZW_CLIP, ZW_PRESERVE, ZW_FMODE, ZW_STAGES, ZW_MODE2, ZW_GROUPS, ZW_IN, ZW_MID,
    ZW_OUT, ZW_ORD1, ZW_ORD2, ZF_CVAL, ZF_IN_SCALE, ZF_IN_OFFSET, ZF_SIGMA,
    MW_RANK, MW_MODE, MW_ORDER, MW_PREFILTER, MW_POINTS, MW_IN, SW_RANK, SW_MODE, SW_ORDER, SW_AXES, SW_IN,
    PW_RANK, PW_FILTER, PW_IN, PW_OUT, PW_NEED, PF_BOX0, PF_BOX1, AW_RANK, AW_IN, AW_OUT,
    LW_RANK, LW_STAGES, LW_IN, LW_MID, LW_OUT, LW_ORD1, LW_ORD2,
)

#: Threads per block of every launch. The min / max launch's two shared pages are IMG_TPB float32 words each
#: (2 KiB: inside every vendor's shared-memory limit, Metal's 32 KiB included).
comptime IMG_TPB = 256

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo): a context per call exhausts Metal
#: command queues.
comptime IMG_CTX_SLOT = IMAGE_CTX_SLOT  # (the session's queue: core/session_queue.mojo)
comptime _IMG_POOL = "MojolearnImageTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnImageTransferStagesFastV1"


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


# ---------------------------------------------------------------------------------------------------- kernels


def img_pad_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = img_pad_value(src, pi, pf, t)


def img_affine_kernel(buf: ImgF32Ptr, scale: Float32, offset: Float32, n_in: Int32):
    """skimage `img_as_float` of an integer image: x * scale + offset, in place (one product, one add)."""
    var t = _gid()
    if t >= Int(n_in):
        return
    buf[unsafe_offset=t] = img_add(img_mul(buf[unsafe_offset=t], scale), offset)


def img_prefilter_kernel(c: ImgF32Ptr, pi: ImgI32Ptr, axis_in: Int32, order_in: Int32, mode_in: Int32,
                         lines_in: Int32):
    """One line of the coefficient array along `axis` per thread (image/resample_body.mojo
    `img_prefilter_line`)."""
    var line = _gid()
    if line >= Int(lines_in):
        return
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var axis = Int(axis_in)
    var base = img_line_base(line, axis, rank, pi, IW_CDIM)
    var stride = img_axis_stride(axis, rank, pi, IW_CDIM)
    img_prefilter_line(c, base, stride, Int(pi[unsafe_offset=IW_CDIM + axis]), Int(order_in), Int(mode_in))


def img_gather_kernel(src: ImgF32Ptr, coords: ImgF32Ptr, dst: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr,
                      n_out_in: Int32):
    var t = _gid()
    if t >= Int(n_out_in):
        return
    dst[unsafe_offset=t] = img_gather_point(src, coords, pi, pf, t, Int(n_out_in))


def img_vote_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, n_out_in: Int32):
    var t = _gid()
    if t >= Int(n_out_in):
        return
    dst[unsafe_offset=t] = img_vote_point(src, pi, pf, t)


def img_label_scan_kernel(src: ImgF32Ptr, b: ImgF32Ptr, n_in: Int32):
    """b[2] = 1 when any label word is not a finite integer below 2^24 (every writer stores the same word)."""
    var t = _gid()
    if t >= Int(n_in):
        return
    if not img_label_ok(src[unsafe_offset=t]):
        b[unsafe_offset=2] = Float32(1)


def img_reduce_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, pi: ImgI32Ptr, n_out_in: Int32):
    var t = _gid()
    if t >= Int(n_out_in):
        return
    dst[unsafe_offset=t] = img_reduce_point(src, pi, t)


def img_onehot_kernel(src: ImgF32Ptr, stack: ImgF32Ptr, n_in_in: Int32, first: Float32, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    stack[unsafe_offset=t] = img_onehot_value(src, t, Int(n_in_in), first)


def img_label_pick_kernel(stack: ImgF32Ptr, dst: ImgF32Ptr, n_out_in: Int32, k_in: Int32, first: Float32,
                          rule_in: Int32, fresh_in: Int32):
    var t = _gid()
    if t >= Int(n_out_in):
        return
    var prev = Float32(0) if Int(fresh_in) != 0 else dst[unsafe_offset=t]
    dst[unsafe_offset=t] = img_label_pick(stack, prev, t, Int(n_out_in), Int(k_in), first, Int(rule_in))


def img_correlate_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, w: ImgF32Ptr, radius_in: Int32, axis_in: Int32,
                         pi: ImgI32Ptr, fmode_in: Int32, cval: Float32, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = img_correlate_point(src, w, Int(radius_in), Int(axis_in), pi, Int(fmode_in), cval, t)


def img_pil_coeff_kernel(bounds: ImgI32Ptr, kk: ImgF32Ptr, n_out_in: Int32, in_size_in: Int32, in0: Float32,
                         scale: Float32, kind_in: Int32, ksize_in: Int32):
    var o = _gid()
    if o >= Int(n_out_in):
        return
    img_pil_coeffs(o, Int(in_size_in), in0, scale, Int(kind_in), Int(ksize_in), bounds, kk)


def img_pil_pass_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, bounds: ImgI32Ptr, kk: ImgF32Ptr, ksize_in: Int32,
                        axis_in: Int32, pi: ImgI32Ptr, kind_in: Int32, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = img_pass_point(src, bounds, kk, Int(ksize_in), Int(axis_in), pi, Int(kind_in), t)


def img_area_pass_kernel(src: ImgF32Ptr, dst: ImgF32Ptr, axis_in: Int32, pi: ImgI32Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = img_area_point(src, Int(axis_in), pi, t)


def img_minmax_part_kernel(src: ImgF32Ptr, part: ImgF32Ptr, pi: ImgI32Ptr, dims_at_in: Int32, mask_in: Int32,
                           per_in: Int32, nb_in: Int32):
    """Block (g, k) of G * nb blocks of IMG_TPB threads: the NaN-skipping minimum and maximum
    (`img_min_step` / `img_max_step`) of elements k * IMG_TPB + t, stepping nb * IMG_TPB, of group g, then the
    block's shared-memory tree: part[2 (g nb + k)], part[2 (g nb + k) + 1]. Exact in any grouping, so the words
    are the host column's. A NaN word means every value seen was NaN."""
    comptime assert IMG_TPB * 8 <= 32768, "img_minmax_part_kernel: shared pages exceed 32 KiB"
    var lo = stack_allocation[IMG_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var hi = stack_allocation[IMG_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var nb = Int(nb_in)
    var g = Int(block_idx.x) // nb
    var k = Int(block_idx.x) % nb
    var per = Int(per_in)
    var mask = Int(mask_in)
    var at = Int(dims_at_in)
    var mlo = img_nan()
    var mhi = img_nan()
    var j = k * IMG_TPB + t
    while j < per:
        var v = src[unsafe_offset=img_group_flat(g, j, mask, pi, at)]
        mlo = img_min_step(mlo, v)
        mhi = img_max_step(mhi, v)
        j += nb * IMG_TPB
    lo[unsafe_offset=t] = mlo
    hi[unsafe_offset=t] = mhi
    barrier()
    var w = IMG_TPB // 2
    while w >= 1:
        if t < w:
            lo[unsafe_offset=t] = img_min_step(lo[unsafe_offset=t], lo[unsafe_offset=t + w])
            hi[unsafe_offset=t] = img_max_step(hi[unsafe_offset=t], hi[unsafe_offset=t + w])
        barrier()
        w = w // 2
    if t == 0:
        part[unsafe_offset=2 * (g * nb + k)] = lo[unsafe_offset=0]
        part[unsafe_offset=2 * (g * nb + k) + 1] = hi[unsafe_offset=0]


def img_minmax_fold_kernel(part: ImgF32Ptr, b: ImgF32Ptr, at_in: Int32, nb_in: Int32, groups_in: Int32):
    """One thread per group: its nb partial words folded in block order into b[at + 2 g], b[at + 2 g + 1]."""
    var g = _gid()
    if g >= Int(groups_in):
        return
    var nb = Int(nb_in)
    var lo = img_nan()
    var hi = img_nan()
    for k in range(nb):  # small-loop(the group's partial blocks)
        lo = img_min_step(lo, part[unsafe_offset=2 * (g * nb + k)])
        hi = img_max_step(hi, part[unsafe_offset=2 * (g * nb + k) + 1])
    b[unsafe_offset=Int(at_in) + 2 * g] = lo
    b[unsafe_offset=Int(at_in) + 2 * g + 1] = hi


def img_clip_finalize_kernel(b: ImgF32Ptr, cval: Float32, preserve_in: Int32, groups_in: Int32):
    """One thread per group g of G: b[4G + 2g], b[4G + 2g + 1] = skimage's clip range from the input's
    (b[2g], b[2g + 1]) and, under 'constant', the output's (b[2G + 2g], b[2G + 2g + 1])."""
    var g = _gid()
    var ng = Int(groups_in)
    if g >= ng:
        return
    var lo = Float32(0)
    var hi = Float32(0)
    img_clip_bounds(b[unsafe_offset=2 * g], b[unsafe_offset=2 * g + 1], b[unsafe_offset=2 * ng + 2 * g], b[unsafe_offset=2 * ng + 2 * g + 1], cval, Int(preserve_in) != 0,
                    lo, hi)
    b[unsafe_offset=4 * ng + 2 * g] = lo
    b[unsafe_offset=4 * ng + 2 * g + 1] = hi


def img_clip_kernel(buf: ImgF32Ptr, b: ImgF32Ptr, pi: ImgI32Ptr, mask_in: Int32, groups_in: Int32, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    var g = img_group_of(t, Int(mask_in), pi, IW_OUT)
    var at = 4 * Int(groups_in) + 2 * g
    buf[unsafe_offset=t] = img_clip_value(buf[unsafe_offset=t], b[unsafe_offset=at], b[unsafe_offset=at + 1])


#: The most blocks one group's min / max spreads over (each block IMG_TPB threads, a fixed tree).
comptime IMG_MM_BLOCKS = 64


def _minmax_device(ctx: DeviceContext, src: ImgF32Ptr, b: ImgF32Ptr, pib: ImgI32Ptr, dims_at: Int, mask: Int,
                   groups: Int, n: Int, at: Int) raises:
    """b[at + 2g], b[at + 2g + 1] = group g's minimum and maximum over the `n`-element array at `src` (lengths
    pi[dims_at ...]): one launch of groups * nb blocks, one fold launch. Enqueued; the caller drains."""
    var per = n // groups
    var nb = min(IMG_MM_BLOCKS, max(1, ceildiv(per, IMG_TPB)))
    var part = ctx.enqueue_create_buffer[DType.float32](2 * groups * nb)
    ctx.enqueue_function[img_minmax_part_kernel](
        src, part.unsafe_ptr(), pib, Int32(dims_at), Int32(mask), Int32(per), Int32(nb),
        grid_dim=(groups * nb, 1, 1), block_dim=(IMG_TPB, 1, 1))
    ctx.enqueue_function[img_minmax_fold_kernel](
        part.unsafe_ptr(), b, Int32(at), Int32(nb), Int32(groups), grid_dim=(_grid(groups), 1, 1),
        block_dim=(IMG_TPB, 1, 1))
    ctx.synchronize()
    _ = part^  # read by the fold above; drained


# ---------------------------------------------------------------------------------------------------- helpers


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _up_f32(ctx: DeviceContext, words: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(words)
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), IMG_TPB)


def img_move_kernel(src: ImgF32Ptr, moves: ImgF32Ptr, dst: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, n_out_in: Int32):
    """A gather at a shift's or a rotation's coordinates (lane w753)."""
    var t = _gid()
    if t >= Int(n_out_in):
        return
    dst[unsafe_offset=t] = img_gather_point[True](src, moves, pi, pf, t, Int(n_out_in))


@always_inline
def _stage_writes(stage: ImgStage) -> Bool:
    """Whether the stage's prefilter runs in place on its source."""
    return stage.pre_mask != 0 and stage.npad <= 0


def _stage_device[MOVED: Bool = False](ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], stage: ImgStage,
                  coords: ImgF32Ptr, vote_rule: Int, into: Int = 0) raises -> DeviceBuffer[DType.float32]:
    """One gather stage on the device: the padded copy (when the stage pads), the prefilter along every axis of
    `stage.pre_mask` (in place, on `src` itself when nothing is padded: the caller's buffer is this call's own,
    `_stage_writes`), then the gather (or, for vote_rule >= 0, the label vote with that threshold rule). `into`: the
    device memory the answer stays in (0: a buffer of its own). Drained before return."""
    var pi_words = stage.pi.copy()
    if vote_rule >= 0:
        pi_words[IW_PIL] = Int32(vote_rule)
    var pib = _up_i32(ctx, pi_words)
    var pfb = _up_f32(ctx, stage.pf)
    var padded = stage.npad > 0
    var coef = ctx.enqueue_create_buffer[DType.float32](stage.n_coef if padded else 1)
    var dst = answer_words[DType.float32](ctx, into, stage.n_out, into != 0)
    _stage_device_run[MOVED](ctx, src, stage, coords, vote_rule, pib, pfb, coef, dst)
    ctx.synchronize()
    _ = coef^  # read by the prefilter and the gather above; drained
    _ = pib^
    _ = pfb^
    return dst^


def _stage_device_run[MOVED: Bool = False](ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], stage: ImgStage,
                      coords: ImgF32Ptr, vote_rule: Int, mut pib: DeviceBuffer[DType.int32],
                      mut pfb: DeviceBuffer[DType.float32], mut coef: DeviceBuffer[DType.float32],
                      mut dst: DeviceBuffer[DType.float32]) raises:
    """The launches of `_stage_device` on buffers the caller made (its words `pib` / `pfb`, the padded `coef` and
    `dst`), queued only: no upload, allocation or drain, so a loop over same-shaped stages prepares them once
    (perf-audit-12: the label splines rebuilt, uploaded, allocated and drained them per chunk of labels)."""
    var padded = stage.npad > 0
    if padded:
        ctx.enqueue_function[img_pad_kernel](
            src.unsafe_ptr(), coef.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), Int32(stage.n_coef),
            grid_dim=(_grid(stage.n_coef), 1, 1), block_dim=(IMG_TPB, 1, 1),
        )
    var cptr = coef.unsafe_ptr() if padded else src.unsafe_ptr()
    for a in range(stage.rank):  # driver-loop: over the axes the prefilter runs along (at most IMG_MAX_RANK)
        if (stage.pre_mask >> a) & 1 == 1:
            var lines = stage.n_coef // Int(stage.pi[IW_CDIM + a])
            ctx.enqueue_function[img_prefilter_kernel](
                cptr, pib.unsafe_ptr(), Int32(a), stage.pi[IW_ORD + a], Int32(stage.mode), Int32(lines),
                grid_dim=(_grid(lines), 1, 1), block_dim=(IMG_TPB, 1, 1),
            )
    if vote_rule >= 0:
        ctx.enqueue_function[img_vote_kernel](
            cptr, dst.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), Int32(stage.n_out),
            grid_dim=(_grid(stage.n_out), 1, 1), block_dim=(IMG_TPB, 1, 1),
        )
    else:
        comptime if MOVED:
            ctx.enqueue_function[img_move_kernel](
                cptr, coords, dst.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), Int32(stage.n_out),
                grid_dim=(_grid(stage.n_out), 1, 1), block_dim=(IMG_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[img_gather_kernel](
                cptr, coords, dst.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), Int32(stage.n_out),
                grid_dim=(_grid(stage.n_out), 1, 1), block_dim=(IMG_TPB, 1, 1),
            )


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    transfer_download_f32_into[_IMG_POOL](ctx, buf, n, f32_ptr(addr))


# ---- arrays lent on the device (lane w912, 2026-12-25; core/device_lent.mojo). An operation's `there` says which of its
# addresses are device memory, bit k for address k (0, every call of host arrays: each site below pays one bit test).


@always_inline
def img_there(there: Int, k: Int) -> Bool:
    """Whether address k of an operation is device memory."""
    return (there >> k) & 1 != 0


def img_up(ctx: DeviceContext, address: Int, n: Int, there: Bool) raises -> DeviceBuffer[DType.float32]:
    """The n words at `address` for launches that only read them: the lent words where they lie, else the one upload."""
    if there:
        return device_view[DType.float32](ctx, address, n)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), n, n)


def img_own(ctx: DeviceContext, address: Int, n: Int, there: Bool, length: Int) raises -> DeviceBuffer[DType.float32]:
    """`img_up` for launches that write the buffer too, `length` words long: a caller's words are never written, so the
    lent ones are copied once, on the device."""
    if not there:
        return transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), n, length)
    var own = ctx.enqueue_create_buffer[DType.float32](length)
    var first = own.create_sub_buffer[DType.float32](0, n)
    var lent = device_view[DType.float32](ctx, address, n)
    ctx.enqueue_copy(dst_buf=first, src_buf=lent)
    _ = first^  # views: `own` and the caller hold the words
    _ = lent^
    return own^


def img_stays[D: DType](ctx: DeviceContext, words: DeviceBuffer[D], address: Int, count: Int, dtype: Int) raises:
    """The end of a run whose answer, `count` >= 1 words of storage type D holding MEMBER dtype `dtype` one a word, stays at
    device `address`: the words copied there, unless the last launch wrote them there (core/device_lent.mojo
    `answer_words`); the publishing pass and the one wait."""
    if Int(words.unsafe_ptr()) != address:
        var to = device_view[D](ctx, address, count)
        var first = words.create_sub_buffer[D](0, count)
        ctx.enqueue_copy(dst_buf=to, src_buf=first)
        _ = to^  # views: the answer's owner and `words` hold them past the wait below
        _ = first^
    device_answer_end(ctx, address, count, dtype)


def _land(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, address: Int, there: Bool) raises:
    """An operation's float32 answer: the one download, or `img_stays`. Drained."""
    if there:
        img_stays[DType.float32](ctx, buf, address, n, MEMBER_F32)
    else:
        _download(ctx, buf, n, address)


def _orders(p: List[Int], at: Int, rank: Int) -> List[Int]:
    var o = List[Int](length=IMG_MAX_RANK, fill=-1)
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        o[a] = p[at + a]
    return o^


# ---------------------------------------------------------------------------------------------------- operations


def image_zoom_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 1 (image/image_plan.mojo): skimage resize / rescale, scipy zoom, and resample_to_spacing's image
    stages. The input's integer scaling, its range (for the clip), the Gaussian anti-aliasing passes, stage 1,
    the clip, stage 2: all on the device between one upload and one download."""
    var rank = p[ZW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, ZW_IN, rank, "input")
    var mid_d = img_dims(p, ZW_MID, rank, "intermediate")
    var out_d = img_dims(p, ZW_OUT, rank, "output")
    var stages = p[ZW_STAGES]
    var cval = Float32(f[ZF_CVAL])
    var clip = p[ZW_CLIP] != 0
    var n_in = img_count(in_d, rank)
    var s1 = img_stage(rank, in_d, mid_d if stages == 2 else out_d, _orders(p, ZW_ORD1, rank), p[ZW_MODE],
                       p[ZW_RULE], p[ZW_PREFILTER] != 0, cval)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var in_scale = Float32(f[ZF_IN_SCALE])
    var in_offset = Float32(f[ZF_IN_OFFSET])
    var writes = _stage_writes(s1) or in_scale != Float32(1) or in_offset != Float32(0)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK): the Gaussian passes go to and fro between x and tmp
        writes = writes or f[ZF_SIGMA + ax] > Float64(1e-15)
    var x: DeviceBuffer[DType.float32]
    if writes:
        x = img_own(ctx, a[0], n_in, img_there(there, 0), n_in)
    else:
        x = img_up(ctx, a[0], n_in, img_there(there, 0))
    if in_scale != Float32(1) or in_offset != Float32(0):
        ctx.enqueue_function[img_affine_kernel](
            x.unsafe_ptr(), in_scale, in_offset, Int32(n_in), grid_dim=(_grid(n_in), 1, 1), block_dim=(IMG_TPB, 1, 1))
    # the clip's groups (one range per group, image/resample_body.mojo `img_group_*`) and the bounds words:
    # [input lo, hi per group][output lo, hi per group][final lo, hi per group]
    var gmask = p[ZW_GROUPS]
    var groups = img_group_count(gmask, ImgI32Ptr(unsafe_from_address=Int(s1.pi.unsafe_ptr())), IW_IN)
    var b = ctx.enqueue_create_buffer[DType.float32](6 * groups)
    var pib1 = _up_i32(ctx, s1.pi)
    if clip:
        _minmax_device(ctx, x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                       b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                       pib1.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), IW_IN, gmask, groups, n_in, 0)
    # the anti-aliasing Gaussian, axis by axis (ascending, scipy's order), x -> tmp -> x ...
    var in_tmp = False
    var taps = List[Float32]()
    var at = List[Int](length=IMG_MAX_RANK, fill=0)
    var rad = List[Int](length=IMG_MAX_RANK, fill=-1)
    for ax in range(rank):  # driver-loop: over the filtered axes (at most IMG_MAX_RANK)
        var sigma = f[ZF_SIGMA + ax]
        if sigma > Float64(1e-15):
            var w = img_gauss_weights(sigma)
            at[ax] = len(taps)
            rad[ax] = img_gauss_radius(sigma)
            for k in range(len(w)):  # driver-loop: over the filter's taps (a parameter, not data)
                taps.append(w[k])
    var tmp = ctx.enqueue_create_buffer[DType.float32](n_in if len(taps) > 0 else 1)
    if len(taps) > 0:
        var pib = _up_i32(ctx, s1.pi)
        var wb = _up_f32(ctx, taps)
        for ax in range(rank):  # driver-loop: over the filtered axes (at most IMG_MAX_RANK)
            if rad[ax] < 0:
                continue
            var wp = wb.unsafe_ptr().unsafe_offset(at[ax])
            if in_tmp:
                ctx.enqueue_function[img_correlate_kernel](
                    tmp.unsafe_ptr(), x.unsafe_ptr(), wp, Int32(rad[ax]), Int32(ax), pib.unsafe_ptr(),
                    Int32(p[ZW_FMODE]), cval, Int32(n_in), grid_dim=(_grid(n_in), 1, 1), block_dim=(IMG_TPB, 1, 1))
            else:
                ctx.enqueue_function[img_correlate_kernel](
                    x.unsafe_ptr(), tmp.unsafe_ptr(), wp, Int32(rad[ax]), Int32(ax), pib.unsafe_ptr(),
                    Int32(p[ZW_FMODE]), cval, Int32(n_in), grid_dim=(_grid(n_in), 1, 1), block_dim=(IMG_TPB, 1, 1))
            in_tmp = not in_tmp
        ctx.synchronize()
        _ = pib^
        _ = wb^
    # the gather reads no coordinate array under the grid and aligned rules: a one-word stand-in
    var nocoords = ctx.enqueue_create_buffer[DType.float32](1)
    var ncp: ImgF32Ptr = nocoords.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var stays = img_there(there, 1)
    var into = a[1] if stays and stages != 2 else 0
    var y: DeviceBuffer[DType.float32]
    if in_tmp:
        y = _stage_device(ctx, tmp, s1, ncp, -1, into)
    else:
        y = _stage_device(ctx, x, s1, ncp, -1, into)
    if clip:
        var preserve = p[ZW_PRESERVE] != 0
        if preserve:
            _minmax_device(ctx, y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                           b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                           pib1.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), IW_OUT, gmask, groups, s1.n_out,
                           2 * groups)
        ctx.enqueue_function[img_clip_finalize_kernel](
            b.unsafe_ptr(), cval, Int32(1 if preserve else 0), Int32(groups), grid_dim=(_grid(groups), 1, 1),
            block_dim=(IMG_TPB, 1, 1))
        ctx.enqueue_function[img_clip_kernel](
            y.unsafe_ptr(), b.unsafe_ptr(), pib1.unsafe_ptr(), Int32(gmask), Int32(groups), Int32(s1.n_out),
            grid_dim=(_grid(s1.n_out), 1, 1), block_dim=(IMG_TPB, 1, 1))
    if stages == 2:
        var s2 = img_stage(rank, mid_d, out_d, _orders(p, ZW_ORD2, rank), p[ZW_MODE2], IMG_RULE_GRID, True, cval)
        var y2 = _stage_device(ctx, y, s2, ncp, -1, a[1] if stays else 0)
        _land(ctx, y2, s2.n_out, a[1], stays)
        _ = y2^
    else:
        _land(ctx, y, s1.n_out, a[1], stays)
    _ = y^
    _ = nocoords^
    _ = pib1^
    _ = b^
    _ = tmp^
    _ = x^


def _stage_source(ctx: DeviceContext, address: Int, n: Int, there: Bool, stage: ImgStage) raises -> DeviceBuffer[DType.float32]:
    """The n words at `address` as the source of `stage`: a copy of its own where the stage writes it."""
    if _stage_writes(stage):
        return img_own(ctx, address, n, there, n)
    return img_up(ctx, address, n, there)


def image_move_device(src: Int, stage: ImgStage, moves: List[Float32], dst: Int, lent: Bool = False,
                      stays: Bool = False) raises:
    """A shift or a rotation (scipy.ndimage) of the array at `src` (`lent`: device memory): the prefilter, then one gather
    at the coordinates `moves` gives (image/resample_body.mojo `img_moved_coord`), into `dst` (`stays`: device memory)."""
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = _stage_source(ctx, src, stage.n_in, lent, stage)
    var mb = _up_f32(ctx, moves)
    var y = _stage_device[True](ctx, x, stage, mb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), -1, dst if stays else 0)
    _land(ctx, y, stage.n_out, dst, stays)
    _ = y^
    _ = mb^
    _ = x^


def image_map_coordinates_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 2: scipy map_coordinates (the prefilter, then one gather at the given coordinates)."""
    img_check_rank(p[MW_RANK])
    var nc = p[MW_RANK] * p[MW_POINTS]
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var cb: DeviceBuffer[DType.float32]
    if img_there(there, 1) and nc > 0:
        cb = device_view[DType.float32](ctx, a[1], nc)
    else:
        cb = transfer_upload_ptr[DType.float32](ctx, f32_ptr(a[1]), nc, max(nc, 1))
    image_gather_at_device(a[0], cb, p, Float32(f[0]), a[2], img_there(there, 0), img_there(there, 2))
    _ = cb^


def image_gather_at_device(x_at: Int, mut cb: DeviceBuffer[DType.float32], p: List[Int], cval: Float32, dst_at: Int,
                           lent: Bool = False, stays: Bool = False) raises:
    """`image_map_coordinates_device` at coordinates that are on the device already, on this family's context (audit w865:
    ndimage.geometric_transform's, image/ndi_places.mojo; lane w912: medimg's mapped voxels). `lent`, `stays`: the array and
    the answer are device memory. Drained before return."""
    var rank = p[MW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, MW_IN, rank, "input")
    var npts = p[MW_POINTS]
    var out_d = List[Int](length=IMG_MAX_RANK, fill=1)
    out_d[0] = max(npts, 1)
    var ords = List[Int](length=IMG_MAX_RANK, fill=-1)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        ords[ax] = p[MW_ORDER]
    var st = img_stage(rank, in_d, out_d, ords, p[MW_MODE], IMG_RULE_COORDS, p[MW_PREFILTER] != 0, cval)
    st.n_out = npts
    var n_in = img_count(in_d, rank)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = _stage_source(ctx, x_at, n_in, lent, st)
    var into = dst_at if stays and npts > 0 else 0
    var y = _stage_device(ctx, x, st, cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), -1, into)
    _land(ctx, y, npts, dst_at, into != 0)
    _ = y^
    _ = x^


def image_spline_filter_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 3: scipy spline_filter / spline_filter1d: the prefilter along the axes of the mask, in place on
    the uploaded copy (a lent array's copy is the answer's own words), never padded."""
    var rank = p[SW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, SW_IN, rank, "input")
    var ords = List[Int](length=IMG_MAX_RANK, fill=-1)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if (p[SW_AXES] >> ax) & 1 == 1:
            ords[ax] = p[SW_ORDER]
    var st = img_stage(rank, in_d, in_d, ords, p[SW_MODE], IMG_RULE_GRID, True, Float32(0))
    var n = img_count(in_d, rank)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var stays = img_there(there, 0) and img_there(there, 1)
    var x: DeviceBuffer[DType.float32]
    if stays:
        x = device_view[DType.float32](ctx, a[1], n)
        var lent = device_view[DType.float32](ctx, a[0], n)
        ctx.enqueue_copy(dst_buf=x, src_buf=lent)
        _ = lent^  # a view: the caller holds the words
    else:
        x = img_own(ctx, a[0], n, img_there(there, 0), n)
    var pi = st.pi.copy()
    for ax in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): spline_filter never pads
        pi[IW_CDIM + ax] = pi[IW_IN + ax]
    var pib = _up_i32(ctx, pi)
    for ax in range(rank):  # driver-loop: over the filtered axes (at most IMG_MAX_RANK)
        if (st.pre_mask >> ax) & 1 == 1:
            var lines = n // in_d[ax]
            ctx.enqueue_function[img_prefilter_kernel](
                x.unsafe_ptr(), pib.unsafe_ptr(), Int32(ax), Int32(p[SW_ORDER]), Int32(p[SW_MODE]), Int32(lines),
                grid_dim=(_grid(lines), 1, 1), block_dim=(IMG_TPB, 1, 1))
    ctx.synchronize()
    _land(ctx, x, n, a[1], stays)
    _ = pib^
    _ = x^


def _pass_plan(rank: Int, in_d: List[Int], out_d: List[Int]) -> List[Int32]:
    var pi = List[Int32](length=IW_LEN, fill=Int32(1))
    pi[IW_RANK] = Int32(rank)
    for ax in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        pi[IW_IN + ax] = Int32(in_d[ax])
        pi[IW_OUT + ax] = Int32(out_d[ax])
    return pi^


def _pass_max(rank: Int, in_d: List[Int], out_d: List[Int]) -> Int:
    """The largest array a run of passes (last axis first) holds: every prefix of output lengths."""
    var best = img_count(in_d, rank)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        var n = 1
        for b in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            n *= out_d[b] if b >= ax else in_d[b]
        best = max(best, n)
    return best


def image_pil_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 4: Pillow's separable resize, the last axis first (Pillow's horizontal pass, then its vertical
    one), each needed axis' coefficients formed by one launch and applied by one."""
    var rank = p[PW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, PW_IN, rank, "input")
    var out_d = img_dims(p, PW_OUT, rank, "output")
    var cap = _pass_max(rank, in_d, out_d)
    var n_in = img_count(in_d, rank)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    # the input into the first `n_in` words of a buffer as large as the largest pass (one copy, drained inside)
    var buf0 = img_own(ctx, a[0], n_in, img_there(there, 0), cap)
    _pil_passes_device(ctx, buf0, rank, in_d, out_d, cap, p, f, a[1], img_there(there, 1))
    _ = buf0^


def image_pil_reduced_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 7 (lane ref-gaps-2): Pillow's resize with `reducing_gap` (PIL/Image.py:2422-2440): `reduce` by
    the integer factors over the reduce box (one launch, image/resample_body.mojo `img_reduce_point`), then the
    pil passes of operation 4 over the reduced array with the box in its coordinates."""
    var rank = p[PW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, PW_IN, rank, "input")
    var red_d = img_dims(p, RW_RED, rank, "reduced")
    var out_d = img_dims(p, PW_OUT, rank, "output")
    var rpi = _pass_plan(rank, in_d, red_d)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        rpi[IW_ORD + ax] = Int32(p[RW_FAC + ax])
        rpi[IW_CDIM + ax] = Int32(p[RW_START + ax])
        rpi[IW_ACT + ax] = Int32(p[RW_STOP + ax])
    var cap = _pass_max(rank, red_d, out_d)
    var n_in = img_count(in_d, rank)
    var n_red = img_count(red_d, rank)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = img_up(ctx, a[0], n_in, img_there(there, 0))
    var rpib = _up_i32(ctx, rpi)
    var buf0 = ctx.enqueue_create_buffer[DType.float32](cap)
    ctx.enqueue_function[img_reduce_kernel](
        x.unsafe_ptr(), buf0.unsafe_ptr(), rpib.unsafe_ptr(), Int32(n_red), grid_dim=(_grid(n_red), 1, 1),
        block_dim=(IMG_TPB, 1, 1))
    ctx.synchronize()
    _ = rpib^  # read by the reduce above; drained
    _ = x^
    _pil_passes_device(ctx, buf0, rank, red_d, out_d, cap, p, f, a[1], img_there(there, 1))
    _ = buf0^


def _pil_passes_device(ctx: DeviceContext, mut buf0: DeviceBuffer[DType.float32], rank: Int, in_d: List[Int],
                       out_d: List[Int], cap: Int, p: List[Int], f: List[Float64], dst: Int, stays: Bool) raises:
    """The pil passes over `buf0` (its first img_count(in_d) words, `cap` words long) into the caller's output
    `dst` (`stays`: device memory): operation 4's body, shared with operation 7."""
    var kind = p[PW_FILTER]
    var pi = _pass_plan(rank, in_d, out_d)
    var kmax = 1
    var omax = 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if p[PW_NEED + ax] != 0:
            var ks = 1 if kind == IMG_PIL_NEAREST else img_pil_ksize(in_d[ax], out_d[ax], Float32(f[PF_BOX0 + ax]),
                                                                      Float32(f[PF_BOX1 + ax]), img_pil_support(kind))
            kmax = max(kmax, out_d[ax] * ks)
            omax = max(omax, out_d[ax])
    var buf1 = ctx.enqueue_create_buffer[DType.float32](cap)
    var bounds = ctx.enqueue_create_buffer[DType.int32](2 * omax)
    var kk = ctx.enqueue_create_buffer[DType.float32](kmax)
    var pib = _up_i32(ctx, pi)
    var in1 = False
    var ax = rank - 1
    while ax >= 0:  # driver-loop: over the resized axes, last first (at most IMG_MAX_RANK)
        if p[PW_NEED + ax] != 0:
            var box0 = Float32(f[PF_BOX0 + ax])
            var box1 = Float32(f[PF_BOX1 + ax])
            var scale = Float32(Float64(box1 - box0) / Float64(out_d[ax]))
            var ks = 1 if kind == IMG_PIL_NEAREST else img_pil_ksize(in_d[ax], out_d[ax], box0, box1, img_pil_support(kind))
            ctx.enqueue_function[img_pil_coeff_kernel](
                bounds.unsafe_ptr(), kk.unsafe_ptr(), Int32(out_d[ax]), Int32(in_d[ax]), box0, scale, Int32(kind),
                Int32(ks), grid_dim=(_grid(out_d[ax]), 1, 1), block_dim=(IMG_TPB, 1, 1))
            var n = _pass_count_host(ax, rank, in_d, out_d)
            if in1:
                ctx.enqueue_function[img_pil_pass_kernel](
                    buf1.unsafe_ptr(), buf0.unsafe_ptr(), bounds.unsafe_ptr(), kk.unsafe_ptr(), Int32(ks), Int32(ax),
                    pib.unsafe_ptr(), Int32(kind), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(IMG_TPB, 1, 1))
            else:
                ctx.enqueue_function[img_pil_pass_kernel](
                    buf0.unsafe_ptr(), buf1.unsafe_ptr(), bounds.unsafe_ptr(), kk.unsafe_ptr(), Int32(ks), Int32(ax),
                    pib.unsafe_ptr(), Int32(kind), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(IMG_TPB, 1, 1))
            in1 = not in1
        ax -= 1
    ctx.synchronize()
    var n_out = img_count(out_d, rank)
    if in1:
        _land(ctx, buf1, n_out, dst, stays)
    else:
        _land(ctx, buf0, n_out, dst, stays)
    _ = pib^
    _ = kk^
    _ = bounds^
    _ = buf1^


def _pass_count_host(axis: Int, rank: Int, in_d: List[Int], out_d: List[Int]) -> Int:
    """`img_pass_count` on the host's own length lists (the launch size of one pass)."""
    var n = 1
    for b in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        n *= out_d[b] if b >= axis else in_d[b]
    return n


def image_area_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 5: the area (adaptive average) resize, one pass per resized axis, the last axis first."""
    var rank = p[AW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, AW_IN, rank, "input")
    var out_d = img_dims(p, AW_OUT, rank, "output")
    var pi = _pass_plan(rank, in_d, out_d)
    var cap = _pass_max(rank, in_d, out_d)
    var n_in = img_count(in_d, rank)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var buf0 = img_own(ctx, a[0], n_in, img_there(there, 0), cap)
    var buf1 = ctx.enqueue_create_buffer[DType.float32](cap)
    var pib = _up_i32(ctx, pi)
    var in1 = False
    var ax = rank - 1
    while ax >= 0:  # driver-loop: over the resized axes, last first (at most IMG_MAX_RANK)
        if in_d[ax] != out_d[ax]:
            var n = _pass_count_host(ax, rank, in_d, out_d)
            if in1:
                ctx.enqueue_function[img_area_pass_kernel](
                    buf1.unsafe_ptr(), buf0.unsafe_ptr(), Int32(ax), pib.unsafe_ptr(), Int32(n),
                    grid_dim=(_grid(n), 1, 1), block_dim=(IMG_TPB, 1, 1))
            else:
                ctx.enqueue_function[img_area_pass_kernel](
                    buf0.unsafe_ptr(), buf1.unsafe_ptr(), Int32(ax), pib.unsafe_ptr(), Int32(n),
                    grid_dim=(_grid(n), 1, 1), block_dim=(IMG_TPB, 1, 1))
            in1 = not in1
        ax -= 1
    ctx.synchronize()
    var n_out = img_count(out_d, rank)
    if in1:
        _land(ctx, buf1, n_out, a[1], img_there(there, 1))
    else:
        _land(ctx, buf0, n_out, a[1], img_there(there, 1))
    _ = pib^
    _ = buf1^
    _ = buf0^


def _label_spline_device(ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], rank: Int, in_d: List[Int],
                         out_d: List[Int], orders: List[Int], rule: Int) raises -> DeviceBuffer[DType.float32]:
    """One label stage of spline order 2..5 (image/resample_body.mojo "label splines"): the label range and the
    integer check (one min / max, one scan, ONE three-word read: the stack's size comes from it), then per chunk
    of label values the one-hot stack, the padded prefilter and gather of the image path, and the pick. Paid only
    by a label resample of order 2..5."""
    var n_in = img_count(in_d, rank)
    var n_out = img_count(out_d, rank)
    var words = List[Float32](length=3, fill=Float32(0))
    var b = _up_f32(ctx, words)
    var plan_words = _pass_plan(rank, in_d, out_d)
    var pib = _up_i32(ctx, plan_words)
    _minmax_device(ctx, src.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                   b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                   pib.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), IW_IN, 0, 1, n_in, 0)
    ctx.enqueue_function[img_label_scan_kernel](
        src.unsafe_ptr(), b.unsafe_ptr(), Int32(n_in), grid_dim=(_grid(n_in), 1, 1), block_dim=(IMG_TPB, 1, 1))
    var got = List[Float32](length=3, fill=Float32(0))
    transfer_download_f32_into[_IMG_POOL](ctx, b, 3, f32_ptr(Int(got.unsafe_ptr())))
    var n_labels = img_label_count(got[0], got[1], got[2] == Float32(0))
    var lo = got[0]
    var k = img_label_chunk(rank, in_d, out_d, orders, n_labels)
    var dst = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
    var stack = ctx.enqueue_create_buffer[DType.float32](max(k * n_in, 1))
    var nocoords = ctx.enqueue_create_buffer[DType.float32](1)
    # perf-audit-12: the stack stage's plan, its uploaded words and its coefficient and output blocks depend only on
    # the chunk size, so they are made once for k (and once more for a short last chunk), not per chunk; the queue
    # is in order (the next chunk's one-hot launch follows this chunk's pick), so it drains once, after the loop.
    var st = img_label_stack_stage(rank, in_d, out_d, orders, min(k, max(n_labels, 1)))
    var st_k = min(k, max(n_labels, 1))
    var pib_s = _up_i32(ctx, st.pi)
    var pfb_s = _up_f32(ctx, st.pf)
    var coef_s = ctx.enqueue_create_buffer[DType.float32](st.n_coef if st.npad > 0 else 1)
    var y = ctx.enqueue_create_buffer[DType.float32](max(st.n_out, 1))
    var held = List[DeviceBuffer[DType.float32]]()
    var held_i = List[DeviceBuffer[DType.int32]]()
    var c0 = 0
    while c0 < n_labels:  # driver-loop: over chunks of label values (the memory bound's structure, ascending)
        var kc = min(k, n_labels - c0)
        var first = lo + Float32(c0)
        if kc != st_k:
            # the short last chunk: its own plan and blocks, once; the k-sized ones stay held to the drain
            held.append(coef_s^)
            held.append(y^)
            held.append(pfb_s^)
            held_i.append(pib_s^)
            st = img_label_stack_stage(rank, in_d, out_d, orders, kc)
            st_k = kc
            pib_s = _up_i32(ctx, st.pi)
            pfb_s = _up_f32(ctx, st.pf)
            coef_s = ctx.enqueue_create_buffer[DType.float32](st.n_coef if st.npad > 0 else 1)
            y = ctx.enqueue_create_buffer[DType.float32](max(st.n_out, 1))
        ctx.enqueue_function[img_onehot_kernel](
            src.unsafe_ptr(), stack.unsafe_ptr(), Int32(n_in), first, Int32(kc * n_in),
            grid_dim=(_grid(kc * n_in), 1, 1), block_dim=(IMG_TPB, 1, 1))
        _stage_device_run(ctx, stack, st, nocoords.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), -1, pib_s, pfb_s,
                          coef_s, y)
        ctx.enqueue_function[img_label_pick_kernel](
            y.unsafe_ptr(), dst.unsafe_ptr(), Int32(n_out), Int32(kc), first, Int32(rule), Int32(1 if c0 == 0 else 0),
            grid_dim=(_grid(n_out), 1, 1), block_dim=(IMG_TPB, 1, 1))
        c0 += kc
    ctx.synchronize()
    _ = y^  # read by the picks above; drained
    _ = coef_s^
    _ = pib_s^
    _ = pfb_s^
    _ = held^
    _ = held_i^
    _ = nocoords^
    _ = stack^
    _ = pib^
    _ = b^
    _ = len(words)
    _ = len(plan_words)
    _ = len(got)
    return dst^


def _top_order(o: List[Int], rank: Int) -> Int:
    var t = -1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if o[ax] > t:
            t = o[ax]
    return t


def image_labels_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 6: the label resample (nnU-Net's resize_segmentation and its separate-z form): an order-1 stage
    is the label vote, an order-0 stage the nearest gather (exact label words), an order 2..5 stage the label
    splines (`_label_spline_device`)."""
    var rank = p[LW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, LW_IN, rank, "input")
    var mid_d = img_dims(p, LW_MID, rank, "intermediate")
    var out_d = img_dims(p, LW_OUT, rank, "output")
    var stages = p[LW_STAGES]
    var o1 = _orders(p, LW_ORD1, rank)
    var d1 = mid_d.copy() if stages == 2 else out_d.copy()
    var n_in = img_count(in_d, rank)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = img_up(ctx, a[0], n_in, img_there(there, 0))  # (read alone: no stage below prefilters it)
    var stays = img_there(there, 1)
    var nocoords = ctx.enqueue_create_buffer[DType.float32](1)
    var y: DeviceBuffer[DType.float32]
    if _top_order(o1, rank) >= 2:
        y = _label_spline_device(ctx, x, rank, in_d, d1, o1, 0)
    else:
        var s1 = img_stage(rank, in_d, d1, o1, IMG_MODE_NEAREST, IMG_RULE_GRID, False, Float32(0))
        y = _stage_device(ctx, x, s1, nocoords.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                          0 if _any_order(o1, rank, 1) else -1)
    if stages == 2:
        var o2 = _orders(p, LW_ORD2, rank)
        var y2: DeviceBuffer[DType.float32]
        if _top_order(o2, rank) >= 2:
            y2 = _label_spline_device(ctx, y, rank, mid_d, out_d, o2, 1)
        else:
            var s2 = img_stage(rank, mid_d, out_d, o2, IMG_MODE_NEAREST, IMG_RULE_GRID, False, Float32(0))
            y2 = _stage_device(ctx, y, s2, nocoords.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                               1 if _any_order(o2, rank, 1) else -1)
        _land(ctx, y2, img_count(out_d, rank), a[1], stays)
        _ = y2^
    else:
        _land(ctx, y, img_count(d1, rank), a[1], stays)
    _ = y^
    _ = nocoords^
    _ = x^


def _any_order(o: List[Int], rank: Int, want: Int) -> Bool:
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if o[ax] == want:
            return True
    return False

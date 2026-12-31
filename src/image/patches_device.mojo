# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IMAGE PATCHES AND PIXEL GRAPHS ON THE DEVICE (lane w742, 2026-12-23): the launches of image/patches_body.mojo's
bodies, the ones the host column (image/host/patches_host.mojo) calls. One upload of the input, the launches, one
download into the caller's (or the RESULT's) words; no host step over pixels or patches.

  patches         drawn patches: one thread a patch for its first word, then one thread an output word (the gather);
                  every patch in order: the gather alone (a patch's first word is a formula)
  reconstruction  one thread a pixel
  graph           no mask: one thread a voxel writes its row (the row starts are a formula). A mask: one thread a voxel
                  counts its row, two exclusive scans (core/fast_radix_sort.mojo) number the kept voxels and place the
                  rows, the two totals are read back (they size the answer), then the same launch writes the rows"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_zero import enqueue_fill
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.device_lent import LentAnswers, answer_land, answer_words, lent_words
from core.fn_entry_kit import FN_F32, FnResult
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import (
    TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_i32_into, transfer_download_list,
    transfer_upload_ptr,
)
from image.patches_body import (
    ImgI64Ptr, PatchPlan, grid_fill, grid_row_count, grid_row_start, patch_pixel, patch_start_all, patch_start_drawn,
)
from image.patches_result import GridPlan, graph_alloc
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, _IMG_POOL

#: The int32 columns' download stages (a slot holds stages of one element type: core/transfer.mojo); the float32 words
#: use the image family's own.
comptime _I32_POOL = ("MojolearnImageIndexStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnImageIndexStagesFastV1")


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return max((n + IMG_TPB - 1) // IMG_TPB, 1)


# ---------------------------------------------------------------------------------------------------- kernels


def patch_draw_kernel(starts: ImgI32Ptr, patches: Int32, per_image: Int32, h: Int32, w: Int32, c: Int32, ph: Int32,
                      pw: Int32, seed_low: UInt32, seed_high: UInt32):
    var q = _gid()
    if q < Int(patches):
        starts[unsafe_offset=q] = Int32(patch_start_drawn(q, Int(per_image), Int(h), Int(w), Int(c), Int(ph), Int(pw), seed_low,
                                            seed_high))


def patch_gather_kernel(src: ImgF32Ptr, starts: ImgI32Ptr, dst: ImgF32Ptr, n_out: Int32, drawn: Int32,
                        per_image: Int32, h: Int32, w: Int32, c: Int32, ph: Int32, pw: Int32):
    """Word t of the patches: patch q = t / its words, row r of it, word b of the row."""
    var t = _gid()
    if t >= Int(n_out):
        return
    var run = Int(pw) * Int(c)
    var size = Int(ph) * run
    var q = t // size
    var e = t - q * size
    var r = e // run
    var start = Int(starts[unsafe_offset=q]) if drawn != 0 else patch_start_all(q, Int(per_image), Int(h), Int(w), Int(c), Int(pw))
    dst[unsafe_offset=t] = src[unsafe_offset=start + r * Int(w) * Int(c) + (e - r * run)]


def patch_pixel_kernel(patches: ImgF32Ptr, dst: ImgF32Ptr, n_out: Int32, given: Int32, h: Int32, w: Int32, c: Int32,
                       ph: Int32, pw: Int32):
    var t = _gid()
    if t < Int(n_out):
        dst[unsafe_offset=t] = patch_pixel(patches, Int(given), t, Int(h), Int(w), Int(c), Int(ph), Int(pw))


def grid_count_kernel(mask: ImgF32Ptr, rank: ImgI32Ptr, start: ImgI32Ptr, nx: Int32, ny: Int32, nz: Int32):
    """The scans' inputs: 1 for a kept voxel, and its row's entries; both 0 at the word past the last voxel."""
    var v = _gid()
    var whole = Int(nx) * Int(ny) * Int(nz)
    if v > whole:
        return
    var entries = Int32(0)
    if v < whole:
        entries = grid_row_count(mask, v, Int(nx), Int(ny), Int(nz))
    rank[unsafe_offset=v] = Int32(1) if entries > 0 else Int32(0)  # a kept voxel's row holds the voxel itself
    start[unsafe_offset=v] = entries


def grid_totals_kernel(rank: ImgI32Ptr, start: ImgI32Ptr, whole: Int32, totals: ImgI32Ptr):
    if _gid() == 0:
        totals[unsafe_offset=0] = rank[unsafe_offset=Int(whole)]
        totals[unsafe_offset=1] = start[unsafe_offset=Int(whole)]


def grid_fill_kernel(img: ImgF32Ptr, rank: ImgI32Ptr, start: ImgI32Ptr, indptr: ImgI64Ptr, indices: ImgI32Ptr,
                     data: ImgF32Ptr, nx: Int32, ny: Int32, nz: Int32, weighted: Int32, masked: Int32, side: Int32,
                     dense: Int32):
    var v = _gid()
    if v <= Int(nx) * Int(ny) * Int(nz):
        grid_fill(v, Int(nx), Int(ny), Int(nz), img, weighted != 0, rank, start, masked != 0, Int(side), dense != 0,
                  indptr, indices, data)


# ---------------------------------------------------------------------------------------------------- runs


def _pixels(ctx: DeviceContext, address: Int, count: Int, there: Bool) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 of an input: where they lie (`there`: lent on the device, core/device_lent.mojo), else the one upload."""
    if there:
        return lent_words[DType.float32](ctx, address, count, True)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), count, count)


def _pixels_out(ctx: DeviceContext, y: DeviceBuffer[DType.float32], count: Int, dst: Int, there: Bool) raises:
    """The answer `y` of `answer_words`: published where it lies (`there`), else downloaded into `dst`. Waits."""
    if there:
        answer_land(ctx, y, dst, count, True, FN_F32)
        ctx.synchronize()
    else:
        transfer_download_f32_into[_IMG_POOL](ctx, y, count, f32_ptr(dst))


def patches_extract_device(src: Int, p: PatchPlan, dst: Int, there: Bool = False) raises:
    """The patches of the batch at `src` into `dst` (p.patches() x p.patch_words() float32 words); `there`: both addresses are
    device memory."""
    var n_out = p.patches() * p.patch_words()
    if n_out == 0:
        return
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = _pixels(ctx, src, p.words_in(), there)
    var starts = ctx.enqueue_create_buffer[DType.int32](p.patches() if p.drawn else 1)
    var y = answer_words[DType.float32](ctx, dst, n_out, there)
    if p.drawn:
        ctx.enqueue_function[patch_draw_kernel](
            starts.unsafe_ptr(), Int32(p.patches()), Int32(p.per_image), Int32(p.h), Int32(p.w), Int32(p.c),
            Int32(p.ph), Int32(p.pw), UInt32(p.seed & 0xFFFFFFFF), UInt32(p.seed >> 32),
            grid_dim=_grid(p.patches()), block_dim=IMG_TPB)
    ctx.enqueue_function[patch_gather_kernel](
        x.unsafe_ptr(), starts.unsafe_ptr(), y.unsafe_ptr(), Int32(n_out), Int32(1 if p.drawn else 0),
        Int32(p.per_image), Int32(p.h), Int32(p.w), Int32(p.c), Int32(p.ph), Int32(p.pw),
        grid_dim=_grid(n_out), block_dim=IMG_TPB)
    _pixels_out(ctx, y, n_out, dst, there)
    _ = y^
    _ = starts^
    _ = x^


def patches_reconstruct_device(src: Int, given: Int, h: Int, w: Int, c: Int, ph: Int, pw: Int, dst: Int,
                               there: Bool = False) raises:
    """The h x w x c image of the `given` patches at `src` into `dst`; `there`: both addresses are device memory."""
    var n_out = h * w * c
    var n_in = given * ph * pw * c
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = _pixels(ctx, src, n_in, there)
    var y = answer_words[DType.float32](ctx, dst, n_out, there)
    ctx.enqueue_function[patch_pixel_kernel](
        x.unsafe_ptr(), y.unsafe_ptr(), Int32(n_out), Int32(given), Int32(h), Int32(w), Int32(c), Int32(ph),
        Int32(pw), grid_dim=_grid(n_out), block_dim=IMG_TPB)
    _pixels_out(ctx, y, n_out, dst, there)
    _ = y^
    _ = x^


def grid_graph_device(g: GridPlan, mut result: FnResult) raises:
    """`grid_graph_device` of an image and a mask in host memory."""
    var none = LentAnswers(False)
    grid_graph_device(g, result, False, False, none)


def grid_graph_device(g: GridPlan, mut result: FnResult, image_there: Bool, mask_there: Bool, mut answers: LentAnswers) raises:
    """The graph of the grid into the RESULT's fields. An absent image or mask is a one-word buffer no row reads. `image_there`,
    `mask_there`: lent on the device; `answers.there`: the arrays of the graph then stay there (its shape is two numbers)."""
    var stays = answers.there
    var whole = g.voxels()
    var masked = g.mask != 0
    var weighted = g.image != 0
    var nx = Int32(g.nx)
    var ny = Int32(g.ny)
    var nz = Int32(g.nz)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var words = whole + 1 if masked else 1
    var rank = ctx.enqueue_create_buffer[DType.int32](words)
    var start = ctx.enqueue_create_buffer[DType.int32](words)
    var side = whole
    var entries = 0
    if masked:
        var keep = _pixels(ctx, g.mask, whole, mask_there)
        var sums = ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(words), 1))
        var totals = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_function[grid_count_kernel](
            keep.unsafe_ptr(), rank.unsafe_ptr(), start.unsafe_ptr(), nx, ny, nz, grid_dim=_grid(words),
            block_dim=IMG_TPB)
        frs_exclusive_scan(ctx, rank, words, sums)
        frs_exclusive_scan(ctx, start, words, sums)
        ctx.enqueue_function[grid_totals_kernel](
            rank.unsafe_ptr(), start.unsafe_ptr(), Int32(whole), totals.unsafe_ptr(), grid_dim=1,
            block_dim=IMG_TPB)
        var found = transfer_download_list[DType.int32](ctx, totals, 2)
        side = Int(found[0])
        entries = Int(found[1])
        _ = totals^
        _ = sums^
        _ = keep^
    else:
        entries = grid_row_start(whole, g.nx, g.ny, g.nz)
    var fields = graph_alloc(result, g.dense, side, entries, answers)
    var x: DeviceBuffer[DType.float32]
    if weighted:
        x = _pixels(ctx, g.image, whole, image_there)
    else:
        x = ctx.enqueue_create_buffer[DType.float32](1)
    var cells = side * side if g.dense else entries
    var data = answer_words[DType.float32](ctx, Int(fields.data), cells, stays)
    var indices = answer_words[DType.int32](ctx, Int(fields.indices), 0 if g.dense else entries, stays)
    var indptr = answer_words[DType.int64](ctx, Int(fields.indptr), 0 if g.dense else side + 1, stays)
    if g.dense:
        enqueue_fill(ctx, data, Float32(0))
    ctx.enqueue_function[grid_fill_kernel](
        x.unsafe_ptr(), rank.unsafe_ptr(), start.unsafe_ptr(), indptr.unsafe_ptr(), indices.unsafe_ptr(),
        data.unsafe_ptr(), nx, ny, nz, Int32(1 if weighted else 0), Int32(1 if masked else 0), Int32(side),
        Int32(1 if g.dense else 0), grid_dim=_grid(whole + 1), block_dim=IMG_TPB)
    if stays:
        answer_land(ctx, data, Int(fields.data), cells, True, FN_F32)  # (whole numbers hold no NaN to publish)
        ctx.synchronize()
        answers.give(result)
    else:
        if not g.dense:
            ctx.enqueue_copy(dst_ptr=fields.indptr, src_buf=indptr)
            transfer_download_i32_into[_I32_POOL](ctx, indices, entries, fields.indices)
        transfer_download_f32_into[_IMG_POOL](ctx, data, cells, fields.data)
    if cells == 0:
        ctx.synchronize()  # a graph of no pixel downloads no value: nothing above waited for its one offset
    _ = indptr^
    _ = indices^
    _ = data^
    _ = x^
    _ = start^
    _ = rank^

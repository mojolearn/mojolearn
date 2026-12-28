# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TRANSFORMS ON THE DEVICE (lane w753, 2026-12-23; exact words since lane w753a): one upload, a launch that
marks the zeros, one launch an axis with a thread a line (image/ndi_distance.mojo), a launch for each answer asked, one
download of each. The metric, the words' width and whether zeros are carried are the launch's own kernel.

A chamfer transform steps all the elements at once until no count changes, once with the first steps and once with the
second, the host reading one flag every NDI_SETTLE_STEPS steps; the zeros are found afterwards, each element pointing at
the neighbour its count came from and the pointers doubled until they end."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_words
from core.hostptr import i32_ptr
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.neural_context import process_ctx
from core.transfer import transfer_download_i32_into, transfer_download_list, transfer_upload_list
from image.ndi_binary import NDI_SETTLE_STEPS
from image.ndi_binary_device import ndi_change_kernel
from image.ndi_device import _gid, _grid, ndi_buffer
from image.ndi_distance import (
    NDI_CHAMFER, NDI_CHESSBOARD, NDI_EUCLIDEAN, NdiDistance, ndi_box_last, ndi_chamfer_point, ndi_chessboard_line,
    ndi_distance_index, ndi_distance_root, ndi_envelope_line, ndi_last_zero_line, ndi_sampled_distance,
    ndi_sampled_line, ndi_taxicab_line,
)
from image.ndi_fourier import NdiU64Ptr
from image.patches_device import _I32_POOL
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, img_stays, img_up
from medimg.body import mi_line_base


def ndi_distance_start_kernel[T: DType](x: ImgF32Ptr, g: MutPointer[Scalar[T], MutAnyOrigin], site: ImgI32Ptr,
                                        n: Int32, sites: Int32):
    """0 and its own number at a 0, all bits 1 (-1 in a signed word) and no number elsewhere."""
    var t = _gid()
    if t >= Int(n):
        return
    var zero = x[unsafe_offset=t] == Float32(0)
    g[unsafe_offset=t] = Scalar[T](0) if zero else ~Scalar[T](0)
    if sites != 0:
        site[unsafe_offset=t] = Int32(t) if zero else Int32(-1)


def ndi_envelope_kernel[T: DType, FROM: Bool, LAST: Bool](
    src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin], near: ImgI32Ptr,
    nearest: ImgI32Ptr, v: ImgI32Ptr, z: ImgI32Ptr, lines: Int32, n: Int32, stride: Int32):
    var l = _gid()
    if l < Int(lines):
        ndi_envelope_line[T, FROM, LAST](src, dst, near, nearest, v.unsafe_offset(l * Int(n)), z.unsafe_offset(l * Int(n)),
                                         mi_line_base(l, Int(stride), Int(n)), Int(stride), Int(n))


def ndi_sampled_kernel[LAST: Bool](src: NdiU64Ptr, dst: NdiU64Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr, v: ImgI32Ptr,
                                   steps: NdiU64Ptr, lines: Int32, n: Int32, stride: Int32, axis: Int32):
    var l = _gid()
    if l < Int(lines):
        ndi_sampled_line[LAST](src, dst, near, nearest, v.unsafe_offset(l * Int(n)), mi_line_base(l, Int(stride), Int(n)),
                               Int(stride), Int(n), steps[unsafe_offset=Int(axis)])


def ndi_taxicab_kernel[FROM: Bool](src: ImgI32Ptr, dst: ImgI32Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr, v: ImgI32Ptr,
                                   lines: Int32, n: Int32, stride: Int32):
    var l = _gid()
    if l < Int(lines):
        ndi_taxicab_line[FROM](src, dst, near, nearest, v.unsafe_offset(l * Int(n)), mi_line_base(l, Int(stride), Int(n)),
                               Int(stride), Int(n))


def ndi_chessboard_kernel(src: ImgI32Ptr, dst: ImgI32Ptr, lines: Int32, n: Int32, stride: Int32):
    var l = _gid()
    if l < Int(lines):
        ndi_chessboard_line(src, dst, mi_line_base(l, Int(stride), Int(n)), Int(stride), Int(n))


def ndi_last_zero_kernel(distance: ImgI32Ptr, behind: ImgI32Ptr, lines: Int32, n: Int32):
    var l = _gid()
    if l < Int(lines):
        ndi_last_zero_line(distance, behind, l * Int(n), Int(n))


def ndi_box_kernel(distance: ImgI32Ptr, behind: ImgI32Ptr, site: ImgI32Ptr, g: ImgI32Ptr, rank: Int32, n: Int32):
    var t = _gid()
    if t < Int(n):
        site[unsafe_offset=t] = ndi_box_last(distance, behind, g, Int(rank), t)


def ndi_distance_root_kernel[T: DType](g: MutPointer[Scalar[T], MutAnyOrigin], dst: NdiU64Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_distance_root(Int(g[unsafe_offset=t]))


def ndi_sampled_root_kernel(site: ImgI32Ptr, dst: NdiU64Ptr, g: ImgI32Ptr, steps: NdiU64Ptr, rank: Int32, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_sampled_distance(Int(site[unsafe_offset=t]), g, steps, Int(rank), t)


def ndi_distance_index_kernel(site: ImgI32Ptr, dst: ImgI32Ptr, n: Int32, stride: Int32, d: Int32, at: Int32):
    """One axis' positions, the words at + t."""
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=Int(at) * Int(n) + t] = ndi_distance_index(site[unsafe_offset=t], Int(stride), Int(d))


def ndi_chamfer_step_kernel(src: ImgI32Ptr, dst: ImgI32Ptr, g: ImgI32Ptr, rank: Int32, m: Int32, n: Int32):
    var t = _gid()
    if t < Int(n):
        var via = -1
        dst[unsafe_offset=t] = ndi_chamfer_point(src[unsafe_offset=t], src, g, Int(rank), Int(m), t, via)


def ndi_chamfer_link_kernel(before: ImgI32Ptr, after: ImgI32Ptr, g: ImgI32Ptr, link: ImgI32Ptr, rank: Int32, m: Int32,
                            n: Int32):
    """The element a count came from: itself where the steps left it as it was."""
    var t = _gid()
    if t < Int(n):
        var via = -1
        _ = ndi_chamfer_point(before[unsafe_offset=t], after, g, Int(rank), Int(m), t, via)
        link[unsafe_offset=t] = Int32(via if via >= 0 else t)


def ndi_chamfer_double_kernel(link: ImgI32Ptr, dst: ImgI32Ptr, n: Int32):
    """dst = link[link]."""
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = link[unsafe_offset=Int(link[unsafe_offset=t])]


def ndi_chamfer_join_kernel(first: ImgI32Ptr, link: ImgI32Ptr, dst: ImgI32Ptr, n: Int32):
    """dst = first[link]."""
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = first[unsafe_offset=Int(link[unsafe_offset=t])]


def _f64_into(ctx: DeviceContext, words: DeviceBuffer[DType.uint64], p: NdiDistance) raises:
    """The distances into the caller's float64 array, or the device words they stay in (lane w912)."""
    if p.stays:
        img_stays[DType.uint64](ctx, words, p.distances, p.n, MEMBER_F64)
        return
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p.distances), src_buf=words)
    ctx.synchronize()


def _i32_into(ctx: DeviceContext, words: DeviceBuffer[DType.int32], n: Int, address: Int, stays: Bool) raises:
    """The first n words into the caller's int32 array, or the device words they stay in."""
    if stays:
        img_stays[DType.int32](ctx, words, address, n, MEMBER_I32)
    else:
        transfer_download_i32_into[_I32_POOL](ctx, words, n, i32_ptr(address))


def _positions(ctx: DeviceContext, p: NdiDistance, sites: DeviceBuffer[DType.int32]) raises:
    """The positions of the zeros numbered `sites`, one array for each axis."""
    var rank = len(p.dims)
    var where = answer_words[DType.int32](ctx, p.indices, rank * p.n, p.stays)
    var site: ImgI32Ptr = sites.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    for a in range(rank):  # driver-loop: over the array's axes
        ctx.enqueue_function[ndi_distance_index_kernel](
            site, where.unsafe_ptr(), Int32(p.n), Int32(p.strides[a]), Int32(p.dims[a]), Int32(a),
            grid_dim=_grid(p.n), block_dim=IMG_TPB)
    _i32_into(ctx, where, rank * p.n, p.indices, p.stays)
    _ = where^


def _start[T: DType](ctx: DeviceContext, src: Int, lent: Bool, g: MutPointer[Scalar[T], MutAnyOrigin], site: ImgI32Ptr,
                     n: Int, sites: Bool) raises:
    """The array uploaded, or read where it is `lent`, and its zeros marked."""
    var x = img_up(ctx, src, n, lent)
    ctx.enqueue_function[ndi_distance_start_kernel[T]](
        x.unsafe_ptr(), g, site, Int32(n), Int32(1 if sites else 0), grid_dim=_grid(n), block_dim=IMG_TPB)
    ctx.synchronize()  # the array is let go here: the passes read the marks alone
    _ = x^


def _pair[T: DType](ctx: DeviceContext, n: Int) raises -> List[DeviceBuffer[T]]:
    var held = List[DeviceBuffer[T]]()
    held.append(ctx.enqueue_create_buffer[T](n))
    held.append(ctx.enqueue_create_buffer[T](n))
    return held^


def _lengths(p: NdiDistance) -> List[Int32]:
    """The array's lengths, then its steps."""
    var words = List[Int32]()
    for a in range(len(p.dims)):  # small-loop(the array's axes)
        words.append(Int32(p.dims[a]))
    for a in range(len(p.dims)):  # small-loop(the array's axes)
        words.append(Int32(p.strides[a]))
    return words^


def _envelope[T: DType, FROM: Bool, LAST: Bool](
    ctx: DeviceContext, p: NdiDistance, a: Int, held: List[DeviceBuffer[T]], sites: List[DeviceBuffer[DType.int32]],
    cur: Int, v: ImgI32Ptr, z: ImgI32Ptr) raises:
    var lines = p.n // p.dims[a]
    ctx.enqueue_function[ndi_envelope_kernel[T, FROM, LAST]](
        ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), ndi_buffer(sites, cur), ndi_buffer(sites, 1 - cur), v, z,
        Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]), grid_dim=_grid(lines), block_dim=IMG_TPB)


def _euclidean[T: DType](ctx: DeviceContext, src: Int, p: NdiDistance) raises:
    var n = p.n
    var tracked = p.tracked()
    var held = _pair[T](ctx, n)
    var sites = _pair[DType.int32](ctx, n if tracked else 1)
    _start[T](ctx, src, p.lent, ndi_buffer(held, 0), ndi_buffer(sites, 0), n, tracked)
    var scratch = _pair[DType.int32](ctx, n)
    var v = ndi_buffer(scratch, 0)
    var z = ndi_buffer(scratch, 1)
    var cur = 0
    for k in range(len(p.dims)):  # driver-loop: over the array's axes
        var a = p.axis(k)
        if p.dims[a] <= 1:
            continue
        if not tracked:
            _envelope[T, False, False](ctx, p, a, held, sites, cur, v, z)
        elif p.last:
            _envelope[T, True, True](ctx, p, a, held, sites, cur, v, z)
        else:
            _envelope[T, True, False](ctx, p, a, held, sites, cur, v, z)
        cur = 1 - cur
    if p.distances != 0:
        var roots = answer_words[DType.uint64](ctx, p.distances, n, p.stays)
        ctx.enqueue_function[ndi_distance_root_kernel[T]](
            ndi_buffer(held, cur), roots.unsafe_ptr(), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        _f64_into(ctx, roots, p)
        _ = roots^
    if p.indices != 0:
        _positions(ctx, p, sites[cur])
    _ = scratch^
    _ = sites^
    _ = held^


def _sampled[LAST: Bool](ctx: DeviceContext, p: NdiDistance, a: Int, held: List[DeviceBuffer[DType.uint64]],
                         sites: List[DeviceBuffer[DType.int32]], cur: Int, v: ImgI32Ptr, steps: NdiU64Ptr) raises:
    var lines = p.n // p.dims[a]
    ctx.enqueue_function[ndi_sampled_kernel[LAST]](
        ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), ndi_buffer(sites, cur), ndi_buffer(sites, 1 - cur), v, steps,
        Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]), Int32(a), grid_dim=_grid(lines), block_dim=IMG_TPB)


def _spaced(ctx: DeviceContext, src: Int, p: NdiDistance) raises:
    var n = p.n
    var rank = len(p.dims)
    var held = _pair[DType.uint64](ctx, n)
    var sites = _pair[DType.int32](ctx, n)
    _start[DType.uint64](ctx, src, p.lent, ndi_buffer(held, 0), ndi_buffer(sites, 0), n, True)
    var scratch = ctx.enqueue_create_buffer[DType.int32](n)
    var spacing = transfer_upload_list[DType.uint64](ctx, p.steps, rank, rank)
    var v: ImgI32Ptr = scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var steps: NdiU64Ptr = spacing.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cur = 0
    for k in range(rank):  # driver-loop: over the array's axes
        var a = p.axis(k)
        if p.dims[a] <= 1:
            continue
        if p.last:
            _sampled[True](ctx, p, a, held, sites, cur, v, steps)
        else:
            _sampled[False](ctx, p, a, held, sites, cur, v, steps)
        cur = 1 - cur
    if p.distances != 0:
        var g = transfer_upload_list[DType.int32](ctx, _lengths(p), 2 * rank, 2 * rank)
        ctx.enqueue_function[ndi_sampled_root_kernel](
            ndi_buffer(sites, cur), ndi_buffer(held, 0), g.unsafe_ptr(), steps, Int32(rank), Int32(n),
            grid_dim=_grid(n), block_dim=IMG_TPB)
        _f64_into(ctx, held[0], p)
        _ = g^
    if p.indices != 0:
        _positions(ctx, p, sites[cur])
    _ = spacing^
    _ = scratch^
    _ = sites^
    _ = held^


def _counted(ctx: DeviceContext, src: Int, p: NdiDistance) raises:
    """The taxicab and the chessboard distances."""
    var n = p.n
    var rank = len(p.dims)
    var tracked = p.tracked()
    var held = _pair[DType.int32](ctx, n)
    var sites = _pair[DType.int32](ctx, n if p.indices != 0 else 1)
    _start[DType.int32](ctx, src, p.lent, ndi_buffer(held, 0), ndi_buffer(sites, 0), n, tracked)
    var scratch = ctx.enqueue_create_buffer[DType.int32](1 if p.metric == NDI_CHESSBOARD else n)
    var v: ImgI32Ptr = scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cur = 0
    for k in range(rank):  # driver-loop: over the array's axes
        var a = p.axis(k)
        if p.dims[a] <= 1:
            continue
        var lines = n // p.dims[a]
        if p.metric == NDI_CHESSBOARD:
            ctx.enqueue_function[ndi_chessboard_kernel](
                ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]),
                grid_dim=_grid(lines), block_dim=IMG_TPB)
        elif tracked:
            ctx.enqueue_function[ndi_taxicab_kernel[True]](
                ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), ndi_buffer(sites, cur), ndi_buffer(sites, 1 - cur), v,
                Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]), grid_dim=_grid(lines), block_dim=IMG_TPB)
        else:
            ctx.enqueue_function[ndi_taxicab_kernel[False]](
                ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), ndi_buffer(sites, 0), ndi_buffer(sites, 1), v,
                Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]), grid_dim=_grid(lines), block_dim=IMG_TPB)
        cur = 1 - cur
    if p.distances != 0:
        _i32_into(ctx, held[cur], n, p.distances, p.stays)
    if p.boxed():
        var d = p.dims[rank - 1]
        ctx.enqueue_function[ndi_last_zero_kernel](
            ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), Int32(n // d), Int32(d), grid_dim=_grid(n // d),
            block_dim=IMG_TPB)
        var g = transfer_upload_list[DType.int32](ctx, _lengths(p), 2 * rank, 2 * rank)
        ctx.enqueue_function[ndi_box_kernel](
            ndi_buffer(held, cur), ndi_buffer(held, 1 - cur), ndi_buffer(sites, cur), g.unsafe_ptr(), Int32(rank),
            Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        _positions(ctx, p, sites[cur])
        _ = g^
    elif tracked:
        _positions(ctx, p, sites[cur])
    _ = scratch^
    _ = sites^
    _ = held^


def _steps(ctx: DeviceContext, held: List[DeviceBuffer[DType.int32]], g: ImgI32Ptr, rank: Int, m: Int, n: Int) raises:
    """Steps from buffer 0 to buffer 1 and back until one changes no count; both hold the answer then. A count only falls
    and is at least 0, so they end."""
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    while True:  # driver-loop: over the steps, until one changes nothing (one word read every NDI_SETTLE_STEPS)
        ctx.enqueue_memset(flag, Int32(0))
        for k in range(NDI_SETTLE_STEPS):  # driver-loop: over the steps between two reads of the flag
            ctx.enqueue_function[ndi_chamfer_step_kernel](
                ndi_buffer(held, k % 2), ndi_buffer(held, 1 - k % 2), g, Int32(rank), Int32(m), Int32(n),
                grid_dim=_grid(n), block_dim=IMG_TPB)
        ctx.enqueue_function[ndi_change_kernel[DType.int32]](
            ndi_buffer(held, 0), ndi_buffer(held, 1), flag.unsafe_ptr(), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        var changed = transfer_download_list[DType.int32](ctx, flag, 1)
        if changed[0] == 0:
            break
    _ = flag^


def _links(ctx: DeviceContext, before: ImgI32Ptr, after: ImgI32Ptr, links: List[DeviceBuffer[DType.int32]],
           g: ImgI32Ptr, rank: Int, m: Int, n: Int) raises -> Int:
    """The element each count of `after` came from through every step taken since `before`: the one of the two buffers of
    `links` it is in. A path has fewer than n steps, so log2(n) doublings end every one."""
    ctx.enqueue_function[ndi_chamfer_link_kernel](
        before, after, g, ndi_buffer(links, 0), Int32(rank), Int32(m), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
    var cur = 0
    var reach = 1
    while reach < n:  # driver-loop: over the doublings
        ctx.enqueue_function[ndi_chamfer_double_kernel](
            ndi_buffer(links, cur), ndi_buffer(links, 1 - cur), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        cur = 1 - cur
        reach *= 2
    return cur


def _chamfer(ctx: DeviceContext, src: Int, p: NdiDistance) raises:
    var n = p.n
    var rank = len(p.dims)
    var tracked = p.indices != 0
    var held = _pair[DType.int32](ctx, n)
    _start[DType.int32](ctx, src, p.lent, ndi_buffer(held, 0), ndi_buffer(held, 1), n, False)
    var g0 = transfer_upload_list[DType.int32](ctx, p.before, len(p.before), len(p.before))
    var g1 = transfer_upload_list[DType.int32](ctx, p.after, len(p.after), len(p.after))
    var first: ImgI32Ptr = g0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var second: ImgI32Ptr = g1.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if not tracked:
        _steps(ctx, held, first, rank, p.count, n)
        _steps(ctx, held, second, rank, p.count, n)
    else:
        var one = _pair[DType.int32](ctx, n)
        var two = _pair[DType.int32](ctx, n)
        var earlier = ctx.enqueue_create_buffer[DType.int32](n)
        var before: ImgI32Ptr = earlier.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_copy(dst_buf=earlier, src_buf=held[0])
        _steps(ctx, held, first, rank, p.count, n)
        var a = _links(ctx, before, ndi_buffer(held, 0), one, first, rank, p.count, n)
        ctx.enqueue_copy(dst_buf=earlier, src_buf=held[0])
        _steps(ctx, held, second, rank, p.count, n)
        var b = _links(ctx, before, ndi_buffer(held, 0), two, second, rank, p.count, n)
        ctx.enqueue_function[ndi_chamfer_join_kernel](
            ndi_buffer(one, a), ndi_buffer(two, b), ndi_buffer(one, 1 - a), Int32(n), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        _positions(ctx, p, one[1 - a])
        _ = earlier^
        _ = one^
        _ = two^
    if p.distances != 0:
        _i32_into(ctx, held[0], n, p.distances, p.stays)
    _ = g1^
    _ = g0^
    _ = held^


def ndi_distance_device(src: Int, p: NdiDistance) raises:
    """The transform of the float32 array at `src` into the addresses of the plan (its `lent` and `stays`: which are device
    memory)."""
    var ctx = process_ctx[IMG_CTX_SLOT]()
    if p.metric == NDI_CHAMFER:
        _chamfer(ctx, src, p)
    elif p.metric != NDI_EUCLIDEAN:
        _counted(ctx, src, p)
    elif p.sampled():
        _spaced(ctx, src, p)
    elif p.wide:
        _euclidean[DType.int64](ctx, src, p)
    else:
        _euclidean[DType.int32](ctx, src, p)

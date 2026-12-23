# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TRANSFORMS ON THE DEVICE (lane w753, 2026-12-23): one upload, a launch that marks the zeros, one launch
an axis with a thread a line (image/ndi_distance.mojo), a launch for each answer asked, one download of each."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.hostptr import f32_ptr, i32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_download_f32_into, transfer_download_i32_into, transfer_upload_ptr
from image.ndi_distance import (
    NDI_CHESSBOARD, NDI_EUCLIDEAN, NDI_TAXICAB, NdiDistance, ndi_distance_count, ndi_distance_index, ndi_distance_line,
    ndi_distance_root,
)
from image.patches_device import _I32_POOL
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, _IMG_POOL
from medimg.body import mi_inf, mi_line_base


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return max((n + IMG_TPB - 1) // IMG_TPB, 1)


def ndi_distance_start_kernel(x: ImgF32Ptr, g: ImgF32Ptr, site: ImgI32Ptr, n: Int32, sites: Int32):
    """0 and its own number at a 0, +inf and no number elsewhere."""
    var t = _gid()
    if t >= Int(n):
        return
    var zero = x[t] == Float32(0)
    g[t] = Float32(0) if zero else mi_inf()
    if sites != 0:
        site[t] = Int32(t) if zero else Int32(-1)


def ndi_distance_line_kernel[METRIC: Int, FROM: Bool](src: ImgF32Ptr, dst: ImgF32Ptr, near: ImgI32Ptr,
                                                      nearest: ImgI32Ptr, v: ImgI32Ptr, z: ImgF32Ptr, lines: Int32,
                                                      n: Int32, stride: Int32, w: Float32):
    var l = _gid()
    if l < Int(lines):
        ndi_distance_line[METRIC, FROM](
            src, dst, near, nearest, v + l * Int(n), z + (l * (Int(n) + 1) if METRIC == NDI_EUCLIDEAN else 0),
            mi_line_base(l, Int(stride), Int(n)), Int(stride), Int(n), w)


def ndi_distance_root_kernel(g: ImgF32Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        g[t] = ndi_distance_root(g[t])


def ndi_distance_count_kernel(g: ImgF32Ptr, dst: ImgI32Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[t] = ndi_distance_count(g[t])


def ndi_distance_index_kernel(site: ImgI32Ptr, dst: ImgI32Ptr, n: Int32, stride: Int32, d: Int32, at: Int32):
    """One axis' positions, the words at + t."""
    var t = _gid()
    if t < Int(n):
        dst[Int(at) * Int(n) + t] = ndi_distance_index(site[t], Int(stride), Int(d))


@always_inline
def _word[dt: DType](buffer: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A buffer as a launch argument."""
    return buffer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _axis_pass[METRIC: Int](ctx: DeviceContext, p: NdiDistance, a: Int, src: ImgF32Ptr, dst: ImgF32Ptr,
                            near: ImgI32Ptr, nearest: ImgI32Ptr, v: ImgI32Ptr, z: ImgF32Ptr) raises:
    var lines = p.n // p.dims[a]
    if p.sites:
        ctx.enqueue_function[ndi_distance_line_kernel[METRIC, True]](
            src, dst, near, nearest, v, z, Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]), p.weights[a],
            grid_dim=_grid(lines), block_dim=IMG_TPB)
    else:
        ctx.enqueue_function[ndi_distance_line_kernel[METRIC, False]](
            src, dst, near, nearest, v, z, Int32(lines), Int32(p.dims[a]), Int32(p.strides[a]), p.weights[a],
            grid_dim=_grid(lines), block_dim=IMG_TPB)


def ndi_distance_device(src: Int, p: NdiDistance) raises:
    """The transform of the float32 array at `src` into the addresses of the plan."""
    var n = p.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var held = List[DeviceBuffer[DType.float32]]()  # the input's words, reused as the passes' second array
    held.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(src), n, n))
    held.append(ctx.enqueue_create_buffer[DType.float32](n))
    var tracked = n if p.sites else 1
    var sites = List[DeviceBuffer[DType.int32]]()
    sites.append(ctx.enqueue_create_buffer[DType.int32](tracked))
    sites.append(ctx.enqueue_create_buffer[DType.int32](tracked))
    var v = ctx.enqueue_create_buffer[DType.int32](n)
    var z = ctx.enqueue_create_buffer[DType.float32](2 * n if p.metric == NDI_EUCLIDEAN else 1)
    ctx.enqueue_function[ndi_distance_start_kernel](
        _word(held[0]), _word(held[1]), _word(sites[1]), Int32(n), Int32(1 if p.sites else 0), grid_dim=_grid(n),
        block_dim=IMG_TPB)
    var cur = 1
    for a in range(len(p.dims)):  # driver-loop: over the array's axes
        if p.dims[a] <= 1:
            continue
        var to = 1 - cur
        if p.metric == NDI_EUCLIDEAN:
            _axis_pass[NDI_EUCLIDEAN](ctx, p, a, _word(held[cur]), _word(held[to]), _word(sites[cur]),
                                      _word(sites[to]), _word(v), _word(z))
        elif p.metric == NDI_TAXICAB:
            _axis_pass[NDI_TAXICAB](ctx, p, a, _word(held[cur]), _word(held[to]), _word(sites[cur]), _word(sites[to]),
                                    _word(v), _word(z))
        else:
            _axis_pass[NDI_CHESSBOARD](ctx, p, a, _word(held[cur]), _word(held[to]), _word(sites[cur]),
                                       _word(sites[to]), _word(v), _word(z))
        cur = to
    if p.distances != 0:
        if p.metric == NDI_EUCLIDEAN:
            ctx.enqueue_function[ndi_distance_root_kernel](
                _word(held[cur]), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
            transfer_download_f32_into[_IMG_POOL](ctx, held[cur], n, f32_ptr(p.distances))
        else:
            ctx.enqueue_function[ndi_distance_count_kernel](
                _word(held[cur]), _word(v), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
            transfer_download_i32_into[_I32_POOL](ctx, v, n, i32_ptr(p.distances))
    if p.sites:
        var rank = len(p.dims)
        var where = ctx.enqueue_create_buffer[DType.int32](rank * n)
        for a in range(rank):  # driver-loop: over the array's axes
            ctx.enqueue_function[ndi_distance_index_kernel](
                _word(sites[cur]), _word(where), Int32(n), Int32(p.strides[a]), Int32(p.dims[a]), Int32(a),
                grid_dim=_grid(n), block_dim=IMG_TPB)
        transfer_download_i32_into[_I32_POOL](ctx, where, rank * n, i32_ptr(p.indices))
        _ = where^
    _ = z^
    _ = v^
    _ = sites^
    _ = held^

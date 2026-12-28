# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CONNECTED FEATURES AND FILLED HOLES IN ANY NUMBER OF DIMENSIONS ON THE DEVICE (lane w753a, 2026-12-23): the medimg
table's operations 15 and 16 (medimg/plan.mojo) for what its three-dimensional kernels do not hold. image/ndi_label.mojo's
steps, a thread an element, the host reading one flag every NDI_SETTLE_STEPS steps; the numbering by the shared exclusive
scan. The holes are image/ndi_binary.mojo's program."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.hostptr import i32_ptr
from core.member_dtypes import MEMBER_I32
from core.neural_context import process_ctx
from core.transfer import transfer_download_i32_into, transfer_download_list, transfer_upload_list
from image.ndi_binary import NDI_SETTLE_STEPS, ndi_fill_program
from image.ndi_binary_device import ndi_change_kernel, ndi_run_binary_device
from image.ndi_device import _gid, _grid, ndi_buffer
from image.ndi_label import (
    NDI_LABEL_NONE, NdiLabelPlan, ndi_fill_dims, ndi_fill_element, ndi_label_point, ndi_label_start,
)
from image.patches_device import _I32_POOL
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, img_stays, img_there, img_up


def ndi_label_start_kernel(x: ImgF32Ptr, dst: ImgI32Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_label_start(x[unsafe_offset=t], t)


def ndi_label_step_kernel(src: ImgI32Ptr, dst: ImgI32Ptr, g: ImgI32Ptr, rank: Int32, m: Int32, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_label_point(src, g, Int(rank), Int(m), t)


def ndi_label_first_kernel(label: ImgI32Ptr, first: ImgI32Ptr, n: Int32):
    """1 at a feature's first element; the word past the last element is 0."""
    var t = _gid()
    if t <= Int(n):
        first[unsafe_offset=t] = Int32(1) if t < Int(n) and label[unsafe_offset=t] == Int32(t) else Int32(0)


def ndi_label_number_kernel(label: ImgI32Ptr, before: ImgI32Ptr, dst: ImgI32Ptr, n: Int32):
    """One more than the features that start before the element's own."""
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = Int32(0) if label[unsafe_offset=t] == NDI_LABEL_NONE else before[unsafe_offset=Int(label[unsafe_offset=t])] + Int32(1)


def ndi_label_device(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """The int32 labels of the float32 array a[0] into a[1]; the number of features. Bit k of `there`: a[k] is device memory
    (lane w912)."""
    var plan = NdiLabelPlan(p)
    var n = plan.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = img_up(ctx, a[0], n, img_there(there, 0))
    var g = transfer_upload_list[DType.int32](ctx, plan.words, len(plan.words), len(plan.words))
    var gp: ImgI32Ptr = g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var held = List[DeviceBuffer[DType.int32]]()
    held.append(ctx.enqueue_create_buffer[DType.int32](n))
    held.append(ctx.enqueue_create_buffer[DType.int32](n))
    ctx.enqueue_function[ndi_label_start_kernel](
        x.unsafe_ptr(), ndi_buffer(held, 0), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    while True:  # driver-loop: over the steps, until one changes nothing (one word read every NDI_SETTLE_STEPS)
        ctx.enqueue_memset(flag, Int32(0))
        for k in range(NDI_SETTLE_STEPS):  # driver-loop: over the steps between two reads of the flag
            ctx.enqueue_function[ndi_label_step_kernel](
                ndi_buffer(held, k % 2), ndi_buffer(held, 1 - k % 2), gp, Int32(plan.rank), Int32(plan.count), Int32(n),
                grid_dim=_grid(n), block_dim=IMG_TPB)
        ctx.enqueue_function[ndi_change_kernel[DType.int32]](
            ndi_buffer(held, 0), ndi_buffer(held, 1), flag.unsafe_ptr(), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        var changed = transfer_download_list[DType.int32](ctx, flag, 1)
        if changed[0] == 0:
            break
    var before = ctx.enqueue_create_buffer[DType.int32](n + 1)
    ctx.enqueue_function[ndi_label_first_kernel](
        ndi_buffer(held, 0), before.unsafe_ptr(), Int32(n), grid_dim=_grid(n + 1), block_dim=IMG_TPB)
    var sums = ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(n + 1), 1))
    frs_exclusive_scan(ctx, before, n + 1, sums)
    ctx.enqueue_function[ndi_label_number_kernel](
        ndi_buffer(held, 0), before.unsafe_ptr(), ndi_buffer(held, 1), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
    if img_there(there, 1):
        img_stays[DType.int32](ctx, held[1], a[1], n, MEMBER_I32)
    else:
        transfer_download_i32_into[_I32_POOL](ctx, held[1], n, i32_ptr(a[1]))
    var last = before.create_sub_buffer[DType.int32](n, 1)
    var found = transfer_download_list[DType.int32](ctx, last, 1)
    _ = last^
    _ = sums^
    _ = before^
    _ = flag^
    _ = held^
    _ = g^
    _ = x^
    return Int(found[0])


def ndi_fill_device(a: List[Int], p: List[Int], there: Int = 0) raises:
    """The float32 array a[0] with its holes filled into the uint8 words a[1]."""
    ndi_run_binary_device([a[0]], ndi_fill_program(ndi_fill_dims(p), ndi_fill_element(p)), a[1], there & 1,
                          img_there(there, 1))

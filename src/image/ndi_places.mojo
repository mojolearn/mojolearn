# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN ARRAY READ AT THE PLACES A SAVED PROGRAM ANSWERS (audit w865, 2026-12-25): what ndimage.geometric_transform is between its
admission (image/ndi_program_entry.mojo) and its answer. The optimizers' unit evaluates the mapping (optimize/program_over.mojo),
the places become float32 coordinates (`place_word`), and map_coordinates' own run reads the array there.

On the GPU all three stand in one stream of this family's context: the places are written into a buffer of the asker's, a thread a
word turns them into coordinates, and the gather reads those. Nothing crosses host memory between them, and the coordinates are
made once for the two parts of a complex input. On the CPU the same words are made over the host's cores. State: none."""
from core.d64_words import D64, D64_INF, D64_SIGN, dto_f32, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.neural_context import process_ctx
from image.host.ndi_words import ndi_words
from image.host.resample_host import image_map_coordinates_host
from image.ndi_device import _gid, _grid
from image.ndi_fourier import NdiU64Ptr
from image.resample_body import ImgF32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, image_gather_at_device
from optimize.program_request import ProgramRequest
from optimize.seam_program_points import seam_program_over

#: the largest float32
comptime _MOST = Float32(3.4028234663852886e38)


@always_inline
def place_word(v: D64) -> Float32:
    """A place as the interpolation's coordinate: the nearest float32; a finite one past the largest is the largest, so it lies
    outside the array as it did."""
    var c = dto_f32(v)
    if (v & ~D64_SIGN) < D64_INF:
        if c > _MOST:
            return _MOST
        if c < -_MOST:
            return -_MOST
    return c


def ndi_place_kernel(places: NdiU64Ptr, dst: ImgF32Ptr, n: Int64):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = place_word(places[unsafe_offset=t])


@fieldwise_init
struct NdiRead(Copyable, Movable):
    """One array to read: the addresses of its float32 words and of the answer's, both held by the caller, and the constant past
    its edges."""
    var x: Int
    var cval: Float64
    var dst: Int


def ndi_read_at[DEVICE: Bool](mut mapping: ProgramRequest, reads: List[NdiRead], ints: List[Int], lent: Bool = False,
                              stays: Bool = False) raises:
    """The answers of `reads` at the places of `mapping` (PROGRAM_PLACES, `wanted` coordinates each); `ints`:
    image/image_plan.mojo `img_map_ints`. `lent`, `stays` (lane w912): the arrays and the answers are device memory."""
    var n = mapping.units * mapping.wanted
    comptime if DEVICE:
        var ctx = process_ctx[IMG_CTX_SLOT]()
        mapping.device.append(ctx.enqueue_create_buffer[DType.uint64](n))
        seam_program_over(mapping)
        var coordinates = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[ndi_place_kernel](
            mapping.device[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](),
            coordinates.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int64(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        for k in range(len(reads)):  # small-loop(the input, or its real and its imaginary part)
            image_gather_at_device(reads[k].x, coordinates, ints, Float32(reads[k].cval), reads[k].dst, lent, stays)
        _ = coordinates^
        _ = len(mapping.device)  # its buffer, read by the first launch, alive past the drains above
    else:
        seam_program_over(mapping)
        var coordinates = List[Float32](unsafe_uninit_length=n)
        var src: MutPointer[Float64, MutAnyOrigin] = ndi_words(mapping.values)
        var dst: ImgF32Ptr = ndi_words(coordinates)
        var tasks = host_predict_task_count_work(n, n)
        var chunk = host_predict_chunk(n, tasks)

        def task(u: Int) {imm src, imm dst, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's words
                dst[unsafe_offset=t] = place_word(dw(src[unsafe_offset=t]))

        host_parallelize(task, tasks)
        for k in range(len(reads)):  # small-loop(the same)
            image_map_coordinates_host([reads[k].x, Int(coordinates.unsafe_ptr()), reads[k].dst], ints, [reads[k].cval])
        _ = len(coordinates) + len(mapping.values)  # read through their addresses above

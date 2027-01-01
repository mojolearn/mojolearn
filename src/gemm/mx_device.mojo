# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BLOCK-SCALED FP8 AND FP4 on a GPU column (lane w946, 2026-12-26): operations 3 .. 6 of the fp8 table
(gemm/operand_fn_entry.mojo), the device twin of gemm/host/mx_host.mojo over the same body, gemm/mx_cells.mojo.

One launch each way: packing is one thread a block (its scale, then its codes), unpacking one thread an element. The
element format is a compile-time parameter of the kernel, chosen once a call. The float32 arrays are read and written as
uint32 words, so no load or store of a kernel can flush a subnormal. State: none."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F32, MEMBER_U8
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from gemm.mx_cells import (
    MX_BLOCK, MX_E2M1, MX_E4M3, MX_E5M2, mx_blocks, mx_code_bytes, mx_limit, mx_pack_block, mx_request_check, mx_unpack_at,
    mx_extent_check,
)

comptime MX_TPB = 256


def mx_pack_kernel[ELEMENT: Int, TURNED: Bool](
    codes: MutPointer[UInt8, MutAnyOrigin],
    scales: MutPointer[UInt8, MutAnyOrigin],
    x: MutPointer[UInt32, MutAnyOrigin],
    blocks_in: Int32,
    cols_in: Int32,
    limit: UInt32,
):
    """Block b of the tensor, counted along its rows: one thread a block. TURNED (`mx_pack_block`): counted down the rows, the
    first block of each, then the second, so that neighbouring threads read neighbouring words of x."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b >= Int(blocks_in):
        return
    var cols = Int(cols_in)
    var across = mx_blocks(cols)
    comptime if TURNED:
        var rows = Int(blocks_in) // across
        mx_pack_block[ELEMENT, True](codes, scales, x, b % rows, b // rows, cols, limit, rows)
    else:
        mx_pack_block[ELEMENT](codes, scales, x, b // across, b % across, cols, limit)


def mx_unpack_kernel[ELEMENT: Int](
    values: MutPointer[UInt32, MutAnyOrigin],
    codes: MutPointer[UInt8, MutAnyOrigin],
    scales: MutPointer[UInt8, MutAnyOrigin],
    count_in: Int32,
    cols_in: Int32,
):
    """Element i of the tensor: one thread an element."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count_in):
        return
    var cols = Int(cols_in)
    var row = i // cols
    var col = i - row * cols
    var scale = UInt32(scales.unsafe_load(row * mx_blocks(cols) + col // MX_BLOCK))
    values.unsafe_store(i, mx_unpack_at[ELEMENT](codes, row * mx_code_bytes(ELEMENT, cols), col, scale))


def mx_pack_enqueue[ELEMENT: Int, TURNED: Bool = False](
    ctx: DeviceContext, mut codes: DeviceBuffer[DType.uint8], mut scales: DeviceBuffer[DType.uint8],
    mut x: DeviceBuffer[DType.uint32], rows: Int, cols: Int, saturate: Bool,
) raises:
    """THE block-scaled pack's one launch, enqueued (the caller waits, and keeps the three buffers until then): by
    `mx_pack_native` below, by the products of block-scaled rows (gemm/operand_device.mojo `mx_rows_gemm_native`) and by the
    perceptrons' step (sequence/operand_mlp_step.mojo). `rows` rows of `cols` elements are packed; TURNED: x holds them as
    its columns, `cols` rows of `rows` words."""
    var blocks = rows * mx_blocks(cols)
    ctx.enqueue_function[mx_pack_kernel[ELEMENT, TURNED]](
        codes.unsafe_ptr(), scales.unsafe_ptr(), x.unsafe_ptr(), Int32(blocks), Int32(cols),
        UInt32(mx_limit(ELEMENT, saturate)),
        grid_dim=((blocks + MX_TPB - 1) // MX_TPB, 1, 1),
        block_dim=(MX_TPB, 1, 1),
    )


def _unpack_launch[ELEMENT: Int](
    ctx: DeviceContext, mut values: DeviceBuffer[DType.uint32], mut codes: DeviceBuffer[DType.uint8],
    mut scales: DeviceBuffer[DType.uint8], count: Int, cols: Int,
) raises:
    ctx.enqueue_function[mx_unpack_kernel[ELEMENT]](
        values.unsafe_ptr(), codes.unsafe_ptr(), scales.unsafe_ptr(), Int32(count), Int32(cols),
        grid_dim=((count + MX_TPB - 1) // MX_TPB, 1, 1),
        block_dim=(MX_TPB, 1, 1),
    )


def mx_unpack_into(
    ctx: DeviceContext, mut values: DeviceBuffer[DType.uint32], mut codes: DeviceBuffer[DType.uint8],
    mut scales: DeviceBuffer[DType.uint8], rows: Int, cols: Int, element: Int,
) raises:
    """A packed tensor of rows x cols elements that lies on `ctx`'s device, unpacked there into the float32 words `values`:
    one launch, enqueued; the caller holds the three buffers until it has waited. The one launch of an unpacking, by
    `mx_unpack_native` below and by a model that loads packed tensors (training/seam_mx_unpack.mojo)."""
    mx_extent_check("mx unpack", rows, cols, element)
    if element == MX_E4M3:
        _unpack_launch[MX_E4M3](ctx, values, codes, scales, rows * cols, cols)
    elif element == MX_E5M2:
        _unpack_launch[MX_E5M2](ctx, values, codes, scales, rows * cols, cols)
    else:
        _unpack_launch[MX_E2M1](ctx, values, codes, scales, rows * cols, cols)


def _given(a: List[Int]) raises:
    if a[0] == 0 or a[1] == 0 or a[2] == 0:
        raise Error("mojolearn: null buffer address")


def mx_pack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To pack: addresses (codes, scales, x), params (rows, cols, element, saturate); returns the element count. Bit
    k of `there`: address k is device memory on this family's queue (gemm/operand_device.mojo WHERE THE WORDS LIE)."""
    mx_request_check("mx pack", a, p, True)
    _given(a)
    var rows = p[0]
    var cols = p[1]
    var code_count = rows * mx_code_bytes(p[2], cols)
    var scale_count = rows * mx_blocks(cols)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var x = lent_words[DType.uint32](ctx, a[2], rows * cols, there & 4 != 0)
    var codes = answer_words[DType.uint8](ctx, a[0], code_count, there & 1 != 0)
    var scales = answer_words[DType.uint8](ctx, a[1], scale_count, there & 2 != 0)
    if p[2] == MX_E4M3:
        mx_pack_enqueue[MX_E4M3](ctx, codes, scales, x, rows, cols, p[3] != 0)
    elif p[2] == MX_E5M2:
        mx_pack_enqueue[MX_E5M2](ctx, codes, scales, x, rows, cols, p[3] != 0)
    else:
        mx_pack_enqueue[MX_E2M1](ctx, codes, scales, x, rows, cols, True)
    answer_land[DType.uint8](ctx, codes, a[0], code_count, there & 1 != 0, MEMBER_U8)
    answer_land[DType.uint8](ctx, scales, a[1], scale_count, there & 2 != 0, MEMBER_U8)
    ctx.synchronize()
    _ = x^
    _ = codes^
    _ = scales^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return rows * cols


def mx_unpack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To unpack: addresses (values, codes, scales), params (rows, cols, element); returns the element count.
    `there`: `mx_pack_native`'s."""
    mx_request_check("mx unpack", a, p, False)
    _given(a)
    var rows = p[0]
    var cols = p[1]
    var count = rows * cols
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var codes = lent_words[DType.uint8](ctx, a[1], rows * mx_code_bytes(p[2], cols), there & 2 != 0)
    var scales = lent_words[DType.uint8](ctx, a[2], rows * mx_blocks(cols), there & 4 != 0)
    var values = answer_words[DType.uint32](ctx, a[0], count, there & 1 != 0)
    mx_unpack_into(ctx, values, codes, scales, rows, cols, p[2])
    answer_land[DType.uint32](ctx, values, a[0], count, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = codes^
    _ = scales^
    _ = values^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return count

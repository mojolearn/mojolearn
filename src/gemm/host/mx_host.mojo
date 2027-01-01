# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BLOCK-SCALED FP8 AND FP4 on the host column (lane w946, 2026-12-26): operations 3 .. 6 of the fp8 table
(gemm/operand_fn_entry.mojo), the host twin of gemm/mx_device.mojo. Every block is gemm/mx_cells.mojo's one body.

THE SPLIT: a block is a function of its own elements, so the blocks are the units, whatever the row they lie in, split by
the one minimum-work rule (core/host_predict_threads.mojo). A thread count moves no bit.

A LEAF: it imports the body, the address readers and the split, so a module that only unpacks packed weights compiles no
linear algebra with it. State: none."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.hostptr import u32_ptr
from gemm.host.address_words import gemm_words_at
from gemm.mx_cells import (
    MX_BLOCK, MX_E2M1, MX_E4M3, MX_E5M2, mx_blocks, mx_code_bytes, mx_limit, mx_pack_block, mx_request_check, mx_unpack_at,
)

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: The scalar operations of one element for the split's rule, counted in the body: `mx_pack_value` and the scan of the
#: block's largest magnitude, `mx_unpack_value`.
comptime _PACK_WORK = 28
comptime _UNPACK_WORK = 18


def _bytes(address: Int) raises -> _U8P:
    return gemm_words_at[DType.uint8](address)


def mx_pack_host_run[ELEMENT: Int, TURNED: Bool = False](
    codes_at: Int, scales_at: Int, x_at: Int, rows: Int, cols: Int, saturate: Bool
) raises:
    """The rows x cols float32 words at `x_at` into their codes and scale bytes. TURNED (`mx_pack_block`): the words lie with
    rows and columns exchanged, and the blocks are taken down the rows, so that one after the other reads the next words."""
    var limit = UInt32(mx_limit(ELEMENT, saturate))
    var codes = _bytes(codes_at)
    var scales = _bytes(scales_at)
    var x = u32_ptr(x_at)
    var across = mx_blocks(cols)
    var blocks = rows * across
    var tasks = host_predict_task_count_work(blocks, rows * cols * _PACK_WORK)
    var chunk = host_predict_chunk(blocks, tasks)

    def _part(task: Int) {imm codes, imm scales, imm x, imm rows, imm cols, imm across, imm blocks, imm chunk, imm limit}:
        for b in range(task * chunk, min((task + 1) * chunk, blocks)):  # parallel: this task's blocks
            comptime if TURNED:
                mx_pack_block[ELEMENT, True](codes, scales, x, b % rows, b // rows, cols, limit, rows)
            else:
                mx_pack_block[ELEMENT](codes, scales, x, b // across, b % across, cols, limit)

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def mx_unpack_host_run[ELEMENT: Int](values_at: Int, codes_at: Int, scales_at: Int, rows: Int, cols: Int) raises:
    """The codes and scale bytes of rows x cols elements into their float32 words at `values_at`."""
    var values = u32_ptr(values_at)
    var codes = _bytes(codes_at)
    var scales = _bytes(scales_at)
    var across = mx_blocks(cols)
    var blocks = rows * across
    var tasks = host_predict_task_count_work(blocks, rows * cols * _UNPACK_WORK)
    var chunk = host_predict_chunk(blocks, tasks)

    var code_bytes = mx_code_bytes(ELEMENT, cols)

    def _part(task: Int) {
        imm values, imm codes, imm scales, imm cols, imm across, imm blocks, imm chunk, imm code_bytes
    }:
        for b in range(task * chunk, min((task + 1) * chunk, blocks)):  # parallel: this task's blocks
            var row = b // across
            var start = row * code_bytes
            var into = values.unsafe_offset(row * cols)
            var first = (b % across) * MX_BLOCK
            var scale = UInt32(scales.unsafe_load(b))
            for col in range(first, min(first + MX_BLOCK, cols)):
                into.unsafe_store(col, mx_unpack_at[ELEMENT](codes, start, col, scale))

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def mx_pack_native(a: List[Int], p: List[Int]) raises -> Int:
    """To pack: addresses (codes, scales, x), params (rows, cols, element, saturate); returns the element count."""
    mx_request_check("mx pack", a, p, True)
    if p[2] == MX_E4M3:
        mx_pack_host_run[MX_E4M3](a[0], a[1], a[2], p[0], p[1], p[3] != 0)
    elif p[2] == MX_E5M2:
        mx_pack_host_run[MX_E5M2](a[0], a[1], a[2], p[0], p[1], p[3] != 0)
    else:
        mx_pack_host_run[MX_E2M1](a[0], a[1], a[2], p[0], p[1], True)
    return p[0] * p[1]


def mx_unpack_native(a: List[Int], p: List[Int]) raises -> Int:
    """To unpack: addresses (values, codes, scales), params (rows, cols, element); returns the element count."""
    mx_request_check("mx unpack", a, p, False)
    if p[2] == MX_E4M3:
        mx_unpack_host_run[MX_E4M3](a[0], a[1], a[2], p[0], p[1])
    elif p[2] == MX_E5M2:
        mx_unpack_host_run[MX_E5M2](a[0], a[1], a[2], p[0], p[1])
    else:
        mx_unpack_host_run[MX_E2M1](a[0], a[1], a[2], p[0], p[1])
    return p[0] * p[1]

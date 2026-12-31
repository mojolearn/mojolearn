# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BINARY64 MATRIX PRODUCT on a GPU column (lane w970, 2026-12-27): the product of the table
mojolearn.fp64.functions.v1 (gemm/f64_fn_entry.mojo), the device twin of gemm/host/f64_host.mojo over the same body,
gemm/f64_cells.mojo, which has the definition and why the bits are the same on every column.

ONE launch, one thread a cell of C (on the Apple column slices of a large product: gemm/launch_slices.mojo). The operands and the product are 64-bit words on the device (the bits of the
doubles): the Apple GPU, which has no float64 type, computes on them in integers (core/soft_f64.mojo through
core/d64_words.mojo), the others in their binary64 unit; nothing comes to the host between. The kernel's inlined body
is one fused multiply-add in one loop (AGENTS.md part 6, a Metal kernel's inlined size).

The operands are uploaded once and the product downloaded once, with the call's one wait; an operand that lies on the
device is read there, and the product of one stays there. State: none."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_land, answer_words
from core.lent_operand import words_up
from core.member_dtypes import MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from gemm.f64_cells import f64_cell, f64_gemm_check, f64_strides
from gemm.launch_slices import SLICE_STEPS_SOFT_F64, launch_slice_cells

comptime F64_TPB = 256

comptime _U64 = MutPointer[UInt64, MutAnyOrigin]


def f64_gemm_kernel(
    c: _U64,
    a: _U64,
    b: _U64,
    n_in: Int32,
    k_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
    cell0_in: Int32,
    cell1_in: Int32,
):
    """Cell (i, j) of C, one thread a cell, for the cells `[cell0, cell1)`."""
    var cell = Int(cell0_in) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell >= Int(cell1_in):
        return
    var n = Int(n_in)
    var i = cell // n
    var j = cell - i * n
    c.unsafe_store(cell, f64_cell(a, b, i * Int(a_si_in), Int(a_sp_in), j * Int(b_sj_in), Int(b_sp_in), Int(k_in)))


def f64_gemm_enqueue(
    ctx: DeviceContext,
    mut product: DeviceBuffer[DType.uint64],
    mut left: DeviceBuffer[DType.uint64],
    mut right: DeviceBuffer[DType.uint64],
    m: Int,
    n: Int,
    k: Int,
    a_si: Int,
    a_sp: Int,
    b_sp: Int,
    b_sj: Int,
) raises:
    """THE product's launch, enqueued (the caller waits): C[i, j] = the chain over p of A[i * a_si + p * a_sp] *
    B[p * b_sp + j * b_sj], m x n cells of k steps each, into the binary64 words of `product`. On the Apple column a large
    product is several launches with a wait between two (gemm/launch_slices.mojo). Three distinct buffers."""
    var cells = m * n
    var per = launch_slice_cells(cells, k, SLICE_STEPS_SOFT_F64, F64_TPB)
    var cell0 = 0
    while cell0 < cells:  # driver-loop: over launches (one, but for a large product on Apple)
        var cell1 = min(cell0 + per, cells)
        ctx.enqueue_function[f64_gemm_kernel](
            product.unsafe_ptr(), left.unsafe_ptr(), right.unsafe_ptr(), Int32(n), Int32(k), Int32(a_si), Int32(a_sp),
            Int32(b_sp), Int32(b_sj), Int32(cell0), Int32(cell1),
            grid_dim=((cell1 - cell0 + F64_TPB - 1) // F64_TPB, 1, 1),
            block_dim=(F64_TPB, 1, 1),
        )
        cell0 = cell1
        if cell0 < cells:
            ctx.synchronize()


def f64_gemm_native(a: List[Int], p: List[Int], lent: Int = 0, there: Bool = False) raises -> Int:
    """The product: addresses (c, a, b), host binary64 words; params (m, n, k, op); returns the cells. The operands
    uploaded once, the launch, the product downloaded once, one wait. `lent` (core/lent_operand.mojo's lent word): an
    operand on the device is read where it lies, a float32 one widened there; `there`: c is device memory, where the
    product stays."""
    f64_gemm_check("matmul_fp64", a, p)
    var m = p[0]
    var n = p[1]
    var k = p[2]
    var cells = m * n
    var strides = f64_strides(p[3], m, n, k)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var left = words_up[DType.uint64](ctx, a[1], m * k, lent, 0)
    var right = words_up[DType.uint64](ctx, a[2], n * k, lent, 1)
    var product = answer_words[DType.uint64](ctx, a[0], cells, there)
    f64_gemm_enqueue(ctx, product, left, right, m, n, k, strides[0], strides[1], strides[2], strides[3])
    answer_land[DType.uint64](ctx, product, a[0], cells, there, MEMBER_F64)
    ctx.synchronize()
    _ = left^
    _ = right^
    _ = product^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return cells

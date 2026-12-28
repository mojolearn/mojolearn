# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE bfloat16 PRODUCT'S ONE KERNEL (audit w970a, 2026-12-27; the profile mojolearn.identical.gemm.bf16f32.v1,
gemm/IDENTICAL_LOWBIT_CONTRACT.md): the float32 profile's flat plan with its operands widened as they are loaded.
Reached two ways:

  linalg.matmul_bf16      gemm/checks/gemm_lowbit.mojo `identical_gemm_bf16w_fused_into`: a float32 left operand
  operand_format='bfloat16' of the multi-layer perceptron
                          gemm/operand_device.mojo `operand_gemm_enqueue`: both operands bfloat16

It was `identical_gemm_bf16w_flat_kernel` of gemm/checks/gemm_lowbit.mojo; the cell is gemm/fold_cell.mojo's, the same
statements. This file knows no other reduced format, so the units of the float32 product that hold linalg.matmul_bf16
compile none. No state."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from gemm.checks.gemm_fold import contract_partition
from gemm.contract import gemm_oracle_sabotage_value_flip
from gemm.fold_cell import WordLoad, fold_cell
from gemm.launch_slices import SLICE_STEPS_DECODED, launch_slice_cells

#: threads a block. SCHEDULING: no value crosses a thread boundary
comptime BF16_TPB = 256


def bf16_gemm_kernel[TC: DType, TA: DType, TB: DType, FLIP: Bool](
    c: MutPointer[Scalar[TC], MutAnyOrigin],
    a: MutPointer[Scalar[TA], MutAnyOrigin],
    b: MutPointer[Scalar[TB], MutAnyOrigin],
    n_in: Int32,
    k_in: Int32,
    leaf_in: Int32,
    leaves_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
    cell0_in: Int32,
    cell1_in: Int32,
):
    """Cell (i, j) of C, one thread a cell, for the cells `[cell0, cell1)`. An operand is bfloat16 codes (uint16) or
    float32 numbers (float32); C is float32 numbers or their words (TC uint32). FLIP: the value arm of a sabotage build
    (MOJOLEARN_LOWBIT_SABOTAGE)."""
    var cell = Int(cell0_in) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell >= Int(cell1_in):
        return
    var n = Int(n_in)
    var i = cell // n
    var j = cell - i * n
    var value = fold_cell[WordLoad, WordLoad](
        a, b, UInt32(0), UInt32(0), i * Int(a_si_in), Int(a_sp_in), j * Int(b_sj_in), Int(b_sp_in), Int(k_in),
        Int(leaf_in), Int(leaves_in), Int(block_idx.x),
    )
    comptime if FLIP:
        value = gemm_oracle_sabotage_value_flip(value)
    comptime if TC == DType.uint32:
        c.unsafe_store(cell, rebind[Scalar[TC]](bitcast[DType.uint32](value)))
    else:
        comptime assert TC == DType.float32, "the product is float32 numbers or their words"
        c.unsafe_store(cell, rebind[Scalar[TC]](value))


def bf16_gemm_enqueue[TC: DType, TA: DType, TB: DType, //, FLIP: Bool](
    ctx: DeviceContext,
    mut product: DeviceBuffer[TC],
    mut left: DeviceBuffer[TA],
    mut right: DeviceBuffer[TB],
    m: Int,
    n: Int,
    k: Int,
    a_si: Int,
    a_sp: Int,
    b_sp: Int,
    b_sj: Int,
) raises:
    """THE product's launch, enqueued (the caller waits): C[i, j] = the fold over p of A[i * a_si + p * a_sp] *
    B[p * b_sp + j * b_sj]. One launch; on the Apple column a very large product is several, with a wait between
    (gemm/launch_slices.mojo). Three distinct buffers."""
    comptime assert TB == DType.uint16, "the right operand of the bfloat16 product is bfloat16 codes"
    comptime assert TA == DType.uint16 or TA == DType.float32, "the left operand is bfloat16 codes or float32 numbers"
    var partition = contract_partition(k)
    var cells = m * n
    var per = launch_slice_cells(cells, k, SLICE_STEPS_DECODED, BF16_TPB)
    var cell0 = 0
    while cell0 < cells:  # driver-loop: over launches
        var cell1 = min(cell0 + per, cells)
        ctx.enqueue_function[bf16_gemm_kernel[TC, TA, TB, FLIP]](
            product.unsafe_ptr(), left.unsafe_ptr(), right.unsafe_ptr(), Int32(n), Int32(k), Int32(partition[0]),
            Int32(partition[1]), Int32(a_si), Int32(a_sp), Int32(b_sp), Int32(b_sj), Int32(cell0), Int32(cell1),
            grid_dim=((cell1 - cell0 + BF16_TPB - 1) // BF16_TPB, 1, 1),
            block_dim=(BF16_TPB, 1, 1),
        )
        cell0 = cell1
        if cell0 < cells:
            ctx.synchronize()

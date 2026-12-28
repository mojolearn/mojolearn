# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The launches of a `fast` mixture-of-experts block's two products, once its pairs are grouped by expert (audit w1051a:
moved unchanged out of sequence/exec_device.mojo, which imports them inside its fast branches): Apple's simdgroup
products after the one-block grouping (sequence/moe_mma_fast.mojo) and its register tile after the other
(sequence/moe_reg_fast.mojo); every other GPU's threadgroup tile (sequence/moe_tiled_fast.mojo). An identical build runs
the grouped GEMMs (sequence/moe_grouped.mojo).

THE HIDDEN PRODUCT IS TWO KERNELS a target, 'silu' and any other activation: one kernel for both would give the default a
code to read and a branch a cell, the pay of every block for the few that name another activation. `ANY` picks one a
launch, outside every loop.

The arguments are the operations' own (sequence/moe.mojo `op_moe_hidden`, `op_moe_out`), with a.i4 the tile's block count
and a.i6 the grouping (1: one block, 2: any number of experts)."""
from max.gpu.host import DeviceContext

from sequence.moe_mma_fast import (
    MM_BNH, MM_BNO, MM_NT, MOE_MMA, moe_hidden_mma_act_kernel, moe_hidden_mma_kernel, moe_mma_blocks,
    moe_out_mma_kernel,
)
from sequence.moe_reg import MOE_REGTILE, RT
from sequence.moe_reg_fast import moe_hidden_reg_act_kernel, moe_hidden_reg_kernel, moe_out_reg_kernel, moe_reg_blocks
from sequence.moe_tiled_fast import (
    MOE_TPB, moe_combine_kernel, moe_hidden_tiled_act_kernel, moe_hidden_tiled_kernel, moe_out_tiled_kernel,
)
from sequence.ops import Args

#: threads a block of the combine (the executor's TPB)
comptime _COMBINE_TPB = 128


def moe_fast_hidden[ANY: Bool](ctx: DeviceContext, a: Args, n: Int) raises:
    """h over `n` (pair, feature) cells: one launch."""
    comptime if MOE_REGTILE:
        var npairs = n // a.i1
        comptime if MOE_MMA:
            if a.i6 == 1:
                var blocks = moe_mma_blocks(npairs, a.i3, a.i1, MM_BNH)
                comptime if ANY:
                    ctx.enqueue_function[moe_hidden_mma_act_kernel](
                        a.p0, a.p1, a.p4, a.p5, a.p3,
                        Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3), Int32(a.i8),
                        grid_dim=(blocks, 1, 1), block_dim=(MM_NT, 1, 1),
                    )
                else:
                    ctx.enqueue_function[moe_hidden_mma_kernel](
                        a.p0, a.p1, a.p4, a.p5, a.p3,
                        Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3),
                        grid_dim=(blocks, 1, 1), block_dim=(MM_NT, 1, 1),
                    )
                return
        var tiles = moe_reg_blocks(npairs, a.i3, a.i1)
        comptime if ANY:
            ctx.enqueue_function[moe_hidden_reg_act_kernel](
                a.p0, a.p1, a.p4, a.p5, a.p3,
                Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3), Int32(a.i8),
                grid_dim=(tiles, 1, 1), block_dim=(RT, 1, 1),
            )
        else:
            ctx.enqueue_function[moe_hidden_reg_kernel](
                a.p0, a.p1, a.p4, a.p5, a.p3,
                Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3),
                grid_dim=(tiles, 1, 1), block_dim=(RT, 1, 1),
            )
    else:
        comptime if ANY:
            ctx.enqueue_function[moe_hidden_tiled_act_kernel](
                a.p0, a.p1, a.p4, a.p5, a.p6, a.p3,
                Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3), Int32(a.i5), Int32(a.i8),
                grid_dim=(a.i4, 1, 1), block_dim=(MOE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[moe_hidden_tiled_kernel](
                a.p0, a.p1, a.p4, a.p5, a.p6, a.p3,
                Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3), Int32(a.i5),
                grid_dim=(a.i4, 1, 1), block_dim=(MOE_TPB, 1, 1),
            )


def moe_fast_out(ctx: DeviceContext, a: Args, n: Int) raises:
    """y over `n` (token, d) cells: the down product and the weighted sum over the picks, one launch each."""
    comptime if MOE_REGTILE:
        var npairs = (n // a.i0) * a.i2
        var mma_done = False
        comptime if MOE_MMA:
            if a.i6 == 1:
                ctx.enqueue_function[moe_out_mma_kernel](
                    a.p0, a.p1, a.p6, a.p7, a.p5,
                    Int32(a.i0), Int32(a.i1), Int32(a.i3),
                    grid_dim=(moe_mma_blocks(npairs, a.i3, a.i0, MM_BNO), 1, 1), block_dim=(MM_NT, 1, 1),
                )
                mma_done = True
        if not mma_done:
            ctx.enqueue_function[moe_out_reg_kernel](
                a.p0, a.p1, a.p6, a.p7, a.p5,
                Int32(a.i0), Int32(a.i1), Int32(a.i3),
                grid_dim=(moe_reg_blocks(npairs, a.i3, a.i0), 1, 1), block_dim=(RT, 1, 1),
            )
    else:
        ctx.enqueue_function[moe_out_tiled_kernel](
            a.p0, a.p1, a.p6, a.p7, a.p8, a.p5,
            Int32(a.i0), Int32(a.i1), Int32(a.i2), Int32(a.i3), Int32(a.i5),
            grid_dim=(a.i4, 1, 1), block_dim=(MOE_TPB, 1, 1),
        )
    ctx.enqueue_function[moe_combine_kernel](
        a.p3, a.p5, a.p4, Int32(a.i0), Int32(a.i2), Int32(n),
        grid_dim=((n + _COMBINE_TPB - 1) // _COMBINE_TPB, 1, 1), block_dim=(_COMBINE_TPB, 1, 1),
    )

# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fast-only bodies cut from x_decomp/device.mojo. Each is named only inside a `comptime if` branch whose
condition is False in every identical build:

    _launch_gemm_mma    DECOMP_FAST_GEMM_MMA = AFN_GEMM_APPLE (gemm/afn_apple_gate.mojo:
                        GLOBAL_NUMERIC_MODE == NUMERIC_FAST on the Apple column)

The reasoning and the measurements stay beside each constant in x_decomp/device.mojo."""
from max.gpu.host import DeviceContext

from gemm.afn_apple_fast import (
    AFN_EPI_NONE,
    AFN_GEMM_KB,
    AFN_TILE_SQUARE,
    AFN_ZERO_TPB,
    afn_launch_tile,
    afn_zero_kernel,
)
from x_decomp.cells import DFG_BLOCK_TARGET, DFG_MIN_SPLIT_STEPS, F32Ptr


def _launch_gemm_mma(
    ctx: DeviceContext, a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool
) raises:
    # A_eff[i, p] = a[i * a_si + p * a_sp], B_eff[p, j] = b[p * b_sp + j * b_sj]
    var a_si = 1 if ta else k
    var a_sp = m if ta else 1
    var b_sp = 1 if tb else n
    var b_sj = k if tb else 1
    var st = (a_si, a_sp, b_sp, b_sj)
    var tiles = ((m + 63) // 64) * ((n + 63) // 64)
    var splits = 1
    if tiles < DFG_BLOCK_TARGET and k >= 2 * DFG_MIN_SPLIT_STEPS:
        splits = min(DFG_BLOCK_TARGET // tiles, k // DFG_MIN_SPLIT_STEPS)
    if splits > 1:
        var per = (k + splits - 1) // splits
        per = ((per + AFN_GEMM_KB - 1) // AFN_GEMM_KB) * AFN_GEMM_KB
        splits = (k + per - 1) // per
        ctx.enqueue_function[afn_zero_kernel](
            c, Int32(m * n),
            grid_dim=((m * n + 4 * AFN_ZERO_TPB - 1) // (4 * AFN_ZERO_TPB), 1, 1),
            block_dim=(AFN_ZERO_TPB, 1, 1),
        )
        afn_launch_tile[DType.float32, DType.float32, True, AFN_EPI_NONE](
            ctx, AFN_TILE_SQUARE, c, a, b, c, c, m, n, k, st, splits, per
        )
    else:
        afn_launch_tile[DType.float32, DType.float32, False, AFN_EPI_NONE](
            ctx, AFN_TILE_SQUARE, c, a, b, c, c, m, n, k, st, 1, k
        )

# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fused `fast` RBF tile (DEVIATION 2492), moved unchanged from svm/impl/distance/kernel_matrices.mojo.
`kernel_op` there imports `rbf_fused_tile` inside its fast branch; the shape constants and the grid rule it
shares with the identical tile are in svm/impl/distance/rbf_fused_shape.mojo."""

from max.gpu import block_dim, block_idx, thread_idx
from std.math import exp
from std.memory import stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from svm.impl.distance.rbf_fused_shape import RBF_FUSED_TILE_FLOATS, RBF_FUSED_TPB, _grid_tpb


# ---------------------------------------------------------------------------
# DEVIATION 2492 (2026-09-10): THE FUSED FAST RBF TILE
# ---------------------------------------------------------------------------
# `kernel_op` is a GEMM over k = n_features followed by the expansion
# epilogue, which is the reference's shape (`GramMatrixBase::evaluate`, then
# `rbf_kernel_expanded`). For the SMO's tiles k is small (tens of features)
# and the product is `nnz x n_rows` cells, so the GEMM is skinny in exactly
# the dimension a GEMM is tiled for: measured on the M4 at
# 530 x 50,000 x 28, `gemm_nt` took 16.5 ms (90 GFLOP/s) and the epilogue
# another 6 ms reading the tile back. FAST computes the RBF tile in ONE
# kernel instead: each thread owns one row of `b` (its features in
# registers, its squared norm), the rows of `a` stream through shared
# memory with their norms, and the cell is `exp(-gamma * (na + nb - 2 dot))`
# written once, coalesced along the thread axis. Register rows are
# specialized on k rounded up to a multiple of 4, up to 64 features;
# wider inputs keep the GEMM path. IDENTICAL keeps `identical_gemm_into`
# and the pinned epilogue (row 12 exp, row 10 ftz, row 24 one-thread
# feature axis); this arm is FAST only and the FAST arm is free to move
# (the gate for changing FAST is accuracy, and the SVC surface test and
# `svm/checks` run the FAST build against the host oracle).


def rbf_fused_tile_kernel[KPAD: Int](
    dst: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    norm_a: MutPointer[Float32, MutAnyOrigin],
    norm_b: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
    gain: Float32,
):
    """`out[i, j] = exp(-gain * (norm_a[i] + norm_b[j] - 2 <a_i, b_j>))`,
    row-major `[m x n]`, one thread per column j, `a` tiled through shared
    memory. `KPAD` is k rounded up to a multiple of 4; pad lanes are zero
    on both sides and add nothing to the dot."""
    comptime ROWS = RBF_FUSED_TILE_FLOATS // KPAD
    var m = Int(m_in)
    var n = Int(n_in)
    var k = Int(k_in)
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * RBF_FUSED_TPB + tid
    var active = j < n

    var tile = stack_allocation[
        RBF_FUSED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var tile_norm = stack_allocation[
        ROWS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var breg = stack_allocation[KPAD, Scalar[DType.float32]]()
    var nb = Float32(0.0)
    comptime for f in range(KPAD):
        var v = Float32(0.0)
        if active and f < k:
            v = b.unsafe_load(j * k + f)
        breg.unsafe_store(f, v)
    if active:
        nb = norm_b.unsafe_load(j)

    var i0 = 0
    while i0 < m:
        var rows_here = m - i0
        if rows_here > ROWS:
            rows_here = ROWS
        barrier()
        var total = rows_here * KPAD
        var idx = tid
        while idx < total:
            var r = idx // KPAD
            var f = idx - r * KPAD
            var v = Float32(0.0)
            if f < k:
                v = a.unsafe_load((i0 + r) * k + f)
            tile.unsafe_store(idx, v)
            idx += RBF_FUSED_TPB
        idx = tid
        while idx < rows_here:
            tile_norm.unsafe_store(idx, norm_a.unsafe_load(i0 + idx))
            idx += RBF_FUSED_TPB
        barrier()
        if active:
            for r in range(rows_here):
                var tb = r * KPAD
                var dot = Float32(0.0)
                comptime for f in range(KPAD):
                    dot += breg.unsafe_load(f) * tile.unsafe_load(tb + f)
                var s = tile_norm.unsafe_load(r) + nb - dot * Float32(2.0)
                dst.unsafe_store((i0 + r) * n + j, exp(-gain * s))
        i0 += ROWS


def _rbf_fused_launch[KPAD: Int](
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut norm_a: DeviceBuffer[DType.float32],
    mut norm_b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    gain: Float32,
) raises:
    ctx.enqueue_function[rbf_fused_tile_kernel[KPAD]](
        output.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(),
        norm_a.unsafe_ptr(), norm_b.unsafe_ptr(),
        Int32(m), Int32(n), Int32(k), gain,
        grid_dim=(_grid_tpb(n, RBF_FUSED_TPB), 1, 1),
        block_dim=(RBF_FUSED_TPB, 1, 1),
    )


def rbf_fused_tile(
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut norm_a: DeviceBuffer[DType.float32],
    mut norm_b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    gain: Float32,
) raises -> Bool:
    """DEVIATION 2492's dispatch: True when the fused kernel served the
    tile, False when k is too wide and the caller must take the GEMM path."""
    var kpad = ((k + 3) // 4) * 4
    if kpad == 4:
        _rbf_fused_launch[4](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 8:
        _rbf_fused_launch[8](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 12:
        _rbf_fused_launch[12](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 16:
        _rbf_fused_launch[16](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 20:
        _rbf_fused_launch[20](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 24:
        _rbf_fused_launch[24](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 28:
        _rbf_fused_launch[28](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 32:
        _rbf_fused_launch[32](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 36:
        _rbf_fused_launch[36](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 40:
        _rbf_fused_launch[40](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 44:
        _rbf_fused_launch[44](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 48:
        _rbf_fused_launch[48](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 52:
        _rbf_fused_launch[52](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 56:
        _rbf_fused_launch[56](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 60:
        _rbf_fused_launch[60](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    elif kpad == 64:
        _rbf_fused_launch[64](ctx, output, a, b, norm_a, norm_b, m, n, k, gain)
    else:
        return False
    return True

# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The bodies of the matrix-units route of `fast` on NVIDIA and AMD: the calls of MAX `linalg.matmul` and
`gemv_gpu`. The route's constants, its size rule and its entry (`matrix_units_gemm_into`) are in
gemm/fast_matrix_units.mojo, which every build reads; these two bodies are named only inside a
`comptime if GEMM_FAST_MATRIX_UNITS` / `comptime if GEMM_FAST_MAX_MATMUL` branch (both False in every identical
build: `ROUTE_GEMM_MATRIX_UNITS` has the term `FAST_BUILD`, checks/mode_policy.mojo), so an identical build never
names MAX's matmul through this route."""
from layout import TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from linalg.gemv import gemv_gpu
from max.gpu.host import DeviceBuffer, DeviceContext

from core.column_stats import CUDA_MAX_GRID_YZ, TRANSPOSE_TILE, transpose_kernel
from gemm.contract import OP_NN, OP_NT, OP_TN


def vendor_matmul_gemm_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """The one matrix-unit product of the tree, with no route and no size test: `C = op(A) . op(B)` on MAX
    `linalg.matmul` (NVIDIA: TF32 operands, FP32 accumulation; AMD: fp32 MFMA). The neural route above calls it behind
    its compile-time constant and size rule, so it is instantiated only in a fast-rows build with the route on. Same contract as
    `matrix_units_gemm_into`: asynchronous, False (nothing touched) for an OP_TN whose transpose does not fit
    `ws` or an unknown op."""
    if op == OP_NT or op == OP_NN:
        return vendor_matmul_nn_nt_into(ctx, c, a, b, m, n, k, op)
    if op == OP_TN:
        if len(ws) < m * k:
            return False
        # ws[m x k] = a[k x m]^T: the launch of core/gemm.mojo::gemm_tn_via_transpose
        ctx.enqueue_function[transpose_kernel](
            ws.unsafe_ptr(),
            a.unsafe_ptr(),
            Int32(k),
            Int32(m),
            grid_dim=(
                (m + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                min((k + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, CUDA_MAX_GRID_YZ),
                1,
            ),
            block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
        )
        return vendor_matmul_nn_nt_into(ctx, c, ws, b, m, n, k, OP_NN)
    return False


def vendor_matmul_nn_nt_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """THE ONE BODY of MAX's fp32 matmul in the tree (lane max-kernels-ab): `C = A . B` (OP_NN) or `C = A . B^T`
    (OP_NT), row-major and contiguous, on MAX `linalg.matmul` (an NT matrix-vector product on `gemv_gpu`). No
    workspace, no wait, asynchronous on `ctx`; False for any other op. `vendor_matmul_gemm_into` (the neural route
    and, under GEMM_FAST_MAX_MATMUL, the classical entry gemm/checks/gemm_identical.mojo) calls it for NN, NT and
    the NN product over a transposed A. A and B are read only (a self-Gram passes one buffer as both, as
    core/gemm.mojo `gemm_nt_gram` always has into `linalg.matmul`)."""
    if op == OP_NT:
        if n == 1:
            # lane max-kernels-ab: with no size rule an NT matrix-vector product reaches this body.
            # `transpose_b=True` at n == 1 leaves rows of C unwritten (measured 2026-08-19, m=64 n=1 k=32: 63 of
            # 64 rows kept a poison value; gemm/checks/gemm_identical.mojo `_fast_vendor_gemm`, DEVIATION 1876), so
            # it is MAX's matrix-vector kernel, as there: b is a contiguous k-vector, c a contiguous m-vector.
            var vz = TileTensor(c, row_major(m, 1))
            var vx = TileTensor(a, row_major(m, k))
            var vy = TileTensor(b, row_major(k, 1))
            gemv_gpu(vz, vx, vy, ctx)
            return True
        var tc = TileTensor(c, row_major(m, n))
        var ta = TileTensor(a, row_major(m, k))
        var tb = TileTensor(b, row_major(n, k))
        matmul[transpose_b=True, target="gpu"](tc, ta, tb, ctx)
        return True
    if op == OP_NN:
        var tc2 = TileTensor(c, row_major(m, n))
        var ta2 = TileTensor(a, row_major(m, k))
        var tb2 = TileTensor(b, row_major(k, n))
        matmul[transpose_b=False, target="gpu"](tc2, ta2, tb2, ctx)
        return True
    return False

# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nystroem's two ill-conditioned products in a `fast` build on a column whose vendor fp32 product rounds its
operands (NVIDIA: TF32, `checks/kernel_matrix.mojo::column_vendor_fp32_matmul_is_tf32`).

WHY (lane w491, 2026-12-18; found by the first `fast` GPU gate, kernel_methods_cells device row 19, NVIDIA L40S,
release 0.9.1 at 70f9a2d20f: all 144 cells of the cosine basis Gram off the sklearn reference beyond 5e-3; AMD,
whose fp32 MFMA keeps full fp32 operands, passed). The normalization `N = (Q / sqrt(S)) . V` and the embedding
`K(x, basis) . N^T` carry `1 / sqrt(s)` for every basis eigenvalue. On a rank-deficient basis kernel (12 cosine
basis rows of 6 features: six eigenvalues at the fp32 noise floor, about 1e-7, clipped no lower than 1e-12) those
factors reach 3e3 .. 1e6, and the embedding is right only because the products cancel them against
`K q ~ lambda q`. A TF32 operand carries a relative error up to 2^-10 of each term (gemm/fast_matrix_units.mojo
`matrix_units_cell_bound`), so the cancellation leaves about 1e-3 * 3e3 = 3 per cell: a wrong answer, not a
fold-order rounding. The kernel matrices themselves stay on the vendor route: a TF32 Gram of the same rounded
rows is the exact Gram of slightly moved rows, consistent between fit and transform, and its error (2^-9 of
sum |a b| <= 1 for the cosine) is inside the answer's tolerance.

WHAT. The one fast-only fp32-operand body, gemm/fp32_operands_fast.mojo (the shipped full-fp32 dispatch,
`identical_gemm_shipped_into`; the Lanczos solver's products take the same body, audit w495a), so these two products
keep fp32 operands. Bits of `fast` on NVIDIA change for Nystroem; AMD and Apple `fast` keep their route; `identical`
does not compile this file.
"""
from max.gpu.host import DeviceBuffer, DeviceContext

from gemm.fp32_operands_fast import fp32_operands_gemm_into


@always_inline
def nystroem_fp32_gemm_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """`C = op(A) . op(B)` with full fp32 operands. Asynchronous like `identical_gemm_into`; `ws` holds
    `identical_gemm_workspace_max_floats(m, n, k)` floats."""
    fp32_operands_gemm_into(ctx, c, a, b, ws, m, n, k, op)

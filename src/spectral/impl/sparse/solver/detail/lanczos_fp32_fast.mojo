# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Lanczos solver's products (dots, the two re-orthogonalization passes, the Ritz vectors `E_k^T V`) in a
`fast` build on a column whose vendor fp32 matmul rounds its operands (NVIDIA: TF32,
`checks/kernel_matrix.mojo::column_vendor_fp32_matmul_is_tf32`).

WHY (lane w495, 2026-12-18; found by the `fast` GPU gate of release 0.9.1 at 26f7ee572c, NVIDIA sm_80,
umap_device_checks `test_spectral_components`: "fast column 0 of component 0 is not an eigenvector one.previous.a
(residual 0.0002596)"; AMD, whose fp32 MFMA keeps full fp32 operands, passed). Under `GEMM_FAST_MAX_MATMUL` every
product of the classical GEMM entry goes to MAX's matmul (gemm/checks/gemm_identical.mojo
`_identical_gemm_into_device`, `allow_vendor` True or False), which on NVIDIA truncates both operands to TF32
(relative error up to 2^-10 per term, gemm/fast_matrix_units.mojo `MATRIX_UNITS_OPERAND_REL`). Lanczos is asked
for `||beta_k|| <= tol = 1e-5` (spectral/umap_spectral_init.mojo `_sc_params`; cuVS's default), but:
  * the Ritz vectors `x = V^T e` are formed by an OP_TN product over the ncv Krylov vectors: a TF32 operand moves
    each `x` by about 2^-11 * sqrt(ncv) relative, so `||L x - theta x||` is near ||L - theta|| * 1e-3 <= 2e-3 per
    unit vector whatever `||beta_k||` says (the gate measured 2.6e-4 on a unit-norm column);
  * the re-orthogonalization `u -= V^T (V u)` loses V's orthogonality to the same 1e-3, so the three-term
    recurrence's residual estimate `||beta_k||` no longer bounds the true residual, the solve cannot reach 1e-5
    and runs to its iteration bound (10 n on the whole-graph route; `SC_MAX_RESTARTS` and a fallback to the
    uniform draw on the component route, `sc_accept`).
That is a wrong answer for the tolerance the solver states, not a fold-order rounding: an eigensolver at 1e-5 needs
fp32 products. Every Lanczos caller on the NVIDIA `fast` column takes it (spectral embedding, the UMAP spectral
start and its component start, diffusion maps).

WHAT. The shipped full-fp32 dispatch (`identical_gemm_shipped_into`, the lines `identical_gemm_into` runs after its
vendor branches), the same body kernel_methods/nystroem_fp32_fast.mojo calls for Nystroem's products. The products
are matrix-vector shapes (one output column) and one `k x n x ncv` Ritz product per restart, memory-bound: the
pinned fp32 kernels lose little to a matrix unit there. Bits of `fast` on NVIDIA change for every Lanczos solve;
AMD and Apple `fast` keep their route; `identical` does not compile this file.
"""
from max.gpu.host import DeviceBuffer, DeviceContext

from gemm.checks.gemm_identical import identical_gemm_shipped_into, identical_gemm_workspace_max_floats


def lanczos_fp32_gemm_into(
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
    `identical_gemm_workspace_max_floats(m, n, k)` floats (every Lanczos caller sizes it so)."""
    if m <= 0 or n <= 0:
        return
    identical_gemm_shipped_into(ctx, c, a, b, ws, m, n, k, op)


def lanczos_fp32_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """`identical_gemm`'s contract with full fp32 operands: the workspace is made here and the call WAITS before
    it returns (the workspace is freed at its last named use, so it is named again after the wait)."""
    if m <= 0 or n <= 0:
        return
    var ws = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(m, n, k))
    identical_gemm_shipped_into(ctx, c, a, b, ws, m, n, k, op)
    ctx.synchronize()
    _ = ws^

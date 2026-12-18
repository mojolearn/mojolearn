# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE fp32-operand product of a `fast` build on a column whose vendor fp32 matmul rounds its operands
(NVIDIA: TF32, `checks/kernel_matrix.mojo::column_vendor_fp32_matmul_is_tf32`). Lanes w491, w495 and audit w495a,
2026-12-18.

Under `GEMM_FAST_MAX_MATMUL` every product of the classical entry (gemm/checks/gemm_identical.mojo
`identical_gemm_into` / `identical_gemm`, `allow_vendor` True or False) goes to MAX's matmul, which on NVIDIA
truncates both operands to TF32: a relative error up to 2^-10 per term (gemm/fast_matrix_units.mojo
`MATRIX_UNITS_OPERAND_REL`). That is inside the answer for most callers. It is a wrong answer for a caller whose
result cancels large factors or is iterated on to a tolerance far below 1e-3, and such a caller takes this body
instead, behind its own compile-time constant (`<X>_FAST_FP32_PRODUCTS = GEMM_FAST_MAX_MATMUL and TARGET_COLUMN ==
COLUMN_NVIDIA`, a row of tools/ops/fast_only_lint.py), with the reason beside that constant:
  * Nystroem's normalization and embedding (kernel_methods/estimator.mojo `NYS_FAST_FP32_PRODUCTS`; the argument in
    kernel_methods/nystroem_fp32_fast.mojo): they cancel `1 / sqrt(s)` factors up to 1e6;
  * the Lanczos solver's products (spectral/impl/sparse/solver/detail/lanczos.mojo `LZ_FAST_FP32_PRODUCTS`): the Ritz
    product `E_k^T V` feeds the restart's Krylov basis and the returned eigenvectors, and a 1e-5 eigensolver cannot
    converge on operands rounded to 2^-11 (umap_device_checks `test_spectral_components`, NVIDIA sm_80 fast at
    26f7ee572c: residual 2.6e-4 against the check's fp32 bound 2.1e-4).

WHAT. The shipped full-fp32 device dispatch (`identical_gemm_shipped_into`, the lines `identical_gemm_into` runs
after its vendor branches): our pinned fp32 kernels, parallel on the device, no host step. AMD (fp32 MFMA keeps full
fp32 operands) and Apple `fast` keep the vendor route; `identical` does not compile this file. Bits of `fast` on
NVIDIA change for each caller that takes it.
"""
from max.gpu.host import DeviceBuffer, DeviceContext

from gemm.checks.gemm_identical import identical_gemm_shipped_into, identical_gemm_workspace_max_floats


def fp32_operands_gemm_into(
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
    """`C = op(A) . op(B)` with full fp32 operands: `identical_gemm_into`'s contract (asynchronous; `ws` is the
    caller's and holds `identical_gemm_workspace_max_floats(m, n, k)` floats; every buffer stays alive past the
    caller's own wait)."""
    if m <= 0 or n <= 0:
        return
    identical_gemm_shipped_into(ctx, c, a, b, ws, m, n, k, op)


def fp32_operands_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """`identical_gemm`'s contract with full fp32 operands: the workspace is made here and the call WAITS before it
    returns (Mojo frees a local at its last named use, so `ws` is named again after the wait)."""
    if m <= 0 or n <= 0:
        return
    var ws = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(m, n, k))
    identical_gemm_shipped_into(ctx, c, a, b, ws, m, n, k, op)
    ctx.synchronize()
    _ = ws^

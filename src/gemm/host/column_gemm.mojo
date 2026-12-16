# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the host bindings through gemm/checks/gemm_identical.mojo and gemm/neural_dispatch.mojo.
"""The host column's answer for the device GEMM entries (lane mamba-one-body,
2026-12-03).

On the host column (`-D MOJOLEARN_COLUMN_CPU`) `identical_gemm_into` /
`identical_gemm` of `gemm/checks/gemm_identical.mojo` and
`gemm/neural_dispatch.mojo` run `mojolearn.identical.gemm.fp32.v1` through
`gemm/host/neural_gemm.mojo::gemm_host_rows_into`, THE NORMATIVE ANSWER every
device GEMM plan is gated against bit for bit, straight on the CPU context's
buffers (no operand copy). This is what mamba/host/device_shim.mojo did for
the generated Mamba copies, now on the one body; the workspace, the vendor
switch and the caller role select device schedules only and are not read.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from gemm.host.neural_gemm import gemm_host_rows_into
from gemm.host.gemm_host_rows import GhrPtr


def host_column_gemm_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """`C[m x n] = op(A) . op(B)`: A holds m*k values (k*m under OP_TN), B
    n*k, both row-major, exactly as `gemm_oracle` reads them. Waits for the
    context first (its copies and fills may still be queued); returns with
    `c` written."""
    if len(c) < m * n or len(a) < m * k or len(b) < n * k:
        raise Error(
            String("host column GEMM: a buffer shorter than its extents (m=")
            + String(m) + ", n=" + String(n) + ", k=" + String(k) + ")"
        )
    ctx.synchronize()
    if m * n > 0:
        gemm_host_rows_into(
            rebind[GhrPtr](a.unsafe_ptr()), rebind[GhrPtr](b.unsafe_ptr()),
            rebind[GhrPtr](c.unsafe_ptr()), op, m, n, k,
        )

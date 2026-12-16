# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fast-only body cut unchanged from x_decomp/qfix.mojo: `lu_resid_run`, the host-buffer residual of LU_QFIX's
refinement step. Named only inside `comptime if LU_QFIX` (x_decomp/descriptor_resident.mojo `_lu_resid_run`).
LU_QFIX is `GLOBAL_NUMERIC_MODE == NUMERIC_FAST` (x_decomp/qfix.mojo), False in every identical build. The switch,
the launch sizes and the residual kernel `lu_resid_ff_kernel` stay in x_decomp/qfix.mojo: the resident LU solve
(x_decomp/s_linalg_fast.mojo `_lu_solve_resident`) launches that kernel behind a run-time flag in code an identical
build compiles."""
from x_decomp.cells import F32Ptr
from x_decomp.device import _down, _p, _up, xd_ctx
from x_decomp.qfix import QF_LAUNCH_CELLS, QF_RT, QF_TPB, lu_resid_ff_kernel


def lu_resid_run(pa: F32Ptr, px: F32Ptr, pb: F32Ptr, pr: F32Ptr, n: Int, nrhs: Int) raises -> Int:
    """Host r = b - a x (float-float residual, rounded once); a n x n,
    x / b / r n x nrhs, row major host float32 buffers. Returns n."""
    if n <= 0 or nrhs <= 0 or n * n > 2147483647 or n * nrhs > 2147483647:
        raise Error("x_decomp: lu_resid needs 0 < n, nrhs and n * n inside Int32")
    var ctx = xd_ctx()
    var da = _up(ctx, pa, n * n)
    var dx = _up(ctx, px, n * nrhs)
    var db = _up(ctx, pb, n * nrhs)
    var dr = ctx.enqueue_create_buffer[DType.float32](n * nrhs)
    var cols = (nrhs + QF_RT - 1) // QF_RT
    var per = max(1, QF_LAUNCH_CELLS // max(1, n * nrhs))
    var row0 = 0
    while row0 < n:
        var rows = min(per, n - row0)
        ctx.enqueue_function[lu_resid_ff_kernel](
            _p(da), _p(dx), _p(db), _p(dr), Int32(n), Int32(nrhs), Int32(row0),
            grid_dim=(rows, cols, 1), block_dim=(QF_TPB, 1, 1),
        )
        ctx.synchronize()
        row0 += rows
    _down(ctx, dr, pr, n * nrhs)
    ctx.synchronize()
    _ = da^
    _ = dx^
    _ = db^
    _ = dr^
    return n

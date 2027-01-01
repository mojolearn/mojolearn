# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REFINEMENT STEP OF A STACK OF SYSTEMS (x_decomp/lu_stack.mojo `_matrices_kept` and `_refined`): x += A^-1 (b - A x) once, as
a `fast` build refines the answer of one matrix (x_decomp/qfix.mojo LU_QFIX), so a stack keeps that answer's quality. The
residual is that file's compensated sum (`_two_sum`, a product's error by fma), one thread a cell of the answer where
`lu_resid_ff_kernel` gives a row a block: the matrices of a stack are small and there are many. No state."""
from std.math import fma
from max.gpu.host import DeviceContext

from checks.numerics import pinned_mul_f32
from core.launch_words import launch_tid
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.lu_rect import LUR_TPB, _grid
from x_decomp.qfix import QF_LAUNCH_CELLS, _two_sum


def lus_copy_kernel(src: F32Ptr, dst: F32Ptr, total: Int64):
    var t = launch_tid()
    if t < Int(total):
        dst.unsafe_store(t, src.unsafe_load(t))


def lus_copy_launch(ctx: DeviceContext, src: F32Ptr, dst: F32Ptr, total: Int) raises:
    """dst's first `total` words = src's. Enqueued."""
    ctx.enqueue_function[lus_copy_kernel](src, dst, Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)


def lus_residual_kernel(a: F32Ptr, b: F32Ptr, x: F32Ptr, order: I32Ptr, maps: I32Ptr, step: F32Ptr, n: Int64, nrhs: Int64,
                        items: Int64, inverts: Int64, first: Int64, total: Int64):
    """b - A x at one cell of one system a thread, rounded once, into the row where the factor's order takes it. `inverts`: b is the
    identity. Cells first .. total - 1."""
    var t = Int(first) + launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var w = Int(nrhs)
        var per = nn * w
        var m = t // per
        var i = (t - m * per) // w
        var c = t - m * per - i * w
        var k = Int(maps.unsafe_load(m))
        var row = Int(order.unsafe_load(k * nn + i))
        var own = a.unsafe_offset((k * nn + row) * nn)
        var answer = x.unsafe_offset(m * per + c)
        var hi = Float32(0)
        var lo = Float32(0)
        for j in range(nn):
            var aij = own.unsafe_load(j)
            var xv = answer.unsafe_load(j * w)
            var p = pinned_mul_f32(aij, xv)
            var s = _two_sum(hi, p)
            hi = s[0]
            lo = lo + (s[1] + fma(aij, xv, -p))
        var rhs = Float32(0)
        if inverts != 0:
            if row == c:
                rhs = Float32(1)
        else:
            rhs = b.unsafe_load(Int(maps.unsafe_load(Int(items) + m)) * per + row * w + c)
        var d = _two_sum(rhs, -hi)
        step.unsafe_store(t, d[0] + (d[1] - lo))


def lus_residual_launches(ctx: DeviceContext, a: F32Ptr, b: F32Ptr, x: F32Ptr, order: I32Ptr, maps: I32Ptr, step: F32Ptr, n: Int,
                          nrhs: Int, items: Int, inverts: Bool) raises:
    """Every system's residual, its rows in the factor's order, into `step`. Enqueued, in launches of QF_LAUNCH_CELLS multiply-adds
    at most, a whole number of thread blocks each."""
    var total = items * n * nrhs
    var per = max(1, QF_LAUNCH_CELLS // (n * LUR_TPB)) * LUR_TPB
    var first = 0
    while first < total:  # driver-loop: over the launches of one pass
        var end = min(total, first + per)
        ctx.enqueue_function[lus_residual_kernel](a, b, x, order, maps, step, Int64(n), Int64(nrhs), Int64(items),
                                                  Int64(1 if inverts else 0), Int64(first), Int64(end), grid_dim=_grid(end - first),
                                                  block_dim=LUR_TPB)
        first = end


def lus_add_kernel(x: F32Ptr, step: F32Ptr, total: Int64):
    var t = launch_tid()
    if t < Int(total):
        x.unsafe_store(t, x.unsafe_load(t) + step.unsafe_load(t))


def lus_add_launch(ctx: DeviceContext, x: F32Ptr, step: F32Ptr, total: Int) raises:
    """x += step. Enqueued."""
    ctx.enqueue_function[lus_add_kernel](x, step, Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)

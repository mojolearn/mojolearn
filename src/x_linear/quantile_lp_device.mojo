# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QuantileRegressor's linear program on a GPU (lane w747a, 2026-12-23; x_linear/quantile_lp.mojo is the module
note: the program, the solver words and the cells). Four launches a fit of a small program, on the family's one
context: the rows of the program (one thread a row), its cost and bounds (one thread), the solve (one thread: the
whole chain of pivots or Newton steps, the method's body of the optimize family; each method its own kernel, chosen
once per fit), the answer into the result words (one thread). A program above the optimize family's cost rule
(`qlp_spread`) is solved by its driver instead, a launch a stage and a thread a cell (optimize/lp_drive.mojo, which
reads stop words and checks by its own count that no launch was lost). X and y go up once, the d + 4 result words
come down once. Every value is a float64 word (the integer arithmetic on Apple: no Float64 reaches a Metal
kernel, core/d64_words.mojo).

On Apple the four launches are ONE witness unit (x_linear/witness.mojo): they rebuild the program and its answer
from X and y, which no launch writes, so a unit Metal cut is run again.

UNSAFE MEMORY OPERATIONS: the kernels' arguments only (each device buffer's pointer, taken at its launch).
"""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from core.fold_x_device import fold_x_fill
from optimize.simplex_body import PW
from optimize.primal_simplex_body import opt_simplex_problem
from optimize.dual_simplex_body import opt_dual_simplex_problem
from optimize.ipm_body import opt_ipm_problem
from optimize.words import LI_LEN
from optimize.lp_drive import lp_drive_buffers  # lane w996: one large program on every device thread (a leaf)
from x_linear.quantile_lp import qlp_operation, qlp_spread
from x_decomp.ops import FP, IP, ld
from x_linear.finite_device import XLIN_IDN_DEV_FINITE, xlin_finite_device
from x_linear.witness import Witness, witness_end, WITNESS_TRIES
from x_linear.quantile_lp import (
    QLP_IPM, QLP_PRIMAL, QLP_IP_SOLVER, QLP_IP_WORDS, QLP_FP_QUANTILE, QLP_FP_ALPHA, QLP_FP_PRIMAL, QLP_FP_DUAL,
    QLP_FP_GAP, QLP_FP_WORDS, QLP_OUT_EXTRA, qlp_params, qlp_columns, qlp_method, qlp_scratch, qlp_iscratch, qlp_dual_words,
    qlp_row, qlp_cost, qlp_unpack, qlp_plan, qlp_tolerances,
)

comptime QLP_TPB = 256


@always_inline
def _qlp_gid() -> Int:
    return Int(block_idx.x) * QLP_TPB + Int(thread_idx.x)


@always_inline
def _qlp_blocks(count: Int) -> Int:
    return (max(count, 1) + QLP_TPB - 1) // QLP_TPB


def qlp_rows_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, aeq: PW, beq: PW, wf: IP, woff: Int32,
                    nonce: Int32):
    """Thread i: row i of the program."""
    var i = _qlp_gid()
    if i < Int(n):
        qlp_row(x, y, Int(n), Int(d), Int(fi) != 0, i, aeq, beq)
    witness_end(wf, woff, nonce)


def qlp_cost_kernel(y: FP, n: Int32, p: Int32, fi: Int32, sw: Int32, fp: FP, c: PW, lb: PW, ub: PW, wf: IP,
                    woff: Int32, nonce: Int32):
    """One thread: the cost and the bounds."""
    if _qlp_gid() == 0:
        qlp_cost(y, Int(n), Int(p), Int(fi) != 0, Int(sw) != 0, ld(fp, QLP_FP_QUANTILE), ld(fp, QLP_FP_ALPHA), c, lb,
                 ub)
    witness_end(wf, woff, nonce)


def qlp_dual_kernel(c: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pw: IP, pf: PW, ws: PW,
                    wi: IP, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the program by the dual simplex method (optimize/dual_simplex_body.mojo). The program has no
    inequality row (m_ub = 0): the equality rows' pointers stand in for that block and are never read through it."""
    if _qlp_gid() == 0:
        opt_dual_simplex_problem(0, c, aeq, beq, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws, wi)
    witness_end(wf, woff, nonce)


def qlp_ipm_kernel(c: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pw: IP, pf: PW, ws: PW,
                   wi: IP, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the program by the interior-point method and its crossover (optimize/ipm_body.mojo)."""
    if _qlp_gid() == 0:
        opt_ipm_problem(0, c, aeq, beq, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws, wi)
    witness_end(wf, woff, nonce)


def qlp_primal_kernel(c: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW, pw: IP, pf: PW, ws: PW,
                      wi: IP, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the program by the primal simplex method (optimize/primal_simplex_body.mojo)."""
    if _qlp_gid() == 0:
        opt_simplex_problem(0, c, aeq, beq, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws, wi)
    witness_end(wf, woff, nonce)


def qlp_unpack_kernel(xo: PW, info: PW, d: Int32, p: Int32, fi: Int32, res: FP, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the answer into the result words."""
    if _qlp_gid() == 0:
        qlp_unpack(xo, info, Int(d), Int(p), Int(fi) != 0, res)
    witness_end(wf, woff, nonce)


def quantile_lp_device(
    var ctx: DeviceContext, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int,
    ip: List[Int32], fp: List[Float32], n_out: Int, res: FP,
) raises:
    """The fit on a GPU (module note). ip: [max_iter, fit_intercept, sample_weight, solver]; fp: [quantile, alpha,
    primal_feasibility_tolerance, dual_feasibility_tolerance, ipm_optimality_tolerance]. res: coef d, intercept,
    n_iter, converged, the solver that ran."""
    if len(ip) < QLP_IP_WORDS or len(fp) < QLP_FP_WORDS:
        raise Error("RuntimeError: mojolearn core: the QuantileRegressor linear program request has " + String(len(ip))
                    + " int words and " + String(len(fp)) + " float words")
    var max_iter = Int(ip[0])
    var fi = Int(ip[1])
    var sw = Int(ip[2])
    var method = qlp_method(Int(ip[QLP_IP_SOLVER]))
    var p = qlp_params(d, fi != 0)
    var nv = qlp_columns(n, p)
    var spread = qlp_spread(method, n, nv)  # lane w996: the optimize family's cost rule, from the sizes alone
    var plan = qlp_plan(nv, n, max_iter)
    var tols = qlp_tolerances(method, fp[QLP_FP_PRIMAL], fp[QLP_FP_DUAL], fp[QLP_FP_GAP])
    var hfp = fp.copy()
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    var dfp = ctx.enqueue_create_buffer[DType.float32](len(hfp))
    var dplan = ctx.enqueue_create_buffer[DType.int32](len(plan))
    var dtol = ctx.enqueue_create_buffer[DType.uint64](len(tols))
    var dc = ctx.enqueue_create_buffer[DType.uint64](nv)
    var daeq = ctx.enqueue_create_buffer[DType.uint64](max(n * nv, 1))
    var dbeq = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    var dlb = ctx.enqueue_create_buffer[DType.uint64](nv)
    var dub = ctx.enqueue_create_buffer[DType.uint64](nv)
    var dxo = ctx.enqueue_create_buffer[DType.uint64](nv)
    var ddual = ctx.enqueue_create_buffer[DType.uint64](qlp_dual_words(n, nv))
    var dinfo = ctx.enqueue_create_buffer[DType.uint64](LI_LEN)
    # (the one-thread solve's workspace; a program above the cost rule is solved in the driver's own)
    var dws = ctx.enqueue_create_buffer[DType.uint64](1 if spread else max(qlp_scratch(method, n, nv), 1))
    var dwi = ctx.enqueue_create_buffer[DType.int32](1 if spread else max(qlp_iscratch(method, n, nv), 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n_out, d + QLP_OUT_EXTRA))
    if n_x > 0:
        fold_x_fill(ctx, dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X, or a fold slot
    if n_y > 0:
        fold_x_fill(ctx, dy, Int(y), n_y)  # (lane w1090f) host words as before, or a fit's targets in a slot
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    ctx.enqueue_copy(dst_buf=dfp, src_ptr=hfp.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=dplan, src_ptr=plan.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=dtol, src_ptr=tols.unsafe_ptr())
    var g_rows = _qlp_blocks(n)
    var wit = Witness(ctx, g_rows + 4)
    # the launches rebuild the program and its answer from X and y: one unit, rerun on a cut
    var tries = 0
    while True:  # driver-loop: over the tries of one witness unit (one pass unless Metal cut it)
        var nonce = wit.begin()
        var wo = 0
        ctx.enqueue_function[qlp_rows_kernel](
            dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(fi), daeq.unsafe_ptr(), dbeq.unsafe_ptr(),
            wit.p(), Int32(wo), nonce, grid_dim=g_rows, block_dim=QLP_TPB,
        )
        wo += g_rows
        ctx.enqueue_function[qlp_cost_kernel](
            dy.unsafe_ptr(), Int32(n), Int32(p), Int32(fi), Int32(sw), dfp.unsafe_ptr(), dc.unsafe_ptr(),
            dlb.unsafe_ptr(), dub.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=QLP_TPB,
        )
        wo += 1
        # the method is chosen here, once per fit: each kernel holds one method's body
        if spread:
            pass  # (lane w996: a program above the cost rule is solved after this unit, on every device thread)
        elif method == QLP_IPM:
            ctx.enqueue_function[qlp_ipm_kernel](
                dc.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(), dlb.unsafe_ptr(), dub.unsafe_ptr(),
                dxo.unsafe_ptr(), ddual.unsafe_ptr(), dinfo.unsafe_ptr(), dplan.unsafe_ptr(), dtol.unsafe_ptr(),
                dws.unsafe_ptr(), dwi.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=QLP_TPB,
            )
        elif method == QLP_PRIMAL:
            ctx.enqueue_function[qlp_primal_kernel](
                dc.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(), dlb.unsafe_ptr(), dub.unsafe_ptr(),
                dxo.unsafe_ptr(), ddual.unsafe_ptr(), dinfo.unsafe_ptr(), dplan.unsafe_ptr(), dtol.unsafe_ptr(),
                dws.unsafe_ptr(), dwi.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=QLP_TPB,
            )
        else:
            ctx.enqueue_function[qlp_dual_kernel](
                dc.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(), dlb.unsafe_ptr(), dub.unsafe_ptr(),
                dxo.unsafe_ptr(), ddual.unsafe_ptr(), dinfo.unsafe_ptr(), dplan.unsafe_ptr(), dtol.unsafe_ptr(),
                dws.unsafe_ptr(), dwi.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=QLP_TPB,
            )
        if not spread:
            wo += 1
            ctx.enqueue_function[qlp_unpack_kernel](
                dxo.unsafe_ptr(), dinfo.unsafe_ptr(), Int32(d), Int32(p), Int32(fi), dout.unsafe_ptr(), wit.p(),
                Int32(wo), nonce, grid_dim=1, block_dim=QLP_TPB,
            )
            wo += 1
        if wit.ok(ctx, wo, "QuantileRegressor linear program"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    if spread:
        # lane w996 (docs/plans/OPEN_WORK_0.9.2.md E3): the program is above the optimize family's cost rule: its
        # method's stages a launch each, a thread a cell (optimize/lp_drive.mojo), over the buffers the unit above
        # built; then the answer into the result words. The driver's launches each read a bounded number of words and
        # are witnessed by its own count of the pivots or iterations (its module note); the unpacking is a unit here
        var no_rows = ctx.enqueue_create_buffer[DType.uint64](1)  # the program has no inequality row: never read
        var no_side = ctx.enqueue_create_buffer[DType.uint64](1)
        var no_kind = ctx.enqueue_create_buffer[DType.uint64](1)  # nor integrality words
        lp_drive_buffers(qlp_operation(method), ctx, dc, no_rows, no_side, daeq,
                         dbeq, dlb, dub, no_kind, dxo, ddual, dinfo, dplan, dtol, nv, 0, n, 1, max_iter, 0,
                         method == QLP_IPM, 0)
        var again = 0
        while True:  # driver-loop: over the tries of one witness unit (one pass unless Metal cut it)
            var nonce = wit.begin()
            ctx.enqueue_function[qlp_unpack_kernel](
                dxo.unsafe_ptr(), dinfo.unsafe_ptr(), Int32(d), Int32(p), Int32(fi), dout.unsafe_ptr(), wit.p(),
                Int32(0), nonce, grid_dim=1, block_dim=QLP_TPB,
            )
            if wit.ok(ctx, 1, "QuantileRegressor linear program's answer"):
                break
            again += 1
            if again >= WITNESS_TRIES:
                wit.fail()
        _ = no_rows^
        _ = no_side^
        _ = no_kind^
    if n_out > 0:
        ctx.enqueue_copy(dst_ptr=res, src_buf=dout.create_sub_buffer[DType.float32](0, n_out))
    ctx.synchronize()
    _ = hfp^
    _ = plan^
    _ = tols^
    _ = dx^
    _ = dy^
    _ = dfp^
    _ = dplan^
    _ = dtol^
    _ = dc^
    _ = daeq^
    _ = dbeq^
    _ = dlb^
    _ = dub^
    _ = dxo^
    _ = ddual^
    _ = dinfo^
    _ = dws^
    _ = dwi^
    _ = dout^
    _ = wit^

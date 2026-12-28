# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QuantileRegressor's linear program on the host column (lane w747a, 2026-12-23; x_linear/quantile_lp.mojo is the
module note: the program, the solver words and the cells). The same cells and the same method bodies as the kernels
of x_linear/quantile_lp_device.mojo, so the CPU library's words are the GPU libraries': the rows are built across
the host's workers (each row its own words: the task count moves no bit), the cost and bounds on the calling thread,
the solve on the calling thread, or, above the optimize family's cost rule (`qlp_spread`), each stage of a pivot or
Newton step across the host's workers, the answer into the result words. Called by x_linear/x_linear_host_impl.mojo `x_linear_fit_host`; it uses host threads,
so no GPU-reachable module imports it (the x_linear/quantile_host.mojo precedent).

Once per fit: the program's arrays and the method's workspace (float64 words, their sizes from
x_linear/quantile_lp.mojo), allocated here and freed at the end. UNSAFE MEMORY OPERATIONS: the pointers the cells
and the bodies take (their argument form), each formed from a list this function holds until the last call.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.simplex_body import PW, PI
from optimize.primal_simplex_body import opt_simplex_one, opt_simplex_problem
from optimize.dual_simplex_body import opt_dual_simplex_one, opt_dual_simplex_problem
from optimize.ipm_body import opt_ipm_one, opt_ipm_problem
from x_linear.quantile_lp import qlp_spread  # lane w996
from optimize.words import LI_LEN
from x_decomp.ops import FP
from x_linear.quantile_lp import (
    QLP_IPM, QLP_PRIMAL, QLP_IP_SOLVER, QLP_IP_WORDS, QLP_FP_QUANTILE, QLP_FP_ALPHA, QLP_FP_PRIMAL, QLP_FP_DUAL,
    QLP_FP_GAP, QLP_FP_WORDS, qlp_params, qlp_columns, qlp_method, qlp_scratch, qlp_iscratch, qlp_dual_words,
    qlp_row, qlp_cost, qlp_unpack, qlp_plan, qlp_tolerances,
)


def quantile_lp_fit_host(x: FP, y: FP, n: Int, d: Int, ip: List[Int32], fp: List[Float32], res: FP) raises:
    """The fit on the host column (module note). ip: [max_iter, fit_intercept, sample_weight, solver]; fp:
    [quantile, alpha, primal_feasibility_tolerance, dual_feasibility_tolerance, ipm_optimality_tolerance]. res:
    coef d, intercept, n_iter, converged, the solver that ran."""
    if len(ip) < QLP_IP_WORDS or len(fp) < QLP_FP_WORDS:
        raise Error("RuntimeError: mojolearn core: the QuantileRegressor linear program request has " + String(len(ip))
                    + " int words and " + String(len(fp)) + " float words")
    var max_iter = Int(ip[0])
    var fi = Int(ip[1]) != 0
    var sw = Int(ip[2]) != 0
    var method = qlp_method(Int(ip[QLP_IP_SOLVER]))
    var p = qlp_params(d, fi)
    var nv = qlp_columns(n, p)
    var plan = qlp_plan(nv, n, max_iter)
    var tols = qlp_tolerances(method, fp[QLP_FP_PRIMAL], fp[QLP_FP_DUAL], fp[QLP_FP_GAP])
    # every word below is written before it is read: the rows by `qlp_row`, the cost and bounds by `qlp_cost`, the
    # answer blocks and the workspace by the method's body
    var c = List[UInt64](unsafe_uninit_length=nv)
    var aeq = List[UInt64](unsafe_uninit_length=max(n * nv, 1))
    var beq = List[UInt64](unsafe_uninit_length=max(n, 1))
    var lb = List[UInt64](unsafe_uninit_length=nv)
    var ub = List[UInt64](unsafe_uninit_length=nv)
    var xo = List[UInt64](length=nv, fill=UInt64(0))
    var dual = List[UInt64](length=qlp_dual_words(n, nv), fill=UInt64(0))
    var info = List[UInt64](length=LI_LEN, fill=UInt64(0))
    var ws = List[UInt64](length=max(qlp_scratch(method, n, nv), 1), fill=UInt64(0))
    var wi = List[Int32](length=max(qlp_iscratch(method, n, nv), 1), fill=Int32(0))
    var x_at = Int(x)
    var y_at = Int(y)
    var aeq_at = Int(aeq.unsafe_ptr())
    var beq_at = Int(beq.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * nv)
    var chunk = host_predict_chunk(n, tasks)

    def rows(worker: Int) {imm x_at, imm y_at, imm aeq_at, imm beq_at, imm n, imm d, imm fi, imm chunk}:
        for i in range(worker * chunk, min(n, (worker + 1) * chunk)):  # native data loop (over one worker's rows)
            qlp_row(FP(unsafe_from_address=x_at), FP(unsafe_from_address=y_at), n, d, fi, i,
                    PW(unsafe_from_address=aeq_at), PW(unsafe_from_address=beq_at))

    host_parallelize(rows, tasks, n * nv)
    var cp = PW(unsafe_from_address=Int(c.unsafe_ptr()))
    var ap = PW(unsafe_from_address=aeq_at)
    var bp = PW(unsafe_from_address=beq_at)
    var lp = PW(unsafe_from_address=Int(lb.unsafe_ptr()))
    var up = PW(unsafe_from_address=Int(ub.unsafe_ptr()))
    var xp = PW(unsafe_from_address=Int(xo.unsafe_ptr()))
    var dp = PW(unsafe_from_address=Int(dual.unsafe_ptr()))
    var np = PW(unsafe_from_address=Int(info.unsafe_ptr()))
    var pw = PI(unsafe_from_address=Int(plan.unsafe_ptr()))
    var pf = PW(unsafe_from_address=Int(tols.unsafe_ptr()))
    var wp = PW(unsafe_from_address=Int(ws.unsafe_ptr()))
    var ip2 = PI(unsafe_from_address=Int(wi.unsafe_ptr()))
    qlp_cost(y, n, p, fi, sw, fp[QLP_FP_QUANTILE], fp[QLP_FP_ALPHA], cp, lp, up)
    # the method is chosen here, once per fit. The program has no inequality row (m_ub = 0): the equality rows'
    # pointers stand in for that block and are never read through it
    # lane w996: a program above the optimize family's cost rule (`qlp_spread`) runs each stage of the method across
    # the host's workers (the bodies' `opt_*_one[True]`), as the device column runs it on every device thread; the
    # cells and their order are the same, so the words are
    var spread = qlp_spread(method, n, nv)
    if method == QLP_IPM:
        if spread:
            opt_ipm_one[True](0, cp, ap, bp, ap, bp, lp, up, xp, dp, np, pw, pf, wp, ip2)
        else:
            opt_ipm_problem(0, cp, ap, bp, ap, bp, lp, up, xp, dp, np, pw, pf, wp, ip2)
    elif method == QLP_PRIMAL:
        if spread:
            opt_simplex_one[True](0, cp, ap, bp, ap, bp, lp, up, xp, dp, np, pw, pf, wp, ip2)
        else:
            opt_simplex_problem(0, cp, ap, bp, ap, bp, lp, up, xp, dp, np, pw, pf, wp, ip2)
    elif spread:
        opt_dual_simplex_one[True](0, cp, ap, bp, ap, bp, lp, up, xp, dp, np, pw, pf, wp, ip2)
    else:
        opt_dual_simplex_problem(0, cp, ap, bp, ap, bp, lp, up, xp, dp, np, pw, pf, wp, ip2)
    qlp_unpack(xp, np, d, p, fi, res)
    # every list read or written through its address: named past the last use
    _ = len(c)
    _ = len(aeq)
    _ = len(beq)
    _ = len(lb)
    _ = len(ub)
    _ = len(xo)
    _ = len(dual)
    _ = len(info)
    _ = len(ws)
    _ = len(wi)
    _ = len(plan)
    _ = len(tols)

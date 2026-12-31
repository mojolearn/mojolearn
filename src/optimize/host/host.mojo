# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family on the host column (lane nf-lpqp, 2026-12-01). HOST ONLY: no DeviceContext, no kernel. The
QP and PDLP operations are optimize/device.mojo's and pdlp_device.mojo's, problem for problem, and every problem's arithmetic is the same
body (optimize/qp_body.mojo, optimize/lp_body.mojo, optimize/primal_simplex_body.mojo), so the CPU column's words are the
device's.

Independent units split across the host pool (core/host_parallel.mojo `host_parallelize`, the task count from
`host_predict_task_count_work`: one per physical core with a work floor): contiguous chunks of problems, each task
with its own scratch (one problem's words, reused across its chunk). The task count decides WHICH THREAD solves a
problem, never what it computes.
"""
from std.math import ceildiv

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF, PI
from optimize.qp_body import opt_qp_polish_scratch, opt_qp_problem, opt_qp_scratch
from optimize.lp_body import (
    opt_pdlp_problem, opt_pdlp_scratch, opt_pdlp_spread_problem, opt_pdlp_spread_scratch, opt_pdlp_spreads,
)
from optimize.primal_simplex_body import opt_simplex_one, opt_simplex_problem, opt_simplex_scratch, opt_simplex_iscratch
from optimize.simplex_body import PW
from core.d64_words import dw
# lane w747: linprog's dual simplex and interior-point bodies (operations 7 and 8)
from optimize.dual_simplex_body import opt_dual_simplex_problem, opt_dual_simplex_scratch, opt_dual_simplex_iscratch
from optimize.ipm_body import opt_ipm_problem, opt_ipm_scratch, opt_ipm_iscratch
from optimize.words import OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, OPT_OP_SIMPLEX
from optimize.milp_body import opt_milp_problem, opt_milp_scratch, opt_milp_iscratch  # operation 9
from optimize.words import OPT_OP_MILP, WW_DEPTH
# lane w996: one large problem across the host's workers (the cost rule)
from optimize.dual_simplex_body import opt_dual_simplex_one
from optimize.ipm_body import opt_ipm_one
from optimize.milp_body import opt_milp_one
from optimize.words import opt_lp_spread
from optimize.min_body import opt_min_problem, opt_min_scratch
from optimize.min_body import opt_min_sqp_rows  # lane nf-leftovers-2
from optimize.usermodel_objective import OBJ_ASKED  # lane w1245: the asking instance of operation 4
from optimize.words import MW_OBJECTIVE
from optimize.words import MW_METHOD, MW_MEQ, MW_MINEQ  # lane nf-leftovers-2
from optimize.words import MW_BOUNDED  # lane w641 (T1): the bounded problems' scratch
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_MAX_ITER, QW_POLISH,
    LW_N, LW_MUB, LW_MEQ, LW_BATCH, LW_MAX_ITER,
    SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ, SW_SL, SW_SU, SF_TOL,
    SF_PRIMAL,
    MW_EACH, MW_N, MW_M, MW_BATCH, MW_MAXITER, MW_MAXCOR,
)


@always_inline
def _f(addr: Int) -> PF:
    return PF(unsafe_from_address=addr)


def _words32(p: List[Int]) -> List[Int32]:
    """The plan words as Int32, as the device column uploads them (optimize/device.mojo `opt_words32`)."""
    var y_out = List[Int32](capacity=len(p))
    for i in range(len(p)):  # small-loop(the operation's plan words)
        y_out.append(Int32(p[i]))
    return y_out^


def _floats32(f: List[Float64]) -> List[Float32]:
    """The settings as Float32, the device column's conversion (optimize/device.mojo `opt_floats32`)."""
    var y_out = List[Float32](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's settings)
        y_out.append(Float32(f[i]))
    return y_out^


def _tasks(batch: Int, per_problem_work: Int) -> Int:
    return host_predict_task_count_work(batch, batch * max(per_problem_work, 1))


def optimize_qp_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1 on the host: chunks of problems, each problem `opt_qp_problem`."""
    if p[QW_POLISH] != 0:  # as the device column: a variant a call
        _qp_host[True](a, p, f)
    else:
        _qp_host[False](a, p, f)


def _qp_host[POLISH: Bool](a: List[Int], p: List[Int], f: List[Float64]) raises:
    var n = p[QW_N]
    var m = p[QW_M]
    var batch = p[QW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
    var per = opt_qp_polish_scratch(n, m) if POLISH else opt_qp_scratch(n, m)
    var tasks = _tasks(batch, (n * n + m * n) * max(p[QW_MAX_ITER], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm pi_addr, imm pf_addr,
                      imm per, imm chunk, imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            opt_qp_problem[POLISH](b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a6), _f(a7),
                                   PI(unsafe_from_address=pi_addr), _f(pf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^


def optimize_pdlp_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2 on the host, by the cost rule (`opt_pdlp_spreads`; the device column takes the same branch,
    optimize/pdlp_device.mojo): chunks of problems, each problem `opt_pdlp_problem`, or problems so large one after another,
    each stage of the method across the host's workers. The words are the same; one compare a call."""
    var n = p[LW_N]
    var m = p[LW_MUB] + p[LW_MEQ]
    var batch = p[LW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
    if opt_pdlp_spreads(n, p[LW_MUB], p[LW_MEQ], batch):
        var one = List[Float32](length=opt_pdlp_spread_scratch(n, m), fill=Float32(0))
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            opt_pdlp_spread_problem(b, _f(a[0]), _f(a[1]), _f(a[2]), _f(a[3]), _f(a[4]), _f(a[5]), _f(a[6]), _f(a[7]),
                                    _f(a[8]), _f(a[9]), PI(unsafe_from_address=Int(words.unsafe_ptr())),
                                    _f(Int(floats.unsafe_ptr())), _f(Int(one.unsafe_ptr())))
        _ = one^
        _ = words^
        _ = floats^
        return
    var per = opt_pdlp_scratch(n, m)
    var tasks = _tasks(batch, max(m * n, n) * max(p[LW_MAX_ITER], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]
    var a8 = a[8]
    var a9 = a[9]

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm a9, imm pi_addr,
                      imm pf_addr, imm per, imm chunk, imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            opt_pdlp_problem(b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a6), _f(a7), _f(a8), _f(a9),
                             PI(unsafe_from_address=pi_addr), _f(pf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^


def optimize_lp64_host(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operations 3, 7, 8 and 9 on the host (lane w747: was the primal simplex's alone): chunks of problems, each the
    operation's body, the one the device kernel runs (`opt_simplex_problem`, optimize/primal_simplex_body.mojo;
    `opt_dual_simplex_problem`, optimize/dual_simplex_body.mojo; `opt_ipm_problem`, optimize/ipm_body.mojo;
    `opt_milp_problem`, optimize/milp_body.mojo), over
    binary64 words (core/d64_words.mojo: native double here). The caller's float64 arrays are read and written in
    place as their words; each task owns one problem's workspace, reused across its chunk. `op` is read once per
    problem."""
    var n = p[SW_N]
    var mub = p[SW_MUB]
    var meq = p[SW_MEQ]
    var batch = p[SW_BATCH]
    var maxiter = p[SW_MAX_ITER]
    var m = mub + meq
    var words = _words32(p)
    var tolw = List[UInt64](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's two or three tolerances, as their words)
        tolw.append(dw(f[i]))
    var per = opt_simplex_scratch(n, mub, meq)
    var iper = opt_simplex_iscratch(n, mub, meq)
    if op == OPT_OP_DUAL_SIMPLEX:
        per = opt_dual_simplex_scratch(n, mub, meq)
        iper = opt_dual_simplex_iscratch(n, mub, meq)
    elif op == OPT_OP_IPM:
        per = opt_ipm_scratch(n, mub, meq)
        iper = opt_ipm_iscratch(n, mub, meq)
    # operation 9 (the integer programs) has an eleventh address, the integrality words, and its path's depth
    var a10 = a[0]
    if op == OPT_OP_MILP:
        per = opt_milp_scratch(n, mub, meq, p[WW_DEPTH])
        iper = opt_milp_iscratch(n, mub, meq, p[WW_DEPTH])
        a10 = a[10]
    var tasks = _tasks(batch, (m + n) * (m + 2 * n) * max(min(maxiter, 64), 1))
    var chunk = ceildiv(batch, tasks)
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]
    var a8 = a[8]
    var a9 = a[9]
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(tolw.unsafe_ptr())
    if opt_lp_spread(op, n, mub, meq, batch):
        # lane w996, THE COST RULE (optimize/words.mojo `opt_lp_spread`; the device column takes the same branch,
        # optimize/lp_spread.mojo): problems this large run one after another, each stage of the method across the
        # host's workers (the bodies' `opt_*_one[True]`), where the tasks below give a problem one thread. The cells
        # and their order are the same, so the words are; one compare a call
        var one = List[UInt64](length=max(per, 1), fill=UInt64(0))
        var one_i = List[Int32](length=max(iper, 1), fill=Int32(0))
        var wp = PW(unsafe_from_address=Int(one.unsafe_ptr()))
        var wq = PI(unsafe_from_address=Int(one_i.unsafe_ptr()))
        var c = PW(unsafe_from_address=a0)
        var aub = PW(unsafe_from_address=a1)
        var bub = PW(unsafe_from_address=a2)
        var aeq = PW(unsafe_from_address=a3)
        var beq = PW(unsafe_from_address=a4)
        var lb = PW(unsafe_from_address=a5)
        var ub = PW(unsafe_from_address=a6)
        var xo = PW(unsafe_from_address=a7)
        var dual = PW(unsafe_from_address=a8)
        var info = PW(unsafe_from_address=a9)
        var pw = PI(unsafe_from_address=pi_addr)
        var pf = PW(unsafe_from_address=pf_addr)
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            if op == OPT_OP_DUAL_SIMPLEX:
                opt_dual_simplex_one[True](b, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, wp, wq)
            elif op == OPT_OP_MILP:
                opt_milp_one[True](b, c, aub, bub, aeq, beq, lb, ub, PW(unsafe_from_address=a10), xo, dual, info, pw, pf,
                                   wp, wq)
            elif op == OPT_OP_SIMPLEX:
                opt_simplex_one[True](b, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, wp, wq)
            else:
                opt_ipm_one[True](b, c, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, wp, wq)
        _ = one^
        _ = one_i^
        _ = words^
        _ = tolw^
        return

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm a9, imm pi_addr,
                      imm pf_addr, imm per, imm iper, imm chunk, imm batch, imm op, imm a10}:
        var ws = List[UInt64](length=max(per, 1), fill=UInt64(0))
        var wsi = List[Int32](length=max(iper, 1), fill=Int32(0))
        var wp = PW(unsafe_from_address=Int(ws.unsafe_ptr()))
        var wq = PI(unsafe_from_address=Int(wsi.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            if op == OPT_OP_DUAL_SIMPLEX:
                opt_dual_simplex_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                         PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                         PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                         PW(unsafe_from_address=a6), PW(unsafe_from_address=a7),
                                         PW(unsafe_from_address=a8), PW(unsafe_from_address=a9),
                                         PI(unsafe_from_address=pi_addr), PW(unsafe_from_address=pf_addr), wp, wq)
            elif op == OPT_OP_MILP:
                opt_milp_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                 PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                 PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                 PW(unsafe_from_address=a6), PW(unsafe_from_address=a10),
                                 PW(unsafe_from_address=a7), PW(unsafe_from_address=a8),
                                 PW(unsafe_from_address=a9), PI(unsafe_from_address=pi_addr),
                                 PW(unsafe_from_address=pf_addr), wp, wq)
            elif op == OPT_OP_IPM:
                opt_ipm_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                PW(unsafe_from_address=a6), PW(unsafe_from_address=a7),
                                PW(unsafe_from_address=a8), PW(unsafe_from_address=a9),
                                PI(unsafe_from_address=pi_addr), PW(unsafe_from_address=pf_addr), wp, wq)
            else:
                opt_simplex_problem(b, PW(unsafe_from_address=a0), PW(unsafe_from_address=a1),
                                    PW(unsafe_from_address=a2), PW(unsafe_from_address=a3),
                                    PW(unsafe_from_address=a4), PW(unsafe_from_address=a5),
                                    PW(unsafe_from_address=a6), PW(unsafe_from_address=a7),
                                    PW(unsafe_from_address=a8), PW(unsafe_from_address=a9),
                                    PI(unsafe_from_address=pi_addr), PW(unsafe_from_address=pf_addr), wp, wq)
        _ = ws^
        _ = wsi^

    host_parallelize(task, tasks)
    _ = words^
    _ = tolw^


def optimize_min_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 4 on the host: chunks of problems, each `opt_min_problem`. Lane w1245: an objective whose program calls
    the library (OBJ_ASKED) runs the asking instance of the same body; which, read once a call."""
    if p[MW_OBJECTIVE] == OBJ_ASKED:
        _min_host[True](a, p, f)
    else:
        _min_host[False](a, p, f)


def _min_host[ASKS: Bool](a: List[Int], p: List[Int], f: List[Float64]) raises:
    """`optimize_min_host`'s run (its statements, as they were), the body's instance a compile-time parameter."""
    var n = p[MW_N]
    var m = p[MW_M]
    var batch = p[MW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
    var per = opt_min_scratch(n, m, p[MW_MAXCOR], opt_min_sqp_rows(p[MW_METHOD], n, p[MW_MEQ], p[MW_MINEQ]),
                              p[MW_BOUNDED] != 0)
    var tasks = _tasks(batch, max(m * n, n * n) * max(p[MW_MAXITER] + batch * p[MW_EACH], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]  # lane nf-leftovers-2: SLSQP's constraint block (a stand-in, never read, for the other methods)

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm pi_addr, imm pf_addr, imm per,
                      imm chunk, imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            opt_min_problem[ASKS](b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), PI(unsafe_from_address=pi_addr),
                            _f(pf_addr), wp, _f(a6))
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^

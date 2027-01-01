# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family on the host column (lane nf-lpqp, 2026-12-01). HOST ONLY: no DeviceContext, no kernel. The
QP and PDLP operations are optimize/device.mojo's and pdlp_device.mojo's, problem for problem, and every problem's arithmetic is the same
body (optimize/qp_body.mojo, optimize/lp_body.mojo), so the CPU column's words are the device's. The float64 linear programs are
optimize/host/host_lp64.mojo's, what every host run begins with optimize/host/host_words.mojo's (lane w1434).

Independent units split across the host pool (core/host_parallel.mojo `host_parallelize`, the task count from
`host_predict_task_count_work`: one per physical core with a work floor): contiguous chunks of problems, each task
with its own scratch (one problem's words, reused across its chunk). The task count decides WHICH THREAD solves a
problem, never what it computes.
"""
from std.math import ceildiv

from core.host_parallel import host_parallelize
from optimize.host.host_words import _f, _floats32, _tasks, _words32
from optimize.linalg_body import PF, PI
from optimize.qp_body import opt_qp_polish_scratch, opt_qp_problem, opt_qp_scratch
from optimize.lp_body import (
    opt_pdlp_problem, opt_pdlp_scratch, opt_pdlp_spread_problem, opt_pdlp_spread_scratch, opt_pdlp_spreads,
)
from optimize.min_body import opt_min_problem, opt_min_scratch
from optimize.min_body import opt_min_sqp_rows  # lane nf-leftovers-2
from optimize.usermodel_objective import OBJ_ASKED  # lane w1245: the asking instance of operation 4
from optimize.words import MW_OBJECTIVE
from optimize.words import MW_METHOD, MW_MEQ, MW_MINEQ  # lane nf-leftovers-2
from optimize.words import MW_BOUNDED  # lane w641 (T1): the bounded problems' scratch
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_MAX_ITER, QW_POLISH,
    LW_N, LW_MUB, LW_MEQ, LW_BATCH, LW_MAX_ITER,
    MW_EACH, MW_N, MW_M, MW_BATCH, MW_MAXITER, MW_MAXCOR,
)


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

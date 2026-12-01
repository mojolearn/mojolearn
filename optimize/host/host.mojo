# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family on the host column (lane nf-lpqp, 2026-12-01). HOST ONLY: no DeviceContext, no kernel. The
QP and PDLP operations are optimize/device.mojo's, problem for problem, and every problem's arithmetic is the same
body (optimize/qp_body.mojo, optimize/lp_body.mojo), so the CPU column's words are the device's. The simplex method
(optimize/host/simplex_host.mojo) runs here only.

Independent units split across the host pool (core/host_parallel.mojo `host_parallelize`, the task count from
`host_predict_task_count_work`: one per physical core with a work floor): contiguous chunks of problems, each task
with its own scratch (one problem's words, reused across its chunk). The task count decides WHICH THREAD solves a
problem, never what it computes.
"""
from std.math import ceildiv
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF, PI
from optimize.qp_body import opt_qp_problem, opt_qp_scratch
from optimize.lp_body import opt_pdlp_problem, opt_pdlp_scratch
from optimize.host.simplex_host import opt_simplex_problem, PD
from optimize.min_body import opt_min_problem, opt_min_scratch
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_MAX_ITER,
    LW_N, LW_MUB, LW_MEQ, LW_BATCH, LW_MAX_ITER,
    SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ, SW_SL, SW_SU, SF_TOL,
    MW_N, MW_M, MW_BATCH, MW_MAXITER, MW_MAXCOR,
)

#: Whether this binary was built with `-D MOJOLEARN_HOST_SABOTAGE=1` (the host binding's read-back probe; the
#: family's fault arms are the patches of optimize/sabotage/).
comptime OPTIMIZE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


@always_inline
def _f(addr: Int) -> PF:
    return PF(unsafe_from_address=addr)


@always_inline
def _d(addr: Int) -> PD:
    return PD(unsafe_from_address=addr)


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
    var n = p[QW_N]
    var m = p[QW_M]
    var batch = p[QW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
    var per = opt_qp_scratch(n, m)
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
            opt_qp_problem(b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a6), _f(a7),
                           PI(unsafe_from_address=pi_addr), _f(pf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^


def optimize_pdlp_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2 on the host: chunks of problems, each problem `opt_pdlp_problem`."""
    var n = p[LW_N]
    var m = p[LW_MUB] + p[LW_MEQ]
    var batch = p[LW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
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


def optimize_simplex_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 3 (host only): chunks of problems, each `opt_simplex_problem` over float64 words."""
    var n = p[SW_N]
    var mub = p[SW_MUB]
    var meq = p[SW_MEQ]
    var batch = p[SW_BATCH]
    var maxiter = p[SW_MAX_ITER]
    var tol = f[SF_TOL]
    var m = mub + meq
    var tasks = _tasks(batch, (m + n) * (m + 2 * n) * max(min(maxiter, 64), 1))
    var chunk = ceildiv(batch, tasks)
    var s0 = p[SW_SC]
    var s1 = p[SW_SAUB]
    var s2 = p[SW_SBUB]
    var s3 = p[SW_SAEQ]
    var s4 = p[SW_SBEQ]
    var s5 = p[SW_SL]
    var s6 = p[SW_SU]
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

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm a9, imm n,
                      imm mub, imm meq, imm maxiter, imm tol, imm chunk, imm batch, imm s0, imm s1, imm s2, imm s3,
                      imm s4, imm s5, imm s6}:
        var strides: List[Int] = [s0, s1, s2, s3, s4, s5, s6]
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            opt_simplex_problem(b, _d(a0), _d(a1), _d(a2), _d(a3), _d(a4), _d(a5), _d(a6), _d(a7), _d(a8), _d(a9),
                                n, mub, meq, maxiter, strides, tol)

    host_parallelize(task, tasks)


def optimize_min_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 4 on the host: chunks of problems, each `opt_min_problem`."""
    var n = p[MW_N]
    var m = p[MW_M]
    var batch = p[MW_BATCH]
    var words = _words32(p)
    var floats = _floats32(f)
    var per = opt_min_scratch(n, m, p[MW_MAXCOR])
    var tasks = _tasks(batch, max(m * n, n * n) * max(p[MW_MAXITER], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm pi_addr, imm pf_addr, imm per, imm chunk,
                      imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's problems)
            opt_min_problem(b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), PI(unsafe_from_address=pi_addr),
                            _f(pf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^

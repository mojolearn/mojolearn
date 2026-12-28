# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The portfolio family on the host column (lane nf-portfolio-rsf, 2026-12-01). HOST ONLY: no DeviceContext, no
kernel. The operations are portfolio/device.mojo's, portfolio for portfolio, and every portfolio's arithmetic is the
same body (portfolio/qp_form.mojo, portfolio/rp_body.mojo), so the CPU column's words are the device's.

Independent units split across the host pool (core/host_parallel.mojo `host_parallelize`, the task count from
`host_predict_task_count_work`: one per physical core with a work floor): contiguous chunks of portfolios, each task
with its own scratch (one portfolio's words, reused across its chunk). The task count decides WHICH THREAD solves a
portfolio, never what it computes.
"""
from std.math import ceildiv
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF, PI
from portfolio.qp_form import pf_qp_problem, pf_qp_scratch, pf_qp_plan, pf_qp_settings
from portfolio.rp_body import pf_rp_problem, pf_rp_scratch
from portfolio.cvar_body import pf_cvar_problem, pf_cvar_scratch, pf_cvar_plan, pf_cvar_settings, pf_cvar_spreads
from portfolio.words import (
    PW_N, PW_BATCH, PW_METHOD, PW_HAS_TARGET, PW_MAX_ITER, PF_EPS_ABS, PF_EPS_REL,
    RW_N, RW_BATCH, RW_MAX_ITER, pf_words32, pf_floats32,
    CW_N, CW_BATCH, CW_T, CW_K, CW_HAS_TARGET, CW_MAX_ITER, CF_EPS_ABS, CF_EPS_REL,
)

#: Whether this binary was built with `-D MOJOLEARN_HOST_SABOTAGE=1` (the host binding's read-back probe; the
#: family's fault arms are the patches of portfolio/sabotage/).
comptime PORTFOLIO_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


@always_inline
def _f(addr: Int) -> PF:
    return PF(unsafe_from_address=addr)


def _tasks(batch: Int, per_portfolio_work: Int) -> Int:
    return host_predict_task_count_work(batch, batch * max(per_portfolio_work, 1))


def portfolio_qp_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1 on the host: chunks of portfolios, each `pf_qp_problem`."""
    var n = p[PW_N]
    var batch = p[PW_BATCH]
    var method = p[PW_METHOD]
    var has_t = p[PW_HAS_TARGET] != 0
    var words = pf_words32(p)
    var floats = pf_floats32(f)
    var qwords = pf_words32(pf_qp_plan(n, method, has_t, p[PW_MAX_ITER]))
    var qfloats = pf_floats32(pf_qp_settings(f[PF_EPS_ABS], f[PF_EPS_REL]))
    var per = pf_qp_scratch(n, method, has_t)
    var tasks = _tasks(batch, 2 * n * n * max(p[PW_MAX_ITER], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var qpi_addr = Int(qwords.unsafe_ptr())
    var qpf_addr = Int(qfloats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm pi_addr, imm pf_addr,
                      imm qpi_addr, imm qpf_addr, imm per, imm chunk, imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's portfolios)
            pf_qp_problem(b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a6), _f(a7),
                          PI(unsafe_from_address=pi_addr), _f(pf_addr), PI(unsafe_from_address=qpi_addr),
                          _f(qpf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^
    _ = qwords^
    _ = qfloats^


def portfolio_cvar_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 3 on the host (lane new-finance): chunks of portfolios, each `pf_cvar_problem`
    (portfolio/cvar_body.mojo), each task with its own scratch (one portfolio's formed program and PDLP words); programs
    above the cost rule (`pf_cvar_spreads`; the device column takes the same branch) one after another, each solve across
    the host's workers. The words are the same."""
    var n = p[CW_N]
    var batch = p[CW_BATCH]
    var T = p[CW_T]
    var k = p[CW_K]
    var has_t = p[CW_HAS_TARGET] != 0
    var words = pf_words32(p)
    var floats = pf_floats32(f)
    var lwords = pf_words32(pf_cvar_plan(n, T, k, has_t, p[CW_MAX_ITER]))
    var lfloats = pf_floats32(pf_cvar_settings(f[CF_EPS_ABS], f[CF_EPS_REL]))
    if pf_cvar_spreads(n, T, k, has_t, batch):
        var one = List[Float32](length=pf_cvar_scratch[True](n, T, k, has_t), fill=Float32(0))
        for b in range(batch):  # driver-loop: over the portfolios of the batch, one after another
            pf_cvar_problem[True](b, _f(a[0]), _f(a[1]), _f(a[2]), _f(a[3]), _f(a[4]), _f(a[5]), _f(a[6]), _f(a[7]),
                                  _f(a[8]), PI(unsafe_from_address=Int(words.unsafe_ptr())), _f(Int(floats.unsafe_ptr())),
                                  PI(unsafe_from_address=Int(lwords.unsafe_ptr())), _f(Int(lfloats.unsafe_ptr())),
                                  _f(Int(one.unsafe_ptr())))
        _ = one^
        _ = words^
        _ = floats^
        _ = lwords^
        _ = lfloats^
        return
    var per = pf_cvar_scratch(n, T, k, has_t)
    var nv = n + 1 + T
    var tasks = _tasks(batch, 2 * nv * (T + k + 2) * max(p[CW_MAX_ITER], 1))
    var chunk = ceildiv(batch, tasks)
    var pi_addr = Int(words.unsafe_ptr())
    var pf_addr = Int(floats.unsafe_ptr())
    var lpi_addr = Int(lwords.unsafe_ptr())
    var lpf_addr = Int(lfloats.unsafe_ptr())
    var a0 = a[0]
    var a1 = a[1]
    var a2 = a[2]
    var a3 = a[3]
    var a4 = a[4]
    var a5 = a[5]
    var a6 = a[6]
    var a7 = a[7]
    var a8 = a[8]

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm pi_addr,
                      imm pf_addr, imm lpi_addr, imm lpf_addr, imm per, imm chunk, imm batch}:
        var ws = List[Float32](length=per, fill=Float32(0))
        var wp = PF(unsafe_from_address=Int(ws.unsafe_ptr()))
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's portfolios)
            pf_cvar_problem[False](b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a6), _f(a7), _f(a8),
                                   PI(unsafe_from_address=pi_addr), _f(pf_addr), PI(unsafe_from_address=lpi_addr),
                                   _f(lpf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^
    _ = lwords^
    _ = lfloats^


def portfolio_rp_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2 on the host: chunks of portfolios, each `pf_rp_problem`."""
    var n = p[RW_N]
    var batch = p[RW_BATCH]
    var words = pf_words32(p)
    var floats = pf_floats32(f)
    var per = pf_rp_scratch(n)
    var tasks = _tasks(batch, n * n * max(p[RW_MAX_ITER], 1))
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
        for b in range(u * chunk, min(batch, (u + 1) * chunk)):  # native data loop (one host task's portfolios)
            pf_rp_problem(b, _f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), PI(unsafe_from_address=pi_addr),
                          _f(pf_addr), wp)
        _ = ws^

    host_parallelize(task, tasks)
    _ = words^
    _ = floats^

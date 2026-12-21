# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a state-space request on the host column (lane nf-kalman, 2026-12-01): the bodies of
statespace/kalman.mojo, statespace/nonlinear.mojo and statespace/structural.mojo, one host task per block of filters,
each task with its own workspace. The device column (statespace/device.mojo) runs the same bodies one thread per
filter and writes the same words.

PARALLEL PLAN: the B filters are independent units; they are dealt into at most SS_HOST_TASKS tasks of consecutive
filters (`host_parallelize`, the caller's floating-point environment on every task). A single filter's recursion is
serial by nature (each step reads the previous one). The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1) negates the
first word of the first output on this column only (`SS_HOST_SABOTAGE`).

Module state: none.
"""
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
from core.hostptr import i32_ptr
from statespace.arith import SP, IP
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_OP_UC_FORECAST,
    SS_KIND_LINEAR, ss_ws_words, ss_status_raise,
)
from statespace.kalman import kf_filter_one, kf_smooth_one, kf_info_one, kf_ll_one
from statespace.nonlinear import nl_filter_one
from statespace.structural import uc_fit_one, uc_forecast_one

comptime SS_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()

#: The most host tasks one call is dealt into (each task owns one workspace).
comptime SS_HOST_TASKS = 256


@always_inline
def ss_ptr(addr: Int) -> SP:
    """The float32 words at a host address (0 for an unused slot: never read)."""
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def ss_iptr(addr: Int) -> IP:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


def ss_run_host(r: KalmanRequest) raises:
    """RUN on the host column; raises the lowest filter's refusal after every filter ran."""
    if r.nb == 4:
        _host_run[4](r)
    elif r.nb == 8:
        _host_run[8](r)
    else:
        _host_run[16](r)
    ss_status_raise(i32_ptr(r.out_status), r.nf)
    comptime if SS_HOST_SABOTAGE:
        var target = r.out_mean
        if r.op == SS_OP_LOGLIK:
            target = r.out_ll
        elif r.op == SS_OP_UC_FIT:
            target = r.out_extra
        var first = ss_ptr(target)
        first[0] = -first[0]


def _host_run[W: Int](r: KalmanRequest) raises:
    var nf = r.nf
    var nt = r.nt
    var n = r.n
    var m = r.m
    var op = r.op
    var kind = r.kind
    var smooth = op == SS_OP_SMOOTH
    var uc = op == SS_OP_UC_FIT
    var keep_all = smooth or uc
    # the smoothers' predicted means and covariances, the structural fit's smoothed states before their transpose,
    # and the log-likelihood terms (B, T), owned by this call
    var pm = List[Float32](length=max(1, nf * nt * n if keep_all else 1), fill=Float32(0.0))
    var pc = List[Float32](length=max(1, nf * nt * n * n if keep_all else 1), fill=Float32(0.0))
    var sm = List[Float32](length=max(1, nf * nt * n if uc else 1), fill=Float32(0.0))
    var sc = List[Float32](length=max(1, nf * nt * n * n if uc else 1), fill=Float32(0.0))
    # the filters' log-likelihood terms: the caller's llf_obs words when asked (task T10: the body writes them there,
    # no copy), else this call's own; the structural fit's are its scratch row (its llf_obs is written apart)
    var own_terms = uc or op == SS_OP_LOGLIK or r.out_llt == 0  # (loglikelihood sums its terms in place)
    var lt = List[Float32](length=max(1, nf * nt if own_terms else 1), fill=Float32(0.0))
    var pmp = pm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pcp = pc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var smp = sm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var scp = sc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ltp: SP = lt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if not own_terms:
        ltp = ss_ptr(r.out_llt)
    var extra = ss_ptr(r.out_extra)
    var uc_flags = r.uc_flags
    var uc_period = r.uc_period
    var uc_maxiter = r.uc_maxiter
    # the structural fit's one-step-ahead predictions (out_pred 0: not asked, never written)
    var pred = ss_ptr(r.out_pred)
    var keep_pred_uc = 1 if r.out_pred != 0 else 0
    # the intermediate results (task T10; statespace/request.mojo): each address 0 when not asked, never written
    var xmask = r.extras_mask()
    var x_innov = ss_ptr(r.out_innov)
    var x_scov = ss_ptr(r.out_scov)
    var x_gain = ss_ptr(r.out_gain)
    var x_pmean = ss_ptr(r.out_pmean)
    var x_pcov = ss_ptr(r.out_pcov)
    var x_llt = ss_ptr(r.out_llt)
    var keep_llt_uc = 1 if (uc and r.out_llt != 0) else 0
    var x_sdist = ss_ptr(r.out_sdist)
    var keep_sdist = 1 if r.out_sdist != 0 else 0
    var forecast = op == SS_OP_UC_FORECAST
    var x = ss_ptr(r.x)
    var f = ss_ptr(r.f)
    var h = ss_ptr(r.h)
    var q = ss_ptr(r.q)
    var rr = ss_ptr(r.r)
    var bo = ss_ptr(r.bo)
    var dof = ss_ptr(r.dof)
    var x0 = ss_ptr(r.x0)
    var p0 = ss_ptr(r.p0)
    var iv0 = ss_ptr(r.iv0)
    var im0 = ss_ptr(r.im0)
    var mean = ss_ptr(r.out_mean)
    var cov = ss_ptr(r.out_cov)
    var llp = ss_ptr(r.out_ll)
    var st = ss_iptr(r.out_status)
    var f_per = r.f_per
    var h_per = r.h_per
    var q_per = r.q_per
    var r_per = r.r_per
    var bo_per = r.bo_per
    var dof_per = r.dof_per
    var x0_per = r.x0_per
    var p0_per = r.p0_per
    var info0 = r.info0
    var iv0_per = r.iv0_per
    var im0_per = r.im0_per
    var tmodel = r.tmodel
    var omodel = r.omodel
    var sqrt_form = r.sqrt_form
    var p_dt = r.p_dt
    var p_sx = r.p_sx
    var p_sy = r.p_sy
    var p_alpha = r.p_alpha
    var p_beta = r.p_beta
    var p_kappa = r.p_kappa
    var keep = 0 if op == SS_OP_LOGLIK else 1
    var keep_pred = 1 if smooth else 0
    var tasks = min(max(nf, 1), SS_HOST_TASKS)
    var per_task = (nf + tasks - 1) // tasks
    var wsw = ss_ws_words(W)

    def task(c: Int) {imm nf, imm nt, imm n, imm m, imm op, imm kind, imm smooth, imm pmp, imm pcp, imm ltp,
                      imm x, imm f, imm h, imm q, imm rr, imm bo, imm dof, imm x0, imm p0, imm iv0, imm im0,
                      imm mean, imm cov, imm llp, imm st, imm f_per, imm h_per, imm q_per, imm r_per, imm bo_per,
                      imm dof_per, imm x0_per, imm p0_per, imm info0, imm iv0_per, imm im0_per, imm tmodel,
                      imm omodel, imm sqrt_form, imm p_dt, imm p_sx, imm p_sy, imm p_alpha, imm p_beta, imm p_kappa,
                      imm keep, imm keep_pred, imm per_task, imm wsw, imm uc, imm smp, imm scp, imm extra,
                      imm uc_flags, imm uc_period, imm uc_maxiter, imm pred, imm keep_pred_uc, imm forecast,
                      imm xmask, imm x_innov, imm x_scov, imm x_gain, imm x_pmean, imm x_pcov, imm x_llt,
                      imm keep_llt_uc, imm x_sdist, imm keep_sdist}:
        var ws = List[Float32](length=wsw, fill=Float32(0.0))
        var wp = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var hi = min(nf, (c + 1) * per_task)
        for b in range(c * per_task, hi):  # the task's filters
            var s: Int32
            if op == SS_OP_INFO:
                s = kf_info_one[W](b, nt, n, m, W, x, f, f_per, h, h_per, q, q_per, rr, r_per, bo, bo_per, dof,
                                   dof_per, x0, x0_per, p0, p0_per, info0, iv0, iv0_per, im0, im0_per, mean, cov, wp)
            elif uc:
                s = uc_fit_one[W](b, nt, n, W, uc_flags, uc_period, uc_maxiter, x, iv0, info0, smp, scp, pmp, pcp,
                                  ltp, mean, cov, extra, pred, keep_pred_uc, wp, xmask, x_innov, x_scov, x_gain,
                                  x_pmean, x_pcov, x_llt, keep_llt_uc, x_sdist, keep_sdist)
            elif forecast:
                # the structural forecasts: x the series' last filtered states (nf x n), nt the steps ahead
                s = uc_forecast_one[W](b, nt, n, W, uc_flags, uc_period, x, mean, wp)
            elif kind == SS_KIND_LINEAR:
                s = kf_filter_one[W](b, nt, n, m, W, x, f, f_per, h, h_per, q, q_per, rr, r_per, bo, bo_per, dof,
                                     dof_per, x0, x0_per, p0, p0_per, mean, keep, cov, keep, pmp, pcp, keep_pred,
                                     ltp, wp, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, 1)
            else:
                s = nl_filter_one[W](b, nt, n, m, W, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha,
                                     p_beta, p_kappa, x, q, q_per, rr, r_per, x0, x0_per, p0, p0_per, mean, keep,
                                     cov, keep, ltp, wp, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov)
            if s == Int32(0) and smooth:  # the door admits the smoother for the linear model only
                s = kf_smooth_one[W](b, nt, n, W, f, f_per, q, q_per, mean, cov, pmp, pcp, wp)
            st[b] = s
            if op == SS_OP_LOGLIK:
                kf_ll_one(b, nt, ltp, llp)
        _ = len(ws)  # read through wp by every filter above

    host_parallelize(task, tasks)
    _ = len(pm)  # read through pmp, pcp, smp, scp and ltp by every task above
    _ = len(pc)
    _ = len(sm)
    _ = len(sc)
    _ = len(lt)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST TASKS of a state-space request (out of statespace/host.mojo unchanged, lane w860, 2026-12-25): the bodies of
statespace/kalman.mojo, statespace/nonlinear.mojo and statespace/structural.mojo at one dimension bucket, one host task per
block of filters, each task with its own workspace. Reached through statespace/seam_host_run.mojo: a split library compiles the
instances in the units kalman, kalmanwide and kalmanfit, for a bucket's bodies unroll its reduction trees lane by lane and the
three buckets' were most of the series library's compile.

PARALLEL PLAN: the B filters are independent units; they are dealt into at most SS_HOST_TASKS tasks of consecutive
filters (`host_parallelize`, the caller's floating-point environment on every task). A single filter's recursion is
serial by nature (each step reads the previous one).

Module state: none.
"""
from core.host_parallel import host_parallelize
from statespace.arith import SP, ss_iptr, ss_ptr
from statespace.request import (
    KalmanRequest, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_OP_UC_FORECAST, SS_OP_UC_PREDICT, SS_OP_UC_COV,
    SS_UCM_NM, SS_KIND_LINEAR, SS_TM_USER, ss_ws_words,
)
from statespace.kalman import kf_filter_one, kf_smooth_one, kf_info_one, kf_ll_one
from statespace.nonlinear import nl_filter_one
from statespace.structural import uc_fit_one, uc_forecast_one, uc_predict_one
from statespace.structural_cov import uc_cov_one, uc_cov_words

#: The most host tasks one call is dealt into (each task owns one workspace).
comptime SS_HOST_TASKS = 256

#: what an instance holds: every operation; the linear, information and nonlinear filters and the smoother; the structural
#: models' fit, forecasts and predictions
comptime SS_PART_ALL = 0
comptime SS_PART_FILTERS = 1
comptime SS_PART_FIT = 2


def ss_host_run[W: Int, PART: Int](r: KalmanRequest) raises:
    """Every filter of the request at the dimension bucket W, its status word written; the caller raises the refusal. PART the
    operations this instance holds (SS_PART_*): the caller asks it for no other."""
    var nf = r.nf
    var nt = r.nt
    var n = r.n
    var m = r.m
    var op = r.op
    var kind = r.kind
    var smooth = op == SS_OP_SMOOTH
    var uc = op == SS_OP_UC_FIT
    var spread = op == SS_OP_UC_COV
    var predict = op == SS_OP_UC_PREDICT or spread  # (the covariance reads and keeps what the predictions do)
    # the covariance's own words, none for another operation
    var cov_words = nf * uc_cov_words(nt, r.uc_params()) if spread else 0
    var cw = List[Float32](length=max(1, cov_words), fill=Float32(0.0))
    var cwp: SP = cw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var keep_all = smooth or uc or predict
    # the smoothers' predicted means and covariances, the structural fit's smoothed states before their transpose,
    # and the log-likelihood terms (B, T), owned by this call
    var pm = List[Float32](length=max(1, nf * nt * n if keep_all else 1), fill=Float32(0.0))
    var pc = List[Float32](length=max(1, nf * nt * n * n if keep_all else 1), fill=Float32(0.0))
    var sm = List[Float32](length=max(1, nf * nt * n if (uc or predict) else 1), fill=Float32(0.0))
    var sc = List[Float32](length=max(1, nf * nt * n * n if (uc or predict) else 1), fill=Float32(0.0))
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
    var spec = ss_ptr(r.uc_spec)  # the structural model's words and its regressors (read by its own operations alone)
    var xreg = ss_ptr(r.uc_x)
    var uc_rows = r.uc_rows
    var uc_maxiter = r.uc_maxiter
    var uc_method = r.uc_method
    var uc_from = r.uc_from
    var uc_span = r.uc_span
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
    # what the filters are, in scalar operations (core/host_predict_threads.mojo's unit): a time step's products of n x n
    # and m x n matrices and the m x m solve; a sigma-point filter's step does as much a point (2 n + 1 of them); a
    # structural fit filters its series twice an iteration; the caller's own models are swept once a point or column
    var step = 8 * n * n * n + 8 * m * n * n + 8 * m * m * (n + m) + 32 + r.um_words
    var work = nf * max(nt, 1) * step
    if uc:
        work *= 2 * max(uc_maxiter, 1)
    elif spread:
        var k = r.uc_params()
        work *= 2 * k * (k + 2)
    elif kind != SS_KIND_LINEAR and not forecast and not predict:
        work *= 2 * n + 1
    var per_task = (nf + tasks - 1) // tasks
    var wsw = ss_ws_words(W)
    # a nonlinear filter's own programs, and a task's words for them (none: the built-in models)
    var ut = ss_ptr(r.um_t)
    var uo = ss_ptr(r.um_o)
    var usw = r.um_words

    def task(c: Int) {imm nf, imm nt, imm n, imm m, imm op, imm kind, imm smooth, imm pmp, imm pcp, imm ltp,
                      imm x, imm f, imm h, imm q, imm rr, imm bo, imm dof, imm x0, imm p0, imm iv0, imm im0,
                      imm mean, imm cov, imm llp, imm st, imm f_per, imm h_per, imm q_per, imm r_per, imm bo_per,
                      imm dof_per, imm x0_per, imm p0_per, imm info0, imm iv0_per, imm im0_per, imm tmodel,
                      imm omodel, imm sqrt_form, imm p_dt, imm p_sx, imm p_sy, imm p_alpha, imm p_beta, imm p_kappa,
                      imm keep, imm keep_pred, imm per_task, imm wsw, imm uc, imm smp, imm scp, imm extra,
                      imm spec, imm xreg, imm uc_rows, imm uc_maxiter, imm pred, imm keep_pred_uc, imm forecast,
                      imm xmask, imm x_innov, imm x_scov, imm x_gain, imm x_pmean, imm x_pcov, imm x_llt,
                      imm keep_llt_uc, imm x_sdist, imm keep_sdist, imm predict, imm uc_method, imm uc_from, imm uc_span,
                      imm spread, imm cwp, imm ut, imm uo, imm usw}:
        var ws = List[Float32](length=wsw + usw, fill=Float32(0.0))
        var wp = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var us = wp.unsafe_offset(wsw)
        var hi = min(nf, (c + 1) * per_task)
        for b in range(c * per_task, hi):  # the task's filters
            var s: Int32
            s = Int32(0)
            comptime if PART != SS_PART_FILTERS:
                # the structural models
                if uc and uc_method == SS_UCM_NM:
                    s = uc_fit_one[W](b, nt, spec, uc_maxiter, x, xreg, iv0, info0, smp, scp, pmp, pcp,
                                      ltp, mean, cov, extra, pred, keep_pred_uc, wp, xmask, x_innov, x_scov, x_gain,
                                      x_pmean, x_pcov, x_llt, keep_llt_uc, x_sdist, keep_sdist)
                elif uc:
                    s = uc_fit_one[W, True](b, nt, spec, uc_maxiter, x, xreg, iv0, info0, smp, scp, pmp,
                                            pcp, ltp, mean, cov, extra, pred, keep_pred_uc, wp, xmask, x_innov, x_scov,
                                            x_gain, x_pmean, x_pcov, x_llt, keep_llt_uc, x_sdist, keep_sdist, uc_method)
                elif forecast:
                    # the structural forecasts: x the series' last filtered states (nf x n), iv0 their fitted parameters,
                    # nt the steps ahead
                    s = uc_forecast_one[W](b, nt, spec, x, iv0, xreg, mean, wp)
                elif spread:
                    s = uc_cov_one[W](b, nt, spec, x, xreg, iv0, uc_method, smp, scp, pmp, pcp, ltp, cwp, mean, wp)
                elif predict:
                    s = uc_predict_one[W](b, nt, spec, x, xreg, uc_rows, iv0, uc_method, uc_from, uc_span, smp,
                                          scp, pmp, pcp, ltp, mean, wp)
            comptime if PART != SS_PART_FIT:
                if uc or forecast or predict:
                    pass  # above
                elif op == SS_OP_INFO:
                    s = kf_info_one[W](b, nt, n, m, W, x, f, f_per, h, h_per, q, q_per, rr, r_per, bo, bo_per, dof,
                                       dof_per, x0, x0_per, p0, p0_per, info0, iv0, iv0_per, im0, im0_per, mean, cov, wp)
                elif kind == SS_KIND_LINEAR:
                    s = kf_filter_one[W](b, nt, n, m, W, x, f, f_per, h, h_per, q, q_per, rr, r_per, bo, bo_per, dof,
                                         dof_per, x0, x0_per, p0, p0_per, mean, keep, cov, keep, pmp, pcp, keep_pred,
                                         ltp, wp, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, 1)
                elif tmodel == SS_TM_USER:
                    s = nl_filter_one[W, True](b, nt, n, m, W, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha,
                                               p_beta, p_kappa, x, q, q_per, rr, r_per, x0, x0_per, p0, p0_per, mean, keep,
                                               cov, keep, ltp, wp, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)
                else:
                    s = nl_filter_one[W, False](b, nt, n, m, W, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha,
                                                p_beta, p_kappa, x, q, q_per, rr, r_per, x0, x0_per, p0, p0_per, mean, keep,
                                                cov, keep, ltp, wp, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)
                if s == Int32(0) and smooth:  # the door admits the smoother for the linear model only
                    s = kf_smooth_one[W](b, nt, n, W, f, f_per, q, q_per, mean, cov, pmp, pcp, wp)
            st[unsafe_offset=b] = s
            if op == SS_OP_LOGLIK:
                kf_ll_one(b, nt, ltp, llp)
        _ = len(ws)  # read through wp by every filter above

    host_parallelize(task, tasks, work)
    _ = len(pm)  # read through pmp, pcp, smp, scp and ltp by every task above
    _ = len(pc)
    _ = len(cw)
    _ = len(sm)
    _ = len(sc)
    _ = len(lt)

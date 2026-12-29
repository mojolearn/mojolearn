# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Linear mixed models (lane nf-mixed, 2026-12-01), as statsmodels' `MixedLM` with design matrices: random
intercepts and slopes per group, ML and REML by the profiled likelihood, fixed-effect standard errors and the BLUPs.

THE MODEL. y_i = X_i beta + Z_i b_i + e_i, b_i ~ N(0, sigma^2 Psi), e_i ~ N(0, sigma^2 I), Psi = L L' with L lower
triangular (its q (q + 1) / 2 words theta are the optimizer's coordinates; the sign of a column of L does not
change Psi, so theta is unconstrained).

THE PROFILED OBJECTIVE (-2 log likelihood with beta and sigma^2 profiled out). Per group, from the data's sufficient
statistics (Z'Z, Z'X, Z'y, X'X, X'y, y'y; computed once per fit), with M_i = I + L' Z_i'Z_i L = C_i C_i'
(Cholesky; positive definite for every theta), W_i = C_i^-1 L' Z_i'X_i, w_i = C_i^-1 L' Z_i'y_i:
    X'V^-1X_i = X_i'X_i - W_i'W_i,  X'V^-1y_i = X_i'y_i - W_i'w_i,  y'V^-1y_i = y_i'y_i - w_i'w_i,
    log|V_i| = log|M_i| = 2 sum log diag C_i                      (V_i = I + Z_i Psi Z_i', Woodbury),
summed over groups (mixedmodels/common.mojo THE ORDER), then beta = (X'V^-1X)^-1 X'V^-1y, RSS = y'V^-1y - beta'X'V^-1y,
    ML:   f = sum log|V_i| + N (1 + log(2 pi RSS / N)),
    REML: f = sum log|V_i| + log|X'V^-1X| + (N - p) (1 + log(2 pi RSS / (N - p))).
The work of one evaluation is O(groups (q^3 + q^2 p + q p^2)), independent of the rows. PINNED: a non-positive
definite X'V^-1X or a non-positive RSS gives f = +infinity (the optimizer never accepts it).

THE OPTIMIZER: Nelder-Mead over theta from L = I (mixedmodels/nm.mojo, SciPy's schedule and stop rules).
statsmodels' default is BFGS on its own parameterization: the optimum is the same, the iterations are not.

AFTER THE FIT: sigma^2 = RSS / N (ML) or RSS / (N - p) (REML); cov(beta) = sigma^2 (X'V^-1X)^-1; cov_re = sigma^2 Psi;
the BLUP of group i, b_i = L M_i^-1 L' Z_i'(y_i - X_i beta) (= Psi Z_i' V_i^-1 r_i); the fitted values
X beta + Z b_(group). Every group is one unit (the leaves of mixedmodels/common.mojo), across the cores.

ONE BODY, TWO COLUMNS (GPU-gap round, lane cov-nf-b, 2026-12-01). Every arithmetic step is a body of
mixedmodels/lmm_words.mojo over float64 words (core/d64_words.mojo); this file runs them on the host cores and
mixedmodels/lmm_device.mojo runs the same bodies as kernels. The Nelder-Mead decisions (mixedmodels/nm.mojo) are the
driver of both columns: each asks for one objective word. The transcription is statement for statement, so the host
column's bits do not change.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw, dv
from mixedmodels.common import (
    F64P, I32P, MmLayout, mm_ptr, mm_iptr, mm_tasks, mm_leaf_count, mm_theta_count, mm_theta_identity, mm_inf,
)
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.gee_words import WP, mmw_tree_fold_host
from mixedmodels.lmm_words import (
    I32W, lmm_stat_width, lmm_eval_width, lmm_work_width, mmw_theta_lower, lmm_suff_block_w, lmm_suff_fold_w, lmm_leaf_w,
    lmm_finish_w, lmm_cov_w, lmm_blup_w, mm_fitted_row_w, LMM_EV_F, LMM_EV_RSS, LMM_EV_LOGDET, LMM_EV_LEN,
    lmm_hess_width, lmm_hess_work_width, lmm_hess_finish_width, lmm_hess_leaf_w, lmm_hess_cov_w,
)
from mixedmodels.blocks import BlockPlan
from mixedmodels.nm import MmNelderMead


def lmm_singular_text() -> String:
    return String("ValueError: MixedLM: the fixed-effects design is singular or the response is constant within the "
                  + "model (are the columns of exog linearly dependent?)")


def lmm_packed(p: Int, q: Int) -> Int:
    """statsmodels' packed parameters of p fixed effects and q random ones: the coefficients, then the lower triangle of
    cov_re / scale."""
    return p + mm_theta_count(q)


def lmm_info_singular_text() -> String:
    return String("ValueError: MixedLM: the information matrix is singular (are the columns of exog linearly "
                  + "dependent?)")


struct LmmData(Movable):
    """A fit's sufficient statistics per group (computed once, a block of rows a unit) and its sizes."""
    var stats: List[Float64]
    var n: Int
    var p: Int
    var q: Int
    var groups: Int

    def __init__(out self, y: F64P, x: F64P, z: F64P, n: Int, p: Int, q: Int, layout: MmLayout):
        # the rows [z, x, y] in group order (the device's `lmm_rows_kernel`)
        var stride = q + p + 1
        var rows = List[Float64](length=max(n * stride, 1), fill=0.0)
        var rp = mm_ptr(rows)
        var op = mm_iptr(layout.order)
        var r_units = mm_tasks(n, n * stride)
        var r_chunk = host_predict_chunk(n, r_units)

        def gather(unit: Int) {imm r_chunk, imm n, imm p, imm q, imm stride, imm op, imm y, imm x, imm z, imm rp}:
            for k in range(unit * r_chunk, min((unit + 1) * r_chunk, n)):  # this task's sorted positions
                var r = op[unsafe_offset=k]
                for a in range(q):  # small-loop(columns)
                    rp[unsafe_offset=k * stride + a] = z[unsafe_offset=r * q + a]
                for a in range(p):  # small-loop(columns)
                    rp[unsafe_offset=k * stride + q + a] = x[unsafe_offset=r * p + a]
                rp[unsafe_offset=k * stride + q + p] = y[unsafe_offset=r]

        host_parallelize(gather, r_units)
        var g_count = layout.groups
        var width = lmm_stat_width(p, q)
        var plan = BlockPlan(layout.starts, width, 1 << 60)  # no batches: the statistics stay for the fit
        var elements = plan.blocks() * width
        var stats = List[Float64](length=max(elements, 1), fill=0.0)
        var sp = mm_wptr(stats)
        var rw = mm_wptr(rows)
        var starts = mm_sptr(layout.starts)
        var cut = mm_sptr(plan.cut)
        var blocks = plan.blocks()
        var units = mm_tasks(blocks, n * width)
        var chunk = host_predict_chunk(blocks, units)

        def task(unit: Int) {imm chunk, imm blocks, imm g_count, imm rw, imm p, imm q, imm starts, imm cut, imm sp}:
            for b in range(unit * chunk, min((unit + 1) * chunk, blocks)):  # this task's blocks of rows (each its own words)
                lmm_suff_block_w(b, rw, p, q, starts, cut, g_count, sp)

        host_parallelize(task, units)
        if plan.most > 1:
            var folds = g_count * width
            var f_units = mm_tasks(folds, elements)
            var f_chunk = host_predict_chunk(folds, f_units)

            def fold(unit: Int) {imm f_chunk, imm folds, imm g_count, imm p, imm q, imm cut, imm sp}:
                for e in range(unit * f_chunk, min((unit + 1) * f_chunk, folds)):  # this task's elements
                    lmm_suff_fold_w(e, p, q, cut, g_count, sp)

            host_parallelize(fold, f_units)
        _ = len(plan.cut)
        _ = len(rows)
        _ = len(layout.order)
        _ = len(layout.starts)
        self.stats = stats^
        self.n = n
        self.p = p
        self.q = q
        self.groups = g_count


struct LmmEval(Movable):
    """One evaluation: the objective, and the totals it came from (X'V^-1X, X'V^-1y, y'V^-1y, log|V|), beta, RSS."""
    var f: Float64
    var xvx: List[Float64]
    var beta: List[Float64]
    var rss: Float64
    var logdet: Float64

    def __init__(out self):
        self.f = 0.0
        self.xvx = List[Float64]()
        self.beta = List[Float64]()
        self.rss = 0.0
        self.logdet = 0.0


def lmm_eval(d: LmmData, theta: List[Float64], reml: Bool) -> LmmEval:
    """The profiled objective at theta (module note): the factor L, every leaf of groups across the cores
    (lmm_leaf_w), the fixed tree, then lmm_finish_w: the device column's bodies, in its order."""
    var p = d.p
    var q = d.q
    var out = LmmEval()
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    mmw_theta_lower(mm_wptr(theta), q, mm_wptr(lw))
    var leaves = mm_leaf_count(d.groups)
    var width = lmm_eval_width(p)
    var wsize = lmm_work_width(p, q)
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var sp = mm_wptr(d.stats)
    var lp = mm_wptr(lw)
    var g_count = d.groups
    var units = mm_tasks(leaves, g_count * (q * q * q + q * q * p + q * p * p))
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm sp, imm p, imm q, imm lp, imm wp, imm pp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            lmm_leaf_w(leaf, g_count, sp, p, q, lp, wp, pp)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, width)
    var fwork = List[Float64](length=p * p, fill=0.0)
    var beta = List[Float64](length=p, fill=0.0)
    var ev = List[Float64](length=LMM_EV_LEN, fill=0.0)
    lmm_finish_w(pp, p, d.n, reml, mm_wptr(fwork), mm_wptr(beta), mm_wptr(ev))
    out.xvx = List[Float64](length=p * p, fill=0.0)
    for k in range(p * p):  # small-loop
        out.xvx[k] = parts[k]
    out.f = ev[LMM_EV_F]
    out.rss = ev[LMM_EV_RSS]
    out.logdet = ev[LMM_EV_LOGDET]
    out.beta = beta^
    _ = len(work)
    _ = len(lw)
    _ = len(fwork)
    return out^


def lmm_observed_cov_host(d: LmmData, lw: List[Float64], best: LmmEval, xinv: List[Float64], reml: Bool,
                          mut cov: List[Float64]) raises:
    """statsmodels' covariance of the packed parameters, the inverse observed information at the optimum
    (mixedmodels/lmm_words.mojo, the note above `lmm_re_count`; lane oracle-2): every leaf of groups across the cores
    (`lmm_hess_leaf_w`), the fixed tree, then `lmm_hess_cov_w`; the device column's bodies, in its order. Once per
    fit, after the optimizer."""
    var p = d.p
    var q = d.q
    var leaves = mm_leaf_count(d.groups)
    var width = lmm_hess_width(p, q, reml)
    var wsize = lmm_hess_work_width(p, q)
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var sp = mm_wptr(d.stats)
    var lp = mm_wptr(lw)
    var bp = mm_wptr(best.beta)
    var xp = mm_wptr(xinv)
    var g_count = d.groups
    var k = (q * (q + 1)) // 2
    var units = mm_tasks(leaves, g_count * (q * q * q + q * q * p + k * k * p * p + k * p * p))
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm sp, imm p, imm q, imm lp, imm bp, imm xp, imm reml,
                         imm wp, imm pp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            lmm_hess_leaf_w(leaf, g_count, sp, p, q, lp, bp, xp, reml, wp, pp)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, width)
    var fwork = List[Float64](length=lmm_hess_finish_width(p, q, reml), fill=0.0)
    if not lmm_hess_cov_w(pp, mm_wptr(best.xvx), xp, dw(best.rss), d.n, p, q, reml, mm_wptr(fwork), mm_wptr(cov)):
        raise Error(lmm_info_singular_text())
    # the lists the pointers above read, named past their last read
    _ = len(parts)
    _ = len(work)
    _ = len(fwork)
    _ = len(d.stats)
    _ = len(lw)
    _ = len(best.beta)
    _ = len(xinv)


struct LmmFit(Movable):
    """What a linear mixed model fit publishes. `cov`: the covariance of the packed parameters, (p + k) squared words over
    the fixed effects and the k = q (q + 1) / 2 words of cov_re / scale's lower triangle, row by row."""
    var fe_params: List[Float64]
    var cov: List[Float64]
    var cov_re: List[Float64]
    var theta: List[Float64]
    var random_effects: List[Float64]
    var fitted: List[Float64]
    var resid: List[Float64]
    var scale: Float64
    var objective: Float64
    var n_iter: Int
    var n_eval: Int
    var converged: Bool

    def __init__(out self):
        self.fe_params = List[Float64]()
        self.cov = List[Float64]()
        self.cov_re = List[Float64]()
        self.theta = List[Float64]()
        self.random_effects = List[Float64]()
        self.fitted = List[Float64]()
        self.resid = List[Float64]()
        self.scale = 0.0
        self.objective = 0.0
        self.n_iter = 0
        self.n_eval = 0
        self.converged = False


def lmm_fit(y: F64P, x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, layout: MmLayout, reml: Bool,
            maxiter: Int, xatol: Float64, fatol: Float64) raises -> LmmFit:
    """The fit of the module note on the host column. `codes` are the rows' group codes (input order), for the
    fitted values."""
    var d = LmmData(y, x, z, n, p, q, layout)
    var start = mm_theta_identity(q)
    var first = lmm_eval(d, start, reml)
    if not (first.f < mm_inf()):
        raise Error(lmm_singular_text())
    var nm = MmNelderMead(start, maxiter, xatol, fatol)
    nm.tell(first.f)
    while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature; each runs on every core)
        var trial = nm.trial.copy()
        nm.tell(lmm_eval(d, trial, reml).f)
    var theta = nm.best()
    var best = lmm_eval(d, theta, reml)
    var fit = LmmFit()
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    mmw_theta_lower(mm_wptr(theta), q, mm_wptr(lw))
    fit.cov = List[Float64](length=lmm_packed(p, q) * lmm_packed(p, q), fill=0.0)
    fit.cov_re = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    var scale = List[Float64](length=1, fill=0.0)
    var cwork = List[Float64](length=2 * p * p + p, fill=0.0)
    var xinv = List[Float64](length=p * p, fill=0.0)
    if not lmm_cov_w(mm_wptr(best.xvx), p, q, mm_wptr(lw), dw(best.rss), n, reml, mm_wptr(cwork),
                     mm_wptr(xinv), mm_wptr(fit.cov_re), mm_wptr(scale)):
        raise Error(lmm_info_singular_text())
    lmm_observed_cov_host(d, lw, best, xinv, reml, fit.cov)
    # the BLUPs, one group per unit (each its own q words and its own workspace span)
    var g_count = d.groups
    var blups = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    var bp = mm_wptr(blups)
    var sp = mm_wptr(d.stats)
    var lp = mm_wptr(lw)
    var betap = mm_wptr(best.beta)
    var units = mm_tasks(g_count, g_count * (q * q * q + q * p))
    var wsize = lmm_work_width(p, q)
    var work = List[Float64](length=units * wsize, fill=0.0)
    var wp = mm_wptr(work)
    var chunk = host_predict_chunk(g_count, units)

    def task(unit: Int) {imm chunk, imm g_count, imm sp, imm p, imm q, imm lp, imm betap, imm wp, imm wsize,
                         imm bp}:
        for g in range(unit * chunk, min((unit + 1) * chunk, g_count)):  # this task's groups
            lmm_blup_w(g, sp, p, q, lp, betap, wp, unit * wsize, bp)

    host_parallelize(task, units)
    fit.fitted = List[Float64](length=n if n > 0 else 1, fill=0.0)
    fit.resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var fp = mm_wptr(fit.fitted)
    var rp = mm_wptr(fit.resid)
    var xw = mm_addr_w(Int(x))
    var zw = mm_addr_w(Int(z))
    var yw = mm_addr_w(Int(y))
    var cw = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(codes)).unsafe_origin_cast[MutAnyOrigin]()
    var row_units = mm_tasks(n, n * (p + q))
    var row_chunk = host_predict_chunk(n, row_units)

    def rows(unit: Int) {imm row_chunk, imm n, imm p, imm q, imm xw, imm zw, imm cw, imm betap, imm bp, imm yw,
                         imm fp, imm rp}:
        for i in range(unit * row_chunk, min((unit + 1) * row_chunk, n)):  # this task's rows (input order)
            mm_fitted_row_w(i, xw, zw, cw, p, q, betap, bp, yw, fp, rp)

    host_parallelize(rows, row_units)
    _ = len(work)
    _ = len(cwork)
    _ = len(d.stats)  # sp reads it in task above
    fit.fe_params = best.beta.copy()
    fit.random_effects = blups^
    fit.theta = theta^
    fit.scale = scale[0]
    fit.objective = best.f
    fit.n_iter = nm.iters
    fit.n_eval = nm.evals + 1
    fit.converged = nm.converged
    _ = len(lw)
    return fit^

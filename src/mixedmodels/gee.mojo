# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Generalized estimating equations (lane nf-mixed, 2026-12-01), as statsmodels' `GEE`: Gaussian, binomial and
Poisson families with their canonical links, independence, exchangeable and first-order autoregressive working
correlation, the robust (sandwich) and the naive covariance.

THE ALGEBRA. With the canonical link d mu / d eta = v(mu), so for group i with s_j = sqrt(v(mu_j)), the scaled rows
x~_j = s_j x_j and the Pearson residuals r~_j = (y_j - mu_j) / s_j, the estimating equation's pieces are
    B_i = X~_i' R_i^-1 X~_i,    u_i = X~_i' R_i^-1 r~_i,
and R_i^-1 is applied in closed form, one pass over the group's rows:
  * independence: R^-1 = I;
  * exchangeable (alpha): R^-1 = (I - c 1 1') / (1 - alpha), c = alpha / (1 - alpha + m alpha);
  * AR(1) (alpha, on the group's rows in time order): R^-1 = T / (1 - alpha^2), T tridiagonal with 1 at both ends,
    1 + alpha^2 inside and -alpha beside the diagonal (a one-row group: R^-1 = 1).
A step is beta += (sum B_i)^-1 sum u_i (the scale cancels). The naive covariance is scale (sum B_i)^-1, the robust
one (sum B_i)^-1 (sum u_i u_i') (sum B_i)^-1, both times `scaling_factor` (statsmodels `_covmat`).

THE DEPENDENCE PARAMETER (statsmodels `Exchangeable.update`, unweighted, and `Autoregressive(grid=True)` for AR(1)):
    phi_m = sum r~^2 / (N - ddof),
    exchangeable: alpha = (sum_i sum_{j<k} r~_ij r~_ik / phi_m) / (sum_i m_i (m_i - 1) / 2 - ddof),
    AR(1):        alpha = sum_i [sum_j r~_ij r~_i,j+1 / (m_i - 1)] / sum_i [sum_j r~_ij^2 / m_i]  (groups m_i > 1),
ddof = `ddof_scale` (default: the number of coefficients). PINNED: the exchangeable alpha is clamped to
[-1 / (m_max - 1) + 1e-6, 0.999] and the AR(1) alpha to [-0.999, 0.999] (the working correlation stays positive
definite); a zero or negative denominator gives alpha = 0. The reported scale is phi_m for the Gaussian family
and 1 for the binomial and Poisson families (statsmodels `estimate_scale`).

THE SCHEDULE (statsmodels' `GEE.fit`). alpha starts at 0 and beta at `start_params`; without it at zero for the Gaussian
family, whose first step is the least-squares fit, and for the binomial and Poisson families at one weighted
least-squares step from the responses (mixedmodels/gee_words.mojo THE START), where statsmodels takes its GLM fit: the
fixed point is the same. Iteration `it`: (1) alpha from the residuals at beta where the step before it asks one
(`gee_dep_due`: statsmodels updates after every `params_niter`-th step from step `first_dep_update` on), (2) B and u at
(beta, alpha), (3) the score norm ||sum u||_2, (4) beta += (sum B)^-1 sum u; the fit stops after step (4) when the
score norm is < ctol (PINNED: strict, on the word) and alpha, when it is estimated, has been updated at least once, or
after `maxiter` iterations. A fit that ran out of iterations takes the update its last step asks; a converged one keeps
the alpha its last step was taken with. Then the scale at the final beta, and B, u, sum u u' once more for the
covariances.

Every group is one unit (mixedmodels/common.mojo THE ORDER): the passes run across the cores, leaf by leaf.

ONE BODY, TWO COLUMNS (GPU-gap round, lane cov-nf-b, 2026-12-01). Every arithmetic step is a body of
mixedmodels/gee_words.mojo over float64 words (core/d64_words.mojo): here the host column runs it on the cores,
mixedmodels/gee_device.mojo runs the same bodies as kernels (one thread per leaf, one per tree pair, one for the
step). The host words are the float64 words of the code they replaced (the transcription is statement for
statement), so the host column's bits do not change.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64_ZERO, dw, dv
from mixedmodels.common import (
    F64P, MmLayout, mm_tasks, mm_gather, mm_leaf_count,
)
from mixedmodels.reads import mm_offset_host
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.gee_words import (
    WP, SP, gee_work_width, gee_resid_leaf_w, gee_full_leaf_w, mmw_tree_fold_host, gee_alpha_w, gee_step_w, gee_final_w, gee_row_w,
    GEE_ST_SCORE, GEE_ST_CONVERGED, GEE_ST_SINGULAR, GEE_ST_ALPHA, GEE_ST_LEN,
)

comptime MM_COV_INDEPENDENCE = 0
comptime MM_COV_EXCHANGEABLE = 1
comptime MM_COV_AR1 = 2

comptime MM_COV_ROBUST = 0
comptime MM_COV_NAIVE = 1
comptime MM_COV_BIAS_REDUCED = 2

#: the clamps of the working correlation's parameter (PINNED, see the module note) are mixedmodels/gee_words.mojo's
#: MMW_ALPHA_HI (0.999) and MMW_ALPHA_GAP (1e-6), the words the one body reads on both columns.


def gee_singular_text() -> String:
    return String("ValueError: GEE: the information matrix is singular (are the columns of exog linearly dependent?)")


@always_inline
def gee_dep_due(it: Int, every: Int, first: Int) -> Bool:
    """Whether the dependence parameters are updated before the step of iteration `it`: after the step of iteration it - 1
    where it - 1 is a multiple of `every` (params_niter) and at least `first` (first_dep_update). Never before the first
    step, which is taken at independence, as statsmodels'."""
    return it > 0 and (it - 1) % max(every, 1) == 0 and it - 1 >= first


struct GeeData(Movable):
    """The fit's inputs in group order (gathered once per fit)."""
    var y: List[Float64]
    var x: List[Float64]
    var off: List[Float64]
    var starts: List[Int]
    var n: Int
    var p: Int
    var groups: Int
    var max_size: Int

    def __init__(out self, y: F64P, x: F64P, off: F64P, n: Int, p: Int, layout: MmLayout):
        self.y = mm_gather(y, 1, layout.order)
        self.x = mm_gather(x, p, layout.order)
        self.off = mm_gather(off, 1, layout.order)
        self.starts = layout.starts.copy()
        self.n = n
        self.p = p
        self.groups = layout.groups
        self.max_size = layout.max_size


def gee_resid_pass(d: GeeData, family: Int, cov: Int, beta: List[Float64]) -> List[Float64]:
    """(sum r~^2, the pair sum, the pair count) at beta: every leaf of groups across the cores (gee_resid_leaf_w, the
    device's body), then the fixed tree. The sums are leaf 0's words."""
    var leaves = mm_leaf_count(d.groups)
    var parts = List[Float64](length=leaves * 3, fill=0.0)
    var pp = mm_wptr(parts)
    var yp = mm_wptr(d.y)
    var xp = mm_wptr(d.x)
    var op = mm_wptr(d.off)
    var bp = mm_wptr(beta)
    var sp = mm_sptr(d.starts)
    var p = d.p
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * p)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm yp, imm xp, imm op, imm p,
                         imm bp, imm sp, imm pp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            gee_resid_leaf_w(leaf, g_count, family, cov, yp, xp, op, p, sp, bp, pp)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, 3)
    _ = len(beta)
    return parts^


def gee_full_pass[START: Bool = False](d: GeeData, family: Int, cov: Int, alpha: Float64, beta: List[Float64],
                                       meat: Bool) -> List[Float64]:
    """(sum B, sum u[, sum u u']) at (beta, alpha), `START` those of the start's step: every leaf of groups across the
    cores (gee_full_leaf_w, the device's body), then the fixed tree. The sums are leaf 0's words."""
    var p = d.p
    var leaves = mm_leaf_count(d.groups)
    var width = p * p + p + (p * p if meat else 0)
    var wsize = gee_work_width(p)
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var yp = mm_wptr(d.y)
    var xp = mm_wptr(d.x)
    var op = mm_wptr(d.off)
    var bp = mm_wptr(beta)
    var sp = mm_sptr(d.starts)
    var g_count = d.groups
    var aw = dw(alpha)
    var units = mm_tasks(leaves, d.n * p * p)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm aw, imm yp, imm xp,
                         imm op, imm p, imm bp, imm sp, imm pp, imm wp, imm width, imm meat}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            gee_full_leaf_w[START](leaf, g_count, family, cov, aw, yp, xp, op, p, sp, bp, meat, wp, pp, width)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, width)
    _ = len(work)
    _ = len(beta)
    return parts^


struct GeeFit(Movable):
    """What a GEE fit publishes: the coefficients, both covariances, the scale, the working correlation's parameter,
    the means of the input rows (input order), the iterations, whether the score test stopped them, and the last
    score norm."""
    var params: List[Float64]
    var cov_robust: List[Float64]
    var cov_naive: List[Float64]
    var mu: List[Float64]
    var resid: List[Float64]
    var scale: Float64
    var alpha: Float64
    var n_iter: Int
    var converged: Bool
    var score_norm: Float64

    def __init__(out self):
        self.params = List[Float64]()
        self.cov_robust = List[Float64]()
        self.cov_naive = List[Float64]()
        self.mu = List[Float64]()
        self.resid = List[Float64]()
        self.scale = 0.0
        self.alpha = 0.0
        self.n_iter = 0
        self.converged = False
        self.score_norm = 0.0


def gee_exposure_text() -> String:
    return String("ValueError: GEE: exposure must be positive")


def gee_fit(y: F64P, x: F64P, offset: F64P, has_offset: Bool, exposure: F64P, has_exposure: Bool, n: Int, p: Int,
            layout: MmLayout, family: Int, cov: Int, update_dep: Bool, maxiter: Int, ctol: Float64,
            beta0: List[Float64], ddof: Int, scaling: Float64, start: Bool, dep_every: Int,
            dep_first: Int) raises -> GeeFit:
    """The pinned schedule of the module note on the host column, every step one of mixedmodels/gee_words.mojo's
    bodies (the device column, mixedmodels/gee_device.mojo, runs the same bodies in the same order). Raises
    (ValueError) when the information matrix is singular, or when an exposure is not positive (the rows' fixed part
    offset + log exposure is mixedmodels/reads_words.mojo's body, on the column that fits)."""
    var offw = List[Float64]()
    if mm_offset_host(offset, has_offset, exposure, has_exposure, n, offw):
        raise Error(gee_exposure_text())
    var off = F64P(unsafe_from_address=Int(offw.unsafe_ptr()))
    var d = GeeData(y, x, off, n, p, layout)
    var beta = beta0.copy()
    var estimated = cov != MM_COV_INDEPENDENCE and update_dep
    var updated = False
    var state = List[Float64](length=GEE_ST_LEN, fill=0.0)
    var stp = mm_wptr(state)
    var work = List[Float64](length=3 * p * p + p, fill=0.0)
    var wkp = mm_wptr(work)
    var fit = GeeFit()
    if start:
        # a singular step leaves its word set, which the first iteration (or the covariances) reads
        var first = gee_full_pass[True](d, family, cov, 0.0, beta, False)
        gee_step_w(mm_wptr(first), p, mm_wptr(beta), wkp, dw(ctol), stp)
        _ = len(first)
    for it in range(maxiter):  # driver-loop: over the pinned iterations (each reads the last; serial by nature)
        if estimated and gee_dep_due(it, dep_every, dep_first):
            var sums = gee_resid_pass(d, family, cov, beta)
            gee_alpha_w(mm_wptr(sums), n, ddof, cov, d.max_size, stp)
            _ = len(sums)
            updated = True
        var tot = gee_full_pass(d, family, cov, dv(stp[unsafe_offset=GEE_ST_ALPHA]), beta, False)
        gee_step_w(mm_wptr(tot), p, mm_wptr(beta), wkp, dw(ctol), stp)
        _ = len(tot)
        if stp[unsafe_offset=GEE_ST_SINGULAR] != D64_ZERO:
            raise Error(gee_singular_text())
        fit.n_iter = it + 1
        fit.score_norm = dv(stp[unsafe_offset=GEE_ST_SCORE])
        if stp[unsafe_offset=GEE_ST_CONVERGED] != D64_ZERO and (updated or not estimated):
            fit.converged = True
            break
    var sums = gee_resid_pass(d, family, cov, beta)
    if estimated and not fit.converged and gee_dep_due(fit.n_iter, dep_every, dep_first):
        gee_alpha_w(mm_wptr(sums), n, ddof, cov, d.max_size, stp)
    var last_pass = gee_full_pass(d, family, cov, dv(stp[unsafe_offset=GEE_ST_ALPHA]), beta, True)
    fit.cov_naive = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    fit.cov_robust = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    var scale = List[Float64](length=1, fill=0.0)
    gee_final_w(mm_wptr(last_pass), mm_wptr(sums), p, n, ddof, family, dw(scaling), wkp, mm_wptr(fit.cov_robust),
                mm_wptr(fit.cov_naive), mm_wptr(scale), stp)
    if stp[unsafe_offset=GEE_ST_SINGULAR] != D64_ZERO:
        raise Error(gee_singular_text())
    fit.params = beta.copy()
    fit.mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    fit.resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var mp = mm_wptr(fit.mu)
    var rp = mm_wptr(fit.resid)
    var bp = mm_wptr(beta)
    var xw = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(x)).unsafe_origin_cast[MutAnyOrigin]()
    var ow = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(off)).unsafe_origin_cast[MutAnyOrigin]()
    var yw = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(y)).unsafe_origin_cast[MutAnyOrigin]()
    var units = mm_tasks(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm chunk, imm n, imm p, imm family, imm xw, imm ow, imm yw, imm bp, imm mp, imm rp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows (input order)
            gee_row_w(i, family, xw, ow, yw, p, bp, mp, rp)

    host_parallelize(rows, units)
    fit.scale = scale[0]
    fit.alpha = dv(stp[unsafe_offset=GEE_ST_ALPHA])
    _ = len(beta)
    _ = len(sums)
    _ = len(last_pass)
    _ = len(work)
    _ = len(state)
    _ = len(offw)
    return fit^

# SPDX-License-Identifier: Apache-2.0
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

THE DEPENDENCE PARAMETER (statsmodels `Exchangeable.update`, unweighted, and the same moment form for AR(1)):
    phi_m = sum r~^2 / (N - ddof),
    exchangeable: alpha = (sum_i sum_{j<k} r~_ij r~_ik / phi_m) / (sum_i m_i (m_i - 1) / 2 - ddof),
    AR(1):        alpha = (sum_i sum_j r~_ij r~_i,j+1 / phi_m) / (N - groups - ddof)   (consecutive rows),
ddof = `ddof_scale` (default: the number of coefficients). PINNED: the exchangeable alpha is clamped to
[-1 / (m_max - 1) + 1e-6, 0.999] and the AR(1) alpha to [-0.999, 0.999] (the working correlation stays positive
definite); a zero or negative denominator gives alpha = 0. The reported scale is phi_m for the Gaussian family
and 1 for the binomial and Poisson families (statsmodels `estimate_scale`).

THE SCHEDULE (pinned). beta starts at `start_params` or zero, alpha at 0. Each iteration: (1) alpha from the
residuals at beta (when the working correlation has a parameter and `update_dep`), (2) B and u at (beta, alpha),
(3) the score norm ||sum u||_2, (4) beta += (sum B)^-1 sum u; the fit stops after step (4) when the score norm is
< ctol (PINNED: strict, on the word) or after `maxiter` iterations. Then alpha and the scale at the final beta,
and B, u, sum u u' once more for the covariances. statsmodels starts from a GLM fit; the fixed point is the same.

Every group is one unit (mixedmodels/common.mojo THE ORDER): the passes run across the cores, leaf by leaf.
"""
from std.math import sqrt
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from mixedmodels.common import (
    F64P, IP, MmLayout, mul, sqrtd, mm_dot, mm_ptr, mm_iptr, mm_tasks, mm_gather, mm_leaf_count, mm_tree_fold,
    mm_mean_body, mm_variance_body, mm_spd_inverse, mm_spd_solve, mm_canon_nan, mm_means, mm_resid,
    MM_LEAF_GROUPS, MM_FAMILY_GAUSSIAN,
)

comptime MM_COV_INDEPENDENCE = 0
comptime MM_COV_EXCHANGEABLE = 1
comptime MM_COV_AR1 = 2

comptime MM_COV_ROBUST = 0
comptime MM_COV_NAIVE = 1

#: the clamps of the working correlation's parameter (PINNED, see the module note)
comptime GEE_ALPHA_HI = 0.999
comptime GEE_ALPHA_GAP = 1.0e-6


@always_inline
def gee_resid_body(family: Int, cov: Int, y: F64P, x: F64P, off: F64P, p: Int, r0: Int, r1: Int, beta: F64P,
                   acc: F64P, aat: Int):
    """One group's residual sums at beta into acc[aat] (sum r~^2) and acc[aat + 1] (the pair sum: exchangeable
    ((sum r~)^2 - sum r~^2) / 2, statsmodels' form; AR(1) the consecutive products)."""
    var ss = 0.0
    var sr = 0.0
    var adj = 0.0
    var prev = 0.0
    for j in range(r0, r1):  # the group's rows, in order
        var eta = mm_dot(x, j * p, beta, 0, p) + off[j]
        var mu = mm_mean_body(family, eta)
        var s = sqrtd(mm_variance_body(family, mu))
        var r = (y[j] - mu) / s
        ss += mul(r, r)
        sr += r
        if j > r0:
            adj += mul(prev, r)
        prev = r
    var pairs = 0.0
    if cov == MM_COV_EXCHANGEABLE:
        pairs = mul(0.5, mul(sr, sr) - ss)
    elif cov == MM_COV_AR1:
        pairs = adj
    acc[aat] += ss
    acc[aat + 1] += pairs


@always_inline
def gee_group_body(family: Int, cov: Int, alpha: Float64, y: F64P, x: F64P, off: F64P, p: Int, r0: Int, r1: Int,
                   beta: F64P, meat: Bool, ws: F64P, wat: Int, acc: F64P, aat: Int):
    """One group's B (p x p), u (p) and, when `meat`, u u' into acc[aat]: B, then u, then u u'. The workspace at
    ws[wat] holds B, u, the column sums, the current and the previous scaled row (p p + 4 p words)."""
    var b_at = wat
    var u_at = wat + p * p
    var sx_at = u_at + p
    var cur_at = sx_at + p
    var prv_at = cur_at + p
    for k in range(p * p):  # small-loop
        ws[b_at + k] = 0.0
    for k in range(p):  # small-loop
        ws[u_at + k] = 0.0
        ws[sx_at + k] = 0.0
    var sr = 0.0
    var prev_r = 0.0
    var m = r1 - r0
    var interior = 1.0 + mul(alpha, alpha)
    for j in range(r0, r1):  # the group's rows, in order
        var eta = mm_dot(x, j * p, beta, 0, p) + off[j]
        var mu = mm_mean_body(family, eta)
        var s = sqrtd(mm_variance_body(family, mu))
        var r = (y[j] - mu) / s
        for k in range(p):  # small-loop
            ws[cur_at + k] = mul(s, x[j * p + k])
        var d = 1.0
        if cov == MM_COV_AR1 and j > r0 and j < r1 - 1:
            d = interior
        for k in range(p):  # small-loop(the upper triangle)
            var ck = mul(d, ws[cur_at + k])
            for l in range(k, p):  # small-loop
                ws[b_at + k * p + l] += mul(ck, ws[cur_at + l])
            ws[u_at + k] += mul(ck, r)
        if cov == MM_COV_EXCHANGEABLE:
            for k in range(p):  # small-loop
                ws[sx_at + k] += ws[cur_at + k]
            sr += r
        if cov == MM_COV_AR1 and j > r0:
            for k in range(p):  # small-loop
                for l in range(k, p):  # small-loop
                    var cross = mul(ws[prv_at + k], ws[cur_at + l]) + mul(ws[cur_at + k], ws[prv_at + l])
                    ws[b_at + k * p + l] -= mul(alpha, cross)
                var cu = mul(ws[prv_at + k], r) + mul(ws[cur_at + k], prev_r)
                ws[u_at + k] -= mul(alpha, cu)
        for k in range(p):  # small-loop
            ws[prv_at + k] = ws[cur_at + k]
        prev_r = r
    if cov == MM_COV_EXCHANGEABLE:
        var c1 = 1.0 / (1.0 - alpha)
        var c = alpha / (1.0 - alpha + mul(Float64(m), alpha))
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                var t = ws[b_at + k * p + l] - mul(c, mul(ws[sx_at + k], ws[sx_at + l]))
                ws[b_at + k * p + l] = mul(c1, t)
            ws[u_at + k] = mul(c1, ws[u_at + k] - mul(c, mul(ws[sx_at + k], sr)))
    elif cov == MM_COV_AR1 and m > 1:
        var c1 = 1.0 / (1.0 - mul(alpha, alpha))
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                ws[b_at + k * p + l] = mul(c1, ws[b_at + k * p + l])
            ws[u_at + k] = mul(c1, ws[u_at + k])
    for k in range(p):  # small-loop(add, the lower triangle mirrored)
        for l in range(k, p):  # small-loop
            var v = ws[b_at + k * p + l]
            acc[aat + k * p + l] += v
            if l != k:
                acc[aat + l * p + k] += v
        acc[aat + p * p + k] += ws[u_at + k]
    if meat:
        var mat = aat + p * p + p
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                var v = mul(ws[u_at + k], ws[u_at + l])
                acc[mat + k * p + l] += v
                if l != k:
                    acc[mat + l * p + k] += v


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
    """(sum r~^2, the pair sum) at beta: every leaf of groups across the cores, then the fixed tree."""
    var leaves = mm_leaf_count(d.groups)
    var width = 2
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var pp = mm_ptr(parts)
    var yp = mm_ptr(d.y)
    var xp = mm_ptr(d.x)
    var op = mm_ptr(d.off)
    var bp = mm_ptr(beta)
    var sp = mm_iptr(d.starts)
    var p = d.p
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * p)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm yp, imm xp, imm op, imm p,
                         imm bp, imm sp, imm pp, imm width}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            var g1 = min((leaf + 1) * MM_LEAF_GROUPS, g_count)
            for g in range(leaf * MM_LEAF_GROUPS, g1):  # the leaf's groups, ascending
                gee_resid_body(family, cov, yp, xp, op, p, sp[g], sp[g + 1], bp, pp, leaf * width)

    host_parallelize(task, units)
    mm_tree_fold(pp, leaves, width)
    var out = List[Float64](length=width, fill=0.0)
    for k in range(width):  # small-loop
        out[k] = parts[k]
    _ = len(beta)
    return out^


def gee_full_pass(d: GeeData, family: Int, cov: Int, alpha: Float64, beta: List[Float64],
                  meat: Bool) -> List[Float64]:
    """(sum B, sum u[, sum u u']) at (beta, alpha): every leaf of groups across the cores, then the fixed tree."""
    var p = d.p
    var leaves = mm_leaf_count(d.groups)
    var width = p * p + p + (p * p if meat else 0)
    var wsize = p * p + 4 * p
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_ptr(parts)
    var wp = mm_ptr(work)
    var yp = mm_ptr(d.y)
    var xp = mm_ptr(d.x)
    var op = mm_ptr(d.off)
    var bp = mm_ptr(beta)
    var sp = mm_iptr(d.starts)
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * p * p)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm alpha, imm yp, imm xp,
                         imm op, imm p, imm bp, imm sp, imm pp, imm wp, imm width, imm wsize, imm meat}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            var g1 = min((leaf + 1) * MM_LEAF_GROUPS, g_count)
            for g in range(leaf * MM_LEAF_GROUPS, g1):  # the leaf's groups, ascending
                gee_group_body(family, cov, alpha, yp, xp, op, p, sp[g], sp[g + 1], bp, meat, wp, leaf * wsize,
                               pp, leaf * width)

    host_parallelize(task, units)
    mm_tree_fold(pp, leaves, width)
    var out = List[Float64](length=width, fill=0.0)
    for k in range(width):  # small-loop
        out[k] = parts[k]
    _ = len(work)
    _ = len(beta)
    return out^


def gee_pair_count(d: GeeData, cov: Int) -> Int:
    """The pair count of the moment estimator: sum m (m - 1) / 2 (exchangeable), N - groups (AR(1)); integers."""
    if cov == MM_COV_AR1:
        return d.n - d.groups
    var total = 0
    for g in range(d.groups):  # small-loop(groups: integer sizes, once per fit)
        var m = d.starts[g + 1] - d.starts[g]
        total += (m * (m - 1)) // 2
    return total


def gee_alpha(sums: List[Float64], d: GeeData, cov: Int, ddof: Int, pairs: Int) -> Float64:
    """The working correlation's parameter from the residual sums (module note; clamps PINNED)."""
    var phi = sums[0] / Float64(d.n - ddof)
    var denom = Float64(pairs - ddof)
    if not (denom > 0.0) or not (phi > 0.0):
        return 0.0
    var a = (sums[1] / phi) / denom
    if a != a:
        return 0.0
    var hi = GEE_ALPHA_HI
    var lo = -GEE_ALPHA_HI
    if cov == MM_COV_EXCHANGEABLE:
        lo = -1.0 / Float64(d.max_size - 1) + GEE_ALPHA_GAP if d.max_size > 1 else -GEE_ALPHA_HI
    if a > hi:
        a = hi
    if a < lo:
        a = lo
    return a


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


def gee_fit(y: F64P, x: F64P, off: F64P, n: Int, p: Int, layout: MmLayout, family: Int, cov: Int,
            update_dep: Bool, maxiter: Int, ctol: Float64, beta0: List[Float64], ddof: Int,
            scaling: Float64) raises -> GeeFit:
    """The pinned schedule of the module note. Raises (ValueError) when the information matrix is singular."""
    var who = String("GEE")
    var d = GeeData(y, x, off, n, p, layout)
    var beta = beta0.copy()
    var alpha = 0.0
    var has_dep = cov != MM_COV_INDEPENDENCE
    var pairs = gee_pair_count(d, cov) if has_dep else 0
    var fit = GeeFit()
    for it in range(maxiter):  # driver-loop: over the pinned iterations (each reads the last; serial by nature)
        if has_dep and update_dep:
            alpha = gee_alpha(gee_resid_pass(d, family, cov, beta), d, cov, ddof, pairs)
        var tot = gee_full_pass(d, family, cov, alpha, beta, False)
        var b = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
        var u = List[Float64](length=p if p > 0 else 1, fill=0.0)
        var norm2 = 0.0
        for k in range(p):  # small-loop
            u[k] = tot[p * p + k]
            norm2 += mul(u[k], u[k])
        for k in range(p * p):  # small-loop
            b[k] = tot[k]
        var step = mm_spd_solve(b, u, p, who)
        for k in range(p):  # small-loop
            beta[k] = beta[k] + step[k]
        fit.n_iter = it + 1
        fit.score_norm = sqrt(norm2)
        if fit.score_norm < ctol:
            fit.converged = True
            break
    var sums = gee_resid_pass(d, family, cov, beta)
    if has_dep and update_dep:
        alpha = gee_alpha(sums, d, cov, ddof, pairs)
    var phi = sums[0] / Float64(n - ddof)
    var tot = gee_full_pass(d, family, cov, alpha, beta, True)
    var b = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    for k in range(p * p):  # small-loop
        b[k] = tot[k]
    var binv = mm_spd_inverse(b, p, who)
    var scale = phi if family == MM_FAMILY_GAUSSIAN else 1.0
    fit.cov_naive = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    fit.cov_robust = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    var mat = p * p + p
    # B^-1 M B^-1: (B^-1 M) first, then times B^-1, each sum ascending
    var left = List[Float64](length=p * p if p > 0 else 1, fill=0.0)
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var s = 0.0
            for k in range(p):  # small-loop
                s += mul(binv[i * p + k], tot[mat + k * p + j])
            left[i * p + j] = s
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var s = 0.0
            for k in range(p):  # small-loop
                s += mul(left[i * p + k], binv[k * p + j])
            fit.cov_robust[i * p + j] = mul(scaling, s)
            fit.cov_naive[i * p + j] = mul(scaling, mul(scale, binv[i * p + j]))
    # the robust covariance is symmetric in exact arithmetic; its two triangles are made one word (the lower one)
    for i in range(p):  # small-loop
        for j in range(i + 1, p):  # small-loop
            fit.cov_robust[i * p + j] = fit.cov_robust[j * p + i]
    fit.params = beta.copy()
    fit.mu = mm_means(x, off, n, p, beta, family)
    fit.resid = mm_resid(y, fit.mu, n)
    fit.scale = mm_canon_nan(scale)
    fit.alpha = alpha
    _ = len(left)
    return fit^

# SPDX-License-Identifier: Apache-2.0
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
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from mixedmodels.common import (
    F64P, I32P, MmLayout, mul, logd, mm_ptr, mm_iptr, mm_tasks, mm_gather, mm_leaf_count, mm_tree_fold, mm_chol,
    mm_lsolve, mm_ltsolve, mm_lsolve_cols, mm_chol_logdet, mm_spd_inverse, mm_theta_count, mm_theta_lower,
    mm_theta_identity, mm_llt, mm_inf, mm_resid, MM_LEAF_GROUPS, MM_TWO_PI,
)
from mixedmodels.nm import MmNelderMead


@always_inline
def lmm_stat_width(p: Int, q: Int) -> Int:
    """Words of one group's sufficient statistics: Z'Z (q q), Z'X (q p), Z'y (q), X'X (p p), X'y (p), y'y (1)."""
    return q * q + q * p + q + p * p + p + 1


@always_inline
def lmm_suff_body(y: F64P, x: F64P, z: F64P, p: Int, q: Int, r0: Int, r1: Int, st: F64P, sat: Int):
    """One group's sufficient statistics into st[sat] (each sum over the group's rows, in order)."""
    var zz = sat
    var zx = zz + q * q
    var zy = zx + q * p
    var xx = zy + q
    var xy = xx + p * p
    var yy = xy + p
    for k in range(lmm_stat_width(p, q)):  # small-loop
        st[sat + k] = 0.0
    for j in range(r0, r1):  # the group's rows, in order
        var yj = y[j]
        for a in range(q):  # small-loop
            var za = z[j * q + a]
            for c in range(q):  # small-loop
                st[zz + a * q + c] += mul(za, z[j * q + c])
            for c in range(p):  # small-loop
                st[zx + a * p + c] += mul(za, x[j * p + c])
            st[zy + a] += mul(za, yj)
        for a in range(p):  # small-loop
            var xa = x[j * p + a]
            for c in range(p):  # small-loop
                st[xx + a * p + c] += mul(xa, x[j * p + c])
            st[xy + a] += mul(xa, yj)
        st[yy] += mul(yj, yj)


@always_inline
def lmm_group_body(st: F64P, sat: Int, p: Int, q: Int, lw: F64P, ws: F64P, wat: Int, acc: F64P, aat: Int):
    """One group's X'V^-1X (p p, both triangles), X'V^-1y (p), y'V^-1y and log|V| into acc[aat] (module note). The
    workspace at ws[wat] holds T = Z'Z L (q q), M (q q), W (q p) and w (q)."""
    var zz = sat
    var zx = zz + q * q
    var zy = zx + q * p
    var xx = zy + q
    var xy = xx + p * p
    var yy = xy + p
    var t_at = wat
    var m_at = t_at + q * q
    var w_at = m_at + q * q
    var v_at = w_at + q * p
    for k in range(q):  # small-loop: T = Z'Z L
        for j in range(q):  # small-loop
            var s = 0.0
            for l in range(q):  # small-loop
                s += mul(st[zz + k * q + l], lw[l * q + j])
            ws[t_at + k * q + j] = s
    for i in range(q):  # small-loop: M = I + L' T (the lower triangle; the factor reads only it)
        for j in range(q):  # small-loop
            if j <= i:
                var s = 0.0
                for k in range(q):  # small-loop
                    s += mul(lw[k * q + i], ws[t_at + k * q + j])
                ws[m_at + i * q + j] = (1.0 + s) if i == j else s
            else:
                ws[m_at + i * q + j] = 0.0
    _ = mm_chol(ws, m_at, q)  # I + a positive semidefinite matrix: every pivot is >= 1 in exact arithmetic
    for i in range(q):  # small-loop: W = L' Z'X, w = L' Z'y
        for c in range(p):  # small-loop
            var s = 0.0
            for k in range(q):  # small-loop
                s += mul(lw[k * q + i], st[zx + k * p + c])
            ws[w_at + i * p + c] = s
        var s2 = 0.0
        for k in range(q):  # small-loop
            s2 += mul(lw[k * q + i], st[zy + k])
        ws[v_at + i] = s2
    mm_lsolve_cols(ws, m_at, q, ws, w_at, p)
    mm_lsolve(ws, m_at, q, ws, v_at)
    for a in range(p):  # small-loop
        for c in range(a, p):  # small-loop
            var s = 0.0
            for i in range(q):  # small-loop
                s += mul(ws[w_at + i * p + a], ws[w_at + i * p + c])
            var v = st[xx + a * p + c] - s
            acc[aat + a * p + c] += v
            if c != a:
                acc[aat + c * p + a] += v
        var s3 = 0.0
        for i in range(q):  # small-loop
            s3 += mul(ws[w_at + i * p + a], ws[v_at + i])
        acc[aat + p * p + a] += st[xy + a] - s3
    var s4 = 0.0
    for i in range(q):  # small-loop
        s4 += mul(ws[v_at + i], ws[v_at + i])
    acc[aat + p * p + p] += st[yy] - s4
    acc[aat + p * p + p + 1] += mm_chol_logdet(ws, m_at, q)


struct LmmData(Movable):
    """A fit's sufficient statistics per group (computed once) and its sizes."""
    var stats: List[Float64]
    var n: Int
    var p: Int
    var q: Int
    var groups: Int

    def __init__(out self, y: F64P, x: F64P, z: F64P, n: Int, p: Int, q: Int, layout: MmLayout):
        var yg = mm_gather(y, 1, layout.order)
        var xg = mm_gather(x, p, layout.order)
        var zg = mm_gather(z, q, layout.order)
        var g_count = layout.groups
        var width = lmm_stat_width(p, q)
        var stats = List[Float64](length=g_count * width if g_count > 0 else 1, fill=0.0)
        var sp = mm_ptr(stats)
        var yp = mm_ptr(yg)
        var xp = mm_ptr(xg)
        var zp = mm_ptr(zg)
        var starts = mm_iptr(layout.starts)
        var units = mm_tasks(g_count, n * width)
        var chunk = host_predict_chunk(g_count, units)

        def task(unit: Int) {imm chunk, imm g_count, imm yp, imm xp, imm zp, imm p, imm q, imm starts, imm sp,
                             imm width}:
            for g in range(unit * chunk, min((unit + 1) * chunk, g_count)):  # this task's groups (each its own slot)
                lmm_suff_body(yp, xp, zp, p, q, starts[g], starts[g + 1], sp, g * width)

        host_parallelize(task, units)
        _ = len(yg)
        _ = len(xg)
        _ = len(zg)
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
    """The profiled objective at theta (module note), every leaf of groups across the cores, then the fixed tree."""
    var p = d.p
    var q = d.q
    var out = LmmEval()
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    mm_theta_lower(mm_ptr(theta), 0, q, mm_ptr(lw), 0)
    var leaves = mm_leaf_count(d.groups)
    var width = p * p + p + 2
    var wsize = 2 * q * q + q * p + q
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_ptr(parts)
    var wp = mm_ptr(work)
    var sp = mm_ptr(d.stats)
    var lp = mm_ptr(lw)
    var swidth = lmm_stat_width(p, q)
    var g_count = d.groups
    var units = mm_tasks(leaves, g_count * (q * q * q + q * q * p + q * p * p))
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm sp, imm swidth, imm p, imm q, imm lp, imm wp,
                         imm wsize, imm pp, imm width}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            var g1 = min((leaf + 1) * MM_LEAF_GROUPS, g_count)
            for g in range(leaf * MM_LEAF_GROUPS, g1):  # the leaf's groups, ascending
                lmm_group_body(sp, g * swidth, p, q, lp, wp, leaf * wsize, pp, leaf * width)

    host_parallelize(task, units)
    mm_tree_fold(pp, leaves, width)
    _ = len(work)
    _ = len(lw)
    out.xvx = List[Float64](length=p * p, fill=0.0)
    for k in range(p * p):  # small-loop
        out.xvx[k] = parts[k]
    var factor = out.xvx.copy()
    var fp = mm_ptr(factor)
    out.logdet = parts[p * p + p + 1]
    if not mm_chol(fp, 0, p):
        out.f = mm_inf()
        return out^
    var beta = List[Float64](length=p, fill=0.0)
    for k in range(p):  # small-loop
        beta[k] = parts[p * p + k]
    var bp = mm_ptr(beta)
    mm_lsolve(fp, 0, p, bp, 0)
    mm_ltsolve(fp, 0, p, bp, 0)
    var s = 0.0
    for k in range(p):  # small-loop
        s += mul(beta[k], parts[p * p + k])
    var rss = parts[p * p + p] - s
    out.beta = beta^
    out.rss = rss
    if not (rss > 0.0):
        out.f = mm_inf()
        return out^
    var nf = Float64(d.n)
    if reml:
        var dof = Float64(d.n - p)
        out.f = out.logdet + mm_chol_logdet(fp, 0, p) + mul(dof, 1.0 + logd(mul(MM_TWO_PI, rss) / dof))
    else:
        out.f = out.logdet + mul(nf, 1.0 + logd(mul(MM_TWO_PI, rss) / nf))
    _ = len(factor)
    return out^


@always_inline
def lmm_blup_body(st: F64P, sat: Int, p: Int, q: Int, lw: F64P, beta: F64P, ws: F64P, wat: Int, dst: F64P,
                  dat: Int):
    """One group's BLUP b = L M^-1 L' (Z'y - Z'X beta) into dst[dat] (q words). Workspace: T, M (q q each), t (q)."""
    var zz = sat
    var zx = zz + q * q
    var zy = zx + q * p
    var t_at = wat
    var m_at = t_at + q * q
    var v_at = m_at + q * q
    for k in range(q):  # small-loop: T = Z'Z L
        for j in range(q):  # small-loop
            var s = 0.0
            for l in range(q):  # small-loop
                s += mul(st[zz + k * q + l], lw[l * q + j])
            ws[t_at + k * q + j] = s
    for i in range(q):  # small-loop: M = I + L' T (lower)
        for j in range(q):  # small-loop
            if j <= i:
                var s = 0.0
                for k in range(q):  # small-loop
                    s += mul(lw[k * q + i], ws[t_at + k * q + j])
                ws[m_at + i * q + j] = (1.0 + s) if i == j else s
            else:
                ws[m_at + i * q + j] = 0.0
    _ = mm_chol(ws, m_at, q)
    for i in range(q):  # small-loop: t = L' (Z'y - Z'X beta)
        var s = 0.0
        for k in range(q):  # small-loop
            var r = st[zy + k] - mm_rowdot(st, zx + k * p, beta, p)
            s += mul(lw[k * q + i], r)
        ws[v_at + i] = s
    mm_lsolve(ws, m_at, q, ws, v_at)
    mm_ltsolve(ws, m_at, q, ws, v_at)
    for i in range(q):  # small-loop: b = L t
        var s = 0.0
        for k in range(q):  # small-loop
            s += mul(lw[i * q + k], ws[v_at + k])
        dst[dat + i] = s


@always_inline
def mm_rowdot(a: F64P, aat: Int, b: F64P, n: Int) -> Float64:
    var s = 0.0
    for k in range(n):  # small-loop
        s += mul(a[aat + k], b[k])
    return s


struct LmmFit(Movable):
    """What a linear mixed model fit publishes."""
    var fe_params: List[Float64]
    var cov_fe: List[Float64]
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
        self.cov_fe = List[Float64]()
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
    """The fit of the module note. `codes` are the rows' group codes (input order), for the fitted values."""
    var who = String("MixedLM")
    var d = LmmData(y, x, z, n, p, q, layout)
    var start = mm_theta_identity(q)
    var first = lmm_eval(d, start, reml)
    if not (first.f < mm_inf()):
        raise Error("ValueError: MixedLM: the fixed-effects design is singular or the response is constant within "
                    + "the model (are the columns of exog linearly dependent?)")
    var nm = MmNelderMead(start, maxiter, xatol, fatol)
    nm.tell(first.f)
    while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature; each runs on every core)
        var trial = nm.trial.copy()
        nm.tell(lmm_eval(d, trial, reml).f)
    var theta = nm.best()
    var best = lmm_eval(d, theta, reml)
    var fit = LmmFit()
    var dof = Float64(n - p) if reml else Float64(n)
    var scale = best.rss / dof
    var inv = mm_spd_inverse(best.xvx, p, who)
    fit.cov_fe = List[Float64](length=p * p, fill=0.0)
    for k in range(p * p):  # small-loop
        fit.cov_fe[k] = mul(scale, inv[k])
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    mm_theta_lower(mm_ptr(theta), 0, q, mm_ptr(lw), 0)
    fit.cov_re = mm_llt(lw, q, scale)
    # the BLUPs, one group per unit (each its own q words)
    var g_count = d.groups
    var blups = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    var bp = mm_ptr(blups)
    var sp = mm_ptr(d.stats)
    var swidth = lmm_stat_width(p, q)
    var lp = mm_ptr(lw)
    var betap = mm_ptr(best.beta)
    var units = mm_tasks(g_count, g_count * (q * q * q + q * p))
    var wsize = 2 * q * q + q
    var work = List[Float64](length=units * wsize, fill=0.0)
    var wp = mm_ptr(work)
    var chunk = host_predict_chunk(g_count, units)

    def task(unit: Int) {imm chunk, imm g_count, imm sp, imm swidth, imm p, imm q, imm lp, imm betap, imm wp,
                         imm wsize, imm bp}:
        for g in range(unit * chunk, min((unit + 1) * chunk, g_count)):  # this task's groups
            lmm_blup_body(sp, g * swidth, p, q, lp, betap, wp, unit * wsize, bp, g * q)

    host_parallelize(task, units)
    _ = len(work)
    _ = len(d.stats)  # sp reads it in task above
    fit.fitted = mm_lmm_fitted(x, z, codes, n, p, q, best.beta, blups)
    fit.resid = mm_resid(y, fit.fitted, n)
    fit.fe_params = best.beta.copy()
    fit.random_effects = blups^
    fit.theta = theta^
    fit.scale = scale
    fit.objective = best.f
    fit.n_iter = nm.iters
    fit.n_eval = nm.evals + 1
    fit.converged = nm.converged
    _ = len(lw)
    return fit^


def mm_lmm_fitted(x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, beta: List[Float64],
                  blups: List[Float64]) -> List[Float64]:
    """x_i . beta + z_i . b_(group of i) of every input row (row-independent: across the cores)."""
    var out = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var dp = mm_ptr(out)
    var bp = mm_ptr(beta)
    var up = mm_ptr(blups)
    var units = mm_tasks(n, n * (p + q))
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm p, imm q, imm x, imm z, imm codes, imm bp, imm up, imm dp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var fixed = mm_rowdot(x, i * p, bp, p)
            var g = Int(codes[i])
            var rand = 0.0
            for a in range(q):  # small-loop
                rand += mul(z[i * q + a], up[g * q + a])
            dp[i] = fixed + rand

    host_parallelize(task, units)
    _ = len(beta)
    _ = len(blups)
    return out^

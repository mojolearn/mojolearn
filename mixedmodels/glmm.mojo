# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Generalized linear mixed models by the Laplace approximation (lane nf-mixed, 2026-12-01): binomial (0 / 1) and
Poisson responses with their canonical links, random intercepts and slopes per group, as lme4's `glmer` with
nAGQ = 1 (statsmodels has no Laplace GLMM; its `BinomialBayesMixedGLM` is variational Bayes, another method).

THE MODEL. eta_i = X_i beta + Z_i L u_i, u_i ~ N(0, I), so b_i = L u_i ~ N(0, L L'). For a group, with the
spherical random effect u,
    h_i(u) = sum_j -log p(y_j | eta_j) + u'u / 2           (mixedmodels/common.mojo `mm_negll_body`),
its mode u^_i, and H_i = L'Z_i' W_i Z_i L + I at u^_i (W = diag v(mu), the canonical link's d mu / d eta), the
Laplace approximation of -2 log p(y_i) is
    f_i = 2 h_i(u^_i) + log|H_i|                         (the (2 pi)^(q/2) of the integral cancels N(0, I)'s),
and the objective is f = sum_i f_i (Poisson: without the constant sum log y!, added back to the log likelihood).

REUSED FROM THE NLME FAMILY'S LAPLACE (nlme/laplace_hd.mojo, read, not called): the same three stages per subject --
SEARCH (the mode by Newton steps with a backtracking acceptance), MID (the Hessian at the mode, its Cholesky factor,
log|H| from the factor), and the subject's term folded over subjects in a fixed order. The nlme code is not called:
it is float32 jets over a structural PK model read from its spec words, specialised to its compartment engine;
here the per-row likelihood is a closed form with exact derivatives (no directional passes are needed) and the
words are float64.

THE INNER SEARCH (PINNED, a pure function of (beta, theta): every evaluation starts at u = 0):
  * Newton direction d = H(u)^-1 g(u), g = L'Z'(mu - y) + u (summed over the group's rows in order, then + u);
  * step 1, halved until h(u - s d) <= h(u) (PINNED TIE RULE: `<=` accepts an equal value), at most
    GLMM_HALVINGS halvings; no acceptable step ends the search;
  * stop when max_a |s d_a| < GLMM_INNER_TOL, or after GLMM_INNER_STEPS steps.
A non-finite group term makes f = +infinity (the optimizer never accepts it).

THE OUTER OPTIMIZER: Nelder-Mead over (beta, theta) jointly (mixedmodels/nm.mojo, SciPy's schedule) from beta of the
GLM fit (mixedmodels/gee.mojo with the independence working correlation: the GLM score equations) and L = I. lme4's
second stage is also a Nelder-Mead over (theta, beta); its implementation and start differ, the optimum is the same.

AFTER THE FIT: the conditional modes b_i = L u^_i; cov(beta) = (sum_i X_i'W_iX_i - D_i'D_i)^-1, D_i = C_i^-1 L'Z_i'W_iX_i
(C_i the factor of H_i), the information of beta with u integrated out at the mode (lme4's `vcov(use.hessian = FALSE)`);
the fitted means g^-1(X beta + Z b) of the rows.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from mixedmodels.common import (
    F64P, I32P, MmLayout, mul, mm_ptr, mm_iptr, mm_tasks, mm_gather, mm_leaf_count, mm_tree_fold, mm_chol, mm_lsolve,
    mm_ltsolve, mm_lsolve_cols, mm_chol_logdet, mm_spd_inverse, mm_theta_count, mm_theta_lower, mm_theta_identity,
    mm_llt, mm_inf, mm_resid, mm_mean_body, mm_variance_body, mm_negll_body, mm_dot, mm_row_sum, mm_log_factorial,
    MM_LEAF_GROUPS, MM_FAMILY_POISSON,
)
from mixedmodels.gee import gee_fit, MM_COV_INDEPENDENCE
from mixedmodels.nm import MmNelderMead

comptime GLMM_INNER_STEPS = 50
comptime GLMM_HALVINGS = 30
comptime GLMM_INNER_TOL = 1.0e-10


@always_inline
def glmm_h(family: Int, y: F64P, xb: F64P, zl: F64P, q: Int, r0: Int, r1: Int, u: F64P, uat: Int) -> Float64:
    """h(u) of the group (module note): the rows' terms in order, then + u'u / 2."""
    var s = 0.0
    for j in range(r0, r1):  # the group's rows, in order
        var eta = xb[j] + mm_dot(zl, j * q, u, uat, q)
        s += mm_negll_body(family, y[j], eta)
    var uu = 0.0
    for a in range(q):  # small-loop
        uu += mul(u[uat + a], u[uat + a])
    return s + mul(0.5, uu)


@always_inline
def glmm_grad_hess(family: Int, y: F64P, xb: F64P, zl: F64P, q: Int, r0: Int, r1: Int, u: F64P, uat: Int,
                   ws: F64P, gat: Int, hat: Int):
    """g = L'Z'(mu - y) + u (q words at ws[gat]) and the lower triangle of H = L'Z'WZL + I (q q at ws[hat])."""
    for a in range(q):  # small-loop
        ws[gat + a] = 0.0
        for b in range(q):  # small-loop
            ws[hat + a * q + b] = 0.0
    for j in range(r0, r1):  # the group's rows, in order
        var eta = xb[j] + mm_dot(zl, j * q, u, uat, q)
        var mu = mm_mean_body(family, eta)
        var v = mm_variance_body(family, mu)
        var e = mu - y[j]
        for a in range(q):  # small-loop
            var za = zl[j * q + a]
            ws[gat + a] += mul(e, za)
            var vza = mul(v, za)
            for b in range(a + 1):  # small-loop(the lower triangle)
                ws[hat + a * q + b] += mul(vza, zl[j * q + b])
    for a in range(q):  # small-loop
        ws[gat + a] += u[uat + a]
        ws[hat + a * q + a] += 1.0


@always_inline
def glmm_group_body(family: Int, y: F64P, x: F64P, z: F64P, p: Int, q: Int, r0: Int, r1: Int, beta: F64P,
                    lw: F64P, xb: F64P, zl: F64P, ws: F64P, wat: Int, modes: F64P, mat: Int) -> Float64:
    """The group's Laplace term f_i (module note); its mode u^_i into modes[mat] (q words). Workspace at ws[wat]:
    u, g, d, trial (q each), H (q q)."""
    var u_at = wat
    var g_at = u_at + q
    var d_at = g_at + q
    var t_at = d_at + q
    var h_at = t_at + q
    for j in range(r0, r1):  # the group's rows: X beta and the rows of Z L, once per evaluation
        xb[j] = mm_dot(x, j * p, beta, 0, p)
        for a in range(q):  # small-loop
            var s = 0.0
            for k in range(q):  # small-loop
                s += mul(z[j * q + k], lw[k * q + a])
            zl[j * q + a] = s
    for a in range(q):  # small-loop
        ws[u_at + a] = 0.0
    var hcur = glmm_h(family, y, xb, zl, q, r0, r1, ws, u_at)
    for _ in range(GLMM_INNER_STEPS):  # driver-loop: the pinned Newton steps (each reads the last)
        glmm_grad_hess(family, y, xb, zl, q, r0, r1, ws, u_at, ws, g_at, h_at)
        if not mm_chol(ws, h_at, q):
            break
        for a in range(q):  # small-loop
            ws[d_at + a] = ws[g_at + a]
        mm_lsolve(ws, h_at, q, ws, d_at)
        mm_ltsolve(ws, h_at, q, ws, d_at)
        var step = 1.0
        var accepted = False
        for _h in range(GLMM_HALVINGS + 1):  # small-loop: step 1, then at most GLMM_HALVINGS halvings
            for a in range(q):  # small-loop
                ws[t_at + a] = ws[u_at + a] - mul(step, ws[d_at + a])
            var ht = glmm_h(family, y, xb, zl, q, r0, r1, ws, t_at)
            if ht <= hcur:
                accepted = True
                hcur = ht
                break
            step = mul(0.5, step)
        if not accepted:
            break
        var largest = 0.0
        for a in range(q):  # small-loop
            var moved = abs(ws[t_at + a] - ws[u_at + a])
            if moved > largest:
                largest = moved
            ws[u_at + a] = ws[t_at + a]
        if largest < GLMM_INNER_TOL:
            break
    glmm_grad_hess(family, y, xb, zl, q, r0, r1, ws, u_at, ws, g_at, h_at)
    for a in range(q):  # small-loop
        modes[mat + a] = ws[u_at + a]
    if not mm_chol(ws, h_at, q):
        return mm_inf()
    var term = mul(2.0, hcur) + mm_chol_logdet(ws, h_at, q)
    if not (term < mm_inf()):
        return mm_inf()
    return term


@always_inline
def glmm_info_body(family: Int, x: F64P, p: Int, q: Int, r0: Int, r1: Int, xb: F64P, zl: F64P, modes: F64P,
                   mat: Int, ws: F64P, wat: Int, acc: F64P, aat: Int):
    """The group's X'WX - D'D at its mode (module note) into acc[aat] (p p, both triangles). Workspace: H (q q),
    D (q p). Reads xb and zl as the last evaluation wrote them."""
    var h_at = wat
    var d_at = h_at + q * q
    for a in range(q * q):  # small-loop
        ws[h_at + a] = 0.0
    for a in range(q * p):  # small-loop
        ws[d_at + a] = 0.0
    for j in range(r0, r1):  # the group's rows, in order
        var eta = xb[j] + mm_dot(zl, j * q, modes, mat, q)
        var v = mm_variance_body(family, mm_mean_body(family, eta))
        for a in range(q):  # small-loop
            var vza = mul(v, zl[j * q + a])
            for b in range(a + 1):  # small-loop
                ws[h_at + a * q + b] += mul(vza, zl[j * q + b])
            for c in range(p):  # small-loop
                ws[d_at + a * p + c] += mul(vza, x[j * p + c])
        for a in range(p):  # small-loop
            var vxa = mul(v, x[j * p + a])
            for c in range(a, p):  # small-loop
                var w = mul(vxa, x[j * p + c])
                acc[aat + a * p + c] += w
                if c != a:
                    acc[aat + c * p + a] += w
    for a in range(q):  # small-loop
        ws[h_at + a * q + a] += 1.0
    if not mm_chol(ws, h_at, q):
        return
    mm_lsolve_cols(ws, h_at, q, ws, d_at, p)
    for a in range(p):  # small-loop
        for c in range(a, p):  # small-loop
            var s = 0.0
            for i in range(q):  # small-loop
                s += mul(ws[d_at + i * p + a], ws[d_at + i * p + c])
            acc[aat + a * p + c] -= s
            if c != a:
                acc[aat + c * p + a] -= s


struct GlmmData(Movable):
    """A fit's inputs in group order and the per-row scratch (X beta, the rows of Z L) each group writes for its own
    rows only."""
    var y: List[Float64]
    var x: List[Float64]
    var z: List[Float64]
    var xb: List[Float64]
    var zl: List[Float64]
    var modes: List[Float64]
    var starts: List[Int]
    var n: Int
    var p: Int
    var q: Int
    var groups: Int

    def __init__(out self, y: F64P, x: F64P, z: F64P, n: Int, p: Int, q: Int, layout: MmLayout):
        self.y = mm_gather(y, 1, layout.order)
        self.x = mm_gather(x, p, layout.order)
        self.z = mm_gather(z, q, layout.order)
        self.xb = List[Float64](length=n if n > 0 else 1, fill=0.0)
        self.zl = List[Float64](length=n * q if n * q > 0 else 1, fill=0.0)
        self.modes = List[Float64](length=layout.groups * q if layout.groups * q > 0 else 1, fill=0.0)
        self.starts = layout.starts.copy()
        self.n = n
        self.p = p
        self.q = q
        self.groups = layout.groups


def glmm_eval(mut d: GlmmData, family: Int, point: List[Float64]) -> Float64:
    """The Laplace objective at point = (beta, theta): every leaf of groups across the cores (each group writes only
    its own rows' scratch and its own mode), the leaf terms in group order, then the fixed tree."""
    var p = d.p
    var q = d.q
    var beta = List[Float64](length=p, fill=0.0)
    for k in range(p):  # small-loop
        beta[k] = point[k]
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    mm_theta_lower(mm_ptr(point), p, q, mm_ptr(lw), 0)
    var leaves = mm_leaf_count(d.groups)
    var wsize = 4 * q + q * q
    var parts = List[Float64](length=leaves, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_ptr(parts)
    var wp = mm_ptr(work)
    var yp = mm_ptr(d.y)
    var xp = mm_ptr(d.x)
    var zp = mm_ptr(d.z)
    var xbp = mm_ptr(d.xb)
    var zlp = mm_ptr(d.zl)
    var mp = mm_ptr(d.modes)
    var bp = mm_ptr(beta)
    var lp = mm_ptr(lw)
    var sp = mm_iptr(d.starts)
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * (p + q * q) * 8)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm yp, imm xp, imm zp, imm p, imm q,
                         imm bp, imm lp, imm xbp, imm zlp, imm wp, imm wsize, imm mp, imm sp, imm pp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            var s = 0.0
            var g1 = min((leaf + 1) * MM_LEAF_GROUPS, g_count)
            for g in range(leaf * MM_LEAF_GROUPS, g1):  # the leaf's groups, ascending
                s += glmm_group_body(family, yp, xp, zp, p, q, sp[g], sp[g + 1], bp, lp, xbp, zlp, wp, leaf * wsize,
                                     mp, g * q)
            pp[leaf] = s

    host_parallelize(task, units)
    mm_tree_fold(pp, leaves, 1)
    var total = parts[0]
    _ = len(work)
    _ = len(beta)
    _ = len(lw)
    if not (total < mm_inf()):
        return mm_inf()
    return total


def glmm_info(d: GlmmData, family: Int) -> List[Float64]:
    """sum_i X_i'W_iX_i - D_i'D_i at the modes of the last evaluation (p p), leaves across the cores, fixed tree."""
    var p = d.p
    var q = d.q
    var leaves = mm_leaf_count(d.groups)
    var width = p * p
    var wsize = q * q + q * p
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_ptr(parts)
    var wp = mm_ptr(work)
    var xp = mm_ptr(d.x)
    var xbp = mm_ptr(d.xb)
    var zlp = mm_ptr(d.zl)
    var mp = mm_ptr(d.modes)
    var sp = mm_iptr(d.starts)
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * (p * p + q * p))
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm xp, imm p, imm q, imm xbp, imm zlp,
                         imm mp, imm wp, imm wsize, imm pp, imm width, imm sp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            var g1 = min((leaf + 1) * MM_LEAF_GROUPS, g_count)
            for g in range(leaf * MM_LEAF_GROUPS, g1):  # the leaf's groups, ascending
                glmm_info_body(family, xp, p, q, sp[g], sp[g + 1], xbp, zlp, mp, g * q, wp, leaf * wsize, pp,
                               leaf * width)

    host_parallelize(task, units)
    mm_tree_fold(pp, leaves, width)
    var out = List[Float64](length=width, fill=0.0)
    for k in range(width):  # small-loop
        out[k] = parts[k]
    _ = len(work)
    return out^


struct GlmmFit(Movable):
    """What a generalized linear mixed model fit publishes."""
    var fe_params: List[Float64]
    var cov_fe: List[Float64]
    var cov_re: List[Float64]
    var theta: List[Float64]
    var random_effects: List[Float64]
    var mu: List[Float64]
    var resid: List[Float64]
    var objective: Float64
    var log_factorials: Float64
    var n_iter: Int
    var n_eval: Int
    var converged: Bool

    def __init__(out self):
        self.fe_params = List[Float64]()
        self.cov_fe = List[Float64]()
        self.cov_re = List[Float64]()
        self.theta = List[Float64]()
        self.random_effects = List[Float64]()
        self.mu = List[Float64]()
        self.resid = List[Float64]()
        self.objective = 0.0
        self.log_factorials = 0.0
        self.n_iter = 0
        self.n_eval = 0
        self.converged = False


def glmm_fit(y: F64P, x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, layout: MmLayout, family: Int,
             maxiter: Int, xatol: Float64, fatol: Float64) raises -> GlmmFit:
    """The fit of the module note. `codes` are the rows' group codes (input order), for the fitted means."""
    var who = String("MixedGLM")
    var zero_off = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var beta0 = List[Float64](length=p, fill=0.0)
    var glm_params = List[Float64]()
    try:
        var glm = gee_fit(y, x, mm_ptr(zero_off), n, p, layout, family, MM_COV_INDEPENDENCE, False, 25, 1.0e-8,
                          beta0, p, 1.0)
        glm_params = glm.params.copy()
    except:
        raise Error("ValueError: MixedGLM: the GLM start has a singular information matrix (are the columns of exog "
                    + "linearly dependent, or is the response separated?)")
    var nt = (q * (q + 1)) // 2
    var start = List[Float64](length=p + nt, fill=0.0)
    for k in range(p):  # small-loop
        start[k] = glm_params[k]
    var ident = mm_theta_identity(q)
    for k in range(nt):  # small-loop
        start[p + k] = ident[k]
    var d = GlmmData(y, x, z, n, p, q, layout)
    var first = glmm_eval(d, family, start)
    if not (first < mm_inf()):
        raise Error("ValueError: MixedGLM: the Laplace objective is not finite at the GLM start (are the columns of "
                    + "exog linearly dependent, or is the response separated?)")
    var nm = MmNelderMead(start, maxiter, xatol, fatol)
    nm.tell(first)
    while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature; each runs on every core)
        var trial = nm.trial.copy()
        nm.tell(glmm_eval(d, family, trial))
    var best = nm.best()
    var objective = glmm_eval(d, family, best)  # the modes and scratch of the best point, for the reads below
    var fit = GlmmFit()
    var info = glmm_info(d, family)
    fit.cov_fe = mm_spd_inverse(info, p, who)
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    mm_theta_lower(mm_ptr(best), p, q, mm_ptr(lw), 0)
    fit.cov_re = mm_llt(lw, q, 1.0)
    var g_count = d.groups
    var blups = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    var up = mm_ptr(blups)
    var mp = mm_ptr(d.modes)
    var lp = mm_ptr(lw)
    var units = mm_tasks(g_count, g_count * q * q)
    var chunk = host_predict_chunk(g_count, units)

    def conditional_modes(unit: Int) {imm chunk, imm g_count, imm q, imm up, imm mp, imm lp}:
        for g in range(unit * chunk, min((unit + 1) * chunk, g_count)):  # this task's groups: b = L u
            for a in range(q):  # small-loop
                var s = 0.0
                for k in range(q):  # small-loop
                    s += mul(lp[a * q + k], mp[g * q + k])
                up[g * q + a] = s

    host_parallelize(conditional_modes, units)
    _ = len(d.modes)  # mp reads it in conditional_modes above
    var beta = List[Float64](length=p, fill=0.0)
    for k in range(p):  # small-loop
        beta[k] = best[k]
    fit.mu = glmm_means(x, z, codes, n, p, q, beta, blups, family)
    fit.resid = mm_resid(y, fit.mu, n)
    var theta = List[Float64](length=nt, fill=0.0)
    for k in range(nt):  # small-loop
        theta[k] = best[p + k]
    if family == MM_FAMILY_POISSON:
        fit.log_factorials = glmm_log_factorials(y, n)
    fit.fe_params = beta^
    fit.random_effects = blups^
    fit.theta = theta^
    fit.objective = objective
    fit.n_iter = nm.iters
    fit.n_eval = nm.evals + 1
    fit.converged = nm.converged
    _ = len(zero_off)
    _ = len(lw)
    return fit^


def glmm_log_factorials(y: F64P, n: Int) -> Float64:
    """sum_i log y_i! (the Poisson likelihood's constant): each row's word across the cores, then the row-leaf tree
    (mixedmodels/common.mojo `mm_row_sum`)."""
    var terms = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var tp = mm_ptr(terms)
    var units = mm_tasks(n, n * 16)
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm y, imm tp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            tp[i] = mm_log_factorial(y[i])

    host_parallelize(task, units)
    if n < 1:
        return 0.0
    return mm_row_sum(terms)


def glmm_means(x: F64P, z: F64P, codes: I32P, n: Int, p: Int, q: Int, beta: List[Float64], blups: List[Float64],
               family: Int) -> List[Float64]:
    """g^-1(x_i . beta + z_i . b_(group of i)) of every input row (row-independent: across the cores)."""
    var out = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var dp = mm_ptr(out)
    var bp = mm_ptr(beta)
    var up = mm_ptr(blups)
    var units = mm_tasks(n, n * (p + q))
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm p, imm q, imm x, imm z, imm codes, imm bp, imm up, imm dp,
                         imm family}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var g = Int(codes[i])
            var eta = mm_dot(x, i * p, bp, 0, p) + mm_dot(z, i * q, up, g * q, q)
            dp[i] = mm_mean_body(family, eta)

    host_parallelize(task, units)
    _ = len(beta)
    _ = len(blups)
    return out^

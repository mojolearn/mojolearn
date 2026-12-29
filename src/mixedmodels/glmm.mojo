# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

LONG GROUPS (lane w1005a). A leaf of groups is one unit while its rows are few; else every sum over a group's rows is made a
block a unit, the groups' searches side by side (mixedmodels/glmm_blocks.mojo, which has the rule), and the GLM start is
mixedmodels/gee_general.mojo's.

ONE BODY, TWO COLUMNS (GPU-gap round, lane cov-nf-b, 2026-12-01). Every arithmetic step is a body of
mixedmodels/glmm_words.mojo over float64 words; this file runs them on the host cores, mixedmodels/glmm_device.mojo
as kernels; the Nelder-Mead decisions are the driver of both. Host bits of the fit do not change; the Poisson
constant sum log y! is a new pinned definition (glmm_words.mojo note), so llf / aic / bic of a Poisson fit change.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dv
from mixedmodels.common import (
    F64P, I32P, MmLayout, mm_ptr, mm_tasks, mm_gather, mm_leaf_count, mm_theta_identity, mm_inf, MM_FAMILY_POISSON,
)
from mixedmodels.gee import gee_fit, MM_COV_INDEPENDENCE
from mixedmodels.gee_general import GeePlainRequest, gee_general_host, gee_rows_long, GG_HOST_WORDS
from mixedmodels.gee_nested import GeeStep
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.gee_words import mmw_tree_fold_host
from mixedmodels.wptr import mm_addr_w
from mixedmodels.blocks import BlockPlan
from mixedmodels.glmm_blocks import (
    GlmmColumn, GlmmShape, GLMM_TRYING, GLMM_STEPPING, glmm_rows_long, glmm_sums_words, glmm_search, glmm_information,
)
from mixedmodels.glmm_blocks_words import (
    glb_unit, glb_state_width, glb_info_width, glb_grad_width, glb_grad_block, glb_slope_rows, GL_GRAD, GL_SLOPE,
)
from mixedmodels.glmm_words import (
    glmm_lower_w, glmm_leaf_w, glmm_total_w, glmm_info_leaf_w, glmm_cov_w, glmm_mode_w, glmm_mean_row_w,
    glmm_logfact_leaf_w, MMW_ROW_CHUNK,
)
from mixedmodels.nm import MmNelderMead


def glmm_start_text() -> String:
    return String("ValueError: MixedGLM: the GLM start has a singular information matrix (are the columns of exog "
                  + "linearly dependent, or is the response separated?)")


def glmm_nonfinite_text() -> String:
    return String("ValueError: MixedGLM: the Laplace objective is not finite at the GLM start (are the columns of "
                  + "exog linearly dependent, or is the response separated?)")


def glmm_info_singular_text() -> String:
    return String("ValueError: MixedGLM: the information matrix is singular (are the columns of exog linearly "
                  + "dependent?)")


def glmm_start_point(glm_params: List[Float64], p: Int, q: Int) -> List[Float64]:
    """(beta of the GLM start, theta of L = I): the optimizer's first point (integer placement and copies only)."""
    var nt = (q * (q + 1)) // 2
    var start = List[Float64](length=p + nt, fill=0.0)
    for k in range(p):  # small-loop
        start[k] = glm_params[k]
    var ident = mm_theta_identity(q)
    for k in range(nt):  # small-loop
        start[p + k] = ident[k]
    return start^


struct GlmStart(Movable):
    """The outputs of the GLM start of a fit with long groups (GEE with the independence working correlation, by
    mixedmodels/gee_general.mojo): the coefficients are read, the rest is not."""
    var beta0: List[Float64]
    var params: List[Float64]
    var rest: List[Float64]
    var counts: List[Int]

    def __init__(out self, n: Int, p: Int):
        self.beta0 = List[Float64](length=p, fill=0.0)
        self.params = List[Float64](length=p, fill=0.0)
        self.rest = List[Float64](length=2 * p * p + 2 * n + 3, fill=0.0)
        self.counts = List[Int](length=2, fill=0)

    def request(self, y: F64P, x: F64P, codes: I32P, n: Int, p: Int, groups: Int, family: Int) -> GeePlainRequest:
        """The call; this value is held until it has run. No offset, exposure or time is given: y's words stand for them,
        unread. The last three words: the start from the responses (mixedmodels/gee_words.mojo THE START), and the schedule
        of a correlation this fit does not have."""
        var words: List[Int] = [n, p, groups, family, MM_COV_INDEPENDENCE, 0, 25, p, 0, 0, 0, 1, 1, 0]
        var rest = Int(self.rest.unsafe_ptr())
        return GeePlainRequest(Int(y), Int(x), Int(y), Int(y), Int(codes), Int(y), Int(self.beta0.unsafe_ptr()),
                               Int(self.params.unsafe_ptr()), rest, rest + 8 * p * p, rest + 16 * p * p,
                               rest + 16 * p * p + 8 * n, rest + 16 * p * p + 16 * n, Int(self.counts.unsafe_ptr()), words,
                               1.0e-8, 1.0)


struct GlmmData(GlmmColumn, Movable):
    """A fit's inputs in group order and the per-row scratch (X beta, the rows of Z L) each group writes for its own
    rows only. A fit with long groups (`long`) has the words of mixedmodels/glmm_blocks_words.mojo beside them, and is the
    host column of its schedule."""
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
    var long: Bool
    var plan: BlockPlan
    var family: Int  # of the evaluation that runs, with its point, factor L and leaves
    var point: List[Float64]
    var lw: List[Float64]
    var parts: List[Float64]
    var slopes: List[Float64]
    var state: List[Float64]
    var sums: List[Float64]
    var flags: List[Int]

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
        self.long = glmm_rows_long(layout.starts, layout.max_size, q)
        self.plan = BlockPlan(layout.starts, glb_info_width(p, q), GG_HOST_WORDS) if self.long else BlockPlan()
        self.family = 0
        self.point = List[Float64]()
        self.lw = List[Float64]()
        self.parts = List[Float64]()
        self.slopes = List[Float64](length=2 * n if self.long else 1, fill=0.0)
        self.state = List[Float64](length=layout.groups * glb_state_width(q) if self.long else 1, fill=0.0)
        self.sums = List[Float64](length=glmm_sums_words(self.plan, q) if self.long else 1, fill=0.0)
        self.flags = List[Int](length=2, fill=0)

    def run[STEP: Int](mut self, step: GeeStep) raises:
        var last = step.units
        var base = step.base
        var count = step.slots
        var width = step.width
        var every = step.meat
        var family = self.family
        var groups = self.groups
        var p = self.p
        var q = self.q
        var yp = mm_wptr(self.y)
        var xp = mm_wptr(self.x)
        var zp = mm_wptr(self.z)
        var sp = mm_sptr(self.starts)
        var cp = mm_sptr(self.plan.cut)
        var ptp = mm_wptr(self.point)
        var lp = mm_wptr(self.lw)
        var xbp = mm_wptr(self.xb)
        var zlp = mm_wptr(self.zl)
        var mp = mm_wptr(self.modes)
        var slp = mm_wptr(self.slopes)
        var stp = mm_wptr(self.state)
        var sup = mm_wptr(self.sums)
        var fp = mm_sptr(self.flags)
        var pp = mm_wptr(self.parts)
        var work = last * step.cost
        comptime if STEP == GL_GRAD:
            last = last // glb_grad_width(q)  # a unit here is a block, all its elements in one pass
        var units = mm_tasks(last, work)
        var chunk = host_predict_chunk(last, units)

        def task(unit: Int) {imm last, imm chunk, imm base, imm count, imm width, imm every, imm family, imm groups, imm p,
                             imm q, imm yp, imm xp, imm zp, imm sp, imm cp, imm ptp, imm lp, imm xbp, imm zlp, imm mp,
                             imm slp, imm stp, imm sup, imm fp, imm pp}:
            comptime if STEP == GL_SLOPE:
                glb_slope_rows(unit * chunk, min((unit + 1) * chunk, last), every, family, groups, q, yp, sp, xbp, zlp, stp,
                               slp)
            else:
                for u in range(unit * chunk, min((unit + 1) * chunk, last)):  # this task's units
                    comptime if STEP == GL_GRAD:
                        glb_grad_block(u, every, groups, q, sp, cp, zlp, slp, stp, sup)
                    else:
                        glb_unit[STEP](u, base, count, width, every, family, groups, p, q, yp, xp, zp, sp, cp, ptp, lp, xbp,
                                       zlp, mp, slp, stp, sup, fp, pp)

        host_parallelize(task, units)

    def going(mut self) raises -> Int:
        return (GLMM_TRYING if self.flags[0] != 0 else 0) + (GLMM_STEPPING if self.flags[1] != 0 else 0)


def _glmm_eval_long(mut d: GlmmData, family: Int, point: List[Float64]) raises -> Float64:
    """`glmm_eval` where the groups are long: mixedmodels/glmm_blocks.mojo's schedule."""
    var leaves = mm_leaf_count(d.groups)
    d.family = family
    d.point = point.copy()
    d.lw = List[Float64](length=d.q * d.q, fill=0.0)
    d.parts = List[Float64](length=leaves, fill=0.0)
    glmm_lower_w(mm_wptr(d.point), d.p, d.q, mm_wptr(d.lw))
    var shape = GlmmShape(d.plan, d.n, d.p, d.q)
    glmm_search(d, shape)
    mmw_tree_fold_host(mm_wptr(d.parts), leaves, 1)
    var ev = List[Float64](length=1, fill=0.0)
    glmm_total_w(mm_wptr(d.parts), mm_wptr(ev))
    return ev[0]


def glmm_eval(mut d: GlmmData, family: Int, point: List[Float64]) raises -> Float64:
    """The Laplace objective at point = (beta, theta): the factor L, every leaf of groups across the cores
    (glmm_leaf_w: each group writes only its own rows' scratch and its own mode), the fixed tree, the total."""
    if d.long:
        return _glmm_eval_long(d, family, point)
    var p = d.p
    var q = d.q
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    glmm_lower_w(mm_wptr(point), p, q, mm_wptr(lw))
    var leaves = mm_leaf_count(d.groups)
    var wsize = 4 * q + q * q
    var parts = List[Float64](length=leaves, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var yp = mm_wptr(d.y)
    var xp = mm_wptr(d.x)
    var zp = mm_wptr(d.z)
    var xbp = mm_wptr(d.xb)
    var zlp = mm_wptr(d.zl)
    var mp = mm_wptr(d.modes)
    var ptp = mm_wptr(point)
    var lp = mm_wptr(lw)
    var sp = mm_sptr(d.starts)
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * (p + q * q) * 8)
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm yp, imm xp, imm zp, imm p, imm q,
                         imm ptp, imm lp, imm xbp, imm zlp, imm wp, imm mp, imm sp, imm pp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            glmm_leaf_w(leaf, g_count, family, yp, xp, zp, p, q, sp, ptp, lp, xbp, zlp, wp, mp, pp)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, 1)
    var ev = List[Float64](length=1, fill=0.0)
    glmm_total_w(pp, mm_wptr(ev))
    _ = len(work)
    _ = len(lw)
    _ = len(point)
    _ = len(parts)  # pp is parts' address: keep it alive past the leaves, the tree and the total
    return ev[0]


def glmm_info(mut d: GlmmData, family: Int) raises -> List[Float64]:
    """sum_i X_i'W_iX_i - D_i'D_i at the modes of the last evaluation (p p), leaves across the cores, fixed tree."""
    var p = d.p
    var q = d.q
    var leaves = mm_leaf_count(d.groups)
    var width = p * p
    if d.long:
        d.parts = List[Float64](length=leaves * width, fill=0.0)
        var shape = GlmmShape(d.plan, d.n, p, q)
        var batches = d.plan.batches.copy()  # the schedule reads the plan while the column runs
        var cut = d.plan.cut.copy()
        glmm_information(d, shape, batches, cut)
        mmw_tree_fold_host(mm_wptr(d.parts), leaves, width)
        return d.parts.copy()
    var wsize = q * q + q * p
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * wsize, fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var xp = mm_wptr(d.x)
    var xbp = mm_wptr(d.xb)
    var zlp = mm_wptr(d.zl)
    var mp = mm_wptr(d.modes)
    var sp = mm_sptr(d.starts)
    var g_count = d.groups
    var units = mm_tasks(leaves, d.n * (p * p + q * p))
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm xp, imm p, imm q, imm xbp, imm zlp,
                         imm mp, imm wp, imm pp, imm sp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            glmm_info_leaf_w(leaf, g_count, family, xp, p, q, sp, xbp, zlp, mp, wp, pp)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, width)
    _ = len(work)
    return parts^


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
    """The fit of the module note on the host column. `codes` are the rows' group codes (input order), for the
    fitted means."""
    var zero_off = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var beta0 = List[Float64](length=p, fill=0.0)
    var glm_params = List[Float64]()
    try:
        if gee_rows_long(layout.starts, layout.max_size, p):
            var glm_start = GlmStart(n, p)
            var r = glm_start.request(y, x, codes, n, p, layout.groups, family)
            gee_general_host(r.a, r.i, r.f, layout)
            _ = len(r.basis)
            _ = len(r.rest)
            glm_params = glm_start.params.copy()
            _ = glm_start^
        else:
            var glm = gee_fit(y, x, mm_ptr(zero_off), False, mm_ptr(zero_off), False, n, p, layout, family,
                              MM_COV_INDEPENDENCE, False, 25, 1.0e-8, beta0, p, 1.0, True, 1, 0)
            glm_params = glm.params.copy()
    except:
        raise Error(glmm_start_text())
    var nt = (q * (q + 1)) // 2
    var start = glmm_start_point(glm_params, p, q)
    var d = GlmmData(y, x, z, n, p, q, layout)
    var first = glmm_eval(d, family, start)
    if not (first < mm_inf()):
        raise Error(glmm_nonfinite_text())
    var nm = MmNelderMead(start, maxiter, xatol, fatol)
    nm.tell(first)
    while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature; each runs on every core)
        var trial = nm.trial.copy()
        nm.tell(glmm_eval(d, family, trial))
    var best = nm.best()
    var objective = glmm_eval(d, family, best)  # the modes and scratch of the best point, for the reads below
    var fit = GlmmFit()
    var info = glmm_info(d, family)
    var lw = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    glmm_lower_w(mm_wptr(best), p, q, mm_wptr(lw))
    fit.cov_fe = List[Float64](length=p * p, fill=0.0)
    fit.cov_re = List[Float64](length=q * q if q > 0 else 1, fill=0.0)
    var cwork = List[Float64](length=2 * p * p + p, fill=0.0)
    if not glmm_cov_w(mm_wptr(info), p, q, mm_wptr(lw), mm_wptr(cwork), mm_wptr(fit.cov_fe), mm_wptr(fit.cov_re)):
        raise Error(glmm_info_singular_text())
    var g_count = d.groups
    var blups = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    var up = mm_wptr(blups)
    var mp = mm_wptr(d.modes)
    var lp = mm_wptr(lw)
    var units = mm_tasks(g_count, g_count * q * q)
    var chunk = host_predict_chunk(g_count, units)

    def conditional_modes(unit: Int) {imm chunk, imm g_count, imm q, imm up, imm mp, imm lp}:
        for g in range(unit * chunk, min((unit + 1) * chunk, g_count)):  # this task's groups: b = L u
            glmm_mode_w(g, q, lp, mp, up)

    host_parallelize(conditional_modes, units)
    _ = len(d.modes)  # mp reads it in conditional_modes above
    fit.mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    fit.resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var mup = mm_wptr(fit.mu)
    var rp = mm_wptr(fit.resid)
    var bp = mm_wptr(best)
    var xw = mm_addr_w(Int(x))
    var zw = mm_addr_w(Int(z))
    var yw = mm_addr_w(Int(y))
    var cw = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(codes)).unsafe_origin_cast[MutAnyOrigin]()
    var row_units = mm_tasks(n, n * (p + q))
    var row_chunk = host_predict_chunk(n, row_units)

    def rows(unit: Int) {imm row_chunk, imm n, imm family, imm xw, imm zw, imm cw, imm p, imm q, imm bp, imm up,
                         imm yw, imm mup, imm rp}:
        for i in range(unit * row_chunk, min((unit + 1) * row_chunk, n)):  # this task's rows (input order)
            glmm_mean_row_w(i, family, xw, zw, cw, p, q, bp, up, yw, mup, rp)

    host_parallelize(rows, row_units)
    if family == MM_FAMILY_POISSON and n > 0:
        var leaves = (n + MMW_ROW_CHUNK - 1) // MMW_ROW_CHUNK
        var lparts = List[Float64](length=leaves, fill=0.0)
        var lpp = mm_wptr(lparts)
        var lunits = mm_tasks(leaves, n * 16)
        var lchunk = host_predict_chunk(leaves, lunits)

        def logfact(unit: Int) {imm lchunk, imm leaves, imm n, imm yw, imm lpp}:
            for leaf in range(unit * lchunk, min((unit + 1) * lchunk, leaves)):  # this task's row leaves
                glmm_logfact_leaf_w(leaf, n, yw, lpp)

        host_parallelize(logfact, lunits)
        mmw_tree_fold_host(lpp, leaves, 1)
        fit.log_factorials = lparts[0]
    var beta = List[Float64](length=p, fill=0.0)
    for k in range(p):  # small-loop
        beta[k] = best[k]
    var theta = List[Float64](length=nt, fill=0.0)
    for k in range(nt):  # small-loop
        theta[k] = best[p + k]
    fit.fe_params = beta^
    fit.random_effects = blups^
    fit.theta = theta^
    fit.objective = objective
    fit.n_iter = nm.iters
    fit.n_eval = nm.evals + 1
    fit.converged = nm.converged
    _ = len(zero_off)
    _ = len(lw)
    _ = len(info)
    _ = len(cwork)
    _ = len(best)
    return fit^

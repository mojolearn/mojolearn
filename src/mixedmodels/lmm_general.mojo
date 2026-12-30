# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedLM by a gradient method, or with variance components, a start, fixed parameters or penalties: the call's words,
the fit both columns run, and the host column. The arithmetic of a step is mixedmodels/lmm_words.mojo's and
mixedmodels/lmm_general_words.mojo's (THE MODEL and what it adds are stated there); the device column is
mixedmodels/lmm_general_device.mojo.

THE FIT searches the free words of theta from the start (L0 = I and tau = 1 without one), by a gradient method
(mixedmodels/descent.mojo) or Nelder-Mead (mixedmodels/nm.mojo), one objective an evaluation; with every word
of theta fixed the objective is read once. Then the covariances, the observed information, the group effects and the
fitted values at the best point.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw
from mixedmodels.common import I32P, MmLayout, mm_f64_at as _f64, mm_layout, mm_tasks, mm_leaf_count, mm_inf
from mixedmodels.wptr import mm_wptr, mm_addr_w
from mixedmodels.gee_words import mmw_tree_fold_host
from mixedmodels.lmm import LmmData, lmm_singular_text, lmm_info_singular_text
from mixedmodels.lmm_words import (
    I32W, LMM_EV_F, LMM_EV_RSS, LMM_EV_LEN, lmm_eval_width, lmm_work_width, lmm_leaf_w, lmm_blup_w, mm_fitted_row_w,
    lmm_hess_width_k, lmm_hess_work_width, lmm_hess_finish_width_k, lmm_hess_cov_k_w,
)
from mixedmodels.lmm_general_words import (
    lmg_theta_count, lmg_lower_w, lmg_finish_w, lmg_cov_w, lmg_hess_leaf_w, lmg_grad_width, lmg_grad_ready_w,
    lmg_grad_leaf_w, lmg_grad_finish_w,
)
from mixedmodels.nm import MmNelderMead
from mixedmodels.descent import LMM_METHOD_NM, Descent, LmmObjective, lmm_descend

#: the addresses, integers and floats of the operation MM_NATIVE_OP_LMM_GENERAL (mixedmodels/plan.mojo holds the
#: family's table of operations)
comptime LG_Y = 0
comptime LG_X = 1
comptime LG_Z = 2  # n x q: the free random effects, then the components' columns
comptime LG_CODES = 3
comptime LG_COMP = 4  # q integer words: a column's component (unread below q0)
comptime LG_FREE = 5  # p + theta float64 words: 0 holds a parameter fixed
comptime LG_START = 6  # p + theta: the coefficients, then theta
comptime LG_FE_PEN = 7  # p
comptime LG_FE = 8  # out: p, (p + theta) squared, q0 x q0, components, groups x q, n, n, theta
comptime LG_COV = 9  # over the coefficients, cov_re / scale's lower triangle row by row, and vcomp / scale
comptime LG_COV_RE = 10
comptime LG_VCOMP = 11
comptime LG_RE = 12
comptime LG_FITTED = 13
comptime LG_RESID = 14
comptime LG_THETA = 15
comptime LG_SCALARS = 16  # out: scale, objective
comptime LG_COUNTS = 17  # out: iterations, evaluations, converged (Int words)
comptime LG_ADDRESSES = 18
comptime LI_N = 0
comptime LI_P = 1
comptime LI_Q0 = 2
comptime LI_Q = 3
comptime LI_COMPS = 4
comptime LI_GROUPS = 5
comptime LI_REML = 6
comptime LI_MAXITER = 7
comptime LI_METHOD = 8  # mixedmodels/descent.mojo LMM_METHOD_*
comptime LI_LEN = 9
comptime LD_XATOL = 0
comptime LD_FATOL = 1
comptime LD_COV_PEN = 2
comptime LD_LEN = 3


struct LmmGeneral(Copyable, Movable):
    """The call and what every step reads of it."""
    var a: List[Int]
    var f: List[Float64]
    var n: Int
    var p: Int
    var q0: Int
    var q: Int
    var comps: Int
    var groups: Int
    var reml: Bool
    var maxiter: Int
    var method: Int
    var dof: Int  # n less the free coefficients for REML, else n

    def __init__(out self, a: List[Int], i: List[Int], f: List[Float64]) raises:
        if len(a) != LG_ADDRESSES or len(i) != LI_LEN or len(f) != LD_LEN:
            raise Error("mixedmodels native ABI: a general MixedLM takes 18 addresses, 9 integer and 3 float words")
        for k in range(LG_ADDRESSES):  # small-loop(the call's addresses)
            if a[k] == 0:
                raise Error("mixedmodels native ABI: null address " + String(k))
        if i[LI_N] < 1 or i[LI_P] < 1 or i[LI_Q] < 1 or i[LI_GROUPS] < 1:
            raise Error("mixedmodels native ABI: empty LMM problem")
        self.a = a.copy()
        self.f = f.copy()
        self.n = i[LI_N]
        self.p = i[LI_P]
        self.q0 = i[LI_Q0]
        self.q = i[LI_Q]
        self.comps = i[LI_COMPS]
        self.groups = i[LI_GROUPS]
        self.reml = i[LI_REML] != 0
        self.maxiter = i[LI_MAXITER]
        self.method = i[LI_METHOD]
        var free = 0
        for k in range(self.p):  # small-loop(coefficients)
            if _f64(a[LG_FREE])[unsafe_offset=k] > 0.0:
                free += 1
        self.dof = self.n - free if self.reml else self.n

    def thetas(self) -> Int:
        return lmg_theta_count(self.q0, self.comps)

    def layout(self) -> MmLayout:
        return mm_layout(I32P(unsafe_from_address=self.a[LG_CODES]), self.n, self.groups, _f64(self.a[LG_CODES]), False)

    def codes(self) -> I32W:
        """The rows' group codes, the caller's own words, as the bodies and an upload read them."""
        return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=self.a[LG_CODES]).unsafe_origin_cast[MutAnyOrigin]()


trait LmmColumn(LmmObjective):
    """The column keeps what the gradient and the finish read of the last evaluation."""

    def finish(mut self, theta: List[Float64]) raises -> Bool:
        """Every output but the counts and the objective, from the last evaluation (at theta); False when the
        information is singular."""
        ...


def lmm_general_fit[C: LmmColumn](mut column: C, g: LmmGeneral) raises:
    """The fit (module note) on either column."""
    var words = g.thetas()
    var theta = List[Float64](length=max(words, 1), fill=0.0)
    var places = List[Int]()
    var start = List[Float64]()
    for t in range(words):  # small-loop(theta's words)
        theta[t] = _f64(g.a[LG_START])[unsafe_offset=g.p + t]
        if _f64(g.a[LG_FREE])[unsafe_offset=g.p + t] > 0.0:
            places.append(t)
            start.append(theta[t])
    var first = column.evaluate(theta)
    if not (first < mm_inf()):
        raise Error(lmm_singular_text())
    var iterations = 0
    var evaluations = 1
    var converged = True
    var objective = first
    if len(places) > 0 and g.method != LMM_METHOD_NM:
        var descent = Descent(theta, places, g.n)
        lmm_descend(descent, column, g.method, g.maxiter, first)
        theta = descent.theta.copy()
        objective = column.evaluate(theta)
        iterations = descent.iterations
        evaluations = descent.evaluations + 1
        converged = descent.converged
    elif len(places) > 0:
        var nm = MmNelderMead(start, g.maxiter, g.f[LD_XATOL], g.f[LD_FATOL])
        nm.tell(first)
        while not nm.done():  # driver-loop: over the optimizer's evaluations (serial by nature)
            for t in range(len(places)):  # small-loop(theta's free words)
                theta[places[t]] = nm.trial[t]
            nm.tell(column.evaluate(theta))
        var best = nm.best()
        for t in range(len(places)):  # small-loop(theta's free words)
            theta[places[t]] = best[t]
        objective = column.evaluate(theta)
        iterations = nm.iters
        evaluations = nm.evals + 1
        converged = nm.converged
    if not column.finish(theta):
        raise Error(lmm_info_singular_text())
    for t in range(words):  # small-loop(theta's words)
        _f64(g.a[LG_THETA])[unsafe_offset=t] = theta[t]
    _f64(g.a[LG_SCALARS])[unsafe_offset=1] = objective
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=g.a[LG_COUNTS])
    counts[unsafe_offset=0] = iterations
    counts[unsafe_offset=1] = evaluations
    counts[unsafe_offset=2] = 1 if converged else 0


def lmm_general_slope[C: LmmColumn](mut column: C, g: LmmGeneral) raises:
    """THE OBJECTIVE'S GRADIENT AT A GIVEN THETA (lane w1116; the operation MM_NATIVE_OP_LMM_SLOPE, on either column):
    one evaluation at the theta of LG_START (a fit's answer), then the column's own gradient there, the derivative of
    the profiled -2 log-likelihood with its penalties in every word of theta (0 for a word `free` holds). It writes
    the gradient's words to LG_THETA and the objective to LG_SCALARS[1], and nothing else: no search, no finish. No
    fit comes here; MixedLM's `objective_gradient` is read through it."""
    var words = g.thetas()
    var theta = List[Float64](length=max(words, 1), fill=0.0)
    for t in range(words):  # small-loop(theta's words)
        theta[t] = _f64(g.a[LG_START])[unsafe_offset=g.p + t]
    var value = column.evaluate(theta)
    if not (value < mm_inf()):
        raise Error(lmm_singular_text())
    var slope = List[Float64](length=max(words, 1), fill=0.0)
    if words > 0:
        column.gradient(slope)
    for t in range(words):  # small-loop(theta's words)
        var free = _f64(g.a[LG_FREE])[unsafe_offset=g.p + t] > 0.0
        _f64(g.a[LG_THETA])[unsafe_offset=t] = slope[t] if free else 0.0
    _f64(g.a[LG_SCALARS])[unsafe_offset=1] = value


# ================================================================ the host column


struct HostLmm(LmmColumn, Movable):
    """The sufficient statistics and the work words, allocated once per fit."""
    var g: LmmGeneral
    var d: LmmData
    var leaves: Int
    var lw: List[Float64]
    var parts: List[Float64]
    var ws: List[Float64]
    var work: List[Float64]
    var beta: List[Float64]
    var ev: List[Float64]
    var slopes: List[Float64]  # the gradient's partials and work words, empty until one is asked
    var slope_ws: List[Float64]
    var xinv: List[Float64]

    def __init__(out self, var g: LmmGeneral):
        self.slopes = List[Float64]()
        self.slope_ws = List[Float64]()
        self.xinv = List[Float64]()
        self.d = LmmData(_f64(g.a[LG_Y]), _f64(g.a[LG_X]), _f64(g.a[LG_Z]), g.n, g.p, g.q, g.layout())
        self.leaves = mm_leaf_count(g.groups)
        self.lw = List[Float64](length=g.q * g.q, fill=0.0)
        self.parts = List[Float64](length=self.leaves * lmm_eval_width(g.p), fill=0.0)
        self.ws = List[Float64](length=self.leaves * lmm_work_width(g.p, g.q), fill=0.0)
        self.work = List[Float64](length=g.p * g.p + g.p, fill=0.0)
        self.beta = List[Float64](length=g.p, fill=0.0)
        self.ev = List[Float64](length=LMM_EV_LEN, fill=0.0)
        self.g = g^

    def evaluate(mut self, theta: List[Float64]) raises -> Float64:
        var p = self.g.p
        var q = self.g.q
        var g_count = self.g.groups
        lmg_lower_w(mm_wptr(theta), self.g.q0, q, mm_addr_w(self.g.a[LG_COMP]), mm_wptr(self.lw))
        _ = len(theta)
        var leaves = self.leaves
        var sp = mm_wptr(self.d.stats)
        var lp = mm_wptr(self.lw)
        var wp = mm_wptr(self.ws)
        var pp = mm_wptr(self.parts)
        var units = mm_tasks(leaves, g_count * (q * q * q + q * q * p + q * p * p))
        var chunk = host_predict_chunk(leaves, units)

        def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm sp, imm p, imm q, imm lp, imm wp, imm pp}:
            for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
                lmm_leaf_w(leaf, g_count, sp, p, q, lp, wp, pp)

        host_parallelize(task, units)
        mmw_tree_fold_host(pp, leaves, lmm_eval_width(p))
        lmg_finish_w(pp, p, self.g.n, self.g.dof, self.g.reml, mm_addr_w(self.g.a[LG_FREE]),
                     mm_addr_w(self.g.a[LG_START]), mm_addr_w(self.g.a[LG_FE_PEN]), dw(self.g.f[LD_COV_PEN]), lp,
                     self.g.q0, q, mm_wptr(self.work), mm_wptr(self.beta), mm_wptr(self.ev))
        return self.ev[LMM_EV_F]

    def gradient(mut self, mut dst: List[Float64]) raises:
        var p = self.g.p
        var q = self.g.q
        var reml = self.g.reml
        var g_count = self.g.groups
        var leaves = self.leaves
        if len(self.slopes) == 0:  # the first gradient of a fit: Nelder-Mead allocates none of these
            self.slopes = List[Float64](length=leaves * lmg_grad_width(q), fill=0.0)
            self.slope_ws = List[Float64](length=leaves * lmm_hess_work_width(p, q), fill=0.0)
            self.xinv = List[Float64](length=p * p + p, fill=0.0)
        var sp = mm_wptr(self.d.stats)
        var lp = mm_wptr(self.lw)
        var bp = mm_wptr(self.beta)
        var xp = mm_wptr(self.xinv)
        var wp = mm_wptr(self.slope_ws)
        var hp = mm_wptr(self.slopes)
        lmg_grad_ready_w(mm_wptr(self.parts), p, mm_addr_w(self.g.a[LG_FREE]), mm_addr_w(self.g.a[LG_FE_PEN]), bp,
                         mm_wptr(self.work), xp)
        var units = mm_tasks(leaves, g_count * (q * q * q + q * q * p + q * p * p))
        var chunk = host_predict_chunk(leaves, units)

        def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm sp, imm p, imm q, imm lp, imm bp, imm xp, imm reml,
                             imm wp, imm hp}:
            for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
                lmg_grad_leaf_w(leaf, g_count, sp, p, q, lp, bp, xp, reml, wp, hp)

        host_parallelize(task, units)
        mmw_tree_fold_host(hp, leaves, lmg_grad_width(q))
        lmg_grad_finish_w(hp, dw(self.ev[LMM_EV_RSS]), self.g.dof, dw(self.g.f[LD_COV_PEN]), lp, self.g.q0, q,
                          self.g.comps, mm_addr_w(self.g.a[LG_COMP]), mm_wptr(dst))

    def finish(mut self, theta: List[Float64]) raises -> Bool:
        var p = self.g.p
        var q = self.g.q
        var q0 = self.g.q0
        var comps = self.g.comps
        var n = self.g.n
        var reml = self.g.reml
        var g_count = self.g.groups
        var leaves = self.leaves
        var rss = dw(self.ev[LMM_EV_RSS])
        var comp = mm_addr_w(self.g.a[LG_COMP])
        var free = mm_addr_w(self.g.a[LG_FREE])
        var lp = mm_wptr(self.lw)
        var sp = mm_wptr(self.d.stats)
        var bp = mm_wptr(self.beta)
        var xinv = List[Float64](length=p * p, fill=0.0)
        var xp = mm_wptr(xinv)
        if not lmg_cov_w(mm_wptr(self.parts), p, q0, q, comps, mm_wptr(theta), lp, rss, self.g.dof, free,
                         mm_wptr(self.work), xp, mm_addr_w(self.g.a[LG_COV_RE]), mm_addr_w(self.g.a[LG_VCOMP]),
                         mm_addr_w(self.g.a[LG_SCALARS])):
            return False
        _ = len(theta)
        var k = lmg_theta_count(q0, comps)
        var width = lmm_hess_width_k(p, k, reml)
        var parts = List[Float64](length=leaves * width, fill=0.0)
        var work = List[Float64](length=leaves * lmm_hess_work_width(p, q), fill=0.0)
        var hp = mm_wptr(parts)
        var wp = mm_wptr(work)
        var units = mm_tasks(leaves, g_count * (q * q * q + q * q * p + k * k * p * p + k * p * p))
        var chunk = host_predict_chunk(leaves, units)

        def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm sp, imm p, imm q0, imm q, imm comps, imm comp, imm lp,
                             imm bp, imm xp, imm reml, imm wp, imm hp}:
            for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
                lmg_hess_leaf_w(leaf, g_count, sp, p, q0, q, comps, comp, lp, bp, xp, reml, wp, hp)

        host_parallelize(task, units)
        mmw_tree_fold_host(hp, leaves, width)
        var finish = List[Float64](length=lmm_hess_finish_width_k(p, k, reml), fill=0.0)
        var ok = lmm_hess_cov_k_w(hp, mm_wptr(self.parts), xp, rss, self.g.dof, p, k, reml, free, True, mm_wptr(finish),
                                  mm_addr_w(self.g.a[LG_COV]))
        _ = len(parts)
        _ = len(work)
        _ = len(finish)
        _ = len(xinv)
        if not ok:
            return False
        # the group effects, one group a unit, then the fitted values, one row a unit
        var effects = mm_addr_w(self.g.a[LG_RE])
        var g_units = mm_tasks(g_count, g_count * (q * q * q + q * p))
        var g_chunk = host_predict_chunk(g_count, g_units)
        var wsize = lmm_work_width(p, q)
        var g_work = List[Float64](length=g_units * wsize, fill=0.0)
        var gp = mm_wptr(g_work)

        def group(unit: Int) {imm g_chunk, imm g_count, imm sp, imm p, imm q, imm lp, imm bp, imm gp, imm wsize,
                              imm effects}:
            for i in range(unit * g_chunk, min((unit + 1) * g_chunk, g_count)):  # this task's groups
                lmm_blup_w(i, sp, p, q, lp, bp, gp, unit * wsize, effects)

        host_parallelize(group, g_units)
        _ = len(g_work)
        var xw = mm_addr_w(self.g.a[LG_X])
        var zw = mm_addr_w(self.g.a[LG_Z])
        var yw = mm_addr_w(self.g.a[LG_Y])
        var cw = self.g.codes()
        var fp = mm_addr_w(self.g.a[LG_FITTED])
        var rp = mm_addr_w(self.g.a[LG_RESID])
        var r_units = mm_tasks(n, n * (p + q))
        var r_chunk = host_predict_chunk(n, r_units)

        def rows(unit: Int) {imm r_chunk, imm n, imm p, imm q, imm xw, imm zw, imm cw, imm bp, imm effects, imm yw,
                             imm fp, imm rp}:
            for i in range(unit * r_chunk, min((unit + 1) * r_chunk, n)):  # this task's rows (input order)
                mm_fitted_row_w(i, xw, zw, cw, p, q, bp, effects, yw, fp, rp)

        host_parallelize(rows, r_units)
        for j in range(p):  # small-loop(coefficients)
            _f64(self.g.a[LG_FE])[unsafe_offset=j] = self.beta[j]
        return True


def lmm_general_host(a: List[Int], i: List[Int], f: List[Float64]) raises:
    """MM_NATIVE_OP_LMM_GENERAL on the host column."""
    var g = LmmGeneral(a, i, f)
    var column = HostLmm(g.copy())
    lmm_general_fit(column, g)
    _ = column^


def lmm_general_slope_host(a: List[Int], i: List[Int], f: List[Float64]) raises:
    """MM_NATIVE_OP_LMM_SLOPE on the host column (`lmm_general_slope`; LMM_GENERAL's words)."""
    var g = LmmGeneral(a, i, f)
    var column = HostLmm(g.copy())
    lmm_general_slope(column, g)
    _ = column^

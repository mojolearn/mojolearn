# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE with weights, a constraint, a nested working correlation or a stated scale (lane w988, 2026-12-28): the call's
words, the schedule both columns run, the host column, and what the constraint needs once per fit (its basis and its
score test). The arithmetic of a step is mixedmodels/gee_general_words.mojo's; the device column is
mixedmodels/gee_general_device.mojo.

THE SCHEDULE is mixedmodels/gee.mojo's (statsmodels' iteration with the coefficients started at start_params or 0): the
dependence parameters from the residuals at beta, B and u, a step, until the score norm is < ctol or maxiter; then the
parameters, B, u and sum u u' once more for the covariances. A constrained fit starts at the point of the constraint
nearest to the start and stays on it.

THE CONSTRAINT L beta = R (`GeeConstraint`): L's rows orthonormalized in order (Gram-Schmidt, twice: L = T Q1', T lower
triangular), beta0 = Q1 T^-1 R + (I - Q1 Q1') start, and the null space's basis from the coordinate directions, each time
the one with the longest part outside the span (the first on a tie). Host, p-sized, once per fit.

THE SCORE TEST of the constraint (statsmodels' `score_test`): with B, u and M = sum u u' of the full model at the
constrained fit, Q0 the null space's basis and Q1 the constrained directions, A_ij = Q_i' B Q_j, C_ij = Q_i' M Q_j:
    s = Q1' u,   V = C_11 - A_01' A_00^-1 C_01 - C_01' A_00^-1 A_01 + A_01' A_00^-1 C_00 A_00^-1 A_01,
    s' V^-1 s, chi-squared with as many degrees of freedom as L has rows (the scale cancels). Host, p-sized, once.
"""
from std.math import sqrt
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64_ZERO, dw, dv
from core.tails64 import chi2_sf
from mixedmodels.common import F64P, I32P, MmLayout, mm_layout, mm_tasks, mm_gather, mm_leaf_count, mul
from mixedmodels.reads import mm_offset_host
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.gee import gee_exposure_text, gee_singular_text, MM_COV_INDEPENDENCE
from mixedmodels.gee_words import (
    WP, mmw_tree_fold_host, gee_row_w, GEE_ST_SCORE, GEE_ST_CONVERGED, GEE_ST_SINGULAR, GEE_ST_ALPHA, GEE_ST_LEN,
    MMW_COV_EXCHANGEABLE,
)
from mixedmodels.gee_general_words import (
    ggw_resid_width, ggw_dep_width, ggw_group_work, ggw_step_work, ggw_resid_leaf, ggw_full_leaf, ggw_dep, ggw_step,
    ggw_final, MMW_COV_NESTED, GG_LAUNCH_WORDS,
)
from mixedmodels.lmm_words import mmw_gj_inverse

#: the operation of the family's table (mixedmodels/plan.mojo's go on to 5), its addresses, integers and floats
comptime MM_NATIVE_OP_GEE_GENERAL = 6
comptime GG_Y = 0
comptime GG_X = 1
comptime GG_OFF = 2
comptime GG_EXPOSURE = 3
comptime GG_CODES = 4
comptime GG_TIME = 5
comptime GG_BETA0 = 6
comptime GG_WEIGHTS = 7
comptime GG_NEST = 8
comptime GG_BASIS = 9  # p x r
comptime GG_PARAMS = 10  # out: p, robust and naive p x p, means and residuals n
comptime GG_ROBUST = 11
comptime GG_NAIVE = 12
comptime GG_MU = 13
comptime GG_RESID = 14
comptime GG_SCALARS = 15  # out: scale, alpha, score norm
comptime GG_COUNTS = 16  # out: iterations, converged (Int words)
comptime GG_DEP = 17  # out: Nested's correlations and components (2 (levels + 1))
comptime GG_LAST = 18  # out: B, u, sum u u' at the fit (2 p p + p)
comptime GG_ADDRESSES = 19
comptime GI_N = 0
comptime GI_P = 1
comptime GI_GROUPS = 2
comptime GI_FAMILY = 3
comptime GI_COV = 4
comptime GI_UPDATE_DEP = 5
comptime GI_MAXITER = 6
comptime GI_DDOF = 7
comptime GI_HAS_TIME = 8
comptime GI_HAS_OFFSET = 9
comptime GI_HAS_EXPOSURE = 10
comptime GI_HAS_WEIGHTS = 11
comptime GI_LEVELS = 12
comptime GI_FREE = 13  # r
comptime GI_SCALE_MODE = 14
comptime GI_LEN = 15
comptime GD_CTOL = 0
comptime GD_SCALING = 1
comptime GD_SCALE = 2
comptime GD_LEN = 3


@always_inline
def _f64(address: Int) -> F64P:
    return F64P(unsafe_from_address=address)


struct GeeGeneral(Copyable, Movable):
    """The call: its addresses, integers and floats, and the group layout (an integer placement, once per fit)."""
    var a: List[Int]
    var i: List[Int]
    var f: List[Float64]
    var order: List[Int]
    var starts: List[Int]
    var max_size: Int

    def __init__(out self, a: List[Int], i: List[Int], f: List[Float64]) raises:
        if len(a) != GG_ADDRESSES or len(i) != GI_LEN or len(f) != GD_LEN:
            raise Error("mixedmodels native ABI: a general GEE takes 19 addresses, 15 integer and 3 float words")
        for k in range(GG_ADDRESSES):  # small-loop(the call's addresses)
            if a[k] == 0:
                raise Error("mixedmodels native ABI: null address " + String(k))
        if i[GI_N] < 1 or i[GI_P] < 1 or i[GI_GROUPS] < 1 or i[GI_FREE] < 1:
            raise Error("mixedmodels native ABI: empty GEE problem")
        var layout = mm_layout(I32P(unsafe_from_address=a[GG_CODES]), i[GI_N], i[GI_GROUPS], _f64(a[GG_TIME]),
                               i[GI_HAS_TIME] != 0)
        self.a = a.copy()
        self.i = i.copy()
        self.f = f.copy()
        self.order = layout.order.copy()
        self.starts = layout.starts.copy()
        self.max_size = layout.max_size
        var words = self.work()
        if words > GG_LAUNCH_WORDS:  # the size, before any workspace is allocated
            raise Error("ValueError: GEE: the largest group has " + String(self.max_size) + " rows, whose work arrays need "
                + String((words + (1 << 17) - 1) // (1 << 17)) + " MiB, more than the " + String(GG_LAUNCH_WORDS >> 17)
                + " a group may take"
                + (String(" (cov_struct=Nested() factors a matrix of a group's rows by its rows: use smaller groups or "
                   + "Exchangeable())") if self.nested() else String("")))
        if i[GI_COV] == MMW_COV_EXCHANGEABLE and i[GI_HAS_WEIGHTS] != 0 and _weights_vary(self):
            raise Error("ValueError: GEE: with cov_struct=Exchangeable() the weights must be one value for all rows of a "
                + "group: the correlation's estimate weighs a group's pairs, and a pair of rows with two weights has none")

    def nested(self) -> Bool:
        return self.i[GI_COV] == MMW_COV_NESTED

    def work(self) -> Int:
        return ggw_group_work(self.i[GI_P], self.max_size, self.nested())


def _weights_vary(g: GeeGeneral) -> Bool:
    """Whether some group has rows of different weights: one flag a task over the groups. Once per weighted
    Exchangeable fit, the admission of the caller's own array beside its group layout."""
    var count = g.i[GI_GROUPS]
    var units = mm_tasks(count, g.i[GI_N])
    var chunk = host_predict_chunk(count, units)
    var flags = List[Int](length=units, fill=0)
    var fp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))
    var wp = _f64(g.a[GG_WEIGHTS])
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(g.order.unsafe_ptr()))
    var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(g.starts.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm count, imm fp, imm wp, imm op, imm sp}:
        for k in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's groups
            var first = wp[unsafe_offset=op[unsafe_offset=sp[unsafe_offset=k]]]
            for j in range(sp[unsafe_offset=k] + 1, sp[unsafe_offset=k + 1]):  # the group's rows
                if wp[unsafe_offset=op[unsafe_offset=j]] != first:
                    fp[unsafe_offset=unit] = 1
                    return

    host_parallelize(scan, units)
    _ = len(g.order)
    _ = len(g.starts)
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            return True
    return False


trait GeeColumn:
    """A column's launches of one fit; its state words are read by the driver after a step."""

    def dependence(mut self) raises:
        """The residual sums at beta, then the working correlation's parameters where they are estimated."""
        ...

    def moments(mut self, meat: Bool) raises:
        """sum B, sum u and, when `meat`, sum u u' at beta."""
        ...

    def step(mut self) raises -> List[Float64]:
        """One scoring step; the state words (GEE_ST_*)."""
        ...

    def finish(mut self) raises -> List[Float64]:
        """The covariances, the rows' means and residuals, all outputs into the call's buffers; the state words."""
        ...


def gee_general_fit[C: GeeColumn](mut column: C, g: GeeGeneral) raises:
    """The schedule (module note) on either column."""
    var estimated = g.i[GI_COV] != MM_COV_INDEPENDENCE and g.i[GI_UPDATE_DEP] != 0
    var iterations = 0
    var converged = False
    var score = 0.0
    for it in range(g.i[GI_MAXITER]):  # driver-loop: over the iterations (each reads the last)
        if estimated:
            column.dependence()
        column.moments(False)
        var state = column.step()
        if state[GEE_ST_SINGULAR] != 0.0:
            raise Error(gee_singular_text())
        iterations = it + 1
        score = state[GEE_ST_SCORE]
        if state[GEE_ST_CONVERGED] != 0.0:
            converged = True
            break
    column.dependence()
    column.moments(True)
    var state = column.finish()
    if state[GEE_ST_SINGULAR] != 0.0:
        raise Error(gee_singular_text())
    var scalars = _f64(g.a[GG_SCALARS])
    scalars[unsafe_offset=1] = state[GEE_ST_ALPHA]
    scalars[unsafe_offset=2] = score
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=g.a[GG_COUNTS])
    counts[unsafe_offset=0] = iterations
    counts[unsafe_offset=1] = 1 if converged else 0


# ================================================================ the host column


struct HostGee(GeeColumn, Movable):
    """The rows in group order and the work words, allocated once per fit."""
    var g: GeeGeneral
    var y: List[Float64]
    var x: List[Float64]
    var off_in: List[Float64]
    var off: List[Float64]
    var w: List[Float64]
    var nest: List[Float64]
    var beta: List[Float64]
    var state: List[Float64]
    var dep: List[Float64]
    var resid: List[Float64]
    var parts: List[Float64]
    var ws: List[Float64]
    var work: List[Float64]
    var leaves: Int
    var units: Int

    def __init__(out self, var g: GeeGeneral) raises:
        var n = g.i[GI_N]
        var p = g.i[GI_P]
        var levels = g.i[GI_LEVELS]
        var offw = List[Float64]()
        if mm_offset_host(_f64(g.a[GG_OFF]), g.i[GI_HAS_OFFSET] != 0, _f64(g.a[GG_EXPOSURE]),
                          g.i[GI_HAS_EXPOSURE] != 0, n, offw):
            raise Error(gee_exposure_text())
        self.leaves = mm_leaf_count(g.i[GI_GROUPS])
        self.y = mm_gather(_f64(g.a[GG_Y]), 1, g.order)
        self.x = mm_gather(_f64(g.a[GG_X]), p, g.order)
        self.off = mm_gather(_f64(Int(offw.unsafe_ptr())), 1, g.order)
        self.off_in = offw^
        self.w = mm_gather(_f64(g.a[GG_WEIGHTS]), 1, g.order) if g.i[GI_HAS_WEIGHTS] != 0 else List[Float64](
            length=1, fill=1.0)
        self.nest = mm_gather(_f64(g.a[GG_NEST]), levels, g.order) if g.nested() else List[Float64](length=1, fill=0.0)
        self.beta = List[Float64](length=p, fill=0.0)
        for k in range(p):  # small-loop(coefficients)
            self.beta[k] = _f64(g.a[GG_BETA0])[unsafe_offset=k]
        self.state = List[Float64](length=GEE_ST_LEN, fill=0.0)
        self.dep = List[Float64](length=ggw_dep_width(levels), fill=0.0)
        self.resid = List[Float64](length=self.leaves * ggw_resid_width(levels), fill=0.0)
        self.parts = List[Float64](length=self.leaves * (2 * p * p + p), fill=0.0)
        # one workspace a task: both passes over the leaves run in these tasks
        self.units = mm_tasks(self.leaves, n * (p * p + (g.max_size * g.max_size if g.nested() else 0)))
        self.ws = List[Float64](length=self.units * g.work(), fill=0.0)
        self.work = List[Float64](length=ggw_step_work(p), fill=0.0)
        self.g = g^

    def dependence(mut self) raises:
        var g_count = self.g.i[GI_GROUPS]
        var family = self.g.i[GI_FAMILY]
        var cov = self.g.i[GI_COV]
        var p = self.g.i[GI_P]
        var levels = self.g.i[GI_LEVELS]
        var weighted = self.g.i[GI_HAS_WEIGHTS] != 0
        var leaves = self.leaves
        var wsize = self.g.work()
        var yp = mm_wptr(self.y)
        var xp = mm_wptr(self.x)
        var op = mm_wptr(self.off)
        var sp = mm_sptr(self.g.starts)
        var bp = mm_wptr(self.beta)
        var wp = mm_wptr(self.w)
        var np = mm_wptr(self.nest)
        var ws = mm_wptr(self.ws)
        var pp = mm_wptr(self.resid)
        var units = self.units
        var chunk = host_predict_chunk(leaves, units)

        def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm yp, imm xp, imm op, imm p,
                             imm sp, imm bp, imm wp, imm weighted, imm np, imm levels, imm ws, imm wsize, imm pp}:
            for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
                ggw_resid_leaf(leaf, unit, g_count, family, cov, yp, xp, op, p, sp, bp, wp, weighted, np, levels, ws,
                               wsize, pp)

        host_parallelize(task, units)
        mmw_tree_fold_host(pp, leaves, ggw_resid_width(levels))
        if cov != MM_COV_INDEPENDENCE and self.g.i[GI_UPDATE_DEP] != 0:
            ggw_dep(pp, self.g.i[GI_N], self.g.i[GI_DDOF], self.g.i[GI_FREE], cov, self.g.max_size, levels,
                    mm_wptr(self.state), mm_wptr(self.dep))

    def moments(mut self, meat: Bool) raises:
        var g_count = self.g.i[GI_GROUPS]
        var family = self.g.i[GI_FAMILY]
        var cov = self.g.i[GI_COV]
        var p = self.g.i[GI_P]
        var levels = self.g.i[GI_LEVELS]
        var weighted = self.g.i[GI_HAS_WEIGHTS] != 0
        var leaves = self.leaves
        var wsize = self.g.work()
        var max_size = self.g.max_size
        var width = p * p + p + (p * p if meat else 0)
        var alpha = mm_wptr(self.state)[unsafe_offset=GEE_ST_ALPHA]
        var yp = mm_wptr(self.y)
        var xp = mm_wptr(self.x)
        var op = mm_wptr(self.off)
        var sp = mm_sptr(self.g.starts)
        var bp = mm_wptr(self.beta)
        var wp = mm_wptr(self.w)
        var np = mm_wptr(self.nest)
        var dp = mm_wptr(self.dep)
        var ws = mm_wptr(self.ws)
        var pp = mm_wptr(self.parts)
        var units = self.units
        var chunk = host_predict_chunk(leaves, units)

        def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm cov, imm alpha, imm yp, imm xp, imm op,
                             imm p, imm sp, imm bp, imm wp, imm weighted, imm np, imm levels, imm dp, imm meat, imm ws,
                             imm wsize, imm max_size, imm pp, imm width}:
            for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
                ggw_full_leaf(leaf, unit, g_count, family, cov, alpha, yp, xp, op, p, sp, bp, wp, weighted, np, levels, dp,
                              meat, ws, wsize, max_size, pp, width)

        host_parallelize(task, units)
        mmw_tree_fold_host(pp, leaves, width)

    def step(mut self) raises -> List[Float64]:
        ggw_step(mm_wptr(self.parts), self.g.i[GI_P], mm_addr_w(self.g.a[GG_BASIS]), self.g.i[GI_FREE],
                 mm_wptr(self.beta), mm_wptr(self.work), dw(self.g.f[GD_CTOL]), mm_wptr(self.state))
        return self.state.copy()

    def finish(mut self) raises -> List[Float64]:
        var n = self.g.i[GI_N]
        var p = self.g.i[GI_P]
        ggw_final(mm_wptr(self.parts), mm_wptr(self.resid), p, mm_addr_w(self.g.a[GG_BASIS]), self.g.i[GI_FREE], n,
                  self.g.i[GI_DDOF], self.g.i[GI_FAMILY], self.g.i[GI_SCALE_MODE], dw(self.g.f[GD_SCALE]),
                  dw(self.g.f[GD_SCALING]), mm_wptr(self.work), mm_addr_w(self.g.a[GG_ROBUST]),
                  mm_addr_w(self.g.a[GG_NAIVE]), mm_addr_w(self.g.a[GG_SCALARS]), mm_wptr(self.state))
        for k in range(p):  # small-loop(coefficients)
            _f64(self.g.a[GG_PARAMS])[unsafe_offset=k] = self.beta[k]
        for k in range(len(self.dep)):  # small-loop(the counts of shared labels)
            _f64(self.g.a[GG_DEP])[unsafe_offset=k] = self.dep[k]
        for k in range(2 * p * p + p):  # small-loop(leaf 0's sums)
            _f64(self.g.a[GG_LAST])[unsafe_offset=k] = self.parts[k]
        var family = self.g.i[GI_FAMILY]
        var xw = mm_addr_w(self.g.a[GG_X])
        var ow = mm_wptr(self.off_in)
        var yw = mm_addr_w(self.g.a[GG_Y])
        var bp = mm_wptr(self.beta)
        var mp = mm_addr_w(self.g.a[GG_MU])
        var rp = mm_addr_w(self.g.a[GG_RESID])
        var units = mm_tasks(n, n * p)
        var chunk = host_predict_chunk(n, units)

        def rows(unit: Int) {imm chunk, imm n, imm p, imm family, imm xw, imm ow, imm yw, imm bp, imm mp, imm rp}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows (input order)
                gee_row_w(i, family, xw, ow, yw, p, bp, mp, rp)

        host_parallelize(rows, units)
        return self.state.copy()


def gee_general_host(a: List[Int], i: List[Int], f: List[Float64]) raises:
    """MM_NATIVE_OP_GEE_GENERAL on the host column."""
    var g = GeeGeneral(a, i, f)
    var column = HostGee(g.copy())
    gee_general_fit(column, g)
    _ = column^


def gee_any_negative(p: F64P, n: Int) -> Bool:
    """Whether a weight is below 0 (the member's admission), one flag a task."""
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's weights
            if p[unsafe_offset=i] < 0.0:
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            return True
    return False


# ================================================================ the constraint (host, p-sized, once per fit)


def _dot(a: List[Float64], at: Int, b: List[Float64], bt: Int, n: Int) -> Float64:
    var s = 0.0
    for k in range(n):  # small-loop(coefficients)
        s += mul(a[at + k], b[bt + k])
    return s


struct GeeConstraint(Movable):
    """L beta = R as the fit reads it: `q1` L's orthonormalized rows (q x p), `basis` the null space's (p x r), `beta0`
    the start."""
    var p: Int
    var q: Int
    var r: Int
    var q1: List[Float64]
    var basis: List[Float64]
    var beta0: List[Float64]

    def __init__(out self, lhs: F64P, rhs: F64P, q: Int, p: Int, start: List[Float64]) raises:
        """Refused in words when L's rows are dependent or leave no free direction."""
        self.p = p
        self.q = q
        self.r = p - q
        self.q1 = List[Float64](length=q * p, fill=0.0)
        self.basis = List[Float64](length=p * max(p - q, 1), fill=0.0)
        self.beta0 = List[Float64](length=p, fill=0.0)
        if q >= p:
            raise Error("ValueError: GEE: constraint has " + String(q) + " rows for " + String(p)
                + " coefficients: it leaves none to estimate")
        var level = List[Float64](length=q, fill=0.0)  # T^-1 R
        for i in range(q):  # small-loop(L's rows)
            var size = 0.0
            for k in range(p):  # small-loop(coefficients)
                self.q1[i * p + k] = lhs[unsafe_offset=i * p + k]
                size += mul(self.q1[i * p + k], self.q1[i * p + k])
            var value = rhs[unsafe_offset=i]
            for _ in range(2):  # small-loop(Gram-Schmidt, twice)
                for j in range(i):  # small-loop(the rows before)
                    var c = _dot(self.q1, i * p, self.q1, j * p, p)
                    value -= mul(c, level[j])
                    for k in range(p):  # small-loop(coefficients)
                        self.q1[i * p + k] -= mul(c, self.q1[j * p + k])
            var length = sqrt(_dot(self.q1, i * p, self.q1, i * p, p))
            if not (length > mul(1.0e-10, sqrt(size))) or size == 0.0:
                raise Error("ValueError: GEE: the rows of constraint's L are linearly dependent (row " + String(i) + ")")
            for k in range(p):  # small-loop(coefficients)
                self.q1[i * p + k] = self.q1[i * p + k] / length
            level[i] = value / length
        # the start's part along the free directions, then the constraint's own point
        for k in range(p):  # small-loop(coefficients)
            self.beta0[k] = start[k]
        for i in range(q):  # small-loop(L's directions)
            var c = level[i] - _dot(self.q1, i * p, self.beta0, 0, p)
            for k in range(p):  # small-loop(coefficients)
                self.beta0[k] += mul(c, self.q1[i * p + k])
        # the null space, one direction at a time
        var span = self.q1.copy()
        for c in range(p - q):  # small-loop(the free directions)
            var best = List[Float64](length=p, fill=0.0)
            var longest = -1.0
            for e in range(p):  # small-loop(the coordinate directions)
                var v = List[Float64](length=p, fill=0.0)
                v[e] = 1.0
                for _ in range(2):  # small-loop(Gram-Schmidt, twice)
                    for j in range(len(span) // p):  # small-loop(the directions so far)
                        var along = _dot(v, 0, span, j * p, p)
                        for k in range(p):  # small-loop(coefficients)
                            v[k] -= mul(along, span[j * p + k])
                var length = _dot(v, 0, v, 0, p)
                if length > longest:
                    longest = length
                    best = v^
            var root = sqrt(longest)
            for k in range(p):  # small-loop(coefficients)
                var unit = best[k] / root
                span.append(unit)
                self.basis[k * (p - q) + c] = unit

    def score_test(self, last: List[Float64]) raises -> Tuple[Float64, Float64]:
        """(statistic, p-value) from B, u and M of the full model at the constrained fit (module note)."""
        var p = self.p
        var q = self.q
        var r = self.r
        var bw = 0
        var uw = p * p
        var mw = p * p + p
        # Q = [Q0, Q1] by rows, so A = Q B Q' and C = Q M Q' hold every block
        var rows = List[Float64](length=p * p, fill=0.0)
        for j in range(r):  # small-loop(the free directions)
            for k in range(p):  # small-loop
                rows[j * p + k] = self.basis[k * r + j]
        for j in range(q):  # small-loop(the constrained directions)
            for k in range(p):  # small-loop
                rows[(r + j) * p + k] = self.q1[j * p + k]
        var a = _turned(rows, last, bw, p)
        var c = _turned(rows, last, mw, p)
        var a00 = List[Float64](length=r * r, fill=0.0)
        for i in range(r):  # small-loop
            for j in range(r):  # small-loop
                a00[i * r + j] = a[i * p + j]
        var inverse = List[Float64](length=r * r, fill=0.0)
        if not mmw_gj_inverse(mm_wptr(a00), 0, r, mm_wptr(inverse), 0):
            raise Error(gee_singular_text())
        _ = len(a00)
        # H = A_01' A_00^-1 (q x r); V = C_11 - H C_01 - C_01' H' + H C_00 H'
        var h = List[Float64](length=q * r, fill=0.0)
        for i in range(q):  # small-loop
            for j in range(r):  # small-loop
                for k in range(r):  # small-loop
                    h[i * r + j] += mul(a[k * p + r + i], inverse[k * r + j])
        var v = List[Float64](length=q * q, fill=0.0)
        for i in range(q):  # small-loop
            for j in range(q):  # small-loop
                var s = c[(r + i) * p + r + j]
                for k in range(r):  # small-loop
                    s -= mul(h[i * r + k], c[k * p + r + j])
                    s -= mul(c[(r + i) * p + k], h[j * r + k])
                    for l in range(r):  # small-loop
                        s += mul(mul(h[i * r + k], c[k * p + l]), h[j * r + l])
                v[i * q + j] = s
        var score = List[Float64](length=q, fill=0.0)
        for i in range(q):  # small-loop
            for k in range(p):  # small-loop
                score[i] += mul(self.q1[i * p + k], last[uw + k])
        var solved = List[Float64](length=q * q, fill=0.0)
        if not mmw_gj_inverse(mm_wptr(v), 0, q, mm_wptr(solved), 0):
            raise Error("ValueError: GEE: the constraint's score has a singular covariance (fewer groups than "
                + "constraints?)")
        _ = len(v)
        var statistic = 0.0
        for i in range(q):  # small-loop
            for j in range(q):  # small-loop
                statistic += mul(mul(score[i], solved[i * q + j]), score[j])
        return (statistic, chi2_sf(statistic, q))


def _turned(rows: List[Float64], words: List[Float64], at: Int, p: Int) -> List[Float64]:
    """Q W Q' for the p x p block W at words[at] and Q's rows."""
    var half = List[Float64](length=p * p, fill=0.0)
    var made = List[Float64](length=p * p, fill=0.0)
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            for k in range(p):  # small-loop
                half[i * p + j] += mul(rows[i * p + k], words[at + k * p + j])
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            for k in range(p):  # small-loop
                made[i * p + j] += mul(half[i * p + k], rows[j * p + k])
    return made^

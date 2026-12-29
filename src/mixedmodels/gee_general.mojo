# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE with weights, a constraint, a nested working correlation or a stated scale (lane w988, 2026-12-28): the call's
words, the schedule both columns run, the host column, and what the constraint needs once per fit (its basis and its
score test). The arithmetic of a step is mixedmodels/gee_general_words.mojo's; the device column is
mixedmodels/gee_general_device.mojo.

THE SCHEDULE is mixedmodels/gee.mojo's, its start's step included: the dependence parameters where they are due, B and u,
a step, until the score norm is < ctol or maxiter; then B, u and sum u u' once more for the covariances. A
constrained fit starts at the point of the constraint nearest to the start and stays on it, its start's step too. The scaled rows are made once a point; the residual sums, B and u come from them, a
batch of groups at a time, by `_residuals` and `_moments` below (a Nested fit's by mixedmodels/gee_nested.mojo's schedule).
A plain fit (mixedmodels/gee.mojo) whose groups are long runs this schedule too, by `GeePlainRequest`: the estimate is the
same, and its rows are summed a block a thread.

THE CONSTRAINT L beta = R (`GeeConstraint`): L's rows orthonormalized in order (Gram-Schmidt, twice: L = T Q1', T lower
triangular), beta0 = Q1 T^-1 R + (I - Q1 Q1') start, and the null space's basis from the coordinate directions, each time
the one with the longest part outside the span (the first on a tie). Host, p-sized, once per fit.

THE SCORE TEST of the constraint (statsmodels' `score_test`): with B, u and M = sum u u' of the full model at the
constrained fit, Q0 the null space's basis and Q1 the constrained directions, A_ij = Q_i' B Q_j, C_ij = Q_i' M Q_j:
    s = Q1' u,   V = C_11 - A_01' A_00^-1 C_01 - C_01' A_00^-1 A_01 + A_01' A_00^-1 C_00 A_00^-1 A_01,
    s' V^-1 s, chi-squared with as many degrees of freedom as L has rows (the scale cancels). Host, p-sized, once.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64_ZERO, dw, dv
from core.tails64 import chi2_sf
from mixedmodels.common import (
    F64P, I32P, IP, MmLayout, mm_layout, mm_tasks, mm_gather, mm_leaf_count, mm_ptr, mm_iptr, mul,
    sqrtd,
)
from mixedmodels.reads import mm_offset_host
from mixedmodels.wptr import mm_wptr, mm_sptr, mm_addr_w
from mixedmodels.gee import gee_dep_due, gee_exposure_text, gee_singular_text, MM_COV_INDEPENDENCE
from mixedmodels.gee_words import (
    WP, mmw_tree_fold_host, mmw_tree_pair, gee_row_w, gee_sums_width, GEE_ST_SCORE, GEE_ST_CONVERGED, GEE_ST_SINGULAR,
    GEE_ST_ALPHA, GEE_ST_LEN, MMW_COV_EXCHANGEABLE, MMW_LEAF_GROUPS,
)
from mixedmodels.blocks import BlockPlan, mm_rows_long
from mixedmodels.gee_general_words import (
    gee_bias_final_w, gee_bias_held, ggw_resid_width, ggw_dep_width, ggw_step_work, ggw_block_unit, ggw_sum_block, ggw_dep,
    ggw_step, ggw_final, MMW_COV_NESTED,
    GG_LAUNCH_WORDS, GG_HEAD, GR_LEN, GB_RESID, GB_RESID_LEAF, GB_SUM, GB_SUM_LEAF, GB_FOLD, GB_BIAS_LEAF,
)
from mixedmodels.gee_nested import GeeColumn, GeeStep, NestedPlan, nested_moments, nested_residuals
from mixedmodels.gee_nested_words import ns_group_words, ns_rows_unit, ns_groups_unit, NS_BIAS, NS_START, NS_ROWS, NS_PAIRS
from mixedmodels.gee_project_words import np_unit
from mixedmodels.lmm_words import mmw_gj_inverse

#: the addresses, integers and floats of the operation MM_NATIVE_OP_GEE_GENERAL (mixedmodels/plan.mojo holds the
#: family's table of operations)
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
comptime GG_COUNTS = 16  # out: iterations, converged; Nested: a third, `nested_moments`' answer (Int words)
comptime GG_DEP = 17  # out: Nested's correlations and components (2 (levels + 1))
comptime GG_LAST = 18  # out: B, u, sum u u' at the fit (2 p p + p)
comptime GG_BIAS = 19  # out: the bias-reduced covariance, p x p, where GI_BIAS asks it
comptime GG_ADDRESSES = 20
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
comptime GI_START = 11  # these three as mixedmodels/plan.mojo's GW_START, GW_DEP_EVERY and GW_DEP_FIRST
comptime GI_DEP_EVERY = 12
comptime GI_DEP_FIRST = 13
comptime GI_HAS_WEIGHTS = 14
comptime GI_LEVELS = 15
comptime GI_FREE = 16  # r
comptime GI_SCALE_MODE = 17
comptime GI_BIAS = 18
comptime GI_NEAREST = 19  # Nested: cov_nearest_method 'nearest', else 'clipped'
comptime GI_LEN = 20
comptime GD_CTOL = 0
comptime GD_SCALING = 1
comptime GD_SCALE = 2
comptime GD_LEN = 3

#: the words a batch of groups takes on the host (32 MiB: groups that fit the cores' caches side by side, and no more
#: memory than a fit's own arrays at any group count); a larger group, or leaf of groups, is a batch of its own
comptime GG_HOST_WORDS = 1 << 22


@always_inline
def _f64(address: Int) -> F64P:
    return F64P(unsafe_from_address=address)


struct GeeGeneral(Copyable, Movable):
    """The call: its addresses, integers and floats, the group layout and the batches of its groups with the table of their
    blocks of rows (`plan` for Nested, `rows` for the others; integer placements, once per fit). `budget`: the words of a
    batch on the column that runs it."""
    var a: List[Int]
    var i: List[Int]
    var f: List[Float64]
    var order: List[Int]
    var starts: List[Int]
    var max_size: Int
    var plan: NestedPlan
    var rows: BlockPlan

    def __init__(out self, a: List[Int], i: List[Int], f: List[Float64], budget: Int, known: MmLayout) raises:
        """`known`: the call's group layout where its caller has made it, else one without groups."""
        if len(a) != GG_ADDRESSES or len(i) != GI_LEN or len(f) != GD_LEN:
            raise Error("mixedmodels native ABI: a general GEE takes 20 addresses, 20 integer and 3 float words")
        for k in range(GG_ADDRESSES):  # small-loop(the call's addresses)
            if a[k] == 0:
                raise Error("mixedmodels native ABI: null address " + String(k))
        if i[GI_N] < 1 or i[GI_P] < 1 or i[GI_GROUPS] < 1 or i[GI_FREE] < 1:
            raise Error("mixedmodels native ABI: empty GEE problem")
        self.a = a.copy()
        self.i = i.copy()
        self.f = f.copy()
        if known.groups > 0:
            self.order = known.order.copy()
            self.starts = known.starts.copy()
            self.max_size = known.max_size
        else:
            var layout = mm_layout(I32P(unsafe_from_address=a[GG_CODES]), i[GI_N], i[GI_GROUPS], _f64(a[GG_TIME]),
                                   i[GI_HAS_TIME] != 0)
            self.order = layout.order.copy()
            self.starts = layout.starts.copy()
            self.max_size = layout.max_size
        self.plan = NestedPlan()
        self.rows = BlockPlan()
        var weighted = i[GI_HAS_WEIGHTS] != 0
        if i[GI_COV] == MMW_COV_EXCHANGEABLE and weighted and _weights_vary(self):
            raise Error("ValueError: GEE: with cov_struct=Exchangeable() the weights must be one value for all rows of a "
                + "group: the correlation's estimate weighs a group's pairs, and a pair of rows with two weights has none")
        if not self.nested():
            self.rows = BlockPlan(self.starts, max(gee_sums_width(i[GI_P], i[GI_COV], weighted), GR_LEN), budget)
            return
        var words = ns_group_words(self.max_size, i[GI_P], weighted)
        if words > GG_LAUNCH_WORDS:  # the size, before any workspace is allocated
            raise Error("ValueError: GEE: the largest group has " + String(self.max_size) + " rows, whose work arrays need "
                + String((words + (1 << 17) - 1) // (1 << 17)) + " MiB, more than the " + String(GG_LAUNCH_WORDS >> 17)
                + " a group may take (cov_struct=Nested() factors a matrix of a group's rows by its rows: use smaller "
                + "groups or Exchangeable())")
        self.plan = NestedPlan(self.starts, self.max_size, mm_leaf_count(i[GI_GROUPS]), i[GI_P], i[GI_LEVELS], weighted,
                               budget, i[GI_NEAREST] != 0)

    def nested(self) -> Bool:
        return self.i[GI_COV] == MMW_COV_NESTED

    def words(self) -> Int:
        """The words of the largest batch."""
        return self.plan.words if self.nested() else self.rows.words


def gee_rows_long(starts: List[Int], most: Int, p: Int) -> Bool:
    """Whether a plain fit's rows are summed a block a thread (mixedmodels/blocks.mojo THE RULE): a row's mean, root and
    residual are about 64 operations, and its products one and a sum for each of the p (p + 1) / 2 + p."""
    return mm_rows_long(starts, most, p * (p + 3) + 64)


struct GeePlainRequest(Movable):
    """A plain fit (no weights, no constraint, the family's own scale) as this file's call: every coordinate is a free
    direction. The addresses are the plain call's; `i` its integer words (mixedmodels/plan.mojo GW_*, this call's first
    ones). The caller names `basis` and `rest` again after the call, which reads them by address."""
    var a: List[Int]
    var i: List[Int]
    var f: List[Float64]
    var basis: List[Float64]
    var rest: List[Float64]  # the outputs a plain fit does not publish: the Nested parameters, then B, u and sum u u'

    def __init__(out self, y: Int, x: Int, offset: Int, exposure: Int, codes: Int, time: Int, beta0: Int, params: Int,
                 robust: Int, naive: Int, mu: Int, resid: Int, scalars: Int, counts: Int, i: List[Int], ctol: Float64,
                 scaling: Float64):
        var p = i[GI_P]
        self.basis = List[Float64](length=p * p, fill=0.0)
        for k in range(p):  # small-loop(coefficients)
            self.basis[k * p + k] = 1.0
        self.rest = List[Float64](length=ggw_dep_width(0) + 2 * p * p + p, fill=0.0)
        var spare = Int(self.rest.unsafe_ptr())
        self.a = [y, x, offset, exposure, codes, time, beta0, y, y, Int(self.basis.unsafe_ptr()), params, robust, naive, mu,
                  resid, scalars, counts, spare, spare + 8 * ggw_dep_width(0), spare]  # (the last: GG_BIAS, not asked)
        self.i = List[Int](length=GI_LEN, fill=0)
        for k in range(len(i)):  # small-loop(the plain call's integer words)
            self.i[k] = i[k]
        self.i[GI_FREE] = p
        self.f = [ctol, scaling, 0.0]


def _weights_vary(g: GeeGeneral) -> Bool:
    """Whether some group has rows of different weights: one flag a task over the groups. Once per weighted
    Exchangeable fit, the admission of the caller's own array beside its group layout."""
    var count = g.i[GI_GROUPS]
    var units = mm_tasks(count, g.i[GI_N])
    var chunk = host_predict_chunk(count, units)
    var flags = List[Int](length=units, fill=0)
    var fp = mm_iptr(flags)
    var wp = _f64(g.a[GG_WEIGHTS])
    var op = mm_iptr(g.order)
    var sp = mm_iptr(g.starts)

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


def _batch_sums[C: GeeColumn, SUMS: Int, LEAF: Int](mut column: C, g: GeeGeneral, width: Int, units: Int, cost: Int,
                                                    leaf_cost: Int, meat: Bool) raises:
    """Every batch: SUMS over its blocks of rows (`units` units a block, a partial of `width` words), the groups' blocks
    folded where a group has more than one, then LEAF over its leaves. `cost` is a unit's of SUMS for one row."""
    ref plan = g.rows
    for b in range(len(plan.batches) - 1):  # driver-loop: over the batches of groups (the workspace's budget)
        var base = plan.batches[b]
        var count = plan.batches[b + 1] - base
        var blocks = plan.cut[base + count] - plan.cut[base]
        column.blocks[SUMS](GeeStep(blocks * units, cost * plan.rows, base, count))
        if blocks > count:
            column.blocks[GB_FOLD](GeeStep(count * width, plan.most, base, count, width=width))
        var leaves = (count + MMW_LEAF_GROUPS - 1) // MMW_LEAF_GROUPS
        # (`width`: read by GB_BIAS_LEAF alone)
        column.blocks[LEAF](GeeStep(leaves, MMW_LEAF_GROUPS * leaf_cost, base, count, meat=meat, width=g.i[GI_FREE]))


def _residuals[C: GeeColumn](mut column: C, g: GeeGeneral) raises:
    """The residual sums at beta, from the scaled rows."""
    if g.nested():
        nested_residuals(column, g.plan)
        return
    _batch_sums[C, GB_RESID, GB_RESID_LEAF](column, g, GR_LEN, 1, 10, 2 * GG_HEAD, False)
    column.fold_residuals()


def _bias_reduced[C: GeeColumn](mut column: C, g: GeeGeneral) raises:
    """One pass more over the groups, for the caller who asked: the bias-reduced covariance (mixedmodels/
    gee_general_words.mojo `gee_bias_add_w`) from the fit's B, which the last moments left in leaf 0."""
    column.hold_total()
    var p = g.i[GI_P]
    if g.nested():
        _ = nested_moments[C, NS_BIAS](column, g.plan, True, g.i[GI_FREE])
    else:
        var width = gee_sums_width(p, g.i[GI_COV], False)
        _batch_sums[C, GB_SUM, GB_BIAS_LEAF](column, g, width, width, 10, 12 * p * (p + 1) + p * p * p, True)
        column.fold_leaves(2 * p * p + p)
    column.finish_bias()
    var out = _f64(g.a[GG_BIAS])
    for k in range(p * p):  # small-loop(the covariance)
        if out[unsafe_offset=k] != out[unsafe_offset=k]:
            raise Error("ValueError: GEE: cov_type='bias_reduced' is not available: without one of the groups the others "
                + "do not determine the coefficients")


def _moments[C: GeeColumn](mut column: C, g: GeeGeneral, meat: Bool) raises -> Int:
    """sum B, sum u and, when `meat`, sum u u' at beta, from the scaled rows. Returns what Nested's correlations took
    (`nested_moments`); the others have closed inverses: 0."""
    if g.nested():
        return nested_moments(column, g.plan, meat)
    var p = g.i[GI_P]
    var width = gee_sums_width(p, g.i[GI_COV], g.i[GI_HAS_WEIGHTS] != 0)
    _batch_sums[C, GB_SUM, GB_SUM_LEAF](column, g, width, width, 10, 6 * p * (p + 1), meat)
    column.fold_leaves(p * p + p + (p * p if meat else 0))
    return 0


def gee_general_fit[C: GeeColumn](mut column: C, g: GeeGeneral) raises:
    """The schedule (module note) on either column."""
    var estimated = g.i[GI_COV] != MM_COV_INDEPENDENCE and g.i[GI_UPDATE_DEP] != 0
    var scaled = GeeStep(g.i[GI_N], 3 * g.i[GI_P] + 64)  # a row: p products and sums, then p more, the mean and the root
    var iterations = 0
    var taken = 0
    var converged = False
    var score = 0.0
    var every = g.i[GI_DEP_EVERY]
    var due_from = g.i[GI_DEP_FIRST]
    var updated = False
    if g.i[GI_START] != 0:  # (a singular step leaves its word set, which the next step reads)
        column.nested[NS_START](scaled)
        _ = _moments(column, g, False)
        _ = column.step()
    for it in range(g.i[GI_MAXITER]):  # driver-loop: over the iterations (each reads the last)
        column.nested[NS_ROWS](scaled)
        if estimated and gee_dep_due(it, every, due_from):
            _residuals(column, g)
            column.parameters()
            updated = True
        taken = max(taken, _moments(column, g, False))
        var state = column.step()
        if state[GEE_ST_SINGULAR] != 0.0:
            raise Error(gee_singular_text())
        iterations = it + 1
        score = state[GEE_ST_SCORE]
        if state[GEE_ST_CONVERGED] != 0.0 and (updated or not estimated):
            converged = True
            break
    column.nested[NS_ROWS](scaled)
    _residuals(column, g)
    if estimated and not converged and gee_dep_due(iterations, every, due_from):
        column.parameters()
    taken = max(taken, _moments(column, g, True))
    var state = column.finish()
    if state[GEE_ST_SINGULAR] != 0.0:
        raise Error(gee_singular_text())
    if g.i[GI_BIAS] != 0:
        _bias_reduced(column, g)
    var scalars = _f64(g.a[GG_SCALARS])
    scalars[unsafe_offset=1] = state[GEE_ST_ALPHA]
    scalars[unsafe_offset=2] = score
    var counts = IP(unsafe_from_address=g.a[GG_COUNTS])
    counts[unsafe_offset=0] = iterations
    counts[unsafe_offset=1] = 1 if converged else 0
    if g.nested():  # (a plain fit's caller has two words)
        counts[unsafe_offset=2] = taken


# ================================================================ the host column


def _tree_across_cores(parts: WP, leaves: Int, width: Int):
    """`mmw_tree_fold_host`'s pairs, a level's split across the cores: the partials here are one a row."""
    var stride = 1
    while stride < leaves:  # driver-loop: over the levels of the fixed tree
        var pairs = (leaves + stride - 1) // (2 * stride)  # the multiples i of 2 stride with i + stride < leaves
        var units = mm_tasks(pairs, pairs * width)
        var chunk = host_predict_chunk(pairs, units)

        var apart = stride

        def level(unit: Int) {imm chunk, imm pairs, imm apart, imm parts, imm width}:
            for t in range(unit * chunk, min((unit + 1) * chunk, pairs)):  # this task's pairs
                mmw_tree_pair(parts, width, 2 * apart * t, 2 * apart * t + apart)

        host_parallelize(level, units)
        stride *= 2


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
    var scaled: List[Float64]
    var status: List[Int]  # Nested: the groups' states and the word of a try
    var flag: List[Int]
    var projected: List[Float64]  # Nested: the projections' workspace, empty until a correlation has no factor
    var leaves: Int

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
        self.off = mm_gather(mm_ptr(offw), 1, g.order)
        self.off_in = offw^
        self.w = mm_gather(_f64(g.a[GG_WEIGHTS]), 1, g.order) if g.i[GI_HAS_WEIGHTS] != 0 else List[Float64](
            length=1, fill=1.0)
        self.nest = mm_gather(_f64(g.a[GG_NEST]), levels, g.order) if g.nested() else List[Float64](length=1, fill=0.0)
        self.beta = List[Float64](length=p, fill=0.0)
        for k in range(p):  # small-loop(coefficients)
            self.beta[k] = _f64(g.a[GG_BETA0])[unsafe_offset=k]
        self.state = List[Float64](length=GEE_ST_LEN, fill=0.0)
        self.dep = List[Float64](length=ggw_dep_width(levels), fill=0.0)
        var nested = g.nested()
        # a partial of the residual sums a leaf, or a row
        self.resid = List[Float64](length=(n if nested else self.leaves) * ggw_resid_width(levels), fill=0.0)
        self.parts = List[Float64](length=self.leaves * (2 * p * p + p), fill=0.0)
        self.ws = List[Float64](length=g.words(), fill=0.0)
        self.work = List[Float64](length=ggw_step_work(p), fill=0.0)
        self.scaled = List[Float64](length=n * (p + 1), fill=0.0)
        self.status = List[Int](length=g.i[GI_GROUPS] if nested else 1, fill=0)
        self.flag = List[Int](length=1, fill=0)
        self.projected = List[Float64]()
        self.g = g^

    def blocks[STEP: Int](mut self, step: GeeStep) raises:
        var last = step.units
        var base = step.base
        var count = step.slots
        var width = step.width
        var meat = step.meat
        var cov = self.g.i[GI_COV]
        var p = self.g.i[GI_P]
        var levels = self.g.i[GI_LEVELS]
        var weighted = self.g.i[GI_HAS_WEIGHTS] != 0
        var alpha = mm_wptr(self.state)[unsafe_offset=GEE_ST_ALPHA]
        var sp = mm_sptr(self.g.starts)
        var cp = mm_sptr(self.g.rows.cut)
        var wp = mm_wptr(self.w)
        var rows = mm_wptr(self.scaled)
        var ws = mm_wptr(self.ws)
        var to = mm_wptr(self.resid) if STEP == GB_RESID_LEAF else mm_wptr(self.parts)
        var work = last * step.cost
        comptime if STEP == GB_SUM:
            last = last // gee_sums_width(p, cov, weighted)  # a unit here is a block, all its elements in one pass
        var units = mm_tasks(last, work)
        var chunk = host_predict_chunk(last, units)

        def task(unit: Int) {imm last, imm chunk, imm base, imm count, imm width, imm meat, imm cov, imm p, imm levels,
                             imm weighted, imm alpha, imm sp, imm cp, imm wp, imm rows, imm ws, imm to}:
            for u in range(unit * chunk, min((unit + 1) * chunk, last)):  # this task's units
                comptime if STEP == GB_SUM:
                    ggw_sum_block(u, base, count, cov, alpha, p, sp, cp, wp, weighted, rows, ws)
                else:
                    ggw_block_unit[STEP](u, base, count, width, cov, alpha, p, levels, weighted, meat, sp, cp, wp, rows, ws,
                                         to)

        host_parallelize(task, units)

    def nested[STEP: Int](mut self, step: GeeStep) raises:
        var first = step.first
        var last = step.units
        if last <= first:
            return
        var base = step.base
        var slots = step.slots
        var k0 = step.k0
        var meat = step.meat
        var g_count = self.g.i[GI_GROUPS]
        var family = self.g.i[GI_FAMILY]
        var p = self.g.i[GI_P]
        var levels = self.g.i[GI_LEVELS]
        var weighted = self.g.i[GI_HAS_WEIGHTS] != 0
        var leaves = self.leaves
        var yp = mm_wptr(self.y)
        var xp = mm_wptr(self.x)
        var op = mm_wptr(self.off)
        var sp = mm_sptr(self.g.starts)
        var bp = mm_wptr(self.beta)
        var wp = mm_wptr(self.w)
        var np = mm_wptr(self.nest)
        var dp = mm_wptr(self.dep)
        var tp = mm_sptr(self.g.plan.tab)
        var rows = mm_wptr(self.scaled)
        var ws = mm_wptr(self.ws)
        var state = mm_sptr(self.status)
        var flag = mm_sptr(self.flag)
        var resid = mm_wptr(self.resid)
        var parts = mm_wptr(self.parts)
        var units = mm_tasks(last - first, (last - first) * step.cost)
        var chunk = host_predict_chunk(last - first, units)

        def task(unit: Int) {imm first, imm last, imm chunk, imm base, imm slots, imm k0, imm meat,
                             imm g_count, imm family, imm p, imm levels, imm weighted, imm leaves, imm yp, imm xp, imm op,
                             imm sp, imm bp, imm wp, imm np, imm dp, imm tp, imm rows, imm ws, imm state, imm flag,
                             imm resid, imm parts}:
            for u in range(first + unit * chunk, min(first + (unit + 1) * chunk, last)):  # this task's units
                comptime if STEP <= NS_PAIRS:
                    ns_rows_unit[STEP](u, g_count, family, yp, xp, op, p, sp, bp, wp, weighted, np, levels, rows, resid)
                else:
                    ns_groups_unit[STEP](u, base, slots, k0, meat, g_count, leaves, p, levels, weighted, wp, np,
                                         sp, dp, tp, rows, ws, state, flag, parts)

        host_parallelize(task, units)

    def project[STEP: Int](mut self, step: GeeStep) raises:
        var hold = self.g.plan.words
        if len(self.projected) == 0:  # the first projection of a fit
            self.projected = List[Float64](length=4 * hold, fill=0.0)
        var last = step.units
        var base = step.base
        var slots = step.slots
        var k0 = step.k0
        var tries = step.tries
        var nearest = step.meat
        var g_count = self.g.i[GI_GROUPS]
        var levels = self.g.i[GI_LEVELS]
        var np = mm_wptr(self.nest)
        var sp = mm_sptr(self.g.starts)
        var dp = mm_wptr(self.dep)
        var tp = mm_sptr(self.g.plan.tab)
        var pw = mm_wptr(self.projected)
        var ws = mm_wptr(self.ws)
        var state = mm_sptr(self.status)
        var flag = mm_sptr(self.flag)
        var units = mm_tasks(last, last * step.cost)
        var chunk = host_predict_chunk(last, units)

        def task(unit: Int) {imm last, imm chunk, imm base, imm slots, imm k0, imm tries, imm nearest, imm g_count,
                             imm levels, imm np, imm sp, imm dp, imm tp, imm hold, imm pw, imm ws, imm state, imm flag}:
            for u in range(unit * chunk, min((unit + 1) * chunk, last)):  # this task's units
                np_unit[STEP](u, base, slots, k0, tries, nearest, g_count, levels, np, sp, dp, tp, hold, pw, ws, state, flag)

        host_parallelize(task, units)

    def unfactored(mut self) raises -> Bool:
        return self.flag[0] != 0

    def fold_residuals(mut self) raises:
        _tree_across_cores(mm_wptr(self.resid), self.g.i[GI_N] if self.g.nested() else self.leaves,
                           ggw_resid_width(self.g.i[GI_LEVELS]))

    def fold_leaves(mut self, width: Int) raises:
        mmw_tree_fold_host(mm_wptr(self.parts), self.leaves, width)

    def parameters(mut self) raises:
        ggw_dep(mm_wptr(self.resid), self.g.i[GI_N], self.g.i[GI_DDOF], self.g.i[GI_FREE], self.g.i[GI_COV],
                self.g.max_size, self.g.i[GI_LEVELS], mm_wptr(self.state), mm_wptr(self.dep))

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

    def hold_total(mut self) raises:
        var p = self.g.i[GI_P]
        var r = self.g.i[GI_FREE]
        var total = List[Float64](length=gee_bias_held(p, r, self.leaves), fill=0.0)
        for k in range(p * p):  # small-loop(B)
            total[k] = self.parts[k]
        if r < p:
            for k in range(p * r):  # small-loop(the free directions)
                total[p * p + k] = _f64(self.g.a[GG_BASIS])[unsafe_offset=k]
        self.w = total^

    def finish_bias(mut self) raises:
        var p = self.g.i[GI_P]
        gee_bias_final_w(mm_wptr(self.parts), p, dw(self.g.f[GD_SCALING]), mm_addr_w(self.g.a[GG_BIAS]))


def gee_general_host(a: List[Int], i: List[Int], f: List[Float64], known: MmLayout) raises:
    """MM_NATIVE_OP_GEE_GENERAL on the host column (`known`: `GeeGeneral`'s)."""
    var g = GeeGeneral(a, i, f, GG_HOST_WORDS, known)
    var column = HostGee(g.copy())
    gee_general_fit(column, g)
    _ = column^


def gee_any_negative(p: F64P, n: Int) -> Bool:
    """Whether a weight is below 0 (the member's admission), one flag a task."""
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = mm_iptr(flags)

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

    def __init__(out self, lhs: List[Float64], rhs: List[Float64], q: Int, p: Int, start: List[Float64]) raises:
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
                self.q1[i * p + k] = lhs[i * p + k]
                size += mul(self.q1[i * p + k], self.q1[i * p + k])
            var value = rhs[i]
            for _ in range(2):  # small-loop(Gram-Schmidt, twice)
                for j in range(i):  # small-loop(the rows before)
                    var c = _dot(self.q1, i * p, self.q1, j * p, p)
                    value -= mul(c, level[j])
                    for k in range(p):  # small-loop(coefficients)
                        self.q1[i * p + k] -= mul(c, self.q1[j * p + k])
            var length = sqrtd(_dot(self.q1, i * p, self.q1, i * p, p))
            if not (length > mul(1.0e-10, sqrtd(size))) or size == 0.0:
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
            var root = sqrtd(longest)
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

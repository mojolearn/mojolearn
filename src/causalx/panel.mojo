# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PANELS: the same units seen at several times (lane w1363, 2026-12-31). Least squares with an effect of every entity, of every time or
of both, and what is built on it: the event study and the two by two difference in differences.

THE EFFECTS. The effect of one kind (the entities', or the times' where they are alone) is taken out by leaving each group's own mean
out of every column. The times beside the entities are columns of 0 and 1, one a time but the first, with their entity means taken
out like any other: so a panel that misses rows is fitted exactly, and nothing is iterated. What is left is least squares on the
factors of causalx/steps.mojo, whose first columns are the caller's.

COVARIANCE of beta - beta_0 = P' U'e as causalx/iv.mojo's: unadjusted, robust, by clusters, or by the entities and the times at once
(Cameron, Gelbach and Miller 2011: the two added, less the one of their pairs).

THE EVENT STUDY. A row's relative time is its time less the time its entity was treated first. Each relative time but the reference
is a column of 0 and 1, which the rows of entities never treated have no 1 in. The test that the coefficients before the treatment
are all 0 is Wald's: b' V^-1 b.

THE HOST reads counts, the ends of the relative times, and a few numbers a coefficient. CARE: once a fit; no loop over rows. State:
none. Unsafe memory operations: none."""
from std.math import isfinite
from core.tails64 import chi2_sf, nan64
from causalx.groups import CxGroups, cx_back_to_rows, cx_counts, cx_groups, cx_sums
from causalx.iv import IV_CLUSTERED, IV_UNADJUSTED, cx_f_sf, cx_pvalues
from causalx.steps import (
    cx_basis, cx_errors, cx_field, cx_number, cx_numbers, cx_ones, cx_outside, cx_product, cx_ratio, cx_refused, cx_solved, cx_spread,
    cx_squares, cx_whole, cx_wholes,
)
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_rows
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_matrix as cx_matrix, dm_words as cx_words
from x_decomp.cells import OP_SQRT
from x_decomp.linalg_ops_kit_run import (
    F32_INDEX_MAX, LinKit, OP_ABS, OP_ADD, OP_ADDS, OP_DIV, OP_MUL, OP_SCALE, OP_SELECT, OP_SUB,
)


struct PanelAsk(Copyable, Movable):
    var who: String
    var entity_effects: Bool
    var time_effects: Bool
    var cov: Int
    var cluster_entity: Bool
    var cluster_time: Bool
    var debiased: Bool
    var group_debias: Bool
    var auto_df: Bool
    var count_effects: Bool

    def __init__(out self, var who: String):
        self.who = who^
        self.entity_effects = True
        self.time_effects = True
        self.cov = IV_UNADJUSTED
        self.cluster_entity = False
        self.cluster_time = False
        self.debiased = True
        self.group_debias = False
        self.auto_df = True
        self.count_effects = True


struct PanelMade(Movable):
    """params (k, 1), cov (k, k), errors and tstats (1, k), resids (n, 1) in the caller's order."""
    var params: Int
    var cov: Int
    var errors: Int
    var tstats: Int
    var resids: Int
    var s2: Float64
    var rsquared: Float64
    var df_resid: Int
    var entities: Int
    var times: Int

    def __init__(out self):
        self.params = -1
        self.cov = -1
        self.errors = -1
        self.tstats = -1
        self.resids = -1
        self.s2 = nan64()
        self.rsquared = nan64()
        self.df_resid = 0
        self.entities = 0
        self.times = 0


def cx_indicators(mut kit: LinKit, values: Int, names: Int) raises -> Int:
    """(n, c): 1 where the whole number values (n, 1) is names (1, c)'s, else 0."""
    var wide = kit.ew(OP_MUL, cx_ones(kit, kit.r(values), kit.c(names)), values)
    var apart = kit.ew(OP_ABS, kit.ew(OP_SUB, wide, names))
    return kit.ew(OP_SELECT, apart, kit.constant(Float32(0.0)), kit.constant(Float32(1.0)), scalar=0.5)


def cx_counting(mut kit: LinKit, first: Int, count: Int) raises -> Int:
    """The whole numbers first, first + 1, .. as a row."""
    var row = kit.zeros(1, count)
    var p = kit.ptr(row)
    for j in range(count):  # small-loop(one a column)
        p[unsafe_offset=j] = Float32(first + j)
    return row


def _within[DEVICE: Bool](mut kit: LinKit, g: CxGroups, x: Int, root: Int, mut held: List[Planar]) raises -> Int:
    """x, whose rows stand in the groups' order and are scaled by `root` (-1: by nothing), less each group's (weighted) mean."""
    var sums: Int
    var size: Int
    if root < 0:
        sums = cx_sums[DEVICE](kit, g, x, held)
        size = cx_counts(kit, g)
    else:
        sums = cx_sums[DEVICE](kit, g, kit.ew(OP_MUL, x, root), held)
        size = cx_sums[DEVICE](kit, g, kit.ew(OP_MUL, root, root), held)
    var means = kit.take_rows(kit.ew(OP_DIV, sums, size), g.codes)
    return kit.ew(OP_SUB, x, means if root < 0 else kit.ew(OP_MUL, means, root))


def _clustered[DEVICE: Bool](mut kit: LinKit, parts: Int, ids: Int, debias: Bool, who: String, mut held: List[Planar]) raises -> Int:
    """The covariance of the parts summed by the numbers `ids` of their rows."""
    var g = cx_groups[DEVICE](kit, ids, held)
    if g.count < 2:
        raise cx_refused(who, "the clusters are one cluster: two or more are needed")
    var sums = cx_sums[DEVICE](kit, g, kit.take_rows(parts, g.order), held)
    return cx_product(kit, sums, Float64(g.count) / Float64(g.count - 1) if debias else 1.0)


def panel_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y_in: Int, x_in: Int, entity: Int, time: Int, weights: Int, clusters: Int,
                            ask: PanelAsk, mut held: List[Planar]) raises -> PanelMade:
    """The fit of the module note. y_in (n, 1), x_in (n, k); the numbers of the entities, the times and the clusters (n, 1), the last
    and the weights -1 where they are not given."""
    var who = ask.who
    var made = PanelMade()
    var n = kit.r(y_in)
    var k = kit.c(x_in)
    var absorbing = ask.entity_effects or ask.time_effects
    # the rows in the order of the groups whose means are taken out
    var main = CxGroups(-1, -1, -1, 0, n)
    var y = y_in
    var x = x_in
    var root = -1
    if weights >= 0:
        var least = -Float64(kit.max_word(kit.ew(OP_SCALE, weights, scalar=-1.0)))
        if not (least > 0.0):
            raise cx_refused(who, "weights must be positive, got " + String(least))
        var mean = Float64(kit.total_word(weights)) / Float64(n)
        root = kit.ew(OP_SQRT, kit.ew(OP_SCALE, weights, scalar=1.0 / mean))
        y = kit.ew(OP_MUL, y, root)
        x = kit.ew(OP_MUL, x, root)
    var entities = entity
    var times = time
    var by = clusters
    if absorbing:
        main = cx_groups[DEVICE](kit, entity if ask.entity_effects else time, held)
        y = kit.take_rows(y, main.order)
        x = kit.take_rows(x, main.order)
        entities = kit.take_rows(entity, main.order) if entity >= 0 else -1
        times = kit.take_rows(time, main.order) if time >= 0 else -1
        by = kit.take_rows(clusters, main.order) if clusters >= 0 else -1
        if root >= 0:
            root = kit.take_rows(root, main.order)
    var effects = 0
    var all = x
    if ask.entity_effects:
        made.entities = main.count
        effects = main.count
    if ask.time_effects and not ask.entity_effects:
        made.times = main.count
        effects = main.count
    if ask.time_effects and ask.entity_effects:
        var g = cx_groups[DEVICE](kit, times, held)
        made.times = g.count
        if g.count > 1:
            effects += g.count - 1
            var codes = cx_back_to_rows(kit, g, g.codes)
            var columns = cx_indicators(kit, codes, cx_counting(kit, 1, g.count - 1))
            all = kit.hstack2(x, columns if root < 0 else kit.ew(OP_MUL, columns, root))
    made.df_resid = n - k - effects
    if made.df_resid < 1:
        raise cx_refused(who, String(n) + " rows are too few for " + String(k) + " columns and " + String(effects) + " effects")
    if absorbing:
        all = _within[DEVICE](kit, main, all, root, held)
        y = _within[DEVICE](kit, main, y, root, held)
    var f = cx_basis[DEVICE](a, kit, all, who, String("exog, beside the effects,") if absorbing else String("exog"), held)
    var back = mx_rows(kit, f.back, 0, k)
    var seen = kit.mm(f.u, y, ta=True)
    made.params = kit.mm(back, seen)
    var resid = cx_outside(kit, y, f.u)
    var rest = y  # (what R^2 is measured against: the effects of the times are no part of what exog explains)
    if kit.c(all) > k:
        var own = cx_basis[DEVICE](a, kit, mx_cols(kit, KitPair(all, -1), k, kit.c(all)).re, who, String("the time effects"), held)
        rest = cx_outside(kit, y, own.u)
    var sums = kit.words_of([kit._sum(cx_squares(kit, resid), False), kit._sum(cx_squares(kit, rest), False)])
    made.rsquared = 1.0 - cx_ratio(Float64(sums[0]), Float64(sums[1]))
    var counted = ask.count_effects
    if ask.auto_df:
        # (an effect inside each cluster costs the clustered covariance no degree of freedom)
        var inside = ask.cov == IV_CLUSTERED and ((ask.cluster_entity and ask.entity_effects and not ask.time_effects)
            or (ask.cluster_time and ask.time_effects and not ask.entity_effects))
        counted = not inside
    var freedom = Float64(n)
    if ask.debiased:
        freedom = Float64(n - k - (effects if counted else 0))
    made.s2 = Float64(sums[0]) / freedom
    if ask.cov == IV_UNADJUSTED:
        made.cov = kit.ew(OP_SCALE, kit.mm(back, back, tb=True), scalar=made.s2)
    else:
        var parts = cx_spread(kit, f.u, resid, kit.transpose(back))
        var v: Int
        if ask.cov != IV_CLUSTERED:
            v = cx_product(kit, parts, 1.0)
        elif ask.cluster_entity and ask.cluster_time:
            var one = cx_groups[DEVICE](kit, entities, held)
            var two = cx_groups[DEVICE](kit, times, held)
            if one.count > F32_INDEX_MAX // two.count:
                raise cx_refused(who, "there are 2^24 or more pairs of an entity and a time: cluster by one of them")
            var pair = kit.ew(OP_ADD, kit.ew(OP_SCALE, cx_back_to_rows(kit, one, one.codes), scalar=Float64(two.count)),
                              cx_back_to_rows(kit, two, two.codes))
            var first = _clustered[DEVICE](kit, parts, entities, ask.group_debias, who, held)
            var second = _clustered[DEVICE](kit, parts, times, ask.group_debias, who, held)
            var both = _clustered[DEVICE](kit, parts, pair, ask.group_debias, who, held)
            v = kit.ew(OP_SUB, kit.ew(OP_ADD, first, second), both)
        else:
            var ids = entities if ask.cluster_entity else (times if ask.cluster_time else by)
            if ids < 0:
                raise cx_refused(who, "a clustered covariance needs clusters, cluster_entity or cluster_time")
            v = _clustered[DEVICE](kit, parts, ids, ask.group_debias, who, held)
        made.cov = kit.ew(OP_SCALE, v, scalar=Float64(n) / freedom)
    made.errors = cx_errors(kit, made.cov)
    made.tstats = kit.ew(OP_DIV, kit.reshape(made.params, 1, k), made.errors)
    made.resids = resid if root < 0 else kit.ew(OP_DIV, resid, root)
    if absorbing:
        made.resids = cx_back_to_rows(kit, main, made.resids)
    return made^


def demeaned[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x_in: Int, entity: Int, time: Int, who: String, mut held: List[Planar]) raises -> Int:
    """x_in (n, k) less the effects of the entities, of the times, or of both (-1: not that kind), in the caller's order: what
    `panel_fit` explains and is explained by. A projection: done twice it changes nothing."""
    var main = cx_groups[DEVICE](kit, entity if entity >= 0 else time, held)
    var x = _within[DEVICE](kit, main, kit.take_rows(x_in, main.order), -1, held)
    if entity >= 0 and time >= 0:
        var g = cx_groups[DEVICE](kit, kit.take_rows(time, main.order), held)
        if g.count > 1:
            var codes = cx_back_to_rows(kit, g, g.codes)
            var columns = cx_indicators(kit, codes, cx_counting(kit, 1, g.count - 1))
            var own = cx_basis[DEVICE](a, kit, _within[DEVICE](kit, main, columns, -1, held), who, String("the time effects"), held)
            x = cx_outside(kit, x, own.u)
    return cx_back_to_rows(kit, main, x)


def panel_answers(a: MxIntPtr, mut kit: LinKit, made: PanelMade, n: Int, debiased: Bool) raises:
    """The fields every fit of this file has."""
    var k = kit.r(made.params)
    cx_field(a, kit, String("params"), [k], made.params)
    cx_field(a, kit, String("cov"), [k, k], made.cov)
    cx_field(a, kit, String("std_errors"), [k], made.errors)
    cx_field(a, kit, String("tstats"), [k], made.tstats)
    cx_numbers(a, String("pvalues"), [k], cx_pvalues(cx_words(kit, made.tstats), made.df_resid, debiased))
    cx_field(a, kit, String("resids"), [n], made.resids)
    cx_number(a, String("s2"), made.s2)
    cx_number(a, String("rsquared"), made.rsquared)
    cx_whole(a, String("df_resid"), made.df_resid)


# ---------------------------------------------------------------- the event study


struct EventMade(Movable):
    var fit: PanelMade
    var relative: List[Int64]
    var leads: Int
    var stat: Float64
    var pvalue: Float64

    def __init__(out self, var fit: PanelMade, var relative: List[Int64]):
        self.fit = fit^
        self.relative = relative^
        self.leads = 0
        self.stat = nan64()
        self.pvalue = nan64()


def event_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y: Int, entity: Int, time: Int, cohort: Int, weights: Int, clusters: Int,
                            leads: Int, lags: Int, reference: Int, never: Float64, ask: PanelAsk, mut held: List[Planar]) raises -> EventMade:
    """The event study of the module note. leads, lags: how many relative times before and after the treatment have a column of their
    own, the last of them for all beyond it too; -1: every one there is."""
    var who = ask.who
    var n = kit.r(y)
    var apart = kit.ew(OP_ABS, kit.ew(OP_ADDS, cohort, scalar=-never))
    var treated = kit.ew(OP_SELECT, apart, kit.constant(Float32(1.0)), kit.constant(Float32(0.0)), scalar=0.0)
    var relative = kit.ew(OP_SUB, time, cohort)
    # the ends of the relative times of the treated rows; the others are put at the reference, which is always there
    var away = kit.ew(OP_SELECT, treated, relative, kit.constant(Float32(reference)), scalar=0.5)
    var ends = kit.words_of([kit.max_of(away), kit.max_of(kit.ew(OP_SCALE, away, scalar=-1.0)), kit.max_of(treated)])
    if ends[2] == Float32(0.0):
        raise cx_refused(who, "no row of cohort names a time of treatment")
    var high = Int(ends[0])
    var low = -Int(ends[1])
    if lags >= 0:
        high = min(high, lags)
    if leads >= 0:
        low = max(low, -leads)
    if reference < low or reference > high:
        raise cx_refused(who, "reference = " + String(reference) + " is not among the relative times " + String(low) + " to " + String(high))
    if high - low < 1:
        raise cx_refused(who, "there is one relative time alone: two or more are needed")
    if high - low >= n:
        raise cx_refused(who, "the relative times " + String(low) + " to " + String(high) + " are more than the rows")
    # held between the two ends (x > s ? y : z, twice)
    away = kit.ew(OP_SELECT, away, kit.constant(Float32(high)), away, scalar=Float64(high))
    var turned = kit.ew(OP_SCALE, away, scalar=-1.0)
    away = kit.ew(OP_SELECT, turned, kit.constant(Float32(low)), away, scalar=Float64(-low))
    # the relative times that some treated row has: one that none has is no column
    var width = high - low + 1
    var whole = kit.ew(OP_MUL, cx_indicators(kit, away, cx_counting(kit, low, width)), treated)
    var seen = cx_words(kit, kit._sum(whole, True))
    if seen[reference - low] == Float32(0.0):
        raise cx_refused(who, "no treated row has the relative time reference = " + String(reference))
    var names = List[Int64]()
    var places = List[Float32]()
    var before = 0
    for j in range(width):  # small-loop(the relative times)
        var r = low + j
        if r != reference and seen[j] > Float32(0.0):
            names.append(Int64(r))
            places.append(Float32(j))
            if r < 0:
                before += 1
    var c = len(names)
    if c == 0:
        raise cx_refused(who, "no treated row has a relative time beside the reference")
    var columns = kit.take_cols_m(whole, cx_matrix(kit, places, 1, c), c)
    var fit = panel_fit[DEVICE](a, kit, y, columns, entity, time, weights, clusters, ask, held)
    var made = EventMade(fit^, names^)
    made.leads = before
    if before > 0:
        var b = mx_rows(kit, made.fit.params, 0, before)
        var v = mx_cols(kit, KitPair(mx_rows(kit, made.fit.cov, 0, before), -1), 0, before).re
        var solved = cx_solved(kit, v, b, who, String("the covariance of the coefficients before the treatment is singular: there are "
            + "fewer clusters than such coefficients"))
        made.stat = Float64(kit.total_word(kit.mm(b, solved, ta=True)))
        if ask.debiased:
            made.pvalue = cx_f_sf(made.stat / Float64(before), Float64(before), Float64(made.fit.df_resid))
        elif isfinite(made.stat):
            made.pvalue = chi2_sf(made.stat, before)
    return made^


def event_answers(a: MxIntPtr, mut kit: LinKit, made: EventMade, n: Int, debiased: Bool) raises:
    panel_answers(a, kit, made.fit, n, debiased)
    cx_wholes(a, String("relative_times"), [len(made.relative)], made.relative)
    cx_number(a, String("pretrend_stat"), made.stat)
    cx_number(a, String("pretrend_pvalue"), made.pvalue)
    cx_whole(a, String("pretrend_df"), made.leads)

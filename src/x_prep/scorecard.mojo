# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Credit-scorecard and inference statistics as bodies (lane scorecard-1, 2026-11-29): the optimal WoE binning of a
binary target, the WoE / event-rate / index transform, the scorecard points and scores, the population and
characteristic stability indices, the two-sample Kolmogorov-Smirnov test (and the scorecard KS of a score against a
binary target), and the statsmodels-style inference of a fitted logistic regression.

References (semantics only; nothing is imported): optbinning 0.19 `OptimalBinning` (prebinning, the binning table:
count, non-event, event, event rate, WoE = ln(%non-event / %event), IV, JS; the constraints min_bin_size,
max_bin_size, min_n_bins, max_n_bins, monotonic_trend, min_event_rate_diff, min_bin_n_event, min_bin_n_nonevent,
special codes, the missing bin, cat_cutoff) and `Scorecard` (pdo_odds and min_max scaling, intercept_based,
reverse_scorecard, rounding); scorecardpy `woebin` / `perf_psi` / `perf_eva`; scipy 1.14 `stats.ks_2samp`;
statsmodels 0.14 `Logit` results (bse, tvalues, pvalues, conf_int, llf, llnull, llr, llr_pvalue, prsquared, aic, bic,
HC0 / HC1 sandwich).

ONE SOURCE FOR EVERY COLUMN. Every function here is a body: typed values in, no launch, no allocation, no Python. The
device column (x_prep/scorecard_device.mojo) runs one thread per unit and the CPU column
(x_prep/host/scorecard_host.mojo) the same units over the host cores, so the words are the same on every column by
construction. Every loop inside a unit runs in ascending index order and that order is the fold order. Every add,
multiply, divide, square root, exp and log goes through the prep lane's portable forms (x_prep/prims.mojo); every
integer count becomes a float32 through `_f32` (x_prep/markers.mojo); sorting is the heapsort below over a total order
of integer keys, so it has one answer.

THE OPTIMAL BINNING. optbinning solves the merge of prebins with a MIP / CP solver; here it is an EXACT dynamic
programme over the prebins (no solver dependency). The objective (total IV of the regular bins) is a sum over
contiguous groups of prebins, and every constraint is either a property of one group (its record, event and
non-event counts) or of two consecutive groups (the trend and min_event_rate_diff on their event rates), plus the
number of groups. So the best value with g groups whose last group is prebins [a, b] (in trend phase ph) is the
group's IV plus the best value with g - 1 groups ending at a - 1 whose last group may precede it: the recurrence
visits every partition once and its maximum is the optimum over all contiguous partitions of the prebins that
satisfy the constraints. Limits, stated: (1) optimality is relative to the prebins, as in optbinning; (2) the IV is
float32 through the portable forms, and two partitions whose float32 totals are equal are separated by the first in
the recurrence's order (fewer groups first, then the lower last-group start, then phase 0). max_pvalue (lane w777) is
optbinning's test between bins, the two-sample z test of their event rates: two bins whose p-value is above it may
not both be in the binning. Of consecutive bins (`max_pvalue_policy='consecutive'`) it is one more condition of the
recurrence's step. Of all pairs ('all') it is no property of consecutive groups, so the recurrence's table becomes the
bound of an exact search: the partitions are walked from their last group back (`_dp_all`), a branch left when its
IV so far plus the table's best for the prebins before it does not exceed the best partition found. The answer is
the optimum (status OPTIMAL). The work can grow with the number of partitions when many pairs fail the test, so the
walk of one trend takes at most SC_ALL_VISITS turns; one that needs more returns the best binning it found, with
optbinning's status FEASIBLE (UNKNOWN when it found none); (3) "peak" and "valley"
admit the monotone sequences as their limiting case; "auto" is the best of ascending, descending, peak and valley
(optbinning's "auto" uses a trained heuristic; "auto_asc_desc" is the best of ascending and descending, as
optbinning's); (4) the state table is max_n_bins x max_n_prebins^2 x 2 words per feature.
"""
from std.memory import bitcast
from std.math import nan
from checks.numerics import ftz, portable_log1pf, identical_ndtri
from x_prep.common import key, canon
from x_prep.prims import add, sub, mul, div, logf, expf, sqrtf
from x_prep.prims import quantile_lerp_frac  # audit w530-t20a: the one interpolation body (sc_lerp folded onto it)
from x_prep.stats import F32_MAX
from core.tails_d64 import d_gammaincc_f32  # lanes w530-t1 / w530-t2: the one incomplete gamma (x_prep/stats.mojo gammaincc deleted)
from x_prep.markers import _f32
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dfrom_f32, dfrom_int, dto_int, dfloor, dceil_int, dge, dle, dlt, dgt,
    dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dpow, dneg, dabs, dmin,
)
from core.soft_f64 import sf64_to_f32
from core.special_dist_d64 import smirnov_sum

comptime ScF = MutPointer[Float32, MutAnyOrigin]
comptime ScI = MutPointer[Int32, MutAnyOrigin]
comptime ScU = MutPointer[UInt64, MutAnyOrigin]

comptime SC_PREBIN_CART = 0
comptime SC_PREBIN_QUANTILE = 1
comptime SC_PREBIN_UNIFORM = 2

comptime SC_TREND_NONE = 0
comptime SC_TREND_ASCENDING = 1
comptime SC_TREND_DESCENDING = 2
comptime SC_TREND_PEAK = 3
comptime SC_TREND_VALLEY = 4
comptime SC_TREND_AUTO = 5
comptime SC_TREND_AUTO_ASC_DESC = 6

comptime SC_KIND_NUMERIC = 0
comptime SC_KIND_CATEGORICAL = 1

comptime SC_STATUS_OPTIMAL = 0
comptime SC_STATUS_INFEASIBLE = 1
comptime SC_STATUS_NO_VALUES = 2
# optbinning's words of a solver stopped by its limit, here SC_ALL_VISITS: a binning found, or none
comptime SC_STATUS_FEASIBLE = 3
comptime SC_STATUS_UNKNOWN = 4
#: the turns of one trend's `_dp_all` (max_pvalue_policy 'all'). A turn reads at most 2 max_n_prebins states of the
#: table, so a feature's unit is bounded whatever the data; the count is of steps, never of time, so every column
#: stops at the same one
comptime SC_ALL_VISITS = 1 << 20

# the binning plan words (q, Int32): the request's integers of SC_OP_BIN_FIT (x_prep/scorecard_table.mojo)
comptime SCQ_N = 0
comptime SCQ_D = 1
comptime SCQ_S = 2
comptime SCQ_METHOD = 3
comptime SCQ_M = 4
comptime SCQ_MIN_PREBIN = 5
comptime SCQ_MIN_BIN = 6
comptime SCQ_MAX_BIN = 7
comptime SCQ_MIN_NB = 8
comptime SCQ_MAX_NB = 9
comptime SCQ_TREND = 10
comptime SCQ_MIN_EV = 11
comptime SCQ_MIN_NEV = 12
comptime SCQ_CAT_MIN = 13
comptime SCQ_HAS_CAT = 14
comptime SCQ_MAX_EV = 15
comptime SCQ_MAX_NEV = 16
comptime SCQ_WORDS = 17
# the plan's float words (qf): min_event_rate_diff, max_pvalue's critical z squared (0: None), 1 for the policy 'all'
comptime SCQF_WORDS = 3

# the per-feature integer outputs (header words, then 3 words per table row: count, event, non-event)
comptime SCO_NBINS = 0
comptime SCO_NSPLITS = 1
comptime SCO_STATUS = 2
comptime SCO_TREND = 3
comptime SCO_NCAT = 4
comptime SCO_NVALID = 5
comptime SCO_NPREBINS = 6
comptime SCO_EVENTS = 7
comptime SCO_HEAD = 8
# the per-feature float outputs (header words, then the splits, then 4 words per table row: event rate, WoE, IV, JS)
comptime SCF_IV = 0
comptime SCF_JS = 1
comptime SCF_HEAD = 4

comptime SC_LN2 = Float32(0.6931472)
comptime SC_PI = Float32(3.1415927)
comptime SC_KS_AUTO_MAX_N = 10000
comptime SC_LOGIT_CHUNK = 1024


# ---------------------------------------------------------------- layouts (shared by the door and both columns)


@always_inline
def sc_rows(max_nb: Int) -> Int:
    """Rows of a feature's binning table: max_n_bins regular rows, then special, missing, others."""
    return max_nb + 3


@always_inline
def sc_oi_stride(max_nb: Int) -> Int:
    return SCO_HEAD + 3 * sc_rows(max_nb)


@always_inline
def sc_of_stride(max_nb: Int) -> Int:
    return SCF_HEAD + max_nb + 4 * sc_rows(max_nb)


@always_inline
def sc_dp_words(max_nb: Int, m_max: Int) -> Int:
    return max_nb * m_max * m_max * 2


@always_inline
def sc_wi_stride(n: Int, max_nb: Int, m_max: Int, has_cat: Int) -> Int:
    """Integer scratch words per feature: atom counts T and E (n each), the categorical order (n when any feature is
    categorical), the prebins (T, E, start, prefix T, prefix E, flags, leaves lo / hi / cut), two group lists,
    `_dp_all`'s three lists of a level and the recurrence's back pointers."""
    var cat_words = n if has_cat != 0 else 0
    return 2 * n + cat_words + 9 * (m_max + 2) + 5 * (max_nb + 1) + sc_dp_words(max_nb, m_max)


@always_inline
def sc_wf_stride(n: Int, max_nb: Int, m_max: Int) -> Int:
    """Float scratch words per feature: the atom values (n), the prebin cut values, the leaf improvements,
    `_dp_all`'s two lists of a level and the recurrence's values."""
    return n + 2 * (m_max + 2) + 2 * (max_nb + 1) + sc_dp_words(max_nb, m_max)


# ---------------------------------------------------------------- small helpers


@always_inline
def sc_key_value(k: UInt32) -> Float32:
    """The float32 word of a (non-NaN) `key`: the inverse of x_prep/common.mojo `key`."""
    if (k & UInt32(0x80000000)) != UInt32(0):
        return bitcast[DType.float32](k & UInt32(0x7FFFFFFF))
    return bitcast[DType.float32](~k)


@always_inline
def _sift_u64(u: ScU, base: Int, start: Int, n: Int):
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= n:
            return
        if child + 1 < n and u[base + child] < u[base + child + 1]:
            child += 1
        if u[base + root] < u[base + child]:
            var tmp = u[base + root]
            u[base + root] = u[base + child]
            u[base + child] = tmp
            root = child
        else:
            return


@always_inline
def sc_heap_sort_u64(u: ScU, base: Int, n: Int):
    """In-place heapsort of u[base : base + n] ascending (integer keys: one order, one answer)."""
    if n < 2:
        return
    var start = n // 2 - 1
    while start >= 0:
        _sift_u64(u, base, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        var tmp = u[base]
        u[base] = u[base + end]
        u[base + end] = tmp
        _sift_u64(u, base, 0, end)
        end -= 1


# audit w530-t20a: `sc_lerp` (numpy's `_lerp`, a second copy of the interpolation) deleted; its two callers call
# x_prep/prims.mojo quantile_lerp_frac, the one body, which runs the same statements (git history keeps the copy).


@always_inline
def sc_round_half_even(x: Float32) -> Float32:
    """numpy.round(x) of a float32 below 2^23 in magnitude (points): to the nearest integer, a half to even."""
    if not (abs(x) < Float32(8388608.0)):
        return x
    var ti = x.cast[DType.int32]()
    var t = ti.cast[DType.float32]()
    var fr = sub(x, t)
    if x >= Float32(0):
        if fr > Float32(0.5) or (fr == Float32(0.5) and (ti & 1) != 0):
            return add(t, Float32(1))
        return t
    if fr < Float32(-0.5) or (fr == Float32(-0.5) and (ti & 1) != 0):
        return sub(t, Float32(1))
    return t


@fieldwise_init
struct ScStats(Copyable, Movable):
    """One binning-table row's floats."""
    var er: Float32
    var woe: Float32
    var iv: Float32
    var js: Float32


@always_inline
def sc_row_stats(e: Int, t: Int, e_tot: Int, ne_tot: Int) -> ScStats:
    """event rate E / T; WoE = ln(%non-event / %event); IV = (%ne - %e) WoE; JS the Jensen-Shannon term
    1/2 (p ln(p / m) + q ln(q / m)), m = (p + q) / 2. optbinning 1.1.0 binning/binning_statistics.py:1140-1153
    computes all four only for a row with both events and non-events (`mask`): a pure row has event rate, WoE, IV
    and JS 0 (api-gaps-tab: the event rate and JS of a pure row were computed)."""
    var ne = t - e
    var er = Float32(0)
    var pe = div(_f32(e), _f32(max(e_tot, 1)))
    var pn = div(_f32(ne), _f32(max(ne_tot, 1)))
    var woe = Float32(0)
    var iv = Float32(0)
    var js = Float32(0)
    if e > 0 and ne > 0:
        er = div(_f32(e), _f32(t))
        woe = logf(div(pn, pe))
        iv = mul(sub(pn, pe), woe)
    var mid = mul(Float32(0.5), add(pn, pe))
    if e > 0 and ne > 0 and mid > Float32(0):
        var acc = Float32(0)
        if pn > Float32(0):
            acc = add(acc, mul(pn, logf(div(pn, mid))))
        if pe > Float32(0):
            acc = add(acc, mul(pe, logf(div(pe, mid))))
        js = mul(Float32(0.5), acc)
    return ScStats(er, woe, iv, js)


# ---------------------------------------------------------------- the binning fit (one unit per feature)


@fieldwise_init
struct ScPlan(Copyable, Movable):
    var n: Int
    var d: Int
    var s: Int
    var method: Int
    var m_max: Int
    var min_prebin: Int
    var min_bin: Int
    var max_bin: Int
    var min_nb: Int
    var max_nb: Int
    var trend: Int
    var min_ev: Int
    var min_nev: Int
    var cat_min: Int
    var has_cat: Int
    var max_ev: Int
    var max_nev: Int
    var diff: Float32
    var z2: Float32  # max_pvalue's critical z squared (0: no test)
    var all_pairs: Bool  # max_pvalue_policy 'all'


@always_inline
def sc_plan(q: ScI, qf: ScF) -> ScPlan:
    return ScPlan(Int(q[SCQ_N]), Int(q[SCQ_D]), Int(q[SCQ_S]), Int(q[SCQ_METHOD]), Int(q[SCQ_M]),
                  Int(q[SCQ_MIN_PREBIN]), Int(q[SCQ_MIN_BIN]), Int(q[SCQ_MAX_BIN]), Int(q[SCQ_MIN_NB]),
                  Int(q[SCQ_MAX_NB]), Int(q[SCQ_TREND]), Int(q[SCQ_MIN_EV]), Int(q[SCQ_MIN_NEV]),
                  Int(q[SCQ_CAT_MIN]), Int(q[SCQ_HAS_CAT]), Int(q[SCQ_MAX_EV]), Int(q[SCQ_MAX_NEV]), qf[0],
                  qf[1], qf[2] != Float32(0))


@fieldwise_init
struct ScCut(Copyable, Movable):
    var cut: Int
    var imp: Float32


@always_inline
def _pos_atom(p: Int, ordp: ScI, cat: Bool) -> Int:
    if cat:
        return Int(ordp[p])
    return p


@always_inline
def _gini_n(e: Int, t: Int) -> Float32:
    """t times the Gini impurity of a node, halved: e (t - e) / t."""
    if t <= 0:
        return Float32(0)
    return div(mul(_f32(e), _f32(t - e)), _f32(t))


@always_inline
def _cart_best(lo: Int, hi: Int, msl: Int, at: ScI, ae: ScI, ordp: ScI, cat: Bool) -> ScCut:
    """scikit-learn's best split of one node over positions [lo, hi) (one feature, Gini, min_samples_leaf msl):
    the cut c (left [lo, c)) minimizing the children's weighted impurity, the first one on a tie; -1 when the node
    is pure, too small, or no cut leaves msl records on both sides. The improvement is the node's weighted impurity
    minus the children's (the best-first priority, up to the constant 2 / n)."""
    var nt = 0
    var ne_ = 0
    for p in range(lo, hi):
        var a = _pos_atom(p, ordp, cat)
        nt += Int(at[a])
        ne_ += Int(ae[a])
    if nt < 2 * msl or ne_ == 0 or ne_ == nt or hi - lo < 2:
        return ScCut(-1, Float32(0))
    var best = -1
    var bscore = F32_MAX
    var lt = 0
    var le = 0
    for c in range(lo + 1, hi):
        var a = _pos_atom(c - 1, ordp, cat)
        lt += Int(at[a])
        le += Int(ae[a])
        if lt < msl:
            continue
        if nt - lt < msl:
            break
        var score = add(_gini_n(le, lt), _gini_n(ne_ - le, nt - lt))
        if score < bscore:
            bscore = score
            best = c
    if best < 0:
        return ScCut(-1, Float32(0))
    return ScCut(best, sub(_gini_n(ne_, nt), bscore))


@always_inline
def _mid(a: Float32, b: Float32) -> Float32:
    """The threshold between two consecutive distinct values a < b: their midpoint, b when it rounds to a, so a
    value equal to a goes left and one equal to b goes right."""
    var m = add(mul(Float32(0.5), a), mul(Float32(0.5), b))
    if not (m > a):
        return b
    return m


@always_inline
def _group_ok(a: Int, b: Int, ct: ScI, ce: ScI, plan: ScPlan) -> Bool:
    var t = Int(ct[b + 1]) - Int(ct[a])
    var e = Int(ce[b + 1]) - Int(ce[a])
    if t < plan.min_bin or (plan.max_bin > 0 and t > plan.max_bin):
        return False
    if (plan.max_ev > 0 and e > plan.max_ev) or (plan.max_nev > 0 and t - e > plan.max_nev):
        return False
    return e >= plan.min_ev and t - e >= plan.min_nev and e > 0 and e < t


@always_inline
def _group_er(a: Int, b: Int, ct: ScI, ce: ScI) -> Float32:
    var t = Int(ct[b + 1]) - Int(ct[a])
    var e = Int(ce[b + 1]) - Int(ce[a])
    return div(_f32(e), _f32(t))


@always_inline
def _allowed(trend: Int, ph2: Int, ph: Int, er_a: Float32, er_c: Float32, diff: Float32) -> Bool:
    """May group C (event rate er_c, phase ph) follow group A (er_a, phase ph2)?"""
    var up = sub(er_c, er_a)
    var down = sub(er_a, er_c)
    if trend == SC_TREND_ASCENDING:
        return up >= diff
    if trend == SC_TREND_DESCENDING:
        return down >= diff
    if trend == SC_TREND_PEAK:
        if ph == 0:
            return ph2 == 0 and up >= diff
        return down >= diff
    if trend == SC_TREND_VALLEY:
        if ph == 0:
            return ph2 == 0 and down >= diff
        return up >= diff
    # no trend: only the minimum event-rate difference
    return diff <= Float32(0) or abs(up) >= diff


@always_inline
def _apart(a: Int, b: Int, c: Int, d: Int, ct: ScI, ce: ScI, z2: Float32) -> Bool:
    """Do groups [a, b] and [c, d] pass optbinning's test of two proportions? z = (p1 - p2) / sqrt(p (1 - p)
    (1 / n1 + 1 / n2)), p the event rate of both together, apart when z^2 >= z2. (Each group holds an event and a
    non-event: `_group_ok`, so the variance is positive.)"""
    var n1 = Int(ct[b + 1]) - Int(ct[a])
    var e1 = Int(ce[b + 1]) - Int(ce[a])
    var n2 = Int(ct[d + 1]) - Int(ct[c])
    var e2 = Int(ce[d + 1]) - Int(ce[c])
    var gap = sub(div(_f32(e1), _f32(n1)), div(_f32(e2), _f32(n2)))
    var p = div(_f32(e1 + e2), _f32(n1 + n2))
    var var_ = mul(mul(p, sub(Float32(1), p)), add(div(Float32(1), _f32(n1)), div(Float32(1), _f32(n2))))
    return div(mul(gap, gap), var_) >= z2


@fieldwise_init
struct ScDp(Copyable, Movable):
    var found: Bool
    var value: Float32
    var groups: Int
    var whole: Bool  # every partition was visited or ruled out (False: `_dp_all` met SC_ALL_VISITS)


@always_inline
def _dp_all(trend: Int, m: Int, plan: ScPlan, e_tot: Int, ne_tot: Int, ct: ScI, ce: ScI, dpv: ScF, back: ScI,
            gout: ScI, level: ScI, sums: ScF) -> ScDp:
    """max_pvalue_policy 'all' (module docstring): the best partition whose every two groups are apart, by a depth-first
    walk from the last group back over the states `_dp[True]` left in dpv / back. Level k (0: the last group) holds its
    first prebin, its phase and the next predecessor to try in `level` (three lists of max_nb + 1), and the IV of the
    groups chosen up to it and its own IV in `sums` (two lists). At most SC_ALL_VISITS turns of the walk, a step into a
    group or back out of one; past them the best partition so far is returned, `whole` False."""
    var left = SC_ALL_VISITS
    var mm = plan.m_max
    var w = plan.max_nb + 1
    var phase = level + w
    var next_ = level + 2 * w
    var own = sums + w
    var nph = 2 if (trend == SC_TREND_PEAK or trend == SC_TREND_VALLEY) else 1
    var found = False
    var best = Float32(0)
    var bg = 0
    for g in range(max(1, plan.min_nb), min(plan.max_nb, m) + 1):
        for top in range(m * nph):
            var ix = (((g - 1) * mm + top // nph) * mm + (m - 1)) * 2 + top % nph
            if Int(back[ix]) == -2 or (found and not (dpv[ix] > best)):
                continue
            var k = 0
            level[0] = Int32(top // nph)
            phase[0] = Int32(top % nph)
            next_[0] = Int32(0)
            own[0] = sc_row_stats(Int(ce[m]) - Int(ce[top // nph]), Int(ct[m]) - Int(ct[top // nph]), e_tot, ne_tot).iv
            sums[0] = own[0]
            while k >= 0:
                if left == 0:
                    return ScDp(found, best, bg, False)
                left -= 1
                if k == g - 1:
                    # a whole partition: its IV folded from the first group on, as the recurrence folds it
                    var v = own[k]
                    for r in range(k - 1, -1, -1):
                        v = add(v, own[r])
                    if not found or v > best:
                        found = True
                        best = v
                        bg = g
                        for r in range(g):
                            gout[g - 1 - r] = level[r]
                    k -= 1
                    continue
                var a = Int(level[k])
                var b = (Int(level[k - 1]) if k > 0 else m) - 1
                var er_c = _group_er(a, b, ct, ce)
                var it = Int(next_[k])
                var stepped = False
                while it < a * nph:
                    var a2 = it // nph
                    var ph2 = it % nph
                    it += 1
                    var pix = (((g - 2 - k) * mm + a2) * mm + (a - 1)) * 2 + ph2
                    if Int(back[pix]) == -2:
                        continue
                    if found and not (add(dpv[pix], sums[k]) > best):
                        continue
                    if not _allowed(trend, ph2, Int(phase[k]), _group_er(a2, a - 1, ct, ce), er_c, plan.diff):
                        continue
                    var apart = True
                    for r in range(k + 1):  # against every group chosen
                        var last = (Int(level[r - 1]) if r > 0 else m) - 1
                        if not _apart(a2, a - 1, Int(level[r]), last, ct, ce, plan.z2):
                            apart = False
                            break
                    if not apart:
                        continue
                    next_[k] = Int32(it)
                    k += 1
                    level[k] = Int32(a2)
                    phase[k] = Int32(ph2)
                    next_[k] = Int32(0)
                    own[k] = sc_row_stats(Int(ce[a]) - Int(ce[a2]), Int(ct[a]) - Int(ct[a2]), e_tot, ne_tot).iv
                    sums[k] = add(sums[k - 1], own[k])
                    stepped = True
                    break
                if not stepped:
                    k -= 1
    return ScDp(found, best, bg, True)


@always_inline
def _dp[PAIRS: Bool](trend: Int, m: Int, plan: ScPlan, e_tot: Int, ne_tot: Int, ct: ScI, ce: ScI, dpv: ScF, back: ScI,
        gout: ScI) -> ScDp:
    """The exact recurrence (module docstring) for one trend over m prebins; on success the group starts (prebin
    indices, ascending) are in gout[0 : groups]. PAIRS: two consecutive groups must also be apart by max_pvalue's test
    (a compile-time choice: a fit without it runs none of it)."""
    var mm = plan.m_max
    var g_hi = min(plan.max_nb, m)
    var nph = 2 if (trend == SC_TREND_PEAK or trend == SC_TREND_VALLEY) else 1
    for g in range(g_hi):
        for b in range(m):
            for a in range(b + 1):
                for ph in range(nph):
                    var ix = ((g * mm + a) * mm + b) * 2 + ph
                    back[ix] = Int32(-2)
                    # perf-audit-12: the cells that write nothing but the -2 above (one group: only a == 0, ph == 0;
                    # more groups: a > 0) skip the group test and its three-log statistics, which they computed
                    # and dropped (g_hi x m^2 x nph of them per trend try)
                    if (g == 0 and (a != 0 or ph != 0)) or (g > 0 and a == 0):
                        continue
                    if not _group_ok(a, b, ct, ce, plan):
                        continue
                    var t = Int(ct[b + 1]) - Int(ct[a])
                    var e = Int(ce[b + 1]) - Int(ce[a])
                    var gv = sc_row_stats(e, t, e_tot, ne_tot).iv
                    if g == 0:
                        if a == 0 and ph == 0:
                            dpv[ix] = gv
                            back[ix] = Int32(-1)
                        continue
                    if a == 0:
                        continue
                    var er_c = _group_er(a, b, ct, ce)
                    var found = False
                    var bestv = Float32(0)
                    var barg = -2
                    for a2 in range(a):
                        comptime if PAIRS:
                            if not _apart(a2, a - 1, a, b, ct, ce, plan.z2):
                                continue
                        var er_a = _group_er(a2, a - 1, ct, ce)
                        for ph2 in range(nph):
                            var pix = (((g - 1) * mm + a2) * mm + (a - 1)) * 2 + ph2
                            if Int(back[pix]) == -2:
                                continue
                            if not _allowed(trend, ph2, ph, er_a, er_c, plan.diff):
                                continue
                            var cand = add(dpv[pix], gv)
                            if not found or cand > bestv:
                                bestv = cand
                                barg = a2 * 2 + ph2
                                found = True
                    if found:
                        dpv[ix] = bestv
                        back[ix] = Int32(barg)
    var lo_g = max(1, plan.min_nb)
    var found = False
    var best = Float32(0)
    var bg = 0
    var ba = 0
    var bph = 0
    for g in range(lo_g, g_hi + 1):
        for a in range(m):
            for ph in range(nph):
                var ix = (((g - 1) * mm + a) * mm + (m - 1)) * 2 + ph
                if Int(back[ix]) == -2:
                    continue
                if not found or dpv[ix] > best:
                    best = dpv[ix]
                    bg = g
                    ba = a
                    bph = ph
                    found = True
    if not found:
        return ScDp(False, Float32(0), 0, True)
    # back from the last group to the first
    var tg = bg
    var ta = ba
    var tb = m - 1
    var tph = bph
    while True:
        gout[tg - 1] = Int32(ta)
        var ix = (((tg - 1) * mm + ta) * mm + tb) * 2 + tph
        var arg = Int(back[ix])
        if arg < 0:
            break
        tb = ta - 1
        ta = arg // 2
        tph = arg - 2 * (arg // 2)
        tg -= 1
    return ScDp(True, best, bg, True)


def sc_bin_fit_unit(j: Int, x: ScF, y: ScI, kinds: ScI, special: ScF, q: ScI, qf: ScF, u: ScU, wi: ScI, wf: ScF,
                    outi: ScI, outf: ScF, cv: ScF, cb: ScI):
    """The optimal binning of feature j (one unit): the records of column j are read once (NaN to the missing row,
    a special code to the special row, the rest as keys with their event bit), sorted, grouped into atoms (distinct
    values; for a categorical feature the categories, the rare ones to the others row and the rest in event-rate
    order), prebinned (CART best-first on Gini, the linear quantiles or the uniform grid), refined as optbinning's
    `_prebinning_refinement` (the splits beside a pure or empty prebin removed, all at once, until none is left),
    merged by the exact recurrence, and the table rows written. The host column's form: the records and their sort
    here, the rest `sc_bin_fit_sorted` (the device column forms the records and the sort across its threads,
    x_prep/scorecard_device.mojo `sc_bin_fit_device`, and calls the same body: the atoms are counts of a sorted
    multiset, so both columns hold the same words)."""
    var plan = sc_plan(q, qf)
    var n = plan.n
    var d = plan.d
    var ub = j * n
    if plan.has_cat != 0:
        # this feature's category words (every word written, so both columns return the same arrays)
        for a in range(n):
            cv[j * n + a] = Float32(0)
            cb[j * n + a] = Int32(0)
    # 1. the records of column j
    var cnt = 0
    var e_tot = 0
    var miss_t = 0
    var miss_e = 0
    var spec_t = 0
    var spec_e = 0
    for i in range(n):
        var yi = Int(y[i])
        e_tot += yi
        var v = x[i * d + j]
        if v != v:
            miss_t += 1
            miss_e += yi
            continue
        var sp = False
        for k in range(plan.s):  # small-loop(special codes: the caller's list)
            if v == special[k]:
                sp = True
                break
        if sp:
            spec_t += 1
            spec_e += yi
            continue
        u[ub + cnt] = (UInt64(key(canon(v))) << UInt64(1)) | UInt64(yi)
        cnt += 1
    # 2. sorted
    sc_heap_sort_u64(u, ub, cnt)
    sc_bin_fit_sorted(j, kinds, q, qf, u, wi, wf, outi, outf, cv, cb, cnt, e_tot, miss_t, miss_e, spec_t, spec_e)


def sc_bin_fit_sorted(j: Int, kinds: ScI, q: ScI, qf: ScF, u: ScU, wi: ScI, wf: ScF, outi: ScI, outf: ScF, cv: ScF,
                      cb: ScI, cnt: Int, e_tot: Int, miss_t: Int, miss_e: Int, spec_t: Int, spec_e: Int):
    """`sc_bin_fit_unit` from its sorted records on: u[j*n .. j*n + cnt) the non-missing, non-special records
    (key << 1 | event) ascending by key, e_tot the events of every row, the missing and special rows' counts. The
    feature's category words (cv, cb) are cleared by the caller."""
    var plan = sc_plan(q, qf)
    var n = plan.n
    var bmax = plan.max_nb
    var mm = plan.m_max
    var rows = sc_rows(bmax)
    var oi = outi + j * sc_oi_stride(bmax)
    var of_ = outf + j * sc_of_stride(bmax)
    for r in range(sc_oi_stride(bmax)):
        oi[r] = Int32(0)
    for r in range(sc_of_stride(bmax)):
        of_[r] = Float32(0)
    var cat = Int(kinds[j]) == SC_KIND_CATEGORICAL
    var ub = j * n
    var ne_tot = n - e_tot
    # 2. grouped into atoms
    var at = wi + j * sc_wi_stride(n, bmax, mm, plan.has_cat)
    var ae = at + n
    var ordp = ae + n
    var rest = ordp + (n if plan.has_cat != 0 else 0)
    var pt = rest
    var pe = pt + (mm + 2)
    var ps = pe + (mm + 2)
    var ct = ps + (mm + 2)
    var ce = ct + (mm + 2)
    var flags = ce + (mm + 2)
    var leaf_lo = flags + (mm + 2)
    var leaf_hi = leaf_lo + (mm + 2)
    var leaf_cut = leaf_hi + (mm + 2)
    var gcur = leaf_cut + (mm + 2)
    var gbest = gcur + (bmax + 1)
    var level = gbest + (bmax + 1)
    var back = level + 3 * (bmax + 1)
    var av = wf + j * sc_wf_stride(n, bmax, mm)
    var pv = av + n
    var limp = pv + (mm + 2)
    var sums = limp + (mm + 2)
    var dpv = sums + 2 * (bmax + 1)
    var na = 0
    var k0 = 0
    while k0 < cnt:
        var kk = u[ub + k0] >> UInt64(1)
        var k1 = k0
        var ev = 0
        while k1 < cnt and (u[ub + k1] >> UInt64(1)) == kk:
            ev += Int(u[ub + k1] & UInt64(1))
            k1 += 1
        av[na] = sc_key_value(UInt32(kk))
        at[na] = Int32(k1 - k0)
        ae[na] = Int32(ev)
        na += 1
        k0 = k1
    var npos = na
    var oth_t = 0
    var oth_e = 0
    if cat:
        npos = 0
        for a in range(na):
            var t = Int(at[a])
            if t < plan.cat_min:
                oth_t += t
                oth_e += Int(ae[a])
                continue
            var er = div(_f32(Int(ae[a])), _f32(t))
            u[ub + npos] = (UInt64(key(er)) << UInt64(32)) | UInt64(a)
            npos += 1
        sc_heap_sort_u64(u, ub, npos)
        for r in range(npos):
            ordp[r] = Int32(Int(u[ub + r] & UInt64(0xFFFFFFFF)))
    # 3. prebins: ps[k] the first position of prebin k (ps[m] = npos), pv[k] the split value below it (numeric)
    var m = 0
    if npos > 0:
        ps[0] = Int32(0)
        m = 1
        if cat or plan.method == SC_PREBIN_CART:
            var msl = max(plan.min_prebin, 1)
            leaf_lo[0] = Int32(0)
            leaf_hi[0] = Int32(npos)
            var first = _cart_best(0, npos, msl, at, ae, ordp, cat)
            leaf_cut[0] = Int32(first.cut)
            limp[0] = first.imp
            var nl = 1
            while nl < mm:
                var pick = -1
                var bimp = Float32(0)
                for l in range(nl):  # small-loop(leaves: at most max_n_prebins)
                    if Int(leaf_cut[l]) >= 0 and (pick < 0 or limp[l] > bimp):
                        pick = l
                        bimp = limp[l]
                if pick < 0:
                    break
                var c = Int(leaf_cut[pick])
                var hi = Int(leaf_hi[pick])
                leaf_hi[pick] = Int32(c)
                var left = _cart_best(Int(leaf_lo[pick]), c, msl, at, ae, ordp, cat)
                leaf_cut[pick] = Int32(left.cut)
                limp[pick] = left.imp
                leaf_lo[nl] = Int32(c)
                leaf_hi[nl] = Int32(hi)
                var right = _cart_best(c, hi, msl, at, ae, ordp, cat)
                leaf_cut[nl] = Int32(right.cut)
                limp[nl] = right.imp
                nl += 1
            # the leaves' starts ascending (insertion sort over at most max_n_prebins words)
            for l in range(1, nl):
                var v = leaf_lo[l]
                var w = l - 1
                while w >= 0 and leaf_lo[w] > v:
                    leaf_lo[w + 1] = leaf_lo[w]
                    w -= 1
                leaf_lo[w + 1] = v
            for l in range(1, nl):
                var c = Int(leaf_lo[l])
                ps[l] = Int32(c)
                if not cat:
                    pv[l] = _mid(av[c - 1], av[c])
            m = nl
        else:
            var vmin = av[0]
            var vmax = av[na - 1]
            var step = div(sub(vmax, vmin), _f32(mm))
            var pos = 0
            var last = 0
            var ra = 0
            var rc = Int(at[0])
            for k in range(1, mm):
                var val: Float32
                if plan.method == SC_PREBIN_QUANTILE:
                    var num = (cnt - 1) * k
                    var lo = num // mm
                    var rem = num - lo * mm
                    while rc <= lo:
                        ra += 1
                        rc += Int(at[ra])
                    var a_lo = av[ra]
                    var a_hi = a_lo
                    if lo + 1 < cnt:
                        a_hi = av[ra + 1] if rc <= lo + 1 else a_lo
                    val = quantile_lerp_frac(a_lo, a_hi, div(_f32(rem), _f32(mm)))
                else:
                    val = add(mul(_f32(k), step), vmin)
                while pos < na and av[pos] < val:
                    pos += 1
                if pos <= last or pos >= na:
                    continue
                ps[m] = Int32(pos)
                pv[m] = val
                m += 1
                last = pos
        ps[m] = Int32(npos)
        for k in range(m):
            var t = 0
            var e = 0
            for p in range(Int(ps[k]), Int(ps[k + 1])):
                var a = _pos_atom(p, ordp, cat)
                t += Int(at[a])
                e += Int(ae[a])
            pt[k] = Int32(t)
            pe[k] = Int32(e)
        # 4. the refinement: drop the splits beside pure or empty prebins, all at once, until none is flagged
        while m > 1:
            var flagged = False
            for k in range(m):
                var f = Int(pe[k]) == 0 or Int(pe[k]) == Int(pt[k])
                flags[k] = Int32(1 if f else 0)
                flagged = flagged or f
            if not flagged:
                break
            var w = 0
            var nt = Int(pt[0])
            var ne_ = Int(pe[0])
            for bnd in range(1, m):
                var removed = (bnd - 1 < m - 2 and Int(flags[bnd - 1]) != 0) or (
                    bnd == m - 1 and (Int(flags[m - 2]) != 0 or Int(flags[m - 1]) != 0))
                if removed:
                    nt += Int(pt[bnd])
                    ne_ += Int(pe[bnd])
                else:
                    pt[w] = Int32(nt)
                    pe[w] = Int32(ne_)
                    w += 1
                    ps[w] = ps[bnd]
                    pv[w] = pv[bnd]
                    nt = Int(pt[bnd])
                    ne_ = Int(pe[bnd])
            pt[w] = Int32(nt)
            pe[w] = Int32(ne_)
            w += 1
            ps[w] = Int32(npos)
            m = w
    oi[SCO_NVALID] = Int32(cnt)
    oi[SCO_NPREBINS] = Int32(m)
    oi[SCO_EVENTS] = Int32(e_tot)
    # 5. the merge
    var ng = 0
    var status = SC_STATUS_NO_VALUES
    var used = plan.trend
    if m > 0:
        ct[0] = Int32(0)
        ce[0] = Int32(0)
        for k in range(m):
            ct[k + 1] = Int32(Int(ct[k]) + Int(pt[k]))
            ce[k + 1] = Int32(Int(ce[k]) + Int(pe[k]))
        var tries = 1
        if plan.trend == SC_TREND_AUTO:
            tries = 4
        elif plan.trend == SC_TREND_AUTO_ASC_DESC:
            tries = 2
        var have = False
        var proved = True
        var bestv = Float32(0)
        for tr in range(tries):
            var trend = plan.trend
            if tries > 1:
                trend = SC_TREND_ASCENDING + tr
            var res: ScDp
            if plan.z2 > Float32(0):
                res = _dp[True](trend, m, plan, e_tot, ne_tot, ct, ce, dpv, back, gcur)
                if plan.all_pairs and res.found:
                    res = _dp_all(trend, m, plan, e_tot, ne_tot, ct, ce, dpv, back, gcur, level, sums)
            else:
                res = _dp[False](trend, m, plan, e_tot, ne_tot, ct, ce, dpv, back, gcur)
            proved = proved and res.whole
            if res.found and (not have or res.value > bestv):
                have = True
                bestv = res.value
                ng = res.groups
                used = trend
                for g in range(ng):
                    gbest[g] = gcur[g]
        if have:
            status = SC_STATUS_OPTIMAL if proved else SC_STATUS_FEASIBLE
        else:
            status = SC_STATUS_INFEASIBLE if proved else SC_STATUS_UNKNOWN
            ng = 1
            gbest[0] = Int32(0)
        gbest[ng] = Int32(m)
    # 6. the table
    oi[SCO_NBINS] = Int32(ng)
    oi[SCO_NSPLITS] = Int32(max(ng - 1, 0) if not cat else 0)
    oi[SCO_STATUS] = Int32(status)
    oi[SCO_TREND] = Int32(used)
    var sp_out = of_ + SCF_HEAD
    var rowf = sp_out + bmax
    var rowi = oi + SCO_HEAD
    var iv_tot = Float32(0)
    var js_tot = Float32(0)
    for r in range(rows):
        var t = 0
        var e = 0
        if r < ng:
            var k_lo = Int(gbest[r])
            var k_hi = Int(gbest[r + 1])
            t = Int(ct[k_hi]) - Int(ct[k_lo])
            e = Int(ce[k_hi]) - Int(ce[k_lo])
            if r > 0 and not cat:
                sp_out[r - 1] = pv[k_lo]
        elif r == bmax:
            t = spec_t
            e = spec_e
        elif r == bmax + 1:
            t = miss_t
            e = miss_e
        elif r == bmax + 2:
            t = oth_t
            e = oth_e
        else:
            continue
        rowi[3 * r] = Int32(t)
        rowi[3 * r + 1] = Int32(e)
        rowi[3 * r + 2] = Int32(t - e)
        var st = sc_row_stats(e, t, e_tot, ne_tot)
        rowf[4 * r] = st.er
        rowf[4 * r + 1] = st.woe
        rowf[4 * r + 2] = st.iv
        rowf[4 * r + 3] = st.js
        iv_tot = add(iv_tot, st.iv)
        js_tot = add(js_tot, st.js)
    of_[SCF_IV] = iv_tot
    of_[SCF_JS] = js_tot
    # the categories (value order) and their rows
    if cat:
        oi[SCO_NCAT] = Int32(na)
        var cb_ = cb + j * n
        var cv_ = cv + j * n
        for a in range(na):
            cv_[a] = av[a]
            cb_[a] = Int32(bmax + 2)
        for r in range(ng):
            for k in range(Int(gbest[r]), Int(gbest[r + 1])):
                for p in range(Int(ps[k]), Int(ps[k + 1])):
                    cb_[Int(ordp[p])] = Int32(r)


# ---------------------------------------------------------------- the transform, the points and the scores


comptime SC_METRIC_WOE = 0
comptime SC_METRIC_EVENT_RATE = 1
comptime SC_METRIC_INDICES = 2
comptime SC_METRIC_SCORE = 3


@always_inline
def sc_bin_row(j: Int, v: Float32, bmax: Int, cstride: Int, s: Int, kinds: ScI, special: ScF, bi: ScI, bf: ScF,
               cv: ScF, cb: ScI) -> Int:
    """The table row of value v of feature j: missing (NaN), special (a special code), the category's row (a
    category never seen in the fit goes to the missing row), or the count of the feature's splits <= v."""
    if v != v:
        return bmax + 1
    for k in range(s):  # small-loop(special codes: the caller's list)
        if v == special[k]:
            return bmax
    var oi = bi + j * sc_oi_stride(bmax)
    if Int(kinds[j]) == SC_KIND_CATEGORICAL:
        var nc = Int(oi[SCO_NCAT])
        var base = j * cstride
        var kv = key(canon(v))
        var lo = 0
        var hi = nc
        while lo < hi:
            var mid = (lo + hi) // 2
            var km = key(cv[base + mid])
            if km < kv:
                lo = mid + 1
            elif km > kv:
                hi = mid
            else:
                return Int(cb[base + mid])
        return bmax + 1
    var ns = Int(oi[SCO_NSPLITS])
    var sp = bf + j * sc_of_stride(bmax) + SCF_HEAD
    var lo = 0
    var hi = ns
    while lo < hi:
        var mid = (lo + hi) // 2
        if sp[mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def sc_apply_unit(t: Int, x: ScF, d: Int, metric: Int, spec_const: Bool, spec_val: Float32, miss_const: Bool,
                  miss_val: Float32, bmax: Int, cstride: Int, s: Int, kinds: ScI, special: ScF, bi: ScI, bf: ScF,
                  cv: ScF, cb: ScI, out_f: ScF, out_i: ScI):
    """t = i * d + j: element (i, j) as its row's WoE, event rate or index (special and missing rows take the given
    constant unless "empirical")."""
    var i = t // d
    var j = t - i * d
    var r = sc_bin_row(j, x[t], bmax, cstride, s, kinds, special, bi, bf, cv, cb)
    if metric == SC_METRIC_INDICES:
        out_i[t] = Int32(r)
        return
    var col = 1 if metric == SC_METRIC_WOE else 0
    var val = bf[j * sc_of_stride(bmax) + SCF_HEAD + bmax + 4 * r + col]
    if r == bmax and spec_const:
        val = spec_val
    if r == bmax + 1 and miss_const:
        val = miss_val
    out_f[t] = val


def sc_score_unit(i: Int, x: ScF, d: Int, bmax: Int, cstride: Int, s: Int, kinds: ScI, special: ScF, bi: ScI,
                  bf: ScF, cv: ScF, cb: ScI, points: ScF, base_points: Float32, out_f: ScF):
    """Row i's score: the intercept's points (0 unless intercept_based) plus the points of each feature's row,
    folded over the features in ascending order."""
    var acc = base_points
    var rows = sc_rows(bmax)
    for j in range(d):
        var r = sc_bin_row(j, x[i * d + j], bmax, cstride, s, kinds, special, bi, bf, cv, cb)
        acc = add(acc, points[j * rows + r])
    out_f[i] = acc


@always_inline
def _row_present(j: Int, r: Int, bmax: Int, bi: ScI) -> Bool:
    """A row of feature j's table: its regular rows, special, missing, and others when it holds records."""
    var oi = bi + j * sc_oi_stride(bmax)
    if r < Int(oi[SCO_NBINS]):
        return True
    if r == bmax or r == bmax + 1:
        return True
    if r == bmax + 2:
        return Int(oi[SCO_HEAD + 3 * r]) > 0
    return False


comptime SC_SCALE_PDO_ODDS = 0
comptime SC_SCALE_MIN_MAX = 1
comptime SC_SCALE_NONE = 2


def sc_points_scale_unit(d: Int, bmax: Int, method: Int, intercept_based: Bool, reverse: Bool, rounding: Bool,
                         intercept: Float32, pdo: Float32, odds: Float32, points0: Float32, smin: Float32,
                         smax: Float32, coef: ScF, bi: ScI, bf: ScF, scale: ScF):
    """One unit: the scaling. The score is offset - factor L (offset + factor L with reverse_scorecard), L the
    model's log-odds of the event, intercept + sum_j coef_j WoE_j. pdo_odds: factor = pdo / ln 2 and the score is
    scorecard_points at odds `odds` (non-event to event), offset = scorecard_points - factor ln(odds) (with
    reverse_scorecard, + factor ln(odds)). min_max: L's range over the table rows, intercept + sum_j min / max_r
    coef_j WoE_jr, mapped onto [min, max]. none: factor 1, offset 0. scale = [factor, offset, L min, L max,
    intercept points]."""
    var lmin = intercept
    var lmax = intercept
    var rows = sc_rows(bmax)
    for j in range(d):  # driver-loop: over the model's features (one fold, model-sized)
        var first = True
        var mn = Float32(0)
        var mx = Float32(0)
        var wbase = bf + j * sc_of_stride(bmax) + SCF_HEAD + bmax
        for r in range(rows):
            if not _row_present(j, r, bmax, bi):
                continue
            var c = mul(coef[j], wbase[4 * r + 1])
            if first or c < mn:
                mn = c
            if first or c > mx:
                mx = c
            first = False
        lmin = add(lmin, mn)
        lmax = add(lmax, mx)
    var factor: Float32
    var offset: Float32
    if method == SC_SCALE_NONE:
        factor = Float32(1)
        offset = Float32(0)
    elif method == SC_SCALE_MIN_MAX:
        var span = sub(lmax, lmin)
        factor = div(sub(smax, smin), span) if span > Float32(0) else Float32(0)
        if reverse:
            offset = sub(smin, mul(factor, lmin))
        else:
            offset = add(smax, mul(factor, lmin))
    else:
        # optbinning 1.1.0 scorecard/scorecard.py:139-149: offset = scorecard_points - factor ln(odds) whatever the
        # sense, and only the WoE term flips with reverse_scorecard (api-gaps-tab: the offset and the intercept
        # flipped too)
        factor = div(pdo, SC_LN2)
        offset = sub(points0, mul(factor, logf(odds)))
    scale[0] = factor
    scale[1] = offset
    scale[2] = lmin
    scale[3] = lmax
    # intercept_based (scorecard.py:172-187, 747-759): each feature's scaled points shifted so that its lowest row
    # is 0, the intercept the sum of those lowest points (rounded after the shift); fold over the features ascending
    var ipts = Float32(0)
    if intercept_based:
        for j in range(d):  # driver-loop: over the model's features (one fold, model-sized)
            ipts = add(ipts, _sc_points_min(j, d, bmax, method, reverse, intercept, coef, bi, bf, factor, offset))
        if rounding:
            ipts = sc_round_half_even(ipts)
    scale[4] = ipts


@always_inline
def _sc_scaled(c: Float32, method: Int, reverse: Bool, intercept: Float32, fd: Float32, factor: Float32,
               offset: Float32) -> Float32:
    """One row's scaled points from c = coef_j WoE (optbinning scorecard.py:135-168): pdo_odds and none
    -(sense c + intercept / d) factor + offset / d (sense -1 with reverse_scorecard); min_max the slope
    -factor (+factor reversed) times (c + intercept / d) plus offset / d (the same map as optbinning's
    base_points / n + slope points); none (scaling_method=None): c itself (scorecard.py:706, the binning table's
    Points, unscaled; api-gaps-tab: it was -(c + intercept / d))."""
    if method == SC_SCALE_NONE:
        return c
    if method == SC_SCALE_MIN_MAX:
        var sgn = factor if reverse else sub(Float32(0), factor)
        return add(mul(sgn, add(c, div(intercept, fd))), div(offset, fd))
    var sc_ = sub(Float32(0), c) if reverse else c
    return add(mul(sub(Float32(0), factor), add(sc_, div(intercept, fd))), div(offset, fd))


@always_inline
def _sc_points_min(j: Int, d: Int, bmax: Int, method: Int, reverse: Bool, intercept: Float32, coef: ScF, bi: ScI,
                   bf: ScF, factor: Float32, offset: Float32) -> Float32:
    """The lowest scaled points over feature j's table rows (optbinning `_compute_intercept_based`'s min)."""
    var rows = sc_rows(bmax)
    var fd = _f32(d)
    var wbase = bf + j * sc_of_stride(bmax) + SCF_HEAD + bmax
    var first = True
    var low = Float32(0)
    for r in range(rows):
        if not _row_present(j, r, bmax, bi):
            continue
        var p = _sc_scaled(mul(coef[j], wbase[4 * r + 1]), method, reverse, intercept, fd, factor, offset)
        if first or p < low:
            low = p
        first = False
    return low


def sc_points_unit(j: Int, d: Int, bmax: Int, intercept_based: Bool, reverse: Bool, rounding: Bool,
                   intercept: Float32, coef: ScF, bi: ScI, bf: ScF, scale: ScF, points: ScF, method: Int):
    """Feature j's points per table row (absent rows 0): the scaled points (`_sc_scaled`), less the feature's
    lowest row with intercept_based (the intercept's points, the sum of those lowest, are scale[4]); rounded half
    to even with rounding, after the shift (optbinning scorecard.py:747-759)."""
    var rows = sc_rows(bmax)
    var factor = scale[0]
    var offset = scale[1]
    var fd = _f32(d)
    var wbase = bf + j * sc_of_stride(bmax) + SCF_HEAD + bmax
    var low = Float32(0)
    if intercept_based:
        low = _sc_points_min(j, d, bmax, method, reverse, intercept, coef, bi, bf, factor, offset)
    for r in range(rows):
        var pts = Float32(0)
        if _row_present(j, r, bmax, bi):
            pts = _sc_scaled(mul(coef[j], wbase[4 * r + 1]), method, reverse, intercept, fd, factor, offset)
            if intercept_based:
                pts = sub(pts, low)
            if rounding:
                pts = sc_round_half_even(pts)
        points[j * rows + r] = pts


# ---------------------------------------------------------------- select_features_by_iv (one unit per feature)
#
# lane gpu-owed (2026-12-02): the selection runs on the device too (SC_OP_IV_SELECT), ONE BODY for the host cores
# and the kernel. A feature is kept when its IV total v satisfies lo <= v (and v <= hi when hi is given), compared
# in float64 words (core/d64_words.mojo: the native double on the host, soft binary64 in a kernel; the float32 v
# widens exactly). The order is highest IV first, a tie by the lower feature index: feature j's place is the count
# of kept features i with v_i > v_j, or v_i == v_j and i < j (a rank by counting, one thread per feature, no sort,
# no shared state). Before, the host sorted the negated IVs (core/host_sort64.mojo, stable): the same order, except
# that +0 and -0 now tie (by index) where the bit-keyed sort put -(+0) first; integer output, the same on every
# column.


@always_inline
def _sc_iv_kept(j: Int, bmax: Int, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Bool) -> Bool:
    var v = dfrom_f32(bf[j * sc_of_stride(bmax) + SCF_IV])
    return dge(v, lo) and (not has_hi or dle(v, hi))


def sc_iv_rank_unit(j: Int, d: Int, bmax: Int, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Bool, order: ScI):
    """Feature j's place in the selection (a kept feature writes its index at its place in `order`; a dropped one
    writes nothing). O(d) per feature: the selection reads d model-sized totals."""
    if not _sc_iv_kept(j, bmax, bf, lo, hi, has_hi):
        return
    var vj = bf[j * sc_of_stride(bmax) + SCF_IV]
    var place = 0
    for i in range(d):  # the other features' totals (model-sized)
        if i == j or not _sc_iv_kept(i, bmax, bf, lo, hi, has_hi):
            continue
        var vi = bf[i * sc_of_stride(bmax) + SCF_IV]
        if vi > vj or (vi == vj and i < j):
            place += 1
    order[place] = Int32(j)


def sc_iv_count_unit(d: Int, bmax: Int, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Bool, count: ScI):
    """The number of kept features (one unit: a count over the d totals, model-sized)."""
    var kept = 0
    for i in range(d):  # the features' totals (model-sized)
        if _sc_iv_kept(i, bmax, bf, lo, hi, has_hi):
            kept += 1
    count[0] = Int32(kept)


# ---------------------------------------------------------------- PSI / CSI (one unit per column)


comptime SC_PSI_QUANTILE = 0
comptime SC_PSI_UNIFORM = 1
comptime SC_PSI_GIVEN = 2


@always_inline
def sc_psi_oi_stride(nb: Int) -> Int:
    """[n_edges, status, then the expected and actual counts of nb + 1 rows (nb bins, missing)]."""
    return 2 + 2 * (nb + 1)


@always_inline
def sc_psi_of_stride(nb: Int) -> Int:
    """[psi, pad x 3, the edges (nb slots), then expected %, actual %, contribution of nb + 1 rows]."""
    return 4 + nb + 3 * (nb + 1)


def sc_psi_unit(j: Int, e: ScF, ne: Int, a_: ScF, na: Int, d: Int, nb: Int, method: Int, given: ScF, ngiven: Int,
                eps: Float32, u: ScU, outi: ScI, outf: ScF):
    """Column j: the bins from the expected sample (its linear quantiles at k / nb, or a uniform grid over its
    range, or the given interior edges; the interior edges strictly increasing, a value equal to an edge in the bin
    above it), both samples counted (NaN in the missing row), the proportions over each sample's whole size (a zero
    proportion replaced by eps), and PSI = sum (actual - expected) ln(actual / expected) over the bins and the
    missing row. The host column's form: the records and their sort, then the three bodies the device column runs
    as separate stages across its threads (x_prep/scorecard_device.mojo `sc_psi_device`): `sc_psi_expected` (the
    edges and the expected counts), `sc_psi_actual_count` (the actual sample's counts, here over every row) and
    `sc_psi_finish` (the proportions and PSI). Every count is an exact integer, so both columns hold the same words."""
    var ub = j * ne
    var cnt = 0
    var e_miss = 0
    for i in range(ne):
        var v = e[i * d + j]
        if v != v:
            e_miss += 1
            continue
        u[ub + cnt] = UInt64(key(canon(v)))
        cnt += 1
    sc_heap_sort_u64(u, ub, cnt)
    if not sc_psi_expected(j, ne, nb, method, given, ngiven, u, cnt, e_miss, outi, outf):
        return
    var acnt = outi + j * sc_psi_oi_stride(nb) + 2 + (nb + 1)
    sc_psi_actual_count(j, a_, 0, na, d, nb, outf + j * sc_psi_of_stride(nb) + 4, Int(outi[j * sc_psi_oi_stride(nb)]),
                        acnt)
    sc_psi_finish(j, ne, na, nb, eps, outi, outf)


@always_inline
def _key_below(u: ScU, base: Int, cnt: Int, v: Float32) -> Int:
    """The sorted keys u[base .. base + cnt) (`key` words) whose value is below v: a binary search on the keys
    (`key` orders the canonical words as their values; a NaN v is above every value)."""
    var kv = UInt64(key(canon(v)))
    var lo = 0
    var hi = cnt
    while lo < hi:
        var mid = (lo + hi) // 2
        if u[base + mid] < kv:
            lo = mid + 1
        else:
            hi = mid
    return lo


def sc_psi_expected(j: Int, ne: Int, nb: Int, method: Int, given: ScF, ngiven: Int, u: ScU, cnt: Int, e_miss: Int,
                    outi: ScI, outf: ScF) -> Bool:
    """Column j's rows cleared, its edges from the expected sample's cnt sorted keys u[j*ne ..] (or the given
    edges), and the expected counts of each bin and of the missing row; False when the given edges are not strictly
    increasing (status 1, nothing more is written). A bin's count is the difference of two binary searches over the
    sorted keys (the values at most each edge), the same integers the sorted walk counted."""
    var oi = outi + j * sc_psi_oi_stride(nb)
    var of_ = outf + j * sc_psi_of_stride(nb)
    for r in range(sc_psi_oi_stride(nb)):
        oi[r] = Int32(0)
    for r in range(sc_psi_of_stride(nb)):
        of_[r] = Float32(0)
    var ub = j * ne
    var edges = of_ + 4
    var nedge = 0
    if method == SC_PSI_GIVEN:
        for k in range(ngiven):
            if nedge > 0 and not (given[k] > edges[nedge - 1]):
                oi[1] = Int32(1)
                return False
            edges[nedge] = given[k]
            nedge += 1
    elif cnt > 0:
        var vmin = sc_key_value(UInt32(u[ub]))
        var vmax = sc_key_value(UInt32(u[ub + cnt - 1]))
        var step = div(sub(vmax, vmin), _f32(nb))
        for k in range(1, nb):
            var val: Float32
            if method == SC_PSI_QUANTILE:
                var num = (cnt - 1) * k
                var lo = num // nb
                var rem = num - lo * nb
                var a_lo = sc_key_value(UInt32(u[ub + lo]))
                var a_hi = a_lo
                if lo + 1 < cnt:
                    a_hi = sc_key_value(UInt32(u[ub + lo + 1]))
                val = quantile_lerp_frac(a_lo, a_hi, div(_f32(rem), _f32(nb)))
            else:
                val = add(mul(_f32(k), step), vmin)
            if nedge > 0 and not (val > edges[nedge - 1]):
                continue
            edges[nedge] = val
            nedge += 1
    oi[0] = Int32(nedge)
    var ecnt = oi + 2
    # the expected sample, sorted: bin b holds the values in [edges[b - 1], edges[b]) (the walk's `edges <= v`)
    var below = 0
    for b in range(nedge):  # small-loop(bins: at most n_bins)
        var at = _key_below(u, ub, cnt, edges[b])
        ecnt[b] = Int32(at - below)
        below = at
    ecnt[nedge] = Int32(cnt - below)
    ecnt[nb] = Int32(e_miss)
    return True


def sc_psi_actual_count(j: Int, a_: ScF, lo: Int, hi: Int, d: Int, nb: Int, edges: ScF, nedge: Int, acnt: ScI):
    """The actual sample's rows [lo, hi) of column j counted into acnt (nb + 1 words: the bins, then the missing
    row): a NaN to the missing row, a value to the bin of the edges at or below it (a binary search)."""
    for i in range(lo, hi):
        var v = a_[i * d + j]
        if v != v:
            acnt[nb] = acnt[nb] + 1
            continue
        var l = 0
        var h = nedge
        while l < h:
            var mid = (l + h) // 2
            if edges[mid] <= v:
                l = mid + 1
            else:
                h = mid
        acnt[l] = acnt[l] + 1


def sc_psi_finish(j: Int, ne: Int, na: Int, nb: Int, eps: Float32, outi: ScI, outf: ScF):
    """Column j's proportions over each sample's whole size (a zero replaced by eps) and PSI = sum (actual -
    expected) ln(actual / expected) over the bins and the missing row, from its counts (status 1: nothing)."""
    var oi = outi + j * sc_psi_oi_stride(nb)
    var of_ = outf + j * sc_psi_of_stride(nb)
    if Int(oi[1]) != 0:
        return
    var nbins = Int(oi[0]) + 1
    var ecnt = oi + 2
    var acnt = ecnt + (nb + 1)
    var edges = of_ + 4
    var ep = edges + nb
    var ap = ep + (nb + 1)
    var co = ap + (nb + 1)
    var psi = Float32(0)
    var fe = _f32(max(ne, 1))
    var fa = _f32(max(na, 1))
    for r in range(nb + 1):
        if r >= nbins and r < nb:
            continue
        var pe_ = div(_f32(Int(ecnt[r])), fe)
        var pa_ = div(_f32(Int(acnt[r])), fa)
        if pe_ == Float32(0):
            pe_ = eps
        if pa_ == Float32(0):
            pa_ = eps
        var c = mul(sub(pa_, pe_), logf(div(pa_, pe_)))
        ep[r] = pe_
        ap[r] = pa_
        co[r] = c
        psi = add(psi, c)
    of_[0] = psi


# ---------------------------------------------------------------- the two-sample KS test (one unit per column)


comptime SC_KS_TWO_SIDED = 0
comptime SC_KS_LESS = 1
comptime SC_KS_GREATER = 2
comptime SC_KS_AUTO = 0
comptime SC_KS_EXACT = 1
comptime SC_KS_ASYMP = 2
#: per column: [sign, method word, n1, n2, k high, k low] (k = the statistic's exact numerator max |i n2 - j n1|,
#: below 2^62, in two 31-bit words: the exact p-value stages' input; lane gbdt-gaps-1)
comptime SC_KS_OI = 6
comptime SC_KS_OF = 4
#: the exact p-value's lattice tile (lane gbdt-gaps-1): the (n1 + 1) x (n2 + 1) recurrence is cut into tiles of
#: SC_KS_TILE x SC_KS_TILE points; the tiles of one anti-diagonal are independent units
comptime SC_KS_TILE = 64


@always_inline
def _ks_outside(i: Int, jj: Int, n1: Int, n2: Int, k: Int, alternative: Int) -> Bool:
    var dlt = i * n2 - jj * n1
    if alternative == SC_KS_GREATER:
        return dlt >= k
    if alternative == SC_KS_LESS:
        return -dlt >= k
    return dlt >= k or -dlt >= k


# THE EXACT P-VALUE (lane gbdt-gaps-1, 2026-11-29). P(statistic >= k / (n1 n2)) under the null, exactly: the share
# of the lattice paths from (0, 0) to (n1, n2) that reach the boundary (|i n2 - j n1| >= k two-sided, or the
# one-sided half), by the recurrence on the share of the paths into each point,
#     o(i, j) = i / (i + j) o(i - 1, j) + j / (i + j) o(i, j - 1),   1 on the boundary,
# o(0, j) and o(i, 0) carried along the edges; every share is in [0, 1], so small p-values keep their relative
# precision. It is O(n1 n2) work, the same recurrence scipy's exact method runs; what was serial (one thread per
# column walking every point) is now cut into SC_KS_TILE x SC_KS_TILE tiles: tile (a, b) needs only the bottom row of
# tile (a - 1, b) and the right column of tile (a, b - 1), so the tiles of one anti-diagonal a + b run at once (a
# block of threads per column on the device, the host cores on the CPU column), one diagonal after another. Every
# point is computed from the same two operands by the same statements in the same order as the serial walk, so the
# p-value is the same bits at every tiling, thread count and vendor. Per column the scratch is the edge row
# `top[0 .. n2]` (row i's values as the tiles move down) and the edge column `left[0 .. n1]` (column j's values as
# they move right): n1 + n2 + 2 words, `sc_ks_exact_words`.


@always_inline
def sc_ks_exact_tiles(n: Int) -> Int:
    """Tiles along one side of n interior points (rows 1..n1 or columns 1..n2)."""
    return (n + SC_KS_TILE - 1) // SC_KS_TILE


@always_inline
def sc_ks_k(oi: ScI) -> Int:
    """The statistic's exact numerator k from its two 31-bit words (oi[4] high, oi[5] low)."""
    return (Int(oi[4]) << 31) | Int(oi[5])


@always_inline
def sc_ks_exact_live(oi: ScI) -> Bool:
    """Whether this column's p-value is the exact one still owed (method word exact, k > 0)."""
    return Int(oi[1]) == SC_KS_EXACT and sc_ks_k(oi) > 0


def sc_ks_exact_init_unit(j: Int, alternative: Int, outi: ScI, w: ScF, stride: Int):
    """Column j: the recurrence's edges, o(0, jj) into top and o(i, 0) into left (each a carried walk along one
    edge, O(n1 + n2)). Nothing for a column whose p-value is not the exact one."""
    var oi = outi + j * SC_KS_OI
    if not sc_ks_exact_live(oi):
        return
    var n1 = Int(oi[2])
    var n2 = Int(oi[3])
    var k = sc_ks_k(oi)
    var top = w + j * stride
    var left = top + (n2 + 1)
    top[0] = Float32(1) if _ks_outside(0, 0, n1, n2, k, alternative) else Float32(0)
    for jj in range(1, n2 + 1):
        top[jj] = Float32(1) if _ks_outside(0, jj, n1, n2, k, alternative) else top[jj - 1]
    left[0] = top[0]
    for i in range(1, n1 + 1):
        left[i] = Float32(1) if _ks_outside(i, 0, n1, n2, k, alternative) else left[i - 1]


def sc_ks_exact_tile_unit(j: Int, a: Int, b: Int, alternative: Int, outi: ScI, w: ScF, stride: Int):
    """Column j, tile (a, b): points i in 1 + a T .. min(n1, (a + 1) T), jj in 1 + b T .. min(n2, (b + 1) T), T =
    SC_KS_TILE, row by row. The point above is top[jj] (the previous row's value, left there by this tile's previous
    row or by tile (a - 1, b)), the point to the left is the carry (left[i] at the tile's first column, left there by
    tile (a, b - 1)); the tile leaves its last row in top and its last column in left. Nothing for a tile outside
    the lattice or a column whose p-value is not the exact one."""
    var oi = outi + j * SC_KS_OI
    if not sc_ks_exact_live(oi):
        return
    var n1 = Int(oi[2])
    var n2 = Int(oi[3])
    var k = sc_ks_k(oi)
    var i0 = 1 + a * SC_KS_TILE
    var j0 = 1 + b * SC_KS_TILE
    if i0 > n1 or j0 > n2:
        return
    var i1 = min(n1, i0 + SC_KS_TILE - 1)
    var j1 = min(n2, j0 + SC_KS_TILE - 1)
    var top = w + j * stride
    var left = top + (n2 + 1)
    for i in range(i0, i1 + 1):
        var carry = left[i]
        for jj in range(j0, j1 + 1):
            var v: Float32
            if _ks_outside(i, jj, n1, n2, k, alternative):
                v = Float32(1)
            else:
                var s = _f32(i + jj)
                v = add(mul(div(_f32(i), s), top[jj]), mul(div(_f32(jj), s), carry))
            top[jj] = v
            carry = v
        left[i] = carry


def sc_ks_exact_end_unit(j: Int, outi: ScI, outf: ScF, w: ScF, stride: Int):
    """Column j: the p-value o(n1, n2) (the edge column's last word when n2 is 0, else the edge row's), clamped to
    [0, 1]; 1 for an exact column with k <= 0. Nothing for a column whose p-value is not the exact one."""
    var oi = outi + j * SC_KS_OI
    if Int(oi[1]) != SC_KS_EXACT:
        return
    var p = Float32(1)
    if sc_ks_k(oi) > 0:
        var n1 = Int(oi[2])
        var n2 = Int(oi[3])
        var top = w + j * stride
        var left = top + (n2 + 1)
        p = left[n1] if n2 == 0 else top[n2]
        p = min(max(p, Float32(0)), Float32(1))
    outf[j * SC_KS_OF + 1] = p


# ---------------------------------------------------------------- scipy's kstwo.sf (the asymptotic two-sided p-value)
# SciPy 1.18.1 `ks_2samp(method='asymp')` two-sided is `kstwo.sf(D, round(n1 n2 / (n1 + n2)))`, the EXACT distribution
# of the one-sample two-sided statistic at that n (scipy/stats/_ksstats.py `_kolmogn`, Simard & L'Ecuyer 2011), not
# the Kolmogorov limit this unit used (oracle-1, 2026-12-05: p 0.0272 against scipy's 0.0238 at n 86). Ported in the
# tree's one software double (core/d64_words.mojo: the same words on the host and every GPU, Apple included) with
# `_kolmogn`'s branches and constants. Two DEVIATIONS, both to keep a device unit's frame small (one column per
# unit): where scipy takes Durbin's matrix (DMTW: n <= 140 with n x^2 <= 0.754693, and n > 140 with n x^1.5 <= 1.4)
# this takes Pomeranz's recursion (n <= 140: also exact, the same cdf to rounding; at most 48 words a row) and
# Pelz-Good (n > 140: there the survival function is above ~0.9 and Pelz-Good's cdf error is far below its 2e-4).
comptime _KS_EP = UInt64(0x47F0000000000000)  # 2^128 (scipy's _EP128)
comptime _KS_EM = UInt64(0x37F0000000000000)  # 2^-128
comptime _KS_PI = UInt64(0x400921FB54442D18)
comptime _KS_PI2 = UInt64(0x4023BD3CC9BE45DE)
comptime _KS_PI4 = UInt64(0x40585A2E8C290824)
comptime _KS_PI6 = UInt64(0x408E0B1D11856DF6)
comptime _KS_SQRT2PI = UInt64(0x40040D931FF62705)
comptime _KS_LOG2PI = UInt64(0x3FFD67F1C864BEB4)
comptime _KS_SQRT3 = UInt64(0x3FFBB67AE8584CAA)
comptime _KS_2_2 = UInt64(0x400199999999999A)  # 2.2
#: Pomeranz's row: 2 (floor(n x) + 1) words, n <= 140 and n x^2 <= 4 (n x <= 23.7)
comptime _KS_POM_CAP = 48


@always_inline
def _kd(i: Int) -> D64:
    return dfrom_int(i)


def _ks_clip(p: D64) -> D64:
    """`_clip_prob`."""
    if dlt(p, D64_ZERO):
        return D64_ZERO
    if dgt(p, D64_ONE):
        return D64_ONE
    return p


def _ks_ldexp(p: D64, expnt: Int) -> D64:
    """np.ldexp(p, expnt) for an exponent that is a multiple of 128."""
    var v = p
    var e = expnt
    while e >= 128:
        v = dmul(v, _KS_EP)
        e -= 128
    while e <= -128:
        v = dmul(v, _KS_EM)
        e += 128
    return v


def _ks_j1j2(i: Int, n: Int, ll: Int, ceilf: Int, roundf: Int) -> Tuple[Int, Int]:
    """`_pomeranz_compute_j1j2`."""
    var j1: Int
    var j2: Int
    if i == 0:
        j1 = -ll - ceilf - 1
        j2 = ll + ceilf - 1
    else:
        var half = (i + 1) // 2
        if (i + 1) % 2 == 0:
            if half == n + 1:
                j1 = n - ll - ceilf - 1
                j2 = n + ll + ceilf - 1
            else:
                j1 = half - 1 - ll - roundf - 1
                j2 = half + ll - 1 + ceilf - 1
        else:
            j1 = half - 1 - ll - 1
            j2 = half + ll + roundf - 1
    return (max(j1 + 2, 0), min(j2, n))


def _ks_pomeranz_cdf(n: Int, x: D64) -> D64:
    """`_kolmogn_Pomeranz(n, x, cdf=True)`: Pr(D_n <= x), n <= 140 and n x <= 23.7. The three power rows
    (g/n)^m/m!, (2g/n)^m/m!, ((1 - 2g)/n)^m/m! are one row rebuilt when the step's kind changes (the same
    statements); `np.convolve` is the direct sum, the first operand's index ascending."""
    var nd = _kd(n)
    var t = dmul(nd, x)
    var ll = dto_int(dfloor(t))
    var f = dsub(t, _kd(ll))
    var g = dmin(f, dsub(D64_ONE, f))
    var ceilf = 1 if dgt(f, D64_ZERO) else 0
    var roundf = 1 if dgt(f, D64_HALF) else 0
    var npwrs = min(2 * (ll + 1), _KS_POM_CAP)
    var ratios: Array[UInt64, 3] = [ddiv(g, nd), ddiv(dmul(D64_TWO, g), nd),
                                         ddiv(dsub(D64_ONE, dmul(D64_TWO, g)), nd)]
    var pw = Array[UInt64, _KS_POM_CAP](fill=UInt64(0))
    var va = Array[UInt64, _KS_POM_CAP](fill=UInt64(0))
    var vb = Array[UInt64, _KS_POM_CAP](fill=UInt64(0))
    vb[0] = D64_ONE
    var v0s = 0
    var v1s = 0
    var expnt = 0
    var jj = _ks_j1j2(0, n, ll, ceilf, roundf)
    var j1 = jj[0]
    var j2 = jj[1]
    var kind_now = -1
    for i in range(1, 2 * n + 2):
        var k1 = j1
        # V0, V1 = V1, V0; V0s, V1s = V1s, V0s; V1.fill(0)
        for q in range(npwrs):
            va[q] = vb[q]
            vb[q] = D64_ZERO
        var was = v0s
        v0s = v1s
        v1s = was
        jj = _ks_j1j2(i, n, ll, ceilf, roundf)
        j1 = jj[0]
        j2 = jj[1]
        var kind = 0 if (i == 1 or i == 2 * n + 1) else (1 if i % 2 == 1 else 2)
        if kind != kind_now:
            pw[0] = D64_ONE
            for m in range(1, npwrs):
                pw[m] = ddiv(dmul(pw[m - 1], ratios[kind]), _kd(m))
            kind_now = kind
        var ln2 = j2 - k1 + 1
        if ln2 > 0:
            var a0 = k1 - v0s
            var la = min(ln2, npwrs - a0)
            var lv = min(ln2, npwrs)
            var conv_start = j1 - k1
            var conv_len = min(j2 - j1 + 1, npwrs)
            var top = D64_ZERO
            for o in range(conv_len):
                var idx = conv_start + o
                var acc = D64_ZERO
                for a in range(max(0, idx - (lv - 1)), min(idx, la - 1) + 1):
                    acc = dadd(acc, dmul(va[a0 + a], pw[idx - a]))
                vb[o] = acc
                if dgt(acc, top):
                    top = acc
            if dgt(top, D64_ZERO) and dlt(top, _KS_EM):
                for o in range(conv_len):
                    vb[o] = dmul(vb[o], _KS_EP)
                expnt -= 128
            v1s = v0s + j1 - k1
    var at = n - v1s
    var ans = vb[at] if at >= 0 and at < npwrs else D64_ZERO
    for m in range(1, n + 1):
        if dgt(dabs(ans), _KS_EP):
            ans = dmul(ans, _KS_EM)
            expnt += 128
        ans = dmul(ans, _kd(m))
    return _ks_ldexp(ans, expnt)


def _ks_pelz_good_cdf(n: Int, x: D64) -> D64:
    """`_kolmogn_PelzGood(n, x, cdf=True)`."""
    if dle(x, D64_ZERO):
        return D64_ZERO
    if dge(x, D64_ONE):
        return D64_ONE
    var z = dmul(dsqrt(_kd(n)), x)
    var z2 = dmul(z, z)
    var z3 = dmul(z2, z)
    var z4 = dmul(z2, z2)
    var z6 = dmul(z4, z2)
    var z7 = dmul(z6, z)
    var z8 = dmul(z4, z4)
    var z10 = dmul(z8, z2)
    var qlog = ddiv(ddiv(dneg(_KS_PI2), _kd(8)), z2)
    if dlt(qlog, _kd(-708)):
        return D64_ZERO
    var q = dexp(qlog)
    var k1a = dneg(z2)
    var k1b = ddiv(_KS_PI2, _kd(4))
    var k2a = dadd(dmul(_kd(6), z6), dmul(_kd(2), z4))
    var k2b = ddiv(dmul(dsub(dmul(_kd(2), z4), dmul(_kd(5), z2)), _KS_PI2), _kd(4))
    var k2c = ddiv(dmul(_KS_PI4, dsub(D64_ONE, dmul(_kd(2), z2))), _kd(16))
    var k3d = ddiv(dmul(_KS_PI6, dsub(_kd(5), dmul(_kd(30), z2))), _kd(64))
    var k3c = ddiv(dmul(_KS_PI4, dadd(dmul(_kd(-60), z2), dmul(_kd(212), z4))), _kd(16))
    var k3b = ddiv(dmul(_KS_PI2, dsub(dmul(_kd(135), z4), dmul(_kd(96), z6))), _kd(4))
    var k3a = dsub(dmul(_kd(-30), z6), dmul(_kd(90), z8))
    var maxk = dceil_int(ddiv(dmul(_kd(16), z), _KS_PI))
    var c0 = D64_ZERO
    var c1 = D64_ZERO
    var c2 = D64_ZERO
    var c3 = D64_ZERO
    for k in range(maxk, 0, -1):
        var m2 = _kd((2 * k - 1) * (2 * k - 1))
        var m4 = dmul(m2, m2)
        var m6 = dmul(m4, m2)
        var qpower = dpow(q, _kd(8 * k))
        c0 = dadd(dmul(c0, qpower), D64_ONE)
        c1 = dadd(dmul(c1, qpower), dadd(k1a, dmul(k1b, m2)))
        c2 = dadd(dmul(c2, qpower), dadd(dadd(k2a, dmul(k2b, m2)), dmul(k2c, m4)))
        c3 = dadd(dmul(c3, qpower), dadd(dadd(dadd(k3a, dmul(k3b, m2)), dmul(k3c, m4)), dmul(k3d, m6)))
    c0 = ddiv(dmul(dmul(c0, q), _KS_SQRT2PI), z)
    c1 = ddiv(dmul(dmul(c1, q), _KS_SQRT2PI), dmul(_kd(6), z4))
    c2 = ddiv(dmul(dmul(c2, q), _KS_SQRT2PI), dmul(_kd(72), z7))
    c3 = ddiv(dmul(dmul(c3, q), _KS_SQRT2PI), dmul(_kd(6480), z10))
    var q2 = dexp(ddiv(ddiv(dneg(_KS_PI2), D64_TWO), z2))
    var sqrt3z = dmul(_KS_SQRT3, z)
    var k2extra = D64_ZERO
    var k3extra = D64_ZERO
    for k in range(maxk, 0, -1):
        var ksq = _kd(k * k)
        var qp = dpow(q2, ksq)
        var kspi = dmul(_KS_PI, _kd(k))
        k2extra = dadd(k2extra, dmul(ksq, qp))
        k3extra = dadd(k3extra, dmul(dmul(dmul(dadd(sqrt3z, kspi), dsub(sqrt3z, kspi)), ksq), qp))
    k2extra = dmul(k2extra, ddiv(dmul(_KS_PI2, _KS_SQRT2PI), dmul(_kd(-36), z3)))
    k3extra = dmul(k3extra, ddiv(dmul(_KS_PI2, _KS_SQRT2PI), dmul(_kd(216), z6)))
    c2 = dadd(c2, k2extra)
    c3 = dadd(c3, k3extra)
    var rn = dsqrt(_kd(n))
    c1 = ddiv(c1, rn)
    c2 = ddiv(c2, _kd(n))
    c3 = ddiv(c3, dmul(_kd(n), rn))
    return dadd(dadd(dadd(c0, c1), c2), c3)


def _ks_smirnov(n: Int, x: D64) -> D64:
    """scipy.special.smirnov(n, x) = Pr(D+_n >= x), 1 at and below 0 and 0 from 1 on; the sum is core's (special.smirnov's
    body, core/special_dist_d64.mojo), with its early stop."""
    if dge(x, D64_ONE):
        return D64_ZERO
    if dle(x, D64_ZERO):
        return D64_ONE
    # THE EARLY STOP, BOUNDED (audit-o1, 2026-12-05): on every (n, x) the two-sided tail calls this for (x >= 0.5;
    # n <= 140 with n x^2 > 4; n > 140 with 2.2 <= n x^2 < 370) the terms are unimodal in j (checked in
    # exact logarithms on 339,723 such points, n 2..100000, x on a 0.001 grid: no rise after a fall;
    # logs/audit-o1/smirnov_unimodal.txt). Past the mode each later term is below the current one, so the terms left sum
    # to less than it times their number: stopping when that is below 1e-17 of the sum bounds the dropped tail by 1e-17
    # relative for every n. (A one-sided test at a smaller n x^2 has no term that small: nothing stops early there.)
    return smirnov_sum[True](n, x)


def _ks_log_nfactorial_div_n_pow_n(n: Int) -> D64:
    """`_log_nfactorial_div_n_pow_n`: log(n!/n^n) by Stirling with scipy's eight coefficients."""
    var coeffs: Array[UInt64, 8] = [
        UInt64(0xBF9E4286CB0F5398), UInt64(0x3F7A41A41A41A41A), UInt64(0xBF5F6AB0D9993C7D),
        UInt64(0x3F4B951E2B18FF23), UInt64(0xBF43813813813814), UInt64(0x3F4A01A01A01A01A),
        UInt64(0xBF66C16C16C16C17), UInt64(0x3FB5555555555555),
    ]
    var nd = _kd(n)
    var rn = ddiv(D64_ONE, nd)
    var u = ddiv(rn, nd)
    var poly = coeffs[0]
    for c in range(1, 8):
        poly = dadd(dmul(poly, u), coeffs[c])
    return dadd(dadd(dsub(ddiv(dlog(nd), D64_TWO), nd), ddiv(_KS_LOG2PI, D64_TWO)), dmul(rn, poly))


def sc_kstwo_sf(n: Int, x: D64) -> D64:
    """`kstwo.sf(x, n)`, scipy's `_kolmogn(n, x, cdf=False)` with the deviations above."""
    if dge(x, D64_ONE):
        return D64_ZERO
    if dle(x, D64_ZERO):
        return D64_ONE
    var nd = _kd(n)
    var t = dmul(nd, x)
    if dle(t, D64_ONE):
        if dle(t, D64_HALF):
            return D64_ONE
        var base = dsub(dmul(D64_TWO, t), D64_ONE)
        var prob: D64
        if n <= 140:
            prob = D64_ONE
            var inv = ddiv(D64_ONE, nd)
            for i in range(1, n + 1):
                prob = dmul(prob, dmul(dmul(_kd(i), inv), base))
        else:
            prob = dexp(dadd(_ks_log_nfactorial_div_n_pow_n(n), dmul(nd, dlog(base))))
        return _ks_clip(dsub(D64_ONE, prob))
    if dge(t, _kd(n - 1)):
        return _ks_clip(dmul(D64_TWO, dpow(dsub(D64_ONE, x), nd)))
    if dge(x, D64_HALF):
        return _ks_clip(dmul(D64_TWO, _ks_smirnov(n, x)))
    var nx2 = dmul(t, x)
    if n <= 140:
        if dle(nx2, _kd(4)):
            return _ks_clip(dsub(D64_ONE, _ks_pomeranz_cdf(n, x)))
        return _ks_clip(dmul(D64_TWO, _ks_smirnov(n, x)))
    if dge(nx2, _kd(370)):
        return D64_ZERO
    if dge(nx2, _KS_2_2):
        return _ks_clip(dmul(D64_TWO, _ks_smirnov(n, x)))
    if dge(nx2, _kd(18)):
        return D64_ZERO
    return _ks_clip(dsub(D64_ONE, _ks_pelz_good_cdf(n, x)))


def _ks_two_sided_asymp(n1: Int, n2: Int, kstat: Int) -> Float32:
    """ks_2samp(method='asymp') two-sided: kstwo.sf(D, round(en)), en = m n / (m + n) with m >= n (scipy sorts
    them), round half to even (np.round); D = kstat / (n1 n2) in the double."""
    var big = _kd(max(n1, n2))
    var small = _kd(min(n1, n2))
    var en = ddiv(dmul(big, small), dadd(big, small))
    var fl = dfloor(en)
    var frac = dsub(en, fl)
    var nn = dto_int(fl)
    if dgt(frac, D64_HALF) or (not dlt(frac, D64_HALF) and nn % 2 == 1):
        nn += 1
    if nn < 1:
        return nan[DType.float32]()  # kstwo at n 0 (one row in each sample: en 0.5 rounds to 0) is NaN in scipy
    var d = ddiv(_kd(kstat), dmul(_kd(n1), _kd(n2)))
    return sf64_to_f32(sc_kstwo_sf(nn, d))


def sc_ks_unit(j: Int, s1: ScF, s2: ScF, ylab: ScI, n1_in: Int, n2_in: Int, d: Int, alternative: Int, method: Int,
               labelled: Bool, omit: Bool, lines: Bool, u: ScU, outi: ScI, outf: ScF):
    """Test j: scipy's ks_2samp statistic (the empirical CDFs compared after every distinct pooled value, as exact
    integers i n2 - j n1), its location and sign, and the p-value (the exact one by the tiled stages after this
    unit, sc_ks_exact_init_unit, sc_ks_exact_tile_unit and sc_ks_exact_end_unit; or the asymptotic forms here: the limiting
    one-sample distribution at round(n1 n2 / (n1 + n2)) two-sided (`sc_kstwo_sf`), Hodges' one-sided form as scipy). `labelled`:
    the scorecard KS of one score column against binary codes, sample 1 the events, sample 2 the non-events. `lines`:
    test j reads row j of the samples (d x n1 and d x n2, axis=1), else column j (n1 x d and n2 x d). `omit` (lane
    w731a): a NaN is left out of its sample, the counts are the values that are left, and a sample left empty answers
    NaN; otherwise a NaN in either sample does."""
    var total = n1_in + n2_in
    var ub = j * total
    var step = 1 if lines else d
    var from1 = j * n1_in if lines else j
    var from2 = j * n2_in if lines else j
    var n1 = 0
    if labelled:
        for i in range(n1_in):
            var ev = Int(ylab[i])
            n1 += ev
            u[ub + i] = (UInt64(key(canon(s1[i * d + j]))) << UInt64(1)) | UInt64(1 - ev)
    else:
        n1 = n1_in
        for i in range(n1_in):
            u[ub + i] = UInt64(key(canon(s1[from1 + i * step]))) << UInt64(1)
        for i in range(n2_in):
            u[ub + n1_in + i] = (UInt64(key(canon(s2[from2 + i * step]))) << UInt64(1)) | UInt64(1)
    var n2 = total - n1
    var oi = outi + j * SC_KS_OI
    var of_ = outf + j * SC_KS_OF
    sc_heap_sort_u64(u, ub, total)
    var empty = False
    if omit:
        # the NaNs are the last keys: each leaves its sample
        while total > 0 and (u[ub + total - 1] >> UInt64(1)) == UInt64(0xFFFFFFFF):
            total -= 1
            if (u[ub + total] & UInt64(1)) == UInt64(0):
                n1 -= 1
            else:
                n2 -= 1
        empty = n1 == 0 or n2 == 0
    if empty or (total > 0 and (u[ub + total - 1] >> UInt64(1)) == UInt64(0xFFFFFFFF)):
        # a NaN (the key order puts it last): scipy's nan_policy "propagate", every result NaN, method word -1
        var nan = bitcast[DType.float32](UInt32(0x7FC00000))
        of_[0] = nan
        of_[1] = nan
        of_[2] = nan
        of_[3] = Float32(0)
        oi[0] = Int32(0)
        oi[1] = Int32(-1)
        oi[2] = Int32(n1)
        oi[3] = Int32(n2)
        oi[4] = Int32(0)
        oi[5] = Int32(0)
        return
    var c1 = 0
    var c2 = 0
    var k0 = 0
    var have = False
    var smax = 0
    var smin = 0
    var lmax = Float32(0)
    var lmin = Float32(0)
    while k0 < total:
        var kk = u[ub + k0] >> UInt64(1)
        var k1 = k0
        while k1 < total and (u[ub + k1] >> UInt64(1)) == kk:
            if (u[ub + k1] & UInt64(1)) == UInt64(0):
                c1 += 1
            else:
                c2 += 1
            k1 += 1
        var dlt = c1 * n2 - c2 * n1
        var v = sc_key_value(UInt32(kk))
        if not have or dlt > smax:
            smax = dlt
            lmax = v
        if not have or dlt < smin:
            smin = dlt
            lmin = v
        have = True
        k0 = k1
    var kstat = smax
    var loc = lmax
    var sign = 1
    if alternative == SC_KS_LESS:
        kstat = -smin
        loc = lmin
        sign = -1
    elif alternative == SC_KS_TWO_SIDED and -smin > smax:
        kstat = -smin
        loc = lmin
        sign = -1
    if kstat < 0:
        kstat = 0
    var stat = div(_f32(kstat), _f32(n1 * n2))
    var mode = method
    if mode == SC_KS_AUTO:
        mode = SC_KS_EXACT if max(n1, n2) <= SC_KS_AUTO_MAX_N else SC_KS_ASYMP
    var p = Float32(0)
    if mode == SC_KS_EXACT:
        # the exact p-value is owed to the tiled stages (sc_ks_exact_*_unit), which read k from oi[4:6] and write
        # of_[1]; lane gbdt-gaps-1
        pass
    else:
        var big = _f32(max(n1, n2))
        var small = _f32(min(n1, n2))
        var en = div(mul(big, small), add(big, small))
        var z = mul(sqrtf(en), stat)
        if alternative == SC_KS_TWO_SIDED:
            p = _ks_two_sided_asymp(n1, n2, kstat)
        else:
            var corr = div(mul(mul(Float32(2), z), add(big, mul(Float32(2), small))),
                           mul(sqrtf(mul(mul(big, small), add(big, small))), Float32(3)))
            p = expf(sub(sub(Float32(0), mul(Float32(2), mul(z, z))), corr))
            p = min(max(p, Float32(0)), Float32(1))
    of_[0] = stat
    of_[1] = p
    of_[2] = loc
    of_[3] = Float32(0)
    oi[0] = Int32(sign)
    oi[1] = Int32(mode)
    oi[2] = Int32(n1)
    oi[3] = Int32(n2)
    oi[4] = Int32(kstat >> 31)
    oi[5] = Int32(kstat & 0x7FFFFFFF)


# ---------------------------------------------------------------- logistic regression inference


comptime SC_COV_NONROBUST = 0
comptime SC_COV_HC0 = 1
comptime SC_COV_HC1 = 2
comptime SC_LOGIT_ROW = 3
comptime SC_LOGIT_SCALARS = 9


@always_inline
def sc_logit_entries(k: Int) -> Int:
    """Upper-triangle entries of a k x k symmetric matrix."""
    return k * (k + 1) // 2


@always_inline
def sc_logit_chunks(n: Int) -> Int:
    return (n + SC_LOGIT_CHUNK - 1) // SC_LOGIT_CHUNK


@always_inline
def _softplus(v: Float32) -> Float32:
    """ln(1 + e^v) without overflow: max(v, 0) + log1p(e^-|v|)."""
    var av = abs(v)
    var base = v if v > Float32(0) else Float32(0)
    return add(base, ftz(portable_log1pf(expf(sub(Float32(0), av)))))


@always_inline
def _z(x: ScF, i: Int, pf: Int, icpt: Int, a: Int) -> Float32:
    """Regressor a of row i: 1 for the intercept (first), then the features."""
    if icpt != 0:
        if a == 0:
            return Float32(1)
        return x[i * pf + a - 1]
    return x[i * pf + a]


def sc_logit_row_unit(i: Int, x: ScF, y: ScI, beta: ScF, pf: Int, icpt: Int, wrow: ScF):
    """Row i: eta = z_i . beta (ascending), the weight p (1 - p), the residual y - p and the log-likelihood term
    -ln(1 + e^-eta) for an event, -ln(1 + e^eta) otherwise."""
    var k = pf + icpt
    var eta = Float32(0)
    for a in range(k):
        eta = add(eta, mul(_z(x, i, pf, icpt, a), beta[a]))
    var p = div(Float32(1), add(Float32(1), expf(sub(Float32(0), eta))))
    var yi = Int(y[i])
    wrow[SC_LOGIT_ROW * i] = mul(p, sub(Float32(1), p))
    wrow[SC_LOGIT_ROW * i + 1] = sub(_f32(yi), p)
    if yi != 0:
        wrow[SC_LOGIT_ROW * i + 2] = sub(Float32(0), _softplus(sub(Float32(0), eta)))
    else:
        wrow[SC_LOGIT_ROW * i + 2] = sub(Float32(0), _softplus(eta))


@always_inline
def _entry_ab(ent: Int, k: Int) -> Tuple[Int, Int]:
    var a = 0
    var e = ent
    while e >= k - a:
        e -= k - a
        a += 1
    return (a, a + e)


def sc_logit_part_unit(t: Int, x: ScF, y: ScI, pf: Int, icpt: Int, n: Int, robust: Bool, wrow: ScF, part: ScF,
                       ipart: ScI):
    """t = ent * chunks + c: chunk c's partial of entry ent: the information sum w z_a z_b (ent < E), the meat sum
    e^2 z_a z_b (robust, E <= ent < 2E), the log-likelihood (next) and the event count (last)."""
    var k = pf + icpt
    var ne = sc_logit_entries(k)
    var nch = sc_logit_chunks(n)
    var ent = t // nch
    var c = t - ent * nch
    var lo = c * SC_LOGIT_CHUNK
    var hi = min(lo + SC_LOGIT_CHUNK, n)
    var meat_n = ne if robust else 0
    if ent == ne + meat_n + 1:
        var cnt = 0
        for i in range(lo, hi):
            cnt += Int(y[i])
        ipart[c] = Int32(cnt)
        return
    var acc = Float32(0)
    if ent == ne + meat_n:
        for i in range(lo, hi):
            acc = add(acc, wrow[SC_LOGIT_ROW * i + 2])
    else:
        var is_meat = ent >= ne
        var ab = _entry_ab(ent - ne if is_meat else ent, k)
        for i in range(lo, hi):
            var wt: Float32
            if is_meat:
                var r = wrow[SC_LOGIT_ROW * i + 1]
                wt = mul(r, r)
            else:
                wt = wrow[SC_LOGIT_ROW * i]
            acc = add(acc, mul(wt, mul(_z(x, i, pf, icpt, ab[0]), _z(x, i, pf, icpt, ab[1]))))
    part[t] = acc


def sc_logit_fold_unit(ent: Int, pf: Int, icpt: Int, n: Int, robust: Bool, part: ScF, ipart: ScI, hmat: ScF,
                       mmat: ScF, sc: ScF):
    """Entry ent folded over the chunks in ascending order into the information matrix H, the meat M, the
    log-likelihood (sc[0]) or the event count (sc[9], an exact integer below 2^24)."""
    var k = pf + icpt
    var ne = sc_logit_entries(k)
    var nch = sc_logit_chunks(n)
    var meat_n = ne if robust else 0
    if ent == ne + meat_n + 1:
        var cnt = 0
        for c in range(nch):
            cnt += Int(ipart[c])
        sc[SC_LOGIT_SCALARS] = _f32(cnt)
        return
    var acc = Float32(0)
    for c in range(nch):
        acc = add(acc, part[ent * nch + c])
    if ent == ne + meat_n:
        sc[0] = acc
        return
    var is_meat = ent >= ne
    var ab = _entry_ab(ent - ne if is_meat else ent, k)
    var dst = mmat if is_meat else hmat
    dst[ab[0] * k + ab[1]] = acc
    dst[ab[1] * k + ab[0]] = acc


@always_inline
def sc_ndtri(p: Float32) -> Float32:
    """The standard normal quantile: Wichura's AS 241 PPND7 (checks/numerics.mojo `identical_ndtri`, the family's
    one float32 quantile, as mcrisk's `mc_nppf`). Acklam's rational form that stood here cancels in float32: its
    central denominator is a sum of terms near 1 that ends near 0.005 at p = 0.975, so the quotient lost four digits
    (1.9598706 for 1.9599640, 1.6448606 for 1.6448536; lane native-triage probe, Mac CPU column)."""
    return ftz(identical_ndtri(ftz(p)))


@always_inline
def sc_logit_bounds(b_: Float32, se: Float32, qz: Float32) -> Tuple[Float32, Float32]:
    """One parameter's normal interval (b - qz se, b + qz se): the one expression of the fit's intervals
    (`sc_logit_solve_unit`) and of `sc_logit_conf_int` (lane audit-python)."""
    var w = mul(qz, se)
    return (sub(b_, w), add(b_, w))


def sc_logit_conf_int(k: Int, alpha: Float32, beta: ScF, bse: ScF, dst: ScF):
    """`LogitInferenceResults.conf_int(alpha)` at a level other than the fit's: dst (k x 2, row-major) holds
    b -/+ z(1 - alpha / 2) se from the fitted float32 params and bse, by the fit's own quantile and bounds, so a
    level gives the bits the fit gives at it. Host, O(k) over the parameters (lane audit-python: this was a
    refusal decided in Python)."""
    var qz = sc_ndtri(sub(Float32(1), mul(Float32(0.5), alpha)))
    for a in range(k):  # small-loop(parameters)
        var lh = sc_logit_bounds(beta[a], bse[a], qz)
        dst[2 * a] = lh[0]
        dst[2 * a + 1] = lh[1]


def sc_logit_solve_unit(pf: Int, icpt: Int, n: Int, cov_type: Int, lam: Float32, alpha: Float32, beta: ScF,
                        hmat: ScF, mmat: ScF, work: ScF, out_vec: ScF, out_cov: ScF, sc: ScF, status: ScI):
    """One unit: H plus lam on the penalized (non-intercept) diagonal, its Cholesky factor L (status 1 when H is not
    positive definite), L's inverse, H^-1 = L^-T L^-1, the covariance (H^-1, or H^-1 M H^-1 for HC0, times
    n / (n - k) for HC1), and the statistics: bse, z, two-sided normal p-values, the confidence interval, llnull
    (the constant-only model), llr and its chi-squared p-value, McFadden's pseudo R^2, AIC and BIC. work holds
    3 k^2 words."""
    var k = pf + icpt
    var lmat = work
    var linv = work + k * k
    var tmp = linv + k * k
    for a in range(icpt, k):
        hmat[a * k + a] = add(hmat[a * k + a], lam)
    for r in range(k * k):
        lmat[r] = Float32(0)
        linv[r] = Float32(0)
    for jc in range(k):
        var s = hmat[jc * k + jc]
        for qx in range(jc):
            s = sub(s, mul(lmat[jc * k + qx], lmat[jc * k + qx]))
        if not (s > Float32(0)):
            status[0] = Int32(1)
            return
        var dj = sqrtf(s)
        lmat[jc * k + jc] = dj
        for i in range(jc + 1, k):
            var t = hmat[i * k + jc]
            for qx in range(jc):
                t = sub(t, mul(lmat[i * k + qx], lmat[jc * k + qx]))
            lmat[i * k + jc] = div(t, dj)
    # L^-1 by forward substitution, column by column
    for c in range(k):
        linv[c * k + c] = div(Float32(1), lmat[c * k + c])
        for i in range(c + 1, k):
            var t = Float32(0)
            for qx in range(c, i):
                t = add(t, mul(lmat[i * k + qx], linv[qx * k + c]))
            linv[i * k + c] = div(sub(Float32(0), t), lmat[i * k + i])
    # H^-1 = L^-T L^-1 into out_cov
    for a in range(k):
        for b in range(k):
            var t = Float32(0)
            for qx in range(max(a, b), k):
                t = add(t, mul(linv[qx * k + a], linv[qx * k + b]))
            out_cov[a * k + b] = t
    if cov_type != SC_COV_NONROBUST:
        # tmp = H^-1 M, then cov = tmp H^-1
        for a in range(k):
            for b in range(k):
                var t = Float32(0)
                for qx in range(k):
                    t = add(t, mul(out_cov[a * k + qx], mmat[qx * k + b]))
                tmp[a * k + b] = t
        var scale = Float32(1)
        if cov_type == SC_COV_HC1:
            scale = div(_f32(n), _f32(n - k))
        for a in range(k):
            for b in range(k):
                var t = Float32(0)
                for qx in range(k):
                    t = add(t, mul(tmp[a * k + qx], out_cov[qx * k + b]))
                lmat[a * k + b] = mul(t, scale)
        for r in range(k * k):
            out_cov[r] = lmat[r]
    var qz = sc_ndtri(sub(Float32(1), mul(Float32(0.5), alpha)))
    for a in range(k):
        var b_ = beta[a]
        var se = sqrtf(out_cov[a * k + a])
        var zv = div(b_, se)
        out_vec[a] = b_
        out_vec[k + a] = se
        out_vec[2 * k + a] = zv
        out_vec[3 * k + a] = d_gammaincc_f32(Float32(0.5), mul(Float32(0.5), mul(zv, zv)))
        var lh = sc_logit_bounds(b_, se, qz)
        out_vec[4 * k + a] = lh[0]
        out_vec[5 * k + a] = lh[1]
    var llf = sc[0]
    var n1 = Int(sc[SC_LOGIT_SCALARS])
    var n0 = n - n1
    var n_f = _f32(n)
    var llnull = Float32(0)
    if n1 > 0:
        llnull = add(llnull, mul(_f32(n1), logf(div(_f32(n1), n_f))))
    if n0 > 0:
        llnull = add(llnull, mul(_f32(n0), logf(div(_f32(n0), n_f))))
    # statsmodels 0.15.0 discrete/discrete_model.py:216: df_model = rank(exog) - 1 whether or not exog holds a
    # constant (api-gaps-tab: it was k - icpt, one more without an intercept); chi2.sf with 0 degrees of freedom and
    # 1 - llf / llnull at llnull = 0 are the IEEE results (NaN, an infinity), as statsmodels gives them
    _ = icpt
    var df_model = k - 1
    var llr = mul(Float32(2), sub(llf, llnull))
    var llr_p = nan[DType.float32]()
    if df_model > 0:
        llr_p = d_gammaincc_f32(mul(Float32(0.5), _f32(df_model)), mul(Float32(0.5), max(llr, Float32(0))))
    sc[1] = llnull
    sc[2] = llr
    sc[3] = llr_p
    sc[4] = sub(Float32(1), div(llf, llnull))
    sc[5] = add(mul(Float32(-2), llf), mul(Float32(2), _f32(k)))
    sc[6] = add(mul(Float32(-2), llf), mul(_f32(k), logf(n_f)))
    sc[7] = _f32(df_model)
    sc[8] = _f32(n - k)
    status[0] = Int32(0)

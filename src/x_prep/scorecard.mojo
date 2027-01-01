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
admit the monotone sequences as their limiting case; the three automatic words are optbinning's: a fixed decision tree over
the prebins' event rates (`_decided_trend`) picks one trend and that trend alone is searched, of ascending, descending, peak
and valley for "auto", of the first two for "auto_asc_desc" (by a tree of its own), and for "auto_heuristic" the trend of
"auto" with peak_heuristic and valley_heuristic for peak and valley. The change point of those two is the prebin of the
highest or the lowest event rate, and each side of it is held by itself (`_rule`: still a condition of consecutive groups);
a categorical feature, whose categories stand in the order of their event rates, is ascending whatever trend is named;
"convex", "concave"
and gamma are none, and run the walk of 'all' over the recurrence's table (`_dp_all[True]`, the same limit, a count of turns
that is the same on every column, and the same statuses; optbinning's solver stops at a time instead, and proves the same
optimum OPTIMAL when it has enough); (4) the state table is max_n_bins x max_n_prebins^2 x 2 words per feature.
"""
from std.memory import bitcast
from std.math import nan
from checks.numerics import ftz, identical_ndtri
from core.softplus32 import softplus32 as _softplus
from x_prep.common import key, canon
from x_prep.prims import add, sub, mul, div, logf, expf, sqrtf
from x_prep.prims import quantile_lerp_frac  # audit w530-t20a: the one interpolation body (sc_lerp folded onto it)
from x_prep.common import F32_MAX
from x_prep.prims import _f32  # audit w956a: out of x_prep/markers.mojo, whose units this file does not run
from core.d64_words import dfrom_f32, dge, dle
from core.heap_words import heap_sort_ascending
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, dceil_int, ddiv, deq, dfloor, dfrom_int, dgt, dlog, dlt, dmul, dsub, dto_f32, dto_int, dw
# (lane w962) the KS tests' words alone: their tails, which read a law, are the stage of x_prep/ks_tail.mojo, so an edit of a law
# does not rebuild what compiles this file. The names are imported back for this module's importers
from x_prep.ks_record import (
    SC_KS_TWO_SIDED, SC_KS_LESS, SC_KS_GREATER, SC_KS_AUTO, SC_KS_EXACT, SC_KS_ASYMP, SC_KS_AUTO_MAX_N, SC_KS_OI, SC_KS_OF, sc_ks_k,
)

comptime ScF = MutPointer[Float32, MutAnyOrigin]
comptime ScI = MutPointer[Int32, MutAnyOrigin]
comptime ScU = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def sc_f32(address: Int) -> ScF:
    return ScF(unsafe_from_address=address)


@always_inline
def sc_i32(address: Int) -> ScI:
    return ScI(unsafe_from_address=address)


comptime SC_PREBIN_CART = 0
comptime SC_PREBIN_QUANTILE = 1
comptime SC_PREBIN_UNIFORM = 2
comptime SC_PREBIN_MDLP = 3

comptime SC_TREND_NONE = 0
comptime SC_TREND_ASCENDING = 1
comptime SC_TREND_DESCENDING = 2
comptime SC_TREND_PEAK = 3
comptime SC_TREND_VALLEY = 4
comptime SC_TREND_AUTO = 5
comptime SC_TREND_AUTO_ASC_DESC = 6
comptime SC_TREND_AUTO_HEURISTIC = 7
# the change point is the prebin of the highest (peak) or lowest (valley) event rate, the first on a tie
comptime SC_TREND_PEAK_HEURISTIC = 8
comptime SC_TREND_VALLEY_HEURISTIC = 9
# of every three groups, consecutive or not, twice the middle one's event rate against the sum of the outer two's: `_walk`
comptime SC_TREND_CONVEX = 10
comptime SC_TREND_CONCAVE = 11

comptime SC_KIND_NUMERIC = 0
comptime SC_KIND_CATEGORICAL = 1

comptime SC_STATUS_OPTIMAL = 0
comptime SC_STATUS_INFEASIBLE = 1
comptime SC_STATUS_NO_VALUES = 2
# optbinning's words of a solver stopped by its limit, here SC_ALL_VISITS: a binning found, or none
comptime SC_STATUS_FEASIBLE = 3
comptime SC_STATUS_UNKNOWN = 4
#: a split the caller fixed lies beside a pure prebin: the caller refuses (the first split word holds it)
comptime SC_STATUS_FIXED_LOST = 5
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
comptime SCQ_CUT_LOW = 13  # cat_cutoff as given, binary64 in two words (0: None): this one the low half, SCQ_CUT_HIGH the high
comptime SCQ_HAS_CAT = 14
comptime SCQ_MAX_EV = 15
comptime SCQ_MAX_NEV = 16
comptime SCQ_CUT_HIGH = 17
comptime SCQ_LEAVES = 18  # the leaves the tree stops at (max_n_prebins; SCQ_M may be larger: 'mdlp' counts its own)
comptime SCQ_WORDS = 19
# the plan's float words (qf): min_event_rate_diff, max_pvalue's critical z squared (0: None), 1 for the policy 'all', gamma
comptime SCQF_WORDS = 4

# THE OPTIONS OF ONE FIT (user_splits, user_splits_fixed, class_weight, outlier_detector, split_digits, optbinning's names). Each
# follows optbinning 1.1.0 (binning/binning.py `_fit`, binning/outlier.py, binning/preprocessing.py): the caller's splits are the
# prebins; a fixed one is never merged away; class_weight is a weight a record: it weighs the tree's impurity and every event
# rate (the table's, the trend's and min_event_rate_diff's, max_pvalue's test, the mean rate of an unseen category), and leaves
# the counts, and the WoE, IV and JS, whose shares of one class no weight of that class moves; an outlier is no record of the
# fit (`_kept`); a split is rounded before the values are counted, so the table is the table of the splits it shows. Words that
# stand after the d words of the request's `kinds` when its method word has SC_MORE added, so a fit without them carries and reads
# none. A binary64 option is two words, the low one first
comptime SC_MORE = 4
comptime SCX_SCALE = 0  # split_digits: 10 to that power; for -k digits, -k (0: the splits as they are)
comptime SCX_OUTLIER = 1  # SC_OUTLIER_*
comptime SCX_WEIGHTED = 2  # class_weight: 0 none, 1 the two weights below, 2 'balanced' over every row
comptime SCX_W0 = 3  # the non-events' weight, a float32's bits
comptime SCX_W1 = 4  # the events'
comptime SCX_A = 5  # binary64: the lower quantile; the interval's length; the z-score's threshold
comptime SCX_B = 7  # binary64: the upper quantile; -; the z-score's 0.6745
comptime SCX_K = 9  # binary64: the range's factor
comptime SCX_USERS = 11  # the entries of user_splits
comptime SCX_PREBINS = 12  # the prebins they make (0: user_splits not given)
comptime SCX_FIXED = 13  # 1: a split is fixed
comptime SCX_HEAD = 14  # then the entries' float32 bits, ascending; the prebin of each; one fixed flag a prebin (the split after it)

comptime SC_OUTLIER_NONE = 0
comptime SC_OUTLIER_ETI = 1
comptime SC_OUTLIER_HDI = 2
comptime SC_OUTLIER_ZSCORE = 3
#: the bit of a prebin's start that says its split is fixed, while the refinement moves the starts
comptime SC_FIXED_BIT = Int32(1 << 30)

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
comptime SCF_UNSEEN_GIVEN = 2  # 1: the caller gave cat_unknown (written by the function's entry)
comptime SCF_UNSEEN = 3  # cat_unknown, else the mean event rate: what a category not in the fit transforms to
comptime SCF_HEAD = 4
#: `sc_bin_row`'s answer for a category that was not in the fit
comptime SC_ROW_UNSEEN = -1

comptime SC_LN2 = Float32(0.6931472)
comptime SC_PI = Float32(3.1415927)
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
    categorical), the prebins (T, E, start, prefix T, prefix E, flags, leaves lo / hi / cut), the group list,
    `_dp_all`'s three lists of a level and the recurrence's back pointers."""
    var cat_words = n if has_cat != 0 else 0
    return 2 * n + cat_words + 9 * (m_max + 2) + 4 * (max_nb + 1) + sc_dp_words(max_nb, m_max)


@always_inline
def sc_wf_stride(n: Int, max_nb: Int, m_max: Int) -> Int:
    """Float scratch words per feature: the atom values (n), the prebin cut values, the leaf improvements,
    `_dp_all`'s two lists of a level, the recurrence's values, the groups' rates (`_rates`) and their IVs (`_group_ivs`)."""
    return n + 2 * (m_max + 2) + 2 * (max_nb + 1) + sc_dp_words(max_nb, m_max) + 4 * m_max * m_max


# ---------------------------------------------------------------- small helpers


@always_inline
def sc_key_value(k: UInt32) -> Float32:
    """The float32 word of a (non-NaN) `key`: the inverse of x_prep/common.mojo `key`."""
    if (k & UInt32(0x80000000)) != UInt32(0):
        return bitcast[DType.float32](k & UInt32(0x7FFFFFFF))
    return bitcast[DType.float32](~k)


@always_inline
def sc_heap_sort_u64(u: ScU, base: Int, n: Int):
    """In-place heapsort of u[base : base + n] ascending (integer keys: one order, one answer)."""
    heap_sort_ascending[DType.uint64](u.unsafe_offset(base), n)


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
    var cutoff: D64  # cat_cutoff (0: None)
    var has_cat: Int
    var max_ev: Int
    var max_nev: Int
    var diff: Float32
    var z2: Float32  # max_pvalue's critical z squared (0: no test)
    var all_pairs: Bool  # max_pvalue_policy 'all'
    var more: Bool  # the fit has the option words SCX_*
    var pinned: Bool  # a split is fixed (`sc_bin_fit_sorted` sets it once the prebins are made)
    var leaves: Int
    var gamma: Float32  # as given; over the prebins' records once they are counted
    var turn: Int  # the heuristic trends' change point, a prebin (`sc_bin_fit_sorted` sets it)


@always_inline
def sc_plan(q: ScI, qf: ScF) -> ScPlan:
    return ScPlan(Int(q[unsafe_offset=SCQ_N]), Int(q[unsafe_offset=SCQ_D]), Int(q[unsafe_offset=SCQ_S]), Int(q[unsafe_offset=SCQ_METHOD]) % SC_MORE, Int(q[unsafe_offset=SCQ_M]),
                  Int(q[unsafe_offset=SCQ_MIN_PREBIN]), Int(q[unsafe_offset=SCQ_MIN_BIN]), Int(q[unsafe_offset=SCQ_MAX_BIN]), Int(q[unsafe_offset=SCQ_MIN_NB]),
                  Int(q[unsafe_offset=SCQ_MAX_NB]), Int(q[unsafe_offset=SCQ_TREND]), Int(q[unsafe_offset=SCQ_MIN_EV]), Int(q[unsafe_offset=SCQ_MIN_NEV]),
                  _join64(q[unsafe_offset=SCQ_CUT_LOW], q[unsafe_offset=SCQ_CUT_HIGH]), Int(q[unsafe_offset=SCQ_HAS_CAT]), Int(q[unsafe_offset=SCQ_MAX_EV]), Int(q[unsafe_offset=SCQ_MAX_NEV]), qf[unsafe_offset=0],
                  qf[unsafe_offset=1], qf[unsafe_offset=2] != Float32(0), Int(q[unsafe_offset=SCQ_METHOD]) >= SC_MORE, False,
                  Int(q[unsafe_offset=SCQ_LEAVES]), qf[unsafe_offset=3], 0)


@always_inline
def sc_more_words(users: Int, prebins: Int) -> Int:
    """The option words after the kinds: the head, two words an entry of user_splits, one a prebin."""
    return SCX_HEAD + 2 * users + prebins


@always_inline
def _join64(low: Int32, high: Int32) -> D64:
    return UInt64(bitcast[DType.uint32](low)) | (UInt64(bitcast[DType.uint32](high)) << UInt64(32))


@always_inline
def _word64(p: ScI, at: Int) -> D64:
    return _join64(p[unsafe_offset=at], p[unsafe_offset=at + 1])


@always_inline
def _rec64(u: ScU, at: Int) -> D64:
    """The value of a sorted record (key << 1 | event), exact."""
    return dfrom_f32(sc_key_value(UInt32(u[unsafe_offset=at] >> UInt64(1))))


@always_inline
def _first_at_least(u: ScU, base: Int, cnt: Int, v: D64, above: Bool) -> Int:
    """The first of the cnt sorted records whose value is >= v (`above`: > v); cnt when none is."""
    var lo = 0
    var hi = cnt
    while lo < hi:
        var mid = (lo + hi) // 2
        var x = _rec64(u, base + mid)
        if dlt(x, v) or (above and deq(x, v)):
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _percentile64(u: ScU, base: Int, cnt: Int, q: D64) -> D64:
    """numpy's linear percentile of the sorted records, q in [0, 1]: the lerp from the nearer end."""
    var v = dmul(q, dfrom_int(cnt - 1))
    var f = dfloor(v)
    var i = min(max(dto_int(f), 0), cnt - 1)
    var a = _rec64(u, base + i)
    var b = _rec64(u, base + min(i + 1, cnt - 1))
    var t = dsub(v, f)
    var gap = dsub(b, a)
    if dge(t, D64_HALF):
        return dsub(b, dmul(gap, dsub(D64_ONE, t)))
    return dadd(a, dmul(gap, t))


@always_inline
def _nth_gap(u: ScU, base: Int, cnt: Int, at: Int, m: D64, k: Int) -> D64:
    """The k-th smallest (from 0) of |value - m| over the sorted records, `at` the first record >= m: the distances left of m
    and right of it are two sorted lists, so the split of the k + 1 smallest between them is found by bisection."""
    var lo = max(0, k + 1 - (cnt - at))
    var hi = min(k + 1, at)
    while lo < hi:
        var i = (lo + hi) // 2
        # i from the left, k + 1 - i from the right: enough when the right's last is no larger than the left's next
        if dle(dsub(_rec64(u, base + at + k - i), m), dsub(m, _rec64(u, base + at - 1 - i))):
            hi = i
        else:
            lo = i + 1
    var j = k + 1 - lo
    if lo == 0:
        return dsub(_rec64(u, base + at + j - 1), m)
    var left = dsub(m, _rec64(u, base + at - lo))
    if j == 0:
        return left
    var right = dsub(_rec64(u, base + at + j - 1), m)
    return right if dlt(left, right) else left


@always_inline
def _is_far(v: D64, m: D64, mad: D64, scale: D64, threshold: D64) -> Bool:
    """The modified z-score |0.6745 (v - m) / mad| above the threshold (a zero mad: any value but m)."""
    var gap = dsub(v, m)
    if dlt(gap, D64_ZERO):
        gap = dsub(m, v)
    if deq(mad, D64_ZERO):
        return dgt(gap, D64_ZERO)
    return dgt(ddiv(dmul(scale, gap), mad), threshold)


@always_inline
def _kept(u: ScU, base: Int, cnt: Int, which: Int, x: ScI) -> Tuple[Int, Int]:
    """The records [first, last) an outlier detector keeps of cnt >= 1 sorted ones, in binary64: Tukey's fences (an interval of
    the share `interval_length` of the values, with equal tails or the shortest, widened by k times its length on each side), or
    Iglewicz and Hoaglin's modified z-score. Each keeps one interval of values, so its ends are found by bisection."""
    if which == SC_OUTLIER_ZSCORE:
        var m = dmul(D64_HALF, dadd(_rec64(u, base + (cnt - 1) // 2), _rec64(u, base + cnt // 2)))
        var at = _first_at_least(u, base, cnt, m, False)
        var mad = dmul(D64_HALF, dadd(_nth_gap(u, base, cnt, at, m, (cnt - 1) // 2), _nth_gap(u, base, cnt, at, m, cnt // 2)))
        var threshold = _word64(x, SCX_A)
        var scale = _word64(x, SCX_B)
        var lo = 0
        var hi = at
        while lo < hi:
            var mid = (lo + hi) // 2
            if _is_far(_rec64(u, base + mid), m, mad, scale, threshold):
                lo = mid + 1
            else:
                hi = mid
        var first = lo
        lo = at
        hi = cnt
        while lo < hi:
            var mid = (lo + hi) // 2
            if _is_far(_rec64(u, base + mid), m, mad, scale, threshold):
                hi = mid
            else:
                lo = mid + 1
        return (first, lo)
    var low: D64
    var high: D64
    if which == SC_OUTLIER_ETI:
        low = _percentile64(u, base, cnt, _word64(x, SCX_A))
        high = _percentile64(u, base, cnt, _word64(x, SCX_B))
    else:
        # optbinning 1.1.0 binning/outlier.py `RangeDetector`, 'HDI': the shortest of the intervals from the i-th sorted value to
        # the (i + s)-th, s = ceil(interval_length cnt), the first on a tie. (Where s is all the values, optbinning's search is over
        # nothing and numpy raises; here the interval is the whole range, so no value is an outlier)
        var step = dceil_int(dmul(_word64(x, SCX_A), dfrom_int(cnt)))
        low = _rec64(u, base)
        high = _rec64(u, base + min(step, cnt - 1))
        var width = dsub(high, low)
        for i in range(1, cnt - step):  # the feature's intervals, in order: one subtraction each
            var a = _rec64(u, base + i)
            var b = _rec64(u, base + i + step)
            var wide = dsub(b, a)
            if dlt(wide, width):
                width = wide
                low = a
                high = b
    var reach = dmul(_word64(x, SCX_K), dsub(high, low))
    var first = _first_at_least(u, base, cnt, dsub(low, reach), False)
    # (a negative k below -1/2 crosses the fences: every value is outside one of them)
    return (first, max(first, _first_at_least(u, base, cnt, dadd(high, reach), True)))


@always_inline
def _rint64(p: D64) -> Int:
    """The whole number nearest p, |p| <= 2^52, a half to even."""
    var f = dfloor(p)
    var part = dsub(p, f)
    var whole = dto_int(f)
    if dgt(part, D64_HALF) or (deq(part, D64_HALF) and (whole & 1) != 0):
        whole += 1
    return whole


@always_inline
def sc_round_split(v: Float32, scale: Int) -> Float32:
    """numpy.round(v, digits) of a split. scale = 10^digits <= 10^8: rint(v scale) / scale in binary64, where the product is
    exact; a value of 2^24 or more is whole already. scale = -k, for -k digits (k <= 39, where every float32 rounds to 0):
    rint(v / 10^k) 10^k; a quotient of 2^52 or more is whole already."""
    if scale < 0:
        var ten = D64_ONE
        for _ in range(-scale):  # small-loop(at most 39 digits)
            ten = dmul(ten, dfrom_int(10))
        var parts = ddiv(dfrom_f32(v), ten)
        if not (dlt(dabs(parts), dfrom_int(1 << 52))):
            return v
        return ftz(dto_f32(dmul(dfrom_int(_rint64(parts)), ten)))
    if not (abs(v) < Float32(16777216.0)):
        return v
    var by = dfrom_int(scale)
    return ftz(dto_f32(ddiv(dfrom_int(_rint64(dmul(dfrom_f32(v), by))), by)))


@fieldwise_init
struct ScCut(Copyable, Movable):
    var cut: Int
    var imp: Float32


@always_inline
def _pos_atom(p: Int, ordp: ScI, cat: Bool) -> Int:
    if cat:
        return Int(ordp[unsafe_offset=p])
    return p


@always_inline
def _gini_n(e: Int, t: Int) -> Float32:
    """t times the Gini impurity of a node, halved: e (t - e) / t."""
    if t <= 0:
        return Float32(0)
    return div(mul(_f32(e), _f32(t - e)), _f32(t))


@always_inline
def _gini_w(e: Int, t: Int, w0: Float32, w1: Float32) -> Float32:
    """`_gini_n` of a node whose events weigh w1 and non-events w0."""
    var a = mul(w1, _f32(e))
    var b = mul(w0, _f32(t - e))
    var s = add(a, b)
    if not (s > Float32(0)):
        return Float32(0)
    return mul(a, div(b, s))  # (b / s <= 1: no weight overflows the product)


@always_inline
def _node[WEIGHTED: Bool](e: Int, t: Int, w0: Float32, w1: Float32) -> Float32:
    comptime if WEIGHTED:
        return _gini_w(e, t, w0, w1)
    else:
        return _gini_n(e, t)


@always_inline
def _cart_best[WEIGHTED: Bool](lo: Int, hi: Int, msl: Int, at: ScI, ae: ScI, ordp: ScI, cat: Bool, w0: Float32,
                               w1: Float32) -> ScCut:
    """scikit-learn's best split of one node over positions [lo, hi) (one feature, Gini, min_samples_leaf msl):
    the cut c (left [lo, c)) minimizing the children's weighted impurity, the first one on a tie; -1 when the node
    is pure, too small, or no cut leaves msl records on both sides. The improvement is the node's weighted impurity
    minus the children's (the best-first priority, up to the constant 2 / n). WEIGHTED (class_weight): the impurities
    count an event w1 times and a non-event w0 times; msl counts records, as scikit-learn's does."""
    var nt = 0
    var ne_ = 0
    for p in range(lo, hi):
        var a = _pos_atom(p, ordp, cat)
        nt += Int(at[unsafe_offset=a])
        ne_ += Int(ae[unsafe_offset=a])
    if nt < 2 * msl or ne_ == 0 or ne_ == nt or hi - lo < 2:
        return ScCut(-1, Float32(0))
    var best = -1
    var bscore = F32_MAX
    var lt = 0
    var le = 0
    for c in range(lo + 1, hi):
        var a = _pos_atom(c - 1, ordp, cat)
        lt += Int(at[unsafe_offset=a])
        le += Int(ae[unsafe_offset=a])
        if lt < msl:
            continue
        if nt - lt < msl:
            break
        var score = add(_node[WEIGHTED](le, lt, w0, w1), _node[WEIGHTED](ne_ - le, nt - lt, w0, w1))
        if score < bscore:
            bscore = score
            best = c
    if best < 0:
        return ScCut(-1, Float32(0))
    return ScCut(best, sub(_node[WEIGHTED](ne_, nt, w0, w1), bscore))


@always_inline
def _cart_cut(weighted: Bool, lo: Int, hi: Int, msl: Int, at: ScI, ae: ScI, ordp: ScI, cat: Bool, w0: Float32,
              w1: Float32) -> ScCut:
    """`_cart_best` of one node: the weighted impurity only where class_weight was given."""
    if weighted:
        return _cart_best[True](lo, hi, msl, at, ae, ordp, cat, w0, w1)
    return _cart_best[False](lo, hi, msl, at, ae, ordp, cat, w0, w1)


#: optbinning's MDLP evaluates at most this many split points a node (its max_candidates)
comptime SC_MDLP_CANDIDATES = 32


@fieldwise_init
struct ScMdlp(Copyable, Movable):
    var cut: Int  # the first atom above the split (-1: no split gains)
    var value: Float32
    var again: Bool  # the criterion accepts the split, so its two sides are searched in turn


@always_inline
def _entropy64(e: Int, t: Int) -> D64:
    """The entropy, in nats, of t > 0 records with e events."""
    if e <= 0 or e >= t:
        return D64_ZERO
    var n = dfrom_int(t)
    var p = ddiv(dfrom_int(e), n)
    var r = ddiv(dfrom_int(t - e), n)
    return dsub(D64_ZERO, dadd(dmul(r, dlog(r)), dmul(p, dlog(p))))


@always_inline
def _mdlp_point(place: Int, hi: Int, at: ScI, ae: ScI) -> Bool:
    """Is `place` a split point of a node that ends before atom hi: 2 a, the value of atom a, or 2 a + 1, its midpoint with the
    next one? The points stand where the class changes from one sorted record to the next (binning/mdlp.py `_find_split`), of
    one value the non-events first (the reference's sort leaves equal values in no stated order): inside a value that holds
    both classes, and between two values when the last record of the first and the first of the second differ."""
    var a = place // 2
    var e = Int(ae[unsafe_offset=a])
    if place % 2 == 0:
        return e > 0 and e < Int(at[unsafe_offset=a])
    return a + 1 < hi and (e > 0) != (Int(ae[unsafe_offset=a + 1]) == Int(at[unsafe_offset=a + 1]))


@always_inline
def _mdlp_split(lo: Int, hi: Int, msl: Int, at: ScI, ae: ScI, av: ScF) -> ScMdlp:
    """optbinning 1.1.0's MDLP on one node, the atoms [lo, hi) (binning/mdlp.py, Fayyad and Irani's criterion): of the points
    where the class changes (`_mdlp_point`), the one of largest entropy gain above 0, the first on a tie, with msl records on
    both sides; past 32 points, of the 32 percentiles from 1 to 100 of them. The records at or below the point are the left
    side of the search. (The table counts a value equal to a split above it, the reference's too: a split at a value that holds
    both classes moves that value over.) `again`: the gain exceeds (ln(n - 1) + ln 7 - 2 (E - E1 - E2)) / n, the description
    length of the split (3^k - 2 is 7: a gain above 0 needs both classes; a side of one class has entropy 0, whatever its own
    k)."""
    var res = ScMdlp(-1, Float32(0), False)
    var nt = 0
    var ne_ = 0
    var held = 0
    for a in range(lo, hi):
        nt += Int(at[unsafe_offset=a])
        ne_ += Int(ae[unsafe_offset=a])
        held += (1 if _mdlp_point(2 * a, hi, at, ae) else 0) + (1 if _mdlp_point(2 * a + 1, hi, at, ae) else 0)
    if held == 0 or nt < 2 * msl:
        return res^
    var n = dfrom_int(nt)
    var whole = _entropy64(ne_, nt)
    var best = D64_ZERO
    var sides = D64_ZERO  # E1 + E2 of the best split
    # the points in ascending order: `index` the last one formed, `cur` its value, `stop` the first atom above it, `place` the
    # next one to look at; the records at or below a split: atoms [lo, q)
    var index = -1
    var cur = Float32(0)
    var stop = lo
    var place = 2 * lo
    var q = lo
    var lt = 0
    var le = 0
    var seen = lo
    for i in range(min(held, SC_MDLP_CANDIDATES)):
        var low_at = i
        var rem = 0
        if held > SC_MDLP_CANDIDATES:
            # percentile 1 + 99 i / 31 of the points: the place (held - 1) (31 + 99 i) / 3100
            var num = (held - 1) * (31 + 99 * i)
            low_at = num // 3100
            rem = num - low_at * 3100
        var low = cur
        while index < low_at + (1 if rem > 0 else 0):
            place += 1
            if not _mdlp_point(place - 1, hi, at, ae):
                continue
            var a = (place - 1) // 2
            cur = av[unsafe_offset=a] if place % 2 == 1 else _mid(av[unsafe_offset=a], av[unsafe_offset=a + 1])
            stop = a + 1
            index += 1
            if index == low_at:
                low = cur
        var value = quantile_lerp_frac(low, cur, div(_f32(rem), Float32(3100))) if rem > 0 else cur
        while q < stop and av[unsafe_offset=q] <= value:  # (a midpoint of neighbouring floats is the upper one: `stop`)
            lt += Int(at[unsafe_offset=q])
            le += Int(ae[unsafe_offset=q])
            q += 1
        if q == seen or lt < msl:
            continue
        seen = q
        if nt - lt < msl:
            break
        var left = _entropy64(le, lt)
        var right = _entropy64(ne_ - le, nt - lt)
        var gain = dsub(whole, ddiv(dadd(dmul(dfrom_int(lt), left), dmul(dfrom_int(nt - lt), right)), n))
        if dgt(gain, best):
            best = gain
            sides = dadd(left, right)
            res.cut = q
            res.value = value
    if res.cut >= 0:
        var gap = dsub(whole, sides)
        var length = dadd(dlog(dfrom_int(nt - 1)), dsub(dlog(dfrom_int(7)), dadd(gap, gap)))
        res.again = dgt(best, ddiv(length, n))
    return res^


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
    var t = Int(ct[unsafe_offset=b + 1]) - Int(ct[unsafe_offset=a])
    var e = Int(ce[unsafe_offset=b + 1]) - Int(ce[unsafe_offset=a])
    if t < plan.min_bin or (plan.max_bin > 0 and t > plan.max_bin):
        return False
    if (plan.max_ev > 0 and e > plan.max_ev) or (plan.max_nev > 0 and t - e > plan.max_nev):
        return False
    return e >= plan.min_ev and t - e >= plan.min_nev and e > 0 and e < t


@always_inline
def _rate(e: Int, t: Int, w0: Float32, w1: Float32) -> Float32:
    """The event rate of e events in t > 0 records, an event weighing w1 and a non-event w0 (both above 0; 1 without
    class_weight, and then e / t)."""
    var ev = mul(w1, _f32(e))
    return div(ev, add(ev, mul(w0, _f32(t - e))))


@always_inline
def _rates(m: Int, mm: Int, ct: ScI, ce: ScI, w0: Float32, w1: Float32, rates: ScF):
    """Of every group [a, b] of the m > 1 prebins, at a mm + b of three tables of mm^2: its event rate, its events and its
    records, by weight. Once a feature: the recurrence reads each of them many times for every number of groups and trend."""
    var events = rates.unsafe_offset(mm * mm)
    var records = events.unsafe_offset(mm * mm)
    for a in range(m):
        for b in range(a, m):
            var e = Int(ce[unsafe_offset=b + 1]) - Int(ce[unsafe_offset=a])
            var ne = Int(ct[unsafe_offset=b + 1]) - Int(ct[unsafe_offset=a]) - e
            var ev = mul(w1, _f32(e))
            var every = add(ev, mul(w0, _f32(ne)))
            rates[unsafe_offset=a * mm + b] = div(ev, every)
            events[unsafe_offset=a * mm + b] = ev
            records[unsafe_offset=a * mm + b] = every


@always_inline
def _ivs_of(dpv: ScF, plan: ScPlan) -> ScF:
    """The groups' information values (`_group_ivs`), after the recurrence's values and `_rates`' three tables."""
    return dpv.unsafe_offset(sc_dp_words(plan.max_nb, plan.m_max) + 3 * plan.m_max * plan.m_max)


@always_inline
def _group_ivs(m: Int, plan: ScPlan, e_tot: Int, ne_tot: Int, ct: ScI, ce: ScI, ivs: ScF):
    """Of every group [a, b] of the m prebins that may be a bin (`_group_ok`; no other is read), at a mm + b: its IV. Once a
    feature: the recurrence reads one for every number of groups and phase, and the walk at every step. One bin at most: the
    groups that start at the first prebin alone."""
    for a in range(m if plan.max_nb > 1 else 1):
        for b in range(a, m):
            if _group_ok(a, b, ct, ce, plan):
                ivs[unsafe_offset=a * plan.m_max + b] = sc_row_stats(
                    Int(ce[unsafe_offset=b + 1]) - Int(ce[unsafe_offset=a]), Int(ct[unsafe_offset=b + 1]) - Int(ct[unsafe_offset=a]),
                    e_tot, ne_tot).iv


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
def _rule(trend: Int, before: Int, last: Int, turn: Int) -> Int:
    """The trend `_allowed` holds two consecutive groups to, the first ending at prebin `before` and the second at `last`: the
    trend itself, but for a heuristic one, the side of the change point `turn` both end on (a group that ends before it and
    one that ends at or after it have no order: optbinning 1.1.0 binning/cp.py `add_constraint_monotonic_peak_heuristic`), and
    for 'convex' and 'concave', which are no rule of two groups, none."""
    if trend < SC_TREND_PEAK_HEURISTIC:
        return trend
    if trend >= SC_TREND_CONVEX or (before < turn) != (last < turn):
        return SC_TREND_NONE
    return SC_TREND_ASCENDING if (last < turn) == (trend == SC_TREND_PEAK_HEURISTIC) else SC_TREND_DESCENDING


@always_inline
def _weight64(a: Int, b: Int, ct: ScI, ce: ScI, w0: Float32, w1: Float32) -> D64:
    """The records of the prebins [a, b), by weight."""
    var e = Int(ce[unsafe_offset=b]) - Int(ce[unsafe_offset=a])
    var ne = Int(ct[unsafe_offset=b]) - Int(ct[unsafe_offset=a]) - e
    return dadd(dmul(dfrom_f32(w0), dfrom_int(ne)), dmul(dfrom_f32(w1), dfrom_int(e)))


@always_inline
def _rate64(k: Int, ct: ScI, ce: ScI, w0: Float32, w1: Float32) -> D64:
    """Prebin k's event rate, by weight."""
    var e = Int(ce[unsafe_offset=k + 1]) - Int(ce[unsafe_offset=k])
    return ddiv(dmul(dfrom_f32(w1), dfrom_int(e)), _weight64(k, k + 1, ct, ce, w0, w1))


@always_inline
def _rates64(m: Int, ct: ScI, ce: ScI, w0: Float32, w1: Float32, held: ScI):
    """Every prebin's event rate (`_rate64`), two words each in `held`: the trend's decision reads each of them many times, and
    a rate is a binary64 quotient by integers."""
    for k in range(m):
        var rate = _rate64(k, ct, ce, w0, w1)
        held[unsafe_offset=2 * k] = bitcast[DType.int32]((rate & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
        held[unsafe_offset=2 * k + 1] = bitcast[DType.int32]((rate >> UInt64(32)).cast[DType.uint32]())


@always_inline
def _extreme(m: Int, highest: Bool, held: ScI) -> Int:
    """The prebin of the highest or the lowest event rate of `_rates64`, the first on a tie (binning/auto_monotonic.py
    `peak_valley_trend_change_heuristic`)."""
    var turn = 0
    var most = _word64(held, 0)
    for k in range(1, m):
        var rate = _word64(held, 2 * k)
        if (dgt(rate, most) if highest else dlt(rate, most)):
            turn = k
            most = rate
    return turn


# the thresholds of optbinning 1.1.0's decision, binning/auto_monotonic.py `auto_monotonic_decision`, in its order
comptime _TREND_AREA = dw(0.22145836800336838)
comptime _TREND_HULL_FALLING = dw(0.48331470787525177)
comptime _TREND_MIN_RIGHT_LOW = dw(0.010740397498011589)
comptime _TREND_MIN_RIGHT_HIGH = dw(0.022145185619592667)
comptime _TREND_MAX_RIGHT_FALLING = dw(0.6426683664321899)
comptime _TREND_MIN_RIGHT = dw(0.06137961149215698)
comptime _TREND_HULL = dw(0.23837491869926453)
comptime _TREND_MAX_LEFT_HIGH = dw(0.10170064494013786)
comptime _TREND_MAX_LEFT_LOW = dw(0.01817034650593996)
comptime _TREND_MIN_LEFT_LOW = dw(0.05336669087409973)
comptime _TREND_MAX_RIGHT_LOW = dw(0.0695494469255209)
comptime _TREND_MAX_LEFT = dw(0.14705360680818558)
comptime _TREND_MIN_LEFT_HIGH = dw(0.8308950066566467)
comptime _TREND_MAX_RIGHT = dw(0.1587613895535469)
# and those of its decision between two trends, `auto_monotonic_asc_desc_decision`, in its order
comptime _PAIR_AREA_FALLING = dw(0.4890555590391159)
comptime _PAIR_MAX_RIGHT = dw(0.029244758188724518)
comptime _PAIR_HULL = dw(0.5553120970726013)
comptime _PAIR_MAX_LEFT_LOW = dw(0.03698493912816048)
comptime _PAIR_MIN_LEFT_LOW = dw(0.7991077601909637)
comptime _PAIR_AREA_RISING = dw(0.48206718266010284)
comptime _PAIR_MAX_LEFT_HIGH = dw(0.8631451725959778)
comptime _PAIR_CHANGES = dw(0.5277777910232544)
comptime _PAIR_MIN_LEFT_HIGH = dw(0.8155287206172943)


@always_inline
def _step_sign(k: Int, held: ScI) -> Int:
    """The sign of the step of the event rate from prebin k to the next one."""
    var here = _word64(held, 2 * k)
    var there = _word64(held, 2 * k + 2)
    return (1 if dgt(there, here) else 0) - (1 if dlt(there, here) else 0)


def _decided_trend(word: Int, m: Int, ct: ScI, ce: ScI, w0: Float32, w1: Float32, held: ScI) -> Int:
    """The trend optbinning 1.1.0's 'auto', 'auto_heuristic' or 'auto_asc_desc' (`word`) gives m > 1 prebins before any search: a
    fixed decision tree over eight numbers of their event rates y (binning/auto_monotonic.py `auto_monotonic_data`, and
    `auto_monotonic_decision` for the first two words, `auto_monotonic_asc_desc_decision` for the third), in binary64: the
    sign of the slope of y's least-squares line; the shares of the records left and right of the lowest and of the highest
    prebin; the areas of the triangles (0, y0), lowest, highest and lowest, highest, (m, y last), and of the convex hull of the
    points (k, y_k), both over m (highest - lowest); and the changes of the steps' sign over m. A slope of exactly 0 counts as
    falling (the reference's is then the rounding of its solver). The first two words make one decision; the peak and the
    valley of 'auto_heuristic' are the heuristic ones. `held`: 2 m words, the rates (`_rates64`)."""
    _rates64(m, ct, ce, w0, w1, held)
    var low_at = _extreme(m, False, held)
    var high_at = _extreme(m, True, held)
    var low = _word64(held, 2 * low_at)
    var high = _word64(held, 2 * high_at)
    var span = dsub(high, low)
    var slope = D64_ZERO  # its sign: the sum of (2 k - (m - 1)) y_k
    for k in range(m):
        slope = dadd(slope, dmul(dfrom_int(2 * k - (m - 1)), _word64(held, 2 * k)))
    var rising = dgt(slope, D64_ZERO)
    var area = D64_ZERO
    var hull = D64_ZERO
    if m > 2:
        var box = dmul(span, dfrom_int(m))
        var start = _word64(held, 0)
        var first = dsub(dmul(dfrom_int(low_at), dsub(high, start)), dmul(dfrom_int(high_at), dsub(low, start)))
        var second = dsub(dmul(dfrom_int(high_at - low_at), dsub(_word64(held, 2 * (m - 1)), low)),
                          dmul(dfrom_int(m - low_at), span))
        area = ddiv(dmul(D64_HALF, dadd(dabs(first), dabs(second))), box)  # (equal rates: 0 / 0, below no threshold, as there)
        if dgt(span, D64_ZERO):
            var twice = D64_ZERO  # twice the hull's area: under its upper chain less under its lower one
            for side in range(2):  # small-loop(the lower chain, the upper one)
                var i = 0
                while i < m - 1:
                    # the chain's next point: the one of the least (the greatest) slope from point i
                    var at_i = _word64(held, 2 * i)
                    var j = i
                    var rise = D64_ZERO
                    for k in range(i + 1, m):
                        var up = dsub(_word64(held, 2 * k), at_i)
                        var gap = dsub(dmul(up, dfrom_int(j - i)), dmul(rise, dfrom_int(k - i)))
                        if j == i or (dlt(gap, D64_ZERO) if side == 0 else dgt(gap, D64_ZERO)):
                            j = k
                            rise = up
                    var strip = dmul(dfrom_int(j - i), dadd(dadd(at_i, at_i), rise))
                    twice = dsub(twice, strip) if side == 0 else dadd(twice, strip)
                    i = j
            hull = ddiv(dmul(D64_HALF, twice), box)
    var total = _weight64(0, m, ct, ce, w0, w1)
    var min_left = ddiv(_weight64(0, low_at, ct, ce, w0, w1), total)
    var min_right = ddiv(_weight64(low_at + 1, m, ct, ce, w0, w1), total)
    var max_left = ddiv(_weight64(0, high_at, ct, ce, w0, w1), total)
    var max_right = ddiv(_weight64(high_at + 1, m, ct, ce, w0, w1), total)
    if word == SC_TREND_AUTO_ASC_DESC:
        if not rising:
            if dle(area, _PAIR_AREA_FALLING):
                return SC_TREND_ASCENDING if dle(max_right, _PAIR_MAX_RIGHT) else SC_TREND_DESCENDING
            return SC_TREND_ASCENDING if dle(hull, _PAIR_HULL) else SC_TREND_DESCENDING
        if dle(max_left, _PAIR_MAX_LEFT_LOW):
            return SC_TREND_DESCENDING
        if dle(min_left, _PAIR_MIN_LEFT_LOW):
            if dle(area, _PAIR_AREA_RISING) or dle(max_left, _PAIR_MAX_LEFT_HIGH):
                return SC_TREND_ASCENDING
            return SC_TREND_DESCENDING
        var changes = 0
        for k in range(m - 2):
            if _step_sign(k, held) != _step_sign(k + 1, held):
                changes += 1
        if dle(ddiv(dfrom_int(changes), dfrom_int(m)), _PAIR_CHANGES) and dgt(min_left, _PAIR_MIN_LEFT_HIGH):
            return SC_TREND_ASCENDING
        return SC_TREND_DESCENDING
    var peak = SC_TREND_PEAK_HEURISTIC if word == SC_TREND_AUTO_HEURISTIC else SC_TREND_PEAK
    var valley = SC_TREND_VALLEY_HEURISTIC if word == SC_TREND_AUTO_HEURISTIC else SC_TREND_VALLEY
    if dle(area, _TREND_AREA):
        if rising:
            return SC_TREND_ASCENDING
        if dle(hull, _TREND_HULL_FALLING):
            if dgt(min_right, _TREND_MIN_RIGHT_LOW) and dle(min_right, _TREND_MIN_RIGHT_HIGH):
                return valley
            return SC_TREND_DESCENDING
        return valley if dle(max_right, _TREND_MAX_RIGHT_FALLING) else SC_TREND_DESCENDING
    if dle(min_right, _TREND_MIN_RIGHT):
        if dle(hull, _TREND_HULL):
            return SC_TREND_DESCENDING
        if dle(max_left, _TREND_MAX_LEFT_HIGH):
            return valley if dle(max_left, _TREND_MAX_LEFT_LOW) else SC_TREND_DESCENDING
        return peak
    if dle(min_left, _TREND_MIN_LEFT_LOW):
        if dle(max_right, _TREND_MAX_RIGHT_LOW) or dle(max_left, _TREND_MAX_LEFT):
            return SC_TREND_ASCENDING
        return peak
    if dle(min_left, _TREND_MIN_LEFT_HIGH) or dle(max_right, _TREND_MAX_RIGHT):
        return valley
    return peak


@always_inline
def _apart(a: Int, b: Int, c: Int, d: Int, mm: Int, rates: ScF, z2: Float32) -> Bool:
    """Do groups [a, b] and [c, d] pass optbinning's test of two proportions? z = (p1 - p2) / sqrt(p (1 - p)
    (1 / n1 + 1 / n2)), p the event rate of both together, apart when z^2 >= z2, the events and records counted by
    weight as optbinning 1.1.0 counts them (binning/model_data.py `test_proportions`). (Each group holds an event and a
    non-event: `_group_ok`, so the variance is positive.)"""
    var i = a * mm + b
    var j = c * mm + d
    var events = rates.unsafe_offset(mm * mm)
    var records = events.unsafe_offset(mm * mm)
    var n1 = records[unsafe_offset=i]
    var n2 = records[unsafe_offset=j]
    var gap = sub(rates[unsafe_offset=i], rates[unsafe_offset=j])
    var p = div(add(events[unsafe_offset=i], events[unsafe_offset=j]), add(n1, n2))
    var var_ = mul(mul(p, sub(Float32(1), p)), add(div(Float32(1), n1), div(Float32(1), n2)))
    return div(mul(gap, gap), var_) >= z2


@fieldwise_init
struct ScDp(Copyable, Movable):
    var found: Bool
    var value: Float32
    var groups: Int
    var whole: Bool  # every partition was visited or ruled out (False: `_dp_all` met SC_ALL_VISITS)


@always_inline
def _dp_all[SHAPED: Bool](trend: Int, m: Int, plan: ScPlan, ct: ScI, ce: ScI, dpv: ScF, back: ScI, gout: ScI, level: ScI,
                          sums: ScF) -> ScDp:
    """max_pvalue_policy 'all' (module docstring): the best partition whose every two groups are apart, by a depth-first
    walk from the last group back over the states `_dp[True]` left in dpv / back. Level k (0: the last group) holds its
    first prebin, its phase and the next predecessor to try in `level` (three lists of max_nb + 1), and the IV of the
    groups chosen up to it and its own IV in `sums` (two lists). At most SC_ALL_VISITS turns of the walk, a step into a
    group or back out of one; past them the best partition so far is returned, `whole` False. SHAPED (a compile-time choice:
    the policy alone runs none of it): the trends 'convex' and 'concave' and gamma, which are no property of consecutive groups
    either. Convex: r0 + r_i >= 2 r_j for every group j between two others 0 and i, r the event rates, so a group put
    before the chosen ones needs a rate of at least the largest 2 r_j - (the least rate after j); concave is convex of
    the rates' negatives. gamma takes gamma / (the prebins' records) times (the largest group's records - the smallest's) from
    the IV; more groups only widen that gap, so it comes off the bound too. The groups max_pvalue compares are then the policy's."""
    var left = SC_ALL_VISITS
    var bends = trend >= SC_TREND_CONVEX
    var most = 0  # the records of the largest and the smallest group chosen
    var least = 0
    var need = Float32(0)  # what the rate (its negative for 'concave') of a group before the chosen ones must reach
    var mm = plan.m_max
    var rates = dpv.unsafe_offset(sc_dp_words(plan.max_nb, mm))
    var ivs = _ivs_of(dpv, plan)
    var w = plan.max_nb + 1
    var phase = level.unsafe_offset(w)
    var next_ = level.unsafe_offset(2 * w)
    var own = sums.unsafe_offset(w)
    var nph = 2 if (trend == SC_TREND_PEAK or trend == SC_TREND_VALLEY) else 1
    var found = False
    var best = Float32(0)
    var bg = 0
    for g in range(max(1, plan.min_nb), min(plan.max_nb, m) + 1):
        for top in range(m * nph):
            var ix = (((g - 1) * mm + top // nph) * mm + (m - 1)) * 2 + top % nph
            if Int(back[unsafe_offset=ix]) == -2 or (found and not (dpv[unsafe_offset=ix] > best)):
                continue
            var k = 0
            level[unsafe_offset=0] = Int32(top // nph)
            phase[unsafe_offset=0] = Int32(top % nph)
            next_[unsafe_offset=0] = Int32(0)
            own[unsafe_offset=0] = ivs[unsafe_offset=(top // nph) * mm + m - 1]
            sums[unsafe_offset=0] = own[unsafe_offset=0]
            while k >= 0:
                if left == 0:
                    return ScDp(found, best, bg, False)
                left -= 1
                comptime if SHAPED:
                    var low = Float32(0)
                    var end = m
                    for r in range(k + 1):  # the chosen groups, the last one first
                        var start = Int(level[unsafe_offset=r])
                        var size = Int(ct[unsafe_offset=end]) - Int(ct[unsafe_offset=start])
                        most = max(most, size) if r > 0 else size
                        least = min(least, size) if r > 0 else size
                        if bends:
                            var rate = rates[unsafe_offset=start * mm + end - 1]
                            if trend == SC_TREND_CONCAVE:
                                rate = -rate
                            if r > 0:
                                var bar = sub(add(rate, rate), low)
                                need = bar if r == 1 or bar > need else need
                                low = rate if rate < low else low
                            else:
                                low = rate
                        end = start
                if k == g - 1:
                    # a whole partition: its IV folded from the first group on, as the recurrence folds it
                    var v = own[unsafe_offset=k]
                    for r in range(k - 1, -1, -1):
                        v = add(v, own[unsafe_offset=r])
                    comptime if SHAPED:
                        v = sub(v, mul(plan.gamma, _f32(most - least)))
                    if not found or v > best:
                        found = True
                        best = v
                        bg = g
                        for r in range(g):
                            gout[unsafe_offset=g - 1 - r] = level[unsafe_offset=r]
                    k -= 1
                    continue
                var a = Int(level[unsafe_offset=k])
                var b = (Int(level[unsafe_offset=k - 1]) if k > 0 else m) - 1
                var er_c = rates[unsafe_offset=a * mm + b]
                var rule = _rule(trend, a - 1, b, plan.turn)
                var it = Int(next_[unsafe_offset=k])
                var stepped = False
                while it < a * nph:
                    var a2 = it // nph
                    var ph2 = it % nph
                    it += 1
                    var pix = (((g - 2 - k) * mm + a2) * mm + (a - 1)) * 2 + ph2
                    if Int(back[unsafe_offset=pix]) == -2:
                        continue
                    var reach = add(dpv[unsafe_offset=pix], sums[unsafe_offset=k])
                    comptime if SHAPED:
                        var size = Int(ct[unsafe_offset=a]) - Int(ct[unsafe_offset=a2])
                        reach = sub(reach, mul(plan.gamma, _f32(max(most, size) - min(least, size))))
                    if found and not (reach > best):
                        continue
                    comptime if SHAPED:
                        if bends and k > 0:
                            var rate = rates[unsafe_offset=a2 * mm + a - 1]
                            if (-rate if trend == SC_TREND_CONCAVE else rate) < need:
                                continue
                    if not _allowed(rule, ph2, Int(phase[unsafe_offset=k]), rates[unsafe_offset=a2 * mm + a - 1], er_c, plan.diff):
                        continue
                    var apart = True
                    for r in range(k + 1):  # against every group chosen
                        comptime if SHAPED:
                            if not (plan.z2 > Float32(0)) or (r < k and not plan.all_pairs):
                                continue
                        var last = (Int(level[unsafe_offset=r - 1]) if r > 0 else m) - 1
                        if not _apart(a2, a - 1, Int(level[unsafe_offset=r]), last, mm, rates, plan.z2):
                            apart = False
                            break
                    if not apart:
                        continue
                    next_[unsafe_offset=k] = Int32(it)
                    k += 1
                    level[unsafe_offset=k] = Int32(a2)
                    phase[unsafe_offset=k] = Int32(ph2)
                    next_[unsafe_offset=k] = Int32(0)
                    own[unsafe_offset=k] = ivs[unsafe_offset=a2 * mm + a - 1]
                    sums[unsafe_offset=k] = add(sums[unsafe_offset=k - 1], own[unsafe_offset=k])
                    stepped = True
                    break
                if not stepped:
                    k -= 1
    return ScDp(found, best, bg, True)


@always_inline
def _dp[PAIRS: Bool](trend: Int, m: Int, plan: ScPlan, ct: ScI, ce: ScI, dpv: ScF, back: ScI, gout: ScI) -> ScDp:
    """The exact recurrence (module docstring) for one trend over m prebins; on success the group starts (prebin
    indices, ascending) are in gout[0 : groups]. PAIRS: two consecutive groups must also be apart by max_pvalue's test
    (a compile-time choice: a fit without it runs none of it). `plan.pinned` (user_splits_fixed): no group crosses a fixed
    split, so the groups that end at prebin b start at or after the last fixed split before it: `first`, found once a prebin b
    from the words after `ce` (the scratch's `flags`), which count the fixed splits up to each prebin's start. (`_dp_all` walks
    the states left here, so it needs no test of its own.)"""
    var mm = plan.m_max
    var rates = dpv.unsafe_offset(sc_dp_words(plan.max_nb, mm))
    var ivs = _ivs_of(dpv, plan)
    var g_hi = min(plan.max_nb, m)
    var nph = 2 if (trend == SC_TREND_PEAK or trend == SC_TREND_VALLEY) else 1
    var pin = ce.unsafe_offset(mm + 2)
    for g in range(g_hi):
        var first = 0
        for b in range(m):
            if plan.pinned:
                while pin[unsafe_offset=first] != pin[unsafe_offset=b]:
                    first += 1
                for s in range(first * nph):  # the groups that would cross a fixed split: no state
                    back[unsafe_offset=((g * mm + s // nph) * mm + b) * 2 + s % nph] = Int32(-2)
            for a in range(first, b + 1):
                for ph in range(nph):
                    var ix = ((g * mm + a) * mm + b) * 2 + ph
                    back[unsafe_offset=ix] = Int32(-2)
                    # perf-audit-12: the cells that write nothing but the -2 above (one group: only a == 0, ph == 0;
                    # more groups: a > 0) skip the group test
                    if (g == 0 and (a != 0 or ph != 0)) or (g > 0 and a == 0):
                        continue
                    if not _group_ok(a, b, ct, ce, plan):
                        continue
                    var gv = ivs[unsafe_offset=a * mm + b]
                    if g == 0:
                        if a == 0 and ph == 0:
                            dpv[unsafe_offset=ix] = gv
                            back[unsafe_offset=ix] = Int32(-1)
                        continue
                    if a == 0:
                        continue
                    var er_c = rates[unsafe_offset=a * mm + b]
                    var rule = _rule(trend, a - 1, b, plan.turn)
                    var found = False
                    var bestv = Float32(0)
                    var barg = -2
                    for a2 in range(a):
                        comptime if PAIRS:
                            if not _apart(a2, a - 1, a, b, mm, rates, plan.z2):
                                continue
                        var er_a = rates[unsafe_offset=a2 * mm + a - 1]
                        for ph2 in range(nph):
                            var pix = (((g - 1) * mm + a2) * mm + (a - 1)) * 2 + ph2
                            if Int(back[unsafe_offset=pix]) == -2:
                                continue
                            if not _allowed(rule, ph2, ph, er_a, er_c, plan.diff):
                                continue
                            var cand = add(dpv[unsafe_offset=pix], gv)
                            if not found or cand > bestv:
                                bestv = cand
                                barg = a2 * 2 + ph2
                                found = True
                    if found:
                        dpv[unsafe_offset=ix] = bestv
                        back[unsafe_offset=ix] = Int32(barg)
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
                if Int(back[unsafe_offset=ix]) == -2:
                    continue
                if not found or dpv[unsafe_offset=ix] > best:
                    best = dpv[unsafe_offset=ix]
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
        gout[unsafe_offset=tg - 1] = Int32(ta)
        var ix = (((tg - 1) * mm + ta) * mm + tb) * 2 + tph
        var arg = Int(back[unsafe_offset=ix])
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
            cv[unsafe_offset=j * n + a] = Float32(0)
            cb[unsafe_offset=j * n + a] = Int32(0)
    # 1. the records of column j
    var cnt = 0
    var e_tot = 0
    var miss_t = 0
    var miss_e = 0
    var spec_t = 0
    var spec_e = 0
    for i in range(n):
        var yi = Int(y[unsafe_offset=i])
        e_tot += yi
        var v = x[unsafe_offset=i * d + j]
        if v != v:
            miss_t += 1
            miss_e += yi
            continue
        var sp = False
        for k in range(plan.s):  # small-loop(special codes: the caller's list)
            if v == special[unsafe_offset=k]:
                sp = True
                break
        if sp:
            spec_t += 1
            spec_e += yi
            continue
        u[unsafe_offset=ub + cnt] = (UInt64(key(canon(v))) << UInt64(1)) | UInt64(yi)
        cnt += 1
    # 2. sorted
    sc_heap_sort_u64(u, ub, cnt)
    sc_bin_fit_sorted(j, kinds, q, qf, u, wi, wf, outi, outf, cv, cb, cnt, e_tot, miss_t, miss_e, spec_t, spec_e)


@always_inline
def _user_groups(x: ScI, users: Int, prebins: Int, at: ScI, ae: ScI, av: ScF, na: Int, u: ScU, ub: Int, ordp: ScI,
                 ps: ScI, pt: ScI, pe: ScI, place: ScI, group_at: ScI, mut oth_t: Int, mut oth_e: Int) -> Int:
    """A categorical feature's prebins from user_splits: each group's categories are one prebin and the groups stand in the
    order of their event rates by count (equal ones as given: optbinning's sort of them is not stable), as single categories do;
    a category in no group goes to the others row, and cat_cutoff takes none out of a group (optbinning 1.1.0
    binning/preprocessing.py `split_data` applies it only without user_splits). Writes the atoms' order `ordp`, the prebins'
    starts `ps` and, in group_at[place], the group that stands there; answers the number of atoms placed."""
    for g in range(prebins):
        pt[unsafe_offset=g] = Int32(0)
        pe[unsafe_offset=g] = Int32(0)
    var values = x.unsafe_offset(SCX_HEAD)
    var groups = values.unsafe_offset(users)
    var npos = 0
    for a in range(na):
        var t = Int(at[unsafe_offset=a])
        var e = Int(ae[unsafe_offset=a])
        var kv = key(canon(av[unsafe_offset=a]))
        var lo = 0
        var hi = users
        while lo < hi:
            var mid = (lo + hi) // 2
            if key(bitcast[DType.float32](values[unsafe_offset=mid])) < kv:
                lo = mid + 1
            else:
                hi = mid
        if lo >= users or key(bitcast[DType.float32](values[unsafe_offset=lo])) != kv:
            oth_t += t
            oth_e += e
            continue
        var g = Int(groups[unsafe_offset=lo])
        pt[unsafe_offset=g] += Int32(t)
        pe[unsafe_offset=g] += Int32(e)
        u[unsafe_offset=ub + npos] = (UInt64(g) << UInt64(32)) | UInt64(a)
        npos += 1
    # the groups in event-rate order (insertion sort of at most 256; an empty group's rate is 0: the refinement drops it)
    for g in range(prebins):
        var w = g
        while w > 0:
            var h = Int(group_at[unsafe_offset=w - 1])
            # e / t of g below e / t of h, in exact integers
            if Int(pe[unsafe_offset=g]) * max(Int(pt[unsafe_offset=h]), 1) >= Int(pe[unsafe_offset=h]) * max(Int(pt[unsafe_offset=g]), 1):
                break
            group_at[unsafe_offset=w] = Int32(h)
            w -= 1
        group_at[unsafe_offset=w] = Int32(g)
    for r in range(prebins):
        place[unsafe_offset=Int(group_at[unsafe_offset=r])] = Int32(r)
    for i in range(npos):
        var w = u[unsafe_offset=ub + i]
        u[unsafe_offset=ub + i] = (UInt64(Int(place[unsafe_offset=Int(w >> UInt64(32))])) << UInt64(32)) | (w & UInt64(0xFFFFFFFF))
    sc_heap_sort_u64(u, ub, npos)
    var r = 0
    for i in range(npos):
        var w = u[unsafe_offset=ub + i]
        ordp[unsafe_offset=i] = Int32(Int(w & UInt64(0xFFFFFFFF)))
        while r <= Int(w >> UInt64(32)):
            ps[unsafe_offset=r] = Int32(i)
            r += 1
    while r < prebins:
        ps[unsafe_offset=r] = Int32(npos)
        r += 1
    return npos


def sc_bin_fit_sorted(j: Int, kinds: ScI, q: ScI, qf: ScF, u: ScU, wi: ScI, wf: ScF, outi: ScI, outf: ScF, cv: ScF,
                      cb: ScI, var cnt: Int, var e_tot: Int, miss_t: Int, miss_e: Int, spec_t: Int, spec_e: Int):
    """`sc_bin_fit_unit` from its sorted records on: u[j*n .. j*n + cnt) the non-missing, non-special records
    (key << 1 | event) ascending by key, e_tot the events of every row, the missing and special rows' counts. The
    feature's category words (cv, cb) are cleared by the caller. The options SCX_* (when the plan has them) stand after the
    kinds: the outliers leave the count here, before the atoms, so no row of the table and no total holds them."""
    var plan = sc_plan(q, qf)
    var n = plan.n
    var bmax = plan.max_nb
    var mm = plan.m_max
    var rows = sc_rows(bmax)
    var oi = outi.unsafe_offset(j * sc_oi_stride(bmax))
    var of_ = outf.unsafe_offset(j * sc_of_stride(bmax))
    for r in range(sc_oi_stride(bmax)):
        oi[unsafe_offset=r] = Int32(0)
    for r in range(sc_of_stride(bmax)):
        of_[unsafe_offset=r] = Float32(0)
    var cat = Int(kinds[unsafe_offset=j]) == SC_KIND_CATEGORICAL
    var ub = j * n
    var x = kinds.unsafe_offset(plan.d)
    var scale = 0
    var users = 0
    var prebins = 0
    var fixed = False
    var weighted = False
    var w0 = Float32(1)
    var w1 = Float32(1)
    var total = n
    if plan.more:
        scale = Int(x[unsafe_offset=SCX_SCALE])
        users = Int(x[unsafe_offset=SCX_USERS])
        prebins = Int(x[unsafe_offset=SCX_PREBINS])
        fixed = x[unsafe_offset=SCX_FIXED] != 0
        weighted = x[unsafe_offset=SCX_WEIGHTED] != 0
        if x[unsafe_offset=SCX_WEIGHTED] == 2:
            # scikit-learn's 'balanced' over every row of y (the missing, the special and the outliers' too, as optbinning weighs
            # them before it parts them): count / (2 the class's count)
            w0 = div(_f32(n), _f32(2 * max(n - e_tot, 1)))
            w1 = div(_f32(n), _f32(2 * max(e_tot, 1)))
        elif weighted:
            w0 = bitcast[DType.float32](x[unsafe_offset=SCX_W0])
            w1 = bitcast[DType.float32](x[unsafe_offset=SCX_W1])
        var which = Int(x[unsafe_offset=SCX_OUTLIER])
        if which != SC_OUTLIER_NONE and not cat and cnt > 0:
            var kept = _kept(u, ub, cnt, which, x)
            for p in range(kept[0]):  # the outliers alone
                e_tot -= Int(u[unsafe_offset=ub + p] & UInt64(1))
            for p in range(kept[1], cnt):
                e_tot -= Int(u[unsafe_offset=ub + p] & UInt64(1))
            total = n - (cnt - (kept[1] - kept[0]))
            cnt = kept[1] - kept[0]
            ub += kept[0]
    var ne_tot = total - e_tot
    # 2. grouped into atoms
    var at = wi.unsafe_offset(j * sc_wi_stride(n, bmax, mm, plan.has_cat))
    var ae = at.unsafe_offset(n)
    var ordp = ae.unsafe_offset(n)
    var rest = ordp.unsafe_offset(n if plan.has_cat != 0 else 0)
    var pt = rest
    var pe = pt.unsafe_offset(mm + 2)
    var ps = pe.unsafe_offset(mm + 2)
    var ct = ps.unsafe_offset(mm + 2)
    var ce = ct.unsafe_offset(mm + 2)
    var flags = ce.unsafe_offset(mm + 2)
    var leaf_lo = flags.unsafe_offset(mm + 2)
    var leaf_hi = leaf_lo.unsafe_offset(mm + 2)
    var leaf_cut = leaf_hi.unsafe_offset(mm + 2)
    var gbest = leaf_cut.unsafe_offset(mm + 2)
    var level = gbest.unsafe_offset(bmax + 1)
    var back = level.unsafe_offset(3 * (bmax + 1))
    var av = wf.unsafe_offset(j * sc_wf_stride(n, bmax, mm))
    var pv = av.unsafe_offset(n)
    var limp = pv.unsafe_offset(mm + 2)
    var sums = limp.unsafe_offset(mm + 2)
    var dpv = sums.unsafe_offset(2 * (bmax + 1))
    var na = 0
    var k0 = 0
    while k0 < cnt:
        var kk = u[unsafe_offset=ub + k0] >> UInt64(1)
        var k1 = k0
        var ev = 0
        while k1 < cnt and (u[unsafe_offset=ub + k1] >> UInt64(1)) == kk:
            ev += Int(u[unsafe_offset=ub + k1] & UInt64(1))
            k1 += 1
        av[unsafe_offset=na] = sc_key_value(UInt32(kk))
        at[unsafe_offset=na] = Int32(k1 - k0)
        ae[unsafe_offset=na] = Int32(ev)
        na += 1
        k0 = k1
    var npos = na
    var oth_t = 0
    var oth_e = 0
    if cat and prebins > 0:
        npos = _user_groups(x, users, prebins, at, ae, av, na, u, ub, ordp, ps, pt, pe, leaf_hi, leaf_lo, oth_t, oth_e)
    elif cat:
        npos = 0
        # cat_cutoff is a share of this feature's values (optbinning 1.1.0 binning/preprocessing.py `categorical_cutoff`)
        var cat_min = dceil_int(dmul(plan.cutoff, dfrom_int(cnt)))
        for a in range(na):
            var t = Int(at[unsafe_offset=a])
            if t < cat_min:
                oth_t += t
                oth_e += Int(ae[unsafe_offset=a])
                continue
            var er = div(_f32(Int(ae[unsafe_offset=a])), _f32(t))
            u[unsafe_offset=ub + npos] = (UInt64(key(er)) << UInt64(32)) | UInt64(a)
            npos += 1
        sc_heap_sort_u64(u, ub, npos)
        for r in range(npos):
            ordp[unsafe_offset=r] = Int32(Int(u[unsafe_offset=ub + r] & UInt64(0xFFFFFFFF)))
    # 3. prebins: ps[k] the first position of prebin k (ps[m] = npos), pv[k] the split value below it (numeric)
    var m = 0
    var lost = False  # a split of user_splits_fixed fell to the refinement
    var lost_split = Float32(0)
    if npos > 0:
        ps[unsafe_offset=0] = Int32(0)
        m = 1
        if prebins > 0:
            # the caller's prebins: a feature's groups (their starts are in ps already), or its split points
            if cat:
                m = prebins
            else:
                var pos = 0
                for k in range(users):
                    var val = bitcast[DType.float32](x[unsafe_offset=SCX_HEAD + k])
                    while pos < na and av[unsafe_offset=pos] < val:
                        pos += 1
                    ps[unsafe_offset=m] = Int32(pos)
                    pv[unsafe_offset=m] = val
                    m += 1
                for k in range(prebins):
                    leaf_lo[unsafe_offset=k] = Int32(k)
        elif cat or plan.method == SC_PREBIN_CART:
            var msl = max(plan.min_prebin, 1)
            leaf_lo[unsafe_offset=0] = Int32(0)
            leaf_hi[unsafe_offset=0] = Int32(npos)
            var nl = 1
            # the leaves whose best cut is still to be found: the root, then the two halves of each split. One search in the
            # code for the three of them (a kernel holds a copy of what it calls at every site)
            var next_ = 0
            var after = -1
            while True:
                if next_ >= 0:
                    var cut = _cart_cut(weighted, Int(leaf_lo[unsafe_offset=next_]), Int(leaf_hi[unsafe_offset=next_]), msl, at, ae, ordp,
                                        cat, w0, w1)
                    leaf_cut[unsafe_offset=next_] = Int32(cut.cut)
                    limp[unsafe_offset=next_] = cut.imp
                    next_ = after
                    after = -1
                    continue
                if nl >= plan.leaves:
                    break
                var pick = -1
                var bimp = Float32(0)
                for l in range(nl):  # small-loop(leaves: at most max_n_prebins)
                    if Int(leaf_cut[unsafe_offset=l]) >= 0 and (pick < 0 or limp[unsafe_offset=l] > bimp):
                        pick = l
                        bimp = limp[unsafe_offset=l]
                if pick < 0:
                    break
                var c = Int(leaf_cut[unsafe_offset=pick])
                var hi = Int(leaf_hi[unsafe_offset=pick])
                leaf_hi[unsafe_offset=pick] = Int32(c)
                leaf_lo[unsafe_offset=nl] = Int32(c)
                leaf_hi[unsafe_offset=nl] = Int32(hi)
                next_ = pick
                after = nl
                nl += 1
            # the leaves' starts ascending (insertion sort over at most max_n_prebins words)
            for l in range(1, nl):
                var v = leaf_lo[unsafe_offset=l]
                var w = l - 1
                while w >= 0 and leaf_lo[unsafe_offset=w] > v:
                    leaf_lo[unsafe_offset=w + 1] = leaf_lo[unsafe_offset=w]
                    w -= 1
                leaf_lo[unsafe_offset=w + 1] = v
            for l in range(1, nl):
                var c = Int(leaf_lo[unsafe_offset=l])
                ps[unsafe_offset=l] = Int32(c)
                if not cat:
                    pv[unsafe_offset=l] = _mid(av[unsafe_offset=c - 1], av[unsafe_offset=c])
            m = nl
        elif plan.method == SC_PREBIN_MDLP:
            # every split leaves min_prebin records on both sides, so there are fewer of them than SCQ_M (the entry's count).
            # A side still to be searched is a leaf of the list; one search in the code
            leaf_lo[unsafe_offset=0] = Int32(0)
            leaf_hi[unsafe_offset=0] = Int32(npos)
            var nl = 1
            var l = 0
            while l < nl and m < mm:
                var hi = Int(leaf_hi[unsafe_offset=l])
                var split = _mdlp_split(Int(leaf_lo[unsafe_offset=l]), hi, max(plan.min_prebin, 1), at, ae, av)
                if split.cut < 0:
                    l += 1
                    continue
                # the splits so far stay ascending
                var w = m - 1
                while w >= 1 and pv[unsafe_offset=w] > split.value:
                    pv[unsafe_offset=w + 1] = pv[unsafe_offset=w]
                    w -= 1
                pv[unsafe_offset=w + 1] = split.value
                m += 1
                if not split.again:
                    l += 1
                    continue
                leaf_hi[unsafe_offset=l] = Int32(split.cut)
                leaf_lo[unsafe_offset=nl] = Int32(split.cut)
                leaf_hi[unsafe_offset=nl] = Int32(hi)
                nl += 1
            var pos = 0
            for k in range(1, m):  # (a value equal to a split goes right, as in every table)
                while pos < na and av[unsafe_offset=pos] < pv[unsafe_offset=k]:
                    pos += 1
                ps[unsafe_offset=k] = Int32(pos)
        else:
            var vmin = av[unsafe_offset=0]
            var vmax = av[unsafe_offset=na - 1]
            var step = div(sub(vmax, vmin), _f32(mm))
            var pos = 0
            var last = 0
            var ra = 0
            var rc = Int(at[unsafe_offset=0])
            for k in range(1, mm):
                var val: Float32
                if plan.method == SC_PREBIN_QUANTILE:
                    var num = (cnt - 1) * k
                    var lo = num // mm
                    var rem = num - lo * mm
                    while rc <= lo:
                        ra += 1
                        rc += Int(at[unsafe_offset=ra])
                    var a_lo = av[unsafe_offset=ra]
                    var a_hi = a_lo
                    if lo + 1 < cnt:
                        a_hi = av[unsafe_offset=ra + 1] if rc <= lo + 1 else a_lo
                    val = quantile_lerp_frac(a_lo, a_hi, div(_f32(rem), _f32(mm)))
                else:
                    val = add(mul(_f32(k), step), vmin)
                while pos < na and av[unsafe_offset=pos] < val:
                    pos += 1
                if pos <= last or pos >= na:
                    continue
                ps[unsafe_offset=m] = Int32(pos)
                pv[unsafe_offset=m] = val
                m += 1
                last = pos
        if scale != 0 and not cat:
            # split_digits: the rounded splits cut the values anew (a prebin this empties is dropped by the refinement)
            var pos = 0
            for k in range(1, m):
                pv[unsafe_offset=k] = sc_round_split(pv[unsafe_offset=k], scale)
                while pos < na and av[unsafe_offset=pos] < pv[unsafe_offset=k]:
                    pos += 1
                ps[unsafe_offset=k] = Int32(pos)
        ps[unsafe_offset=m] = Int32(npos)
        for k in range(m):
            var t = 0
            var e = 0
            for p in range(Int(ps[unsafe_offset=k]), Int(ps[unsafe_offset=k + 1])):
                var a = _pos_atom(p, ordp, cat)
                t += Int(at[unsafe_offset=a])
                e += Int(ae[unsafe_offset=a])
            pt[unsafe_offset=k] = Int32(t)
            pe[unsafe_offset=k] = Int32(e)
        var held = 0
        if fixed:
            var flag_of = x.unsafe_offset(SCX_HEAD + 2 * users)
            for k in range(1, m):  # the split below prebin k stands after the prebin before it
                if flag_of[unsafe_offset=Int(leaf_lo[unsafe_offset=k - 1])] != 0:
                    ps[unsafe_offset=k] |= SC_FIXED_BIT
                    held += 1
        # 4. the refinement: drop the splits beside pure or empty prebins, all at once, until none is flagged
        while m > 1:
            var flagged = False
            for k in range(m):
                var f = Int(pe[unsafe_offset=k]) == 0 or Int(pe[unsafe_offset=k]) == Int(pt[unsafe_offset=k])
                flags[unsafe_offset=k] = Int32(1 if f else 0)
                flagged = flagged or f
            if not flagged:
                break
            var w = 0
            var nt = Int(pt[unsafe_offset=0])
            var ne_ = Int(pe[unsafe_offset=0])
            for bnd in range(1, m):
                var removed = (bnd - 1 < m - 2 and Int(flags[unsafe_offset=bnd - 1]) != 0) or (
                    bnd == m - 1 and (Int(flags[unsafe_offset=m - 2]) != 0 or Int(flags[unsafe_offset=m - 1]) != 0))
                if removed:
                    nt += Int(pt[unsafe_offset=bnd])
                    ne_ += Int(pe[unsafe_offset=bnd])
                else:
                    pt[unsafe_offset=w] = Int32(nt)
                    pe[unsafe_offset=w] = Int32(ne_)
                    w += 1
                    ps[unsafe_offset=w] = ps[unsafe_offset=bnd]
                    pv[unsafe_offset=w] = pv[unsafe_offset=bnd]
                    nt = Int(pt[unsafe_offset=bnd])
                    ne_ = Int(pe[unsafe_offset=bnd])
            pt[unsafe_offset=w] = Int32(nt)
            pe[unsafe_offset=w] = Int32(ne_)
            w += 1
            ps[unsafe_offset=w] = Int32(npos)
            m = w
        if held > 0:
            # the fixed splits left, counted up to each prebin's start (`_dp`, `plan.pinned`), their bit taken off again
            var kept = 0
            flags[unsafe_offset=0] = Int32(0)
            for k in range(1, m):
                if (ps[unsafe_offset=k] & SC_FIXED_BIT) != 0:
                    ps[unsafe_offset=k] ^= SC_FIXED_BIT
                    kept += 1
                flags[unsafe_offset=k] = Int32(kept)
            plan.pinned = kept == held
            lost = kept != held
            if lost and not cat:
                var flag_of = x.unsafe_offset(SCX_HEAD + 2 * users)
                for k in range(users - 1, -1, -1):  # the first one lost, for the refusal
                    var val = bitcast[DType.float32](x[unsafe_offset=SCX_HEAD + k])
                    var there = flag_of[unsafe_offset=k] == 0
                    for b in range(1, m):
                        there = there or pv[unsafe_offset=b] == (sc_round_split(val, scale) if scale != 0 else val)
                    if not there:
                        lost_split = val
    oi[unsafe_offset=SCO_NVALID] = Int32(cnt)
    oi[unsafe_offset=SCO_NPREBINS] = Int32(m)
    oi[unsafe_offset=SCO_EVENTS] = Int32(e_tot)
    # 5. the merge
    var ng = 0
    var status = SC_STATUS_NO_VALUES
    var used = plan.trend
    if m > 0:
        ct[unsafe_offset=0] = Int32(0)
        ce[unsafe_offset=0] = Int32(0)
        for k in range(m):
            ct[unsafe_offset=k + 1] = Int32(Int(ct[unsafe_offset=k]) + Int(pt[unsafe_offset=k]))
            ce[unsafe_offset=k + 1] = Int32(Int(ce[unsafe_offset=k]) + Int(pe[unsafe_offset=k]))
        if m > 1 and bmax > 1:
            _rates(m, mm, ct, ce, w0, w1, dpv.unsafe_offset(sc_dp_words(bmax, mm)))
        plan.gamma = div(plan.gamma, _f32(Int(ct[unsafe_offset=m])))
        if cat and plan.trend != SC_TREND_NONE:
            # the categories stand in the order of their event rates: optbinning 1.1.0 binning/binning.py `_fit_optimizer`
            plan.trend = SC_TREND_ASCENDING
        elif plan.trend >= SC_TREND_AUTO and plan.trend <= SC_TREND_AUTO_HEURISTIC:
            # (`back` holds the prebins' rates until the recurrence writes it)
            plan.trend = _decided_trend(plan.trend, m, ct, ce, w0, w1, back) if m > 1 else SC_TREND_ASCENDING
        if plan.trend == SC_TREND_PEAK_HEURISTIC or plan.trend == SC_TREND_VALLEY_HEURISTIC:
            _rates64(m, ct, ce, w0, w1, back)
            plan.turn = _extreme(m, plan.trend == SC_TREND_PEAK_HEURISTIC, back)
        var trend = plan.trend
        used = trend
        var shaped = plan.gamma > Float32(0) or trend >= SC_TREND_CONVEX
        _group_ivs(m, plan, e_tot, ne_tot, ct, ce, _ivs_of(dpv, plan))
        var res: ScDp
        if plan.z2 > Float32(0):
            res = _dp[True](trend, m, plan, ct, ce, dpv, back, gbest)
            if plan.all_pairs and not shaped and res.found:
                res = _dp_all[False](trend, m, plan, ct, ce, dpv, back, gbest, level, sums)
        else:
            res = _dp[False](trend, m, plan, ct, ce, dpv, back, gbest)
        if shaped and res.found:
            res = _dp_all[True](trend, m, plan, ct, ce, dpv, back, gbest, level, sums)
        if res.found:
            status = SC_STATUS_OPTIMAL if res.whole else SC_STATUS_FEASIBLE
            ng = res.groups
        else:
            status = SC_STATUS_INFEASIBLE if res.whole else SC_STATUS_UNKNOWN
            ng = 1
            gbest[unsafe_offset=0] = Int32(0)
        gbest[unsafe_offset=ng] = Int32(m)
    # 6. the table
    oi[unsafe_offset=SCO_NBINS] = Int32(ng)
    oi[unsafe_offset=SCO_NSPLITS] = Int32(max(ng - 1, 0) if not cat else 0)
    oi[unsafe_offset=SCO_STATUS] = Int32(status)
    oi[unsafe_offset=SCO_TREND] = Int32(used)
    var sp_out = of_.unsafe_offset(SCF_HEAD)
    var rowf = sp_out.unsafe_offset(bmax)
    var rowi = oi.unsafe_offset(SCO_HEAD)
    var iv_tot = Float32(0)
    var js_tot = Float32(0)
    for r in range(rows):
        var t = 0
        var e = 0
        if r < ng:
            var k_lo = Int(gbest[unsafe_offset=r])
            var k_hi = Int(gbest[unsafe_offset=r + 1])
            t = Int(ct[unsafe_offset=k_hi]) - Int(ct[unsafe_offset=k_lo])
            e = Int(ce[unsafe_offset=k_hi]) - Int(ce[unsafe_offset=k_lo])
            if r > 0 and not cat:
                sp_out[unsafe_offset=r - 1] = pv[unsafe_offset=k_lo]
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
        rowi[unsafe_offset=3 * r] = Int32(t)
        rowi[unsafe_offset=3 * r + 1] = Int32(e)
        rowi[unsafe_offset=3 * r + 2] = Int32(t - e)
        var st = sc_row_stats(e, t, e_tot, ne_tot)
        rowf[unsafe_offset=4 * r] = _rate(e, t, w0, w1) if weighted and st.er > Float32(0) else st.er
        rowf[unsafe_offset=4 * r + 1] = st.woe
        rowf[unsafe_offset=4 * r + 2] = st.iv
        rowf[unsafe_offset=4 * r + 3] = st.js
        iv_tot = add(iv_tot, st.iv)
        js_tot = add(js_tot, st.js)
    of_[unsafe_offset=SCF_IV] = iv_tot
    of_[unsafe_offset=SCF_JS] = js_tot
    if total > 0:
        of_[unsafe_offset=SCF_UNSEEN] = _rate(e_tot, total, w0, w1)
    if lost:
        oi[unsafe_offset=SCO_STATUS] = Int32(SC_STATUS_FIXED_LOST)
        sp_out[unsafe_offset=0] = lost_split
    # the categories (value order) and their rows
    if cat:
        oi[unsafe_offset=SCO_NCAT] = Int32(na)
        var cb_ = cb.unsafe_offset(j * n)
        var cv_ = cv.unsafe_offset(j * n)
        for a in range(na):
            cv_[unsafe_offset=a] = av[unsafe_offset=a]
            cb_[unsafe_offset=a] = Int32(bmax + 2)
        for r in range(ng):
            for k in range(Int(gbest[unsafe_offset=r]), Int(gbest[unsafe_offset=r + 1])):
                for p in range(Int(ps[unsafe_offset=k]), Int(ps[unsafe_offset=k + 1])):
                    cb_[unsafe_offset=Int(ordp[unsafe_offset=p])] = Int32(r)


# ---------------------------------------------------------------- the transform, the points and the scores


comptime SC_METRIC_WOE = 0
comptime SC_METRIC_EVENT_RATE = 1
comptime SC_METRIC_INDICES = 2
comptime SC_METRIC_SCORE = 3


@always_inline
def sc_bin_row(j: Int, v: Float32, bmax: Int, cstride: Int, s: Int, kinds: ScI, special: ScF, bi: ScI, bf: ScF,
               cv: ScF, cb: ScI) -> Int:
    """The table row of value v of feature j: missing (NaN), special (a special code), the category's row (SC_ROW_UNSEEN for
    one that was not in the fit), or the count of the feature's splits <= v."""
    if v != v:
        return bmax + 1
    for k in range(s):  # small-loop(special codes: the caller's list)
        if v == special[unsafe_offset=k]:
            return bmax
    var oi = bi.unsafe_offset(j * sc_oi_stride(bmax))
    if Int(kinds[unsafe_offset=j]) == SC_KIND_CATEGORICAL:
        var nc = Int(oi[unsafe_offset=SCO_NCAT])
        var base = j * cstride
        var kv = key(canon(v))
        var lo = 0
        var hi = nc
        while lo < hi:
            var mid = (lo + hi) // 2
            var km = key(cv[unsafe_offset=base + mid])
            if km < kv:
                lo = mid + 1
            elif km > kv:
                hi = mid
            else:
                return Int(cb[unsafe_offset=base + mid])
        return SC_ROW_UNSEEN
    var ns = Int(oi[unsafe_offset=SCO_NSPLITS])
    var sp = bf.unsafe_offset(j * sc_of_stride(bmax)).unsafe_offset(SCF_HEAD)
    var lo = 0
    var hi = ns
    while lo < hi:
        var mid = (lo + hi) // 2
        if sp[unsafe_offset=mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def sc_apply_unit(t: Int, x: ScF, d: Int, metric: Int, spec_const: Bool, spec_val: Float32, miss_const: Bool,
                  miss_val: Float32, bmax: Int, cstride: Int, s: Int, kinds: ScI, special: ScF, bi: ScI, bf: ScF,
                  cv: ScF, cb: ScI, out_f: ScF, out_i: ScI):
    """t = i * d + j: element (i, j) as its row's WoE, event rate or index (special and missing rows take the given
    constant unless "empirical"; a category not in the fit takes cat_unknown, or for None what is known of a record of no known
    category: the mean event rate, its WoE, ln of an odds ratio of 1, 0, and no bin, the index -1)."""
    var i = t // d
    var j = t - i * d
    var r = sc_bin_row(j, x[unsafe_offset=t], bmax, cstride, s, kinds, special, bi, bf, cv, cb)
    if r == SC_ROW_UNSEEN:
        var head = bf.unsafe_offset(j * sc_of_stride(bmax))
        var given = head[unsafe_offset=SCF_UNSEEN_GIVEN] != Float32(0)
        if metric == SC_METRIC_INDICES:
            out_i[unsafe_offset=t] = head[unsafe_offset=SCF_UNSEEN].cast[DType.int32]() if given else Int32(SC_ROW_UNSEEN)
        elif given or metric == SC_METRIC_EVENT_RATE:
            out_f[unsafe_offset=t] = head[unsafe_offset=SCF_UNSEEN]
        else:
            out_f[unsafe_offset=t] = Float32(0)
        return
    if metric == SC_METRIC_INDICES:
        out_i[unsafe_offset=t] = Int32(r)
        return
    var col = 1 if metric == SC_METRIC_WOE else 0
    var val = bf[unsafe_offset=j * sc_of_stride(bmax) + SCF_HEAD + bmax + 4 * r + col]
    if r == bmax and spec_const:
        val = spec_val
    if r == bmax + 1 and miss_const:
        val = miss_val
    out_f[unsafe_offset=t] = val


def sc_score_unit(i: Int, x: ScF, d: Int, bmax: Int, cstride: Int, s: Int, kinds: ScI, special: ScF, bi: ScI,
                  bf: ScF, cv: ScF, cb: ScI, points: ScF, base_points: Float32, out_f: ScF):
    """Row i's score: the intercept's points (0 unless intercept_based) plus the points of each feature's row,
    folded over the features in ascending order. A category not in the fit takes the row cat_unknown names, else the
    missing row: optbinning 1.1.0 scorecard/scorecard.py `score` looks the points up by the metric 'indices', whose -1
    is the last row, the missing one. (The entry has checked that the table holds the row: `sc_row_held`.)"""
    var acc = base_points
    var rows = sc_rows(bmax)
    for j in range(d):
        var r = sc_bin_row(j, x[unsafe_offset=i * d + j], bmax, cstride, s, kinds, special, bi, bf, cv, cb)
        if r == SC_ROW_UNSEEN:
            var head = bf.unsafe_offset(j * sc_of_stride(bmax))
            r = Int(head[unsafe_offset=SCF_UNSEEN]) if head[unsafe_offset=SCF_UNSEEN_GIVEN] != Float32(0) else SC_ROW_UNSEEN
            if r < 0:
                r = bmax + 1
        acc = add(acc, points[unsafe_offset=j * rows + r])
    out_f[unsafe_offset=i] = acc


@always_inline
def sc_row_held(r: Int, bmax: Int, bins: Int, others: Int) -> Bool:
    """Is r a row of a feature's table: one of its regular rows, special, missing, or others when that one holds records?"""
    return (r >= 0 and r < bins) or r == bmax or r == bmax + 1 or (r == bmax + 2 and others > 0)


@always_inline
def _row_present(j: Int, r: Int, bmax: Int, bi: ScI) -> Bool:
    """`sc_row_held` of feature j's words."""
    var oi = bi.unsafe_offset(j * sc_oi_stride(bmax))
    return sc_row_held(r, bmax, Int(oi[unsafe_offset=SCO_NBINS]), Int(oi[unsafe_offset=SCO_HEAD + 3 * (bmax + 2)]))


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
        var wbase = bf.unsafe_offset(j * sc_of_stride(bmax)).unsafe_offset(SCF_HEAD).unsafe_offset(bmax)
        for r in range(rows):
            if not _row_present(j, r, bmax, bi):
                continue
            var c = mul(coef[unsafe_offset=j], wbase[unsafe_offset=4 * r + 1])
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
    scale[unsafe_offset=0] = factor
    scale[unsafe_offset=1] = offset
    scale[unsafe_offset=2] = lmin
    scale[unsafe_offset=3] = lmax
    # intercept_based (scorecard.py:172-187, 747-759): each feature's scaled points shifted so that its lowest row
    # is 0, the intercept the sum of those lowest points (rounded after the shift); fold over the features ascending
    var ipts = Float32(0)
    if intercept_based:
        for j in range(d):  # driver-loop: over the model's features (one fold, model-sized)
            ipts = add(ipts, _sc_points_min(j, d, bmax, method, reverse, intercept, coef, bi, bf, factor, offset))
        if rounding:
            ipts = sc_round_half_even(ipts)
    scale[unsafe_offset=4] = ipts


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
    var wbase = bf.unsafe_offset(j * sc_of_stride(bmax)).unsafe_offset(SCF_HEAD).unsafe_offset(bmax)
    var first = True
    var low = Float32(0)
    for r in range(rows):
        if not _row_present(j, r, bmax, bi):
            continue
        var p = _sc_scaled(mul(coef[unsafe_offset=j], wbase[unsafe_offset=4 * r + 1]), method, reverse, intercept, fd, factor, offset)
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
    var factor = scale[unsafe_offset=0]
    var offset = scale[unsafe_offset=1]
    var fd = _f32(d)
    var wbase = bf.unsafe_offset(j * sc_of_stride(bmax)).unsafe_offset(SCF_HEAD).unsafe_offset(bmax)
    var low = Float32(0)
    if intercept_based:
        low = _sc_points_min(j, d, bmax, method, reverse, intercept, coef, bi, bf, factor, offset)
    for r in range(rows):
        var pts = Float32(0)
        if _row_present(j, r, bmax, bi):
            pts = _sc_scaled(mul(coef[unsafe_offset=j], wbase[unsafe_offset=4 * r + 1]), method, reverse, intercept, fd, factor, offset)
            if intercept_based:
                pts = sub(pts, low)
            if rounding:
                pts = sc_round_half_even(pts)
        points[unsafe_offset=j * rows + r] = pts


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
    var v = dfrom_f32(bf[unsafe_offset=j * sc_of_stride(bmax) + SCF_IV])
    return dge(v, lo) and (not has_hi or dle(v, hi))


def sc_iv_rank_unit(j: Int, d: Int, bmax: Int, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Bool, order: ScI):
    """Feature j's place in the selection (a kept feature writes its index at its place in `order`; a dropped one
    writes nothing). O(d) per feature: the selection reads d model-sized totals."""
    if not _sc_iv_kept(j, bmax, bf, lo, hi, has_hi):
        return
    var vj = bf[unsafe_offset=j * sc_of_stride(bmax) + SCF_IV]
    var place = 0
    for i in range(d):  # the other features' totals (model-sized)
        var vi = bf[unsafe_offset=i * sc_of_stride(bmax) + SCF_IV]
        # (j is kept, so a total not below its own is not below lo, and an equal one is kept: a larger one may pass hi)
        if has_hi and vi > vj and dgt(dfrom_f32(vi), hi):
            continue
        if vi > vj or (vi == vj and i < j):
            place += 1
    order[unsafe_offset=place] = Int32(j)


def sc_iv_count_unit(d: Int, bmax: Int, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Bool, count: ScI):
    """The number of kept features (one unit: a count over the d totals, model-sized)."""
    var kept = 0
    for i in range(d):  # the features' totals (model-sized)
        if _sc_iv_kept(i, bmax, bf, lo, hi, has_hi):
            kept += 1
    count[unsafe_offset=0] = Int32(kept)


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
        var v = e[unsafe_offset=i * d + j]
        if v != v:
            e_miss += 1
            continue
        u[unsafe_offset=ub + cnt] = UInt64(key(canon(v)))
        cnt += 1
    sc_heap_sort_u64(u, ub, cnt)
    if not sc_psi_expected(j, ne, nb, method, given, ngiven, u, cnt, e_miss, outi, outf):
        return
    var acnt = outi.unsafe_offset(j * sc_psi_oi_stride(nb)).unsafe_offset(2).unsafe_offset(nb + 1)
    sc_psi_actual_count(j, a_, 0, na, d, nb, outf.unsafe_offset(j * sc_psi_of_stride(nb)).unsafe_offset(4), Int(outi[unsafe_offset=j * sc_psi_oi_stride(nb)]),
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
        if u[unsafe_offset=base + mid] < kv:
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
    var oi = outi.unsafe_offset(j * sc_psi_oi_stride(nb))
    var of_ = outf.unsafe_offset(j * sc_psi_of_stride(nb))
    for r in range(sc_psi_oi_stride(nb)):
        oi[unsafe_offset=r] = Int32(0)
    for r in range(sc_psi_of_stride(nb)):
        of_[unsafe_offset=r] = Float32(0)
    var ub = j * ne
    var edges = of_.unsafe_offset(4)
    var nedge = 0
    if method == SC_PSI_GIVEN:
        for k in range(ngiven):
            if nedge > 0 and not (given[unsafe_offset=k] > edges[unsafe_offset=nedge - 1]):
                oi[unsafe_offset=1] = Int32(1)
                return False
            edges[unsafe_offset=nedge] = given[unsafe_offset=k]
            nedge += 1
    elif cnt > 0:
        var vmin = sc_key_value(UInt32(u[unsafe_offset=ub]))
        var vmax = sc_key_value(UInt32(u[unsafe_offset=ub + cnt - 1]))
        var step = div(sub(vmax, vmin), _f32(nb))
        for k in range(1, nb):
            var val: Float32
            if method == SC_PSI_QUANTILE:
                var num = (cnt - 1) * k
                var lo = num // nb
                var rem = num - lo * nb
                var a_lo = sc_key_value(UInt32(u[unsafe_offset=ub + lo]))
                var a_hi = a_lo
                if lo + 1 < cnt:
                    a_hi = sc_key_value(UInt32(u[unsafe_offset=ub + lo + 1]))
                val = quantile_lerp_frac(a_lo, a_hi, div(_f32(rem), _f32(nb)))
            else:
                val = add(mul(_f32(k), step), vmin)
            if nedge > 0 and not (val > edges[unsafe_offset=nedge - 1]):
                continue
            edges[unsafe_offset=nedge] = val
            nedge += 1
    oi[unsafe_offset=0] = Int32(nedge)
    var ecnt = oi.unsafe_offset(2)
    # the expected sample, sorted: bin b holds the values in [edges[b - 1], edges[b]) (the walk's `edges <= v`)
    var below = 0
    for b in range(nedge):  # small-loop(bins: at most n_bins)
        var at = _key_below(u, ub, cnt, edges[unsafe_offset=b])
        ecnt[unsafe_offset=b] = Int32(at - below)
        below = at
    ecnt[unsafe_offset=nedge] = Int32(cnt - below)
    ecnt[unsafe_offset=nb] = Int32(e_miss)
    return True


def sc_psi_actual_count(j: Int, a_: ScF, lo: Int, hi: Int, d: Int, nb: Int, edges: ScF, nedge: Int, acnt: ScI):
    """The actual sample's rows [lo, hi) of column j counted into acnt (nb + 1 words: the bins, then the missing
    row): a NaN to the missing row, a value to the bin of the edges at or below it (a binary search)."""
    for i in range(lo, hi):
        var v = a_[unsafe_offset=i * d + j]
        if v != v:
            acnt[unsafe_offset=nb] = acnt[unsafe_offset=nb] + 1
            continue
        var l = 0
        var h = nedge
        while l < h:
            var mid = (l + h) // 2
            if edges[unsafe_offset=mid] <= v:
                l = mid + 1
            else:
                h = mid
        acnt[unsafe_offset=l] = acnt[unsafe_offset=l] + 1


def sc_psi_finish(j: Int, ne: Int, na: Int, nb: Int, eps: Float32, outi: ScI, outf: ScF):
    """Column j's proportions over each sample's whole size (a zero replaced by eps) and PSI = sum (actual -
    expected) ln(actual / expected) over the bins and the missing row, from its counts (status 1: nothing)."""
    var oi = outi.unsafe_offset(j * sc_psi_oi_stride(nb))
    var of_ = outf.unsafe_offset(j * sc_psi_of_stride(nb))
    if Int(oi[unsafe_offset=1]) != 0:
        return
    var nbins = Int(oi[unsafe_offset=0]) + 1
    var ecnt = oi.unsafe_offset(2)
    var acnt = ecnt.unsafe_offset(nb + 1)
    var edges = of_.unsafe_offset(4)
    var ep = edges.unsafe_offset(nb)
    var ap = ep.unsafe_offset(nb + 1)
    var co = ap.unsafe_offset(nb + 1)
    var psi = Float32(0)
    var fe = _f32(max(ne, 1))
    var fa = _f32(max(na, 1))
    for r in range(nb + 1):
        if r >= nbins and r < nb:
            continue
        var pe_ = div(_f32(Int(ecnt[unsafe_offset=r])), fe)
        var pa_ = div(_f32(Int(acnt[unsafe_offset=r])), fa)
        if pe_ == Float32(0):
            pe_ = eps
        if pa_ == Float32(0):
            pa_ = eps
        var c = mul(sub(pa_, pe_), logf(div(pa_, pe_)))
        ep[unsafe_offset=r] = pe_
        ap[unsafe_offset=r] = pa_
        co[unsafe_offset=r] = c
        psi = add(psi, c)
    of_[unsafe_offset=0] = psi


# ---------------------------------------------------------------- the two-sample KS test (one unit per column)


#: (the test's words and its record, SC_KS_*: x_prep/ks_record.mojo, imported above and so by this module's importers)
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
def sc_ks_exact_live(oi: ScI) -> Bool:
    """Whether this column's p-value is the exact one still owed (method word exact, k > 0)."""
    return Int(oi[unsafe_offset=1]) == SC_KS_EXACT and sc_ks_k(oi) > 0


def sc_ks_exact_init_unit(j: Int, alternative: Int, outi: ScI, w: ScF, stride: Int):
    """Column j: the recurrence's edges, o(0, jj) into top and o(i, 0) into left (each a carried walk along one
    edge, O(n1 + n2)). Nothing for a column whose p-value is not the exact one."""
    var oi = outi.unsafe_offset(j * SC_KS_OI)
    if not sc_ks_exact_live(oi):
        return
    var n1 = Int(oi[unsafe_offset=2])
    var n2 = Int(oi[unsafe_offset=3])
    var k = sc_ks_k(oi)
    var top = w.unsafe_offset(j * stride)
    var left = top.unsafe_offset(n2 + 1)
    top[unsafe_offset=0] = Float32(1) if _ks_outside(0, 0, n1, n2, k, alternative) else Float32(0)
    for jj in range(1, n2 + 1):
        top[unsafe_offset=jj] = Float32(1) if _ks_outside(0, jj, n1, n2, k, alternative) else top[unsafe_offset=jj - 1]
    left[unsafe_offset=0] = top[unsafe_offset=0]
    for i in range(1, n1 + 1):
        left[unsafe_offset=i] = Float32(1) if _ks_outside(i, 0, n1, n2, k, alternative) else left[unsafe_offset=i - 1]


def sc_ks_exact_tile_unit(j: Int, a: Int, b: Int, alternative: Int, outi: ScI, w: ScF, stride: Int):
    """Column j, tile (a, b): points i in 1 + a T .. min(n1, (a + 1) T), jj in 1 + b T .. min(n2, (b + 1) T), T =
    SC_KS_TILE, row by row. The point above is top[jj] (the previous row's value, left there by this tile's previous
    row or by tile (a - 1, b)), the point to the left is the carry (left[i] at the tile's first column, left there by
    tile (a, b - 1)); the tile leaves its last row in top and its last column in left. Nothing for a tile outside
    the lattice or a column whose p-value is not the exact one."""
    var oi = outi.unsafe_offset(j * SC_KS_OI)
    if not sc_ks_exact_live(oi):
        return
    var n1 = Int(oi[unsafe_offset=2])
    var n2 = Int(oi[unsafe_offset=3])
    var k = sc_ks_k(oi)
    var i0 = 1 + a * SC_KS_TILE
    var j0 = 1 + b * SC_KS_TILE
    if i0 > n1 or j0 > n2:
        return
    var i1 = min(n1, i0 + SC_KS_TILE - 1)
    var j1 = min(n2, j0 + SC_KS_TILE - 1)
    var top = w.unsafe_offset(j * stride)
    var left = top.unsafe_offset(n2 + 1)
    for i in range(i0, i1 + 1):
        var carry = left[unsafe_offset=i]
        for jj in range(j0, j1 + 1):
            var v: Float32
            if _ks_outside(i, jj, n1, n2, k, alternative):
                v = Float32(1)
            else:
                var s = _f32(i + jj)
                v = add(mul(div(_f32(i), s), top[unsafe_offset=jj]), mul(div(_f32(jj), s), carry))
            top[unsafe_offset=jj] = v
            carry = v
        left[unsafe_offset=i] = carry


def sc_ks_exact_end_unit(j: Int, outi: ScI, outf: ScF, w: ScF, stride: Int):
    """Column j: the p-value o(n1, n2) (the edge column's last word when n2 is 0, else the edge row's), clamped to
    [0, 1]; 1 for an exact column with k <= 0. Nothing for a column whose p-value is not the exact one."""
    var oi = outi.unsafe_offset(j * SC_KS_OI)
    if Int(oi[unsafe_offset=1]) != SC_KS_EXACT:
        return
    var p = Float32(1)
    if sc_ks_k(oi) > 0:
        var n1 = Int(oi[unsafe_offset=2])
        var n2 = Int(oi[unsafe_offset=3])
        var top = w.unsafe_offset(j * stride)
        var left = top.unsafe_offset(n2 + 1)
        p = left[unsafe_offset=n1] if n2 == 0 else top[unsafe_offset=n2]
        p = min(max(p, Float32(0)), Float32(1))
    outf[unsafe_offset=j * SC_KS_OF + 1] = p


def sc_ks_unit(j: Int, s1: ScF, s2: ScF, ylab: ScI, n1_in: Int, n2_in: Int, d: Int, alternative: Int, method: Int,
               labelled: Bool, omit: Bool, lines: Bool, u: ScU, outi: ScI, outf: ScF):
    """Test j: scipy's ks_2samp statistic (the empirical CDFs compared after every distinct pooled value, as exact
    integers i n2 - j n1), its location and sign, and the p-value (the exact one by the tiled stages after this
    unit, sc_ks_exact_init_unit, sc_ks_exact_tile_unit and sc_ks_exact_end_unit; the asymptotic two-sided one by the stage of
    x_prep/ks_tail.mojo after it, `ks_tail_unit`; Hodges' one-sided form here, as scipy). `labelled`:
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
            var ev = Int(ylab[unsafe_offset=i])
            n1 += ev
            u[unsafe_offset=ub + i] = (UInt64(key(canon(s1[unsafe_offset=i * d + j]))) << UInt64(1)) | UInt64(1 - ev)
    else:
        n1 = n1_in
        for i in range(n1_in):
            u[unsafe_offset=ub + i] = UInt64(key(canon(s1[unsafe_offset=from1 + i * step]))) << UInt64(1)
        for i in range(n2_in):
            u[unsafe_offset=ub + n1_in + i] = (UInt64(key(canon(s2[unsafe_offset=from2 + i * step]))) << UInt64(1)) | UInt64(1)
    var n2 = total - n1
    var oi = outi.unsafe_offset(j * SC_KS_OI)
    var of_ = outf.unsafe_offset(j * SC_KS_OF)
    sc_heap_sort_u64(u, ub, total)
    var empty = False
    if omit:
        # the NaNs are the last keys: each leaves its sample
        while total > 0 and (u[unsafe_offset=ub + total - 1] >> UInt64(1)) == UInt64(0xFFFFFFFF):
            total -= 1
            if (u[unsafe_offset=ub + total] & UInt64(1)) == UInt64(0):
                n1 -= 1
            else:
                n2 -= 1
        empty = n1 == 0 or n2 == 0
    if empty or (total > 0 and (u[unsafe_offset=ub + total - 1] >> UInt64(1)) == UInt64(0xFFFFFFFF)):
        # a NaN (the key order puts it last): scipy's nan_policy "propagate", every result NaN, method word -1
        var nan = bitcast[DType.float32](UInt32(0x7FC00000))
        of_[unsafe_offset=0] = nan
        of_[unsafe_offset=1] = nan
        of_[unsafe_offset=2] = nan
        of_[unsafe_offset=3] = Float32(0)
        oi[unsafe_offset=0] = Int32(0)
        oi[unsafe_offset=1] = Int32(-1)
        oi[unsafe_offset=2] = Int32(n1)
        oi[unsafe_offset=3] = Int32(n2)
        oi[unsafe_offset=4] = Int32(0)
        oi[unsafe_offset=5] = Int32(0)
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
        var kk = u[unsafe_offset=ub + k0] >> UInt64(1)
        var k1 = k0
        while k1 < total and (u[unsafe_offset=ub + k1] >> UInt64(1)) == kk:
            if (u[unsafe_offset=ub + k1] & UInt64(1)) == UInt64(0):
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
    if mode == SC_KS_EXACT or alternative == SC_KS_TWO_SIDED:
        # the exact p-value is owed to the tiled stages (sc_ks_exact_*_unit), the asymptotic two-sided one to the stage of
        # x_prep/ks_tail.mojo: each reads k from oi[4:6] and writes of_[1]; lane gbdt-gaps-1, lane w962
        pass
    else:
        var big = _f32(max(n1, n2))
        var small = _f32(min(n1, n2))
        var en = div(mul(big, small), add(big, small))
        var z = mul(sqrtf(en), stat)
        var corr = div(mul(mul(Float32(2), z), add(big, mul(Float32(2), small))),
                       mul(sqrtf(mul(mul(big, small), add(big, small))), Float32(3)))
        p = expf(sub(sub(Float32(0), mul(Float32(2), mul(z, z))), corr))
        p = min(max(p, Float32(0)), Float32(1))
    of_[unsafe_offset=0] = stat
    of_[unsafe_offset=1] = p
    of_[unsafe_offset=2] = loc
    of_[unsafe_offset=3] = Float32(0)
    oi[unsafe_offset=0] = Int32(sign)
    oi[unsafe_offset=1] = Int32(mode)
    oi[unsafe_offset=2] = Int32(n1)
    oi[unsafe_offset=3] = Int32(n2)
    oi[unsafe_offset=4] = Int32(kstat >> 31)
    oi[unsafe_offset=5] = Int32(kstat & 0x7FFFFFFF)


# ---------------------------------------------------------------- logistic regression inference


comptime SC_COV_NONROBUST = 0
comptime SC_COV_HC0 = 1
comptime SC_COV_HC1 = 2
#: HC2 and HC3: each residual over sqrt(1 - h), or over 1 - h, h its row's leverage (`sc_logit_leverage_unit`)
comptime SC_COV_HC2 = 3
comptime SC_COV_HC3 = 4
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
def _z(x: ScF, i: Int, pf: Int, icpt: Int, a: Int) -> Float32:
    """Regressor a of row i: 1 for the intercept (first), then the features."""
    if icpt != 0:
        if a == 0:
            return Float32(1)
        return x[unsafe_offset=i * pf + a - 1]
    return x[unsafe_offset=i * pf + a]


def sc_logit_row_unit(i: Int, x: ScF, y: ScI, beta: ScF, pf: Int, icpt: Int, wrow: ScF):
    """Row i: eta = z_i . beta (ascending), the weight p (1 - p), the residual y - p and the log-likelihood term
    -ln(1 + e^-eta) for an event, -ln(1 + e^eta) otherwise."""
    var k = pf + icpt
    var eta = Float32(0)
    for a in range(k):
        eta = add(eta, mul(_z(x, i, pf, icpt, a), beta[unsafe_offset=a]))
    var p = div(Float32(1), add(Float32(1), expf(sub(Float32(0), eta))))
    var yi = Int(y[unsafe_offset=i])
    wrow[unsafe_offset=SC_LOGIT_ROW * i] = mul(p, sub(Float32(1), p))
    wrow[unsafe_offset=SC_LOGIT_ROW * i + 1] = sub(_f32(yi), p)
    if yi != 0:
        wrow[unsafe_offset=SC_LOGIT_ROW * i + 2] = sub(Float32(0), _softplus(sub(Float32(0), eta)))
    else:
        wrow[unsafe_offset=SC_LOGIT_ROW * i + 2] = sub(Float32(0), _softplus(eta))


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
            cnt += Int(y[unsafe_offset=i])
        ipart[unsafe_offset=c] = Int32(cnt)
        return
    var acc = Float32(0)
    if ent == ne + meat_n:
        for i in range(lo, hi):
            acc = add(acc, wrow[unsafe_offset=SC_LOGIT_ROW * i + 2])
    else:
        var is_meat = ent >= ne
        var ab = _entry_ab(ent - ne if is_meat else ent, k)
        for i in range(lo, hi):
            var wt: Float32
            if is_meat:
                var r = wrow[unsafe_offset=SC_LOGIT_ROW * i + 1]
                wt = mul(r, r)
            else:
                wt = wrow[unsafe_offset=SC_LOGIT_ROW * i]
            acc = add(acc, mul(wt, mul(_z(x, i, pf, icpt, ab[0]), _z(x, i, pf, icpt, ab[1]))))
    part[unsafe_offset=t] = acc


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
            cnt += Int(ipart[unsafe_offset=c])
        sc[unsafe_offset=SC_LOGIT_SCALARS] = _f32(cnt)
        return
    var acc = Float32(0)
    for c in range(nch):
        acc = add(acc, part[unsafe_offset=ent * nch + c])
    if ent == ne + meat_n:
        sc[unsafe_offset=0] = acc
        return
    var is_meat = ent >= ne
    var ab = _entry_ab(ent - ne if is_meat else ent, k)
    var dst = mmat if is_meat else hmat
    dst[unsafe_offset=ab[0] * k + ab[1]] = acc
    dst[unsafe_offset=ab[1] * k + ab[0]] = acc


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


def sc_logit_level(alpha: Float32) -> Float32:
    """The normal quantile of an interval of level 1 - alpha."""
    return sc_ndtri(sub(Float32(1), mul(Float32(0.5), alpha)))


def sc_logit_conf_int(k: Int, alpha: Float32, beta: ScF, bse: ScF, dst: ScF):
    """`LogitInferenceResults.conf_int(alpha)` at a level other than the fit's: dst (k x 2, row-major) holds
    b -/+ z(1 - alpha / 2) se from the fitted float32 params and bse, by the fit's own quantile and bounds, so a
    level gives the bits the fit gives at it. Host, O(k) over the parameters (lane audit-python: this was a
    refusal decided in Python)."""
    var qz = sc_logit_level(alpha)
    for a in range(k):  # small-loop(parameters)
        var lh = sc_logit_bounds(beta[unsafe_offset=a], bse[unsafe_offset=a], qz)
        dst[unsafe_offset=2 * a] = lh[0]
        dst[unsafe_offset=2 * a + 1] = lh[1]


def sc_logit_factor_unit(pf: Int, icpt: Int, lam: Float32, hmat: ScF, work: ScF, status: ScI):
    """One unit: the Cholesky factor L (work, k x k) of H plus lam on the penalized (non-intercept) diagonal, and L's
    inverse (the k x k words behind it). status 0, or 1 when that matrix is not positive definite."""
    var k = pf + icpt
    var lmat = work
    var linv = work.unsafe_offset(k * k)
    for r in range(k * k):
        lmat[unsafe_offset=r] = Float32(0)
        linv[unsafe_offset=r] = Float32(0)
    for jc in range(k):
        var s = hmat[unsafe_offset=jc * k + jc]
        if jc >= icpt:
            s = add(s, lam)
        for qx in range(jc):
            s = sub(s, mul(lmat[unsafe_offset=jc * k + qx], lmat[unsafe_offset=jc * k + qx]))
        if not (s > Float32(0)):
            status[unsafe_offset=0] = Int32(1)
            return
        var dj = sqrtf(s)
        lmat[unsafe_offset=jc * k + jc] = dj
        for i in range(jc + 1, k):
            var t = hmat[unsafe_offset=i * k + jc]
            for qx in range(jc):
                t = sub(t, mul(lmat[unsafe_offset=i * k + qx], lmat[unsafe_offset=jc * k + qx]))
            lmat[unsafe_offset=i * k + jc] = div(t, dj)
    # L^-1 by forward substitution, column by column
    for c in range(k):
        linv[unsafe_offset=c * k + c] = div(Float32(1), lmat[unsafe_offset=c * k + c])
        for i in range(c + 1, k):
            var t = Float32(0)
            for qx in range(c, i):
                t = add(t, mul(lmat[unsafe_offset=i * k + qx], linv[unsafe_offset=qx * k + c]))
            linv[unsafe_offset=i * k + c] = div(sub(Float32(0), t), lmat[unsafe_offset=i * k + i])
    status[unsafe_offset=0] = Int32(0)


@always_inline
def sc_logit_leveraged(i: Int, x: ScF, pf: Int, icpt: Int, cov_type: Int, work: ScF, weight: Float32, r: Float32) -> Float32:
    """Row i's residual r for the meat of HC2 or HC3: r / sqrt(1 - h) or r / (1 - h), where h = w z' H^-1 z = w |L^-1 z|^2 is
    the row's leverage in the weighted regression the fit ends on (w its `weight`, L^-1 of `sc_logit_factor_unit`)."""
    var k = pf + icpt
    var linv = work.unsafe_offset(k * k)
    var h = Float32(0)
    for qx in range(k):
        var s = Float32(0)
        for a in range(qx + 1):
            s = add(s, mul(linv[unsafe_offset=qx * k + a], _z(x, i, pf, icpt, a)))
        h = add(h, mul(s, s))
    var left = max(sub(Float32(1), mul(weight, h)), Float32(0))
    return div(r, sqrtf(left) if cov_type == SC_COV_HC2 else left)


def sc_logit_leverage_unit(i: Int, x: ScF, pf: Int, icpt: Int, cov_type: Int, work: ScF, wrow: ScF):
    """Row i's residual in its words as the meat of HC2 or HC3 takes it (`sc_logit_leveraged`)."""
    wrow[unsafe_offset=SC_LOGIT_ROW * i + 1] = sc_logit_leveraged(
        i, x, pf, icpt, cov_type, work, wrow[unsafe_offset=SC_LOGIT_ROW * i], wrow[unsafe_offset=SC_LOGIT_ROW * i + 1])


@always_inline
def sc_logit_cov(k: Int, n: Int, cov_type: Int, mmat: ScF, work: ScF, out_cov: ScF):
    """The covariance of k parameters from the factor of their information H in `work` (`sc_logit_factor_unit`): H^-1 =
    L^-T L^-1, or H^-1 M H^-1 for a robust one, times n / (n - k) for HC1. work holds 3 k^2 words. Shared by
    `sc_logit_solve_unit` and x_prep/scorecard_mlogit.mojo."""
    var lmat = work
    var linv = work.unsafe_offset(k * k)
    var tmp = linv.unsafe_offset(k * k)
    # H^-1 = L^-T L^-1 into out_cov
    for a in range(k):
        for b in range(k):
            var t = Float32(0)
            for qx in range(max(a, b), k):
                t = add(t, mul(linv[unsafe_offset=qx * k + a], linv[unsafe_offset=qx * k + b]))
            out_cov[unsafe_offset=a * k + b] = t
    if cov_type != SC_COV_NONROBUST:
        # tmp = H^-1 M, then cov = tmp H^-1
        for a in range(k):
            for b in range(k):
                var t = Float32(0)
                for qx in range(k):
                    t = add(t, mul(out_cov[unsafe_offset=a * k + qx], mmat[unsafe_offset=qx * k + b]))
                tmp[unsafe_offset=a * k + b] = t
        var scale = Float32(1)
        if cov_type == SC_COV_HC1:
            scale = div(_f32(n), _f32(n - k))
        for a in range(k):
            for b in range(k):
                var t = Float32(0)
                for qx in range(k):
                    t = add(t, mul(tmp[unsafe_offset=a * k + qx], out_cov[unsafe_offset=qx * k + b]))
                lmat[unsafe_offset=a * k + b] = mul(t, scale)
        for r in range(k * k):
            out_cov[unsafe_offset=r] = lmat[unsafe_offset=r]


@always_inline
def sc_logit_statistics(k: Int, alpha: Float32, beta: ScF, out_cov: ScF, out_vec: ScF):
    """The k parameters' words of out_vec: the parameter, bse, z, z^2 / 2 (its tail is the stage's behind the solve) and the
    normal interval's ends."""
    var qz = sc_ndtri(sub(Float32(1), mul(Float32(0.5), alpha)))
    for a in range(k):
        var b_ = beta[unsafe_offset=a]
        var se = sqrtf(out_cov[unsafe_offset=a * k + a])
        var zv = div(b_, se)
        out_vec[unsafe_offset=a] = b_
        out_vec[unsafe_offset=k + a] = se
        out_vec[unsafe_offset=2 * k + a] = zv
        out_vec[unsafe_offset=3 * k + a] = mul(Float32(0.5), mul(zv, zv))
        var lh = sc_logit_bounds(b_, se, qz)
        out_vec[unsafe_offset=4 * k + a] = lh[0]
        out_vec[unsafe_offset=5 * k + a] = lh[1]


def sc_logit_solve_unit(pf: Int, icpt: Int, n: Int, cov_type: Int, lam: Float32, alpha: Float32, beta: ScF,
                        hmat: ScF, mmat: ScF, work: ScF, out_vec: ScF, out_cov: ScF, sc: ScF, status: ScI, freedom: ScI):
    """One unit: the factor of the penalized H (`sc_logit_factor_unit`, status 1 when it is not positive definite; HC2 and
    HC3 have run it already, for the leverages), its covariance (`sc_logit_cov`), and the statistics: bse, z, two-sided normal p-values, the confidence interval, llnull
    (the constant-only model), llr and its chi-squared p-value, McFadden's pseudo R^2, AIC and BIC. work holds
    3 k^2 words. THE P-VALUES ARE FINISHED BY THE STAGE BEHIND THIS UNIT (x_prep/score_tail.mojo `gamma_tail_unit`, which holds
    the incomplete gamma): out_vec[3 k ..] leaves here as z^2 / 2 and, with a feature, sc[3] as llr / 2; freedom[0] is the
    degree of freedom of the first ones, 1, and freedom[1] llr's, k - 1."""
    var k = pf + icpt
    if cov_type < SC_COV_HC2:
        sc_logit_factor_unit(pf, icpt, lam, hmat, work, status)
    if status[unsafe_offset=0] != Int32(0):
        return
    sc_logit_cov(k, n, cov_type, mmat, work, out_cov)
    sc_logit_statistics(k, alpha, beta, out_cov, out_vec)
    var llf = sc[unsafe_offset=0]
    var n1 = Int(sc[unsafe_offset=SC_LOGIT_SCALARS])
    var n0 = n - n1
    var n_f = _f32(n)
    var llnull = Float32(0)
    if n1 > 0:
        llnull = add(llnull, mul(_f32(n1), logf(div(_f32(n1), n_f))))
    if n0 > 0:
        llnull = add(llnull, mul(_f32(n0), logf(div(_f32(n0), n_f))))
    # statsmodels 0.15.0 discrete/discrete_model.py:216: df_model = rank(exog) - 1 whether or not exog holds a
    # constant (api-gaps-tab: it was k - icpt, one more without an intercept)
    sc_logit_scalars(k, n, k - 1, llf, llnull, sc, freedom)
    status[unsafe_offset=0] = Int32(0)


@always_inline
def sc_logit_scalars(k: Int, n: Int, df_model: Int, llf: Float32, llnull: Float32, sc: ScF, freedom: ScI):
    """The words of sc behind the log-likelihood, k the count of parameters, and the degrees of freedom of the two kinds of
    statistic the stage behind finishes. chi2.sf with 0 degrees of freedom and 1 - llf / llnull at llnull = 0 are the IEEE
    results (NaN, an infinity), as statsmodels gives them."""
    var llr = mul(Float32(2), sub(llf, llnull))
    var llr_p = nan[DType.float32]()
    if df_model > 0:
        llr_p = mul(Float32(0.5), max(llr, Float32(0)))  # (its tail is the stage's; NaN stays NaN with no feature)
    freedom[unsafe_offset=0] = Int32(1)
    freedom[unsafe_offset=1] = Int32(df_model)
    sc[unsafe_offset=1] = llnull
    sc[unsafe_offset=2] = llr
    sc[unsafe_offset=3] = llr_p
    sc[unsafe_offset=4] = sub(Float32(1), div(llf, llnull))
    sc[unsafe_offset=5] = add(mul(Float32(-2), llf), mul(Float32(2), _f32(k)))
    sc[unsafe_offset=6] = add(mul(Float32(-2), llf), mul(_f32(k), logf(_f32(n))))
    sc[unsafe_offset=7] = _f32(df_model)
    sc[unsafe_offset=8] = _f32(n - k)


def sc_mlogit_llnull(totals: List[Float32]) -> Float32:
    """The constant-only model's log-likelihood from the classes' total weights: each times the log of its share. Model-sized,
    once a call, beside the classes' counts. Here, not in x_prep/scorecard_mlogit.mojo, because the functions' entry
    (survival/scorecard_fn_entry.mojo) forms it and that family reads this file's words alone."""
    var whole = Float32(0)
    for c in range(len(totals)):  # small-loop(classes)
        whole = add(whole, totals[c])
    var acc = Float32(0)
    for c in range(len(totals)):  # small-loop(classes)
        if totals[c] > Float32(0):
            acc = add(acc, mul(totals[c], logf(div(totals[c], whole))))
    return acc

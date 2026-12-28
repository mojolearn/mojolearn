# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival metrics (lane survival-2, 2026-11-29; the O(n log n) rank-count form and one body for the host and
device columns: lane survival-3), as lifelines 0.27 `utils.concordance_index` and scikit-survival 0.22 `metrics`.

PAIRS. Subject i (an observed event) and subject j are COMPARABLE when t_j > t_i, or t_j == t_i and j is censored (a
subject censored at the time of an event outlived it): scikit-survival's `_get_comparable`. With r the predicted RISK
(higher means an earlier event) and `tol` the tie tolerance, d = r_i - r_j (rounded), a comparable pair is TIED in
risk when |d| <= tol, CONCORDANT when d > tol, DISCORDANT otherwise. Harrell's C = (concordant + tied / 2) /
comparable. lifelines' score is a predicted SURVIVAL time (higher means later): its door passes r = -score and
tol = 0 (exact ties, lifelines'); scikit-survival's estimate is a risk with tied_tol (1e-8 by default).
Uno's C weights pair (i, j) by 1 / G(t_i)^2, G the Kaplan-Meier estimate of the CENSORING distribution of the training
data (events and censorings swapped; at each time the censorings over the subjects at risk less that time's events,
scikit-survival 0.28 nonparametric.py:351-353), as a right-continuous step (G(t) includes a censoring at t), and keeps only the
test subjects with t < tau. The cumulative/dynamic AUC at time t: cases t_i <= t with an event, weight 1 / G(t_i);
controls t_j > t; AUC(t) = sum_cases w_i (controls with d > tol + ties / 2) / sum_cases w_i |controls|.
Brier score at t: mean over test subjects of S_i(t)^2 [t_i <= t, event] / G(t_i) + (1 - S_i(t))^2 [t_i > t] / G(t)
(a zero G gives a zero term, scikit-survival's division by infinity); the integrated score is the trapezoid integral
over the times divided by their range. Past the largest training time G is its last value where that is 0, and a
read there raises otherwise (scikit-survival nonparametric.py:582-584: the weights' flag, the Brier door's check).

THE RANK-COUNT FORM (O(n log^2 n), replacing survival-2's O(n^2) pair walk on both columns). The subjects are ordered
by (time, events before censorings at the same time, index). For an event i the comparable partners are then exactly
the positions [s_i, n) (s_i: the first position after the events at t_i), and the AUC's controls at t the positions
after the last time <= t. The risks in that order are kept in a merge-sort tree (level l holds the blocks of 2^l
positions, each sorted ascending; built level by level, every element placed by a binary search in its sibling
block). For a fixed r_i the rounded difference d(x) = r_i - x never increases as x grows (IEEE subtraction is monotone),
so "d > tol" and "d >= -tol" each hold for a PREFIX of a sorted block: a binary search counts them exactly. The counts
of [s, n) are the counts of [0, n) less those of [0, s) (at most log2 n blocks). THE TIE RULE IS THE PAIRWISE RULE
EXACTLY for every tied_tol >= 0 (lifelines' exact ties are tol = 0): the same rounded d, the same comparisons, so
every per-subject count equals survival-2's pairwise count and the words are unchanged by the change of method.

COUNTS ARE EXACT (integers). The weighted sums are binary64 folds in the fixed order of survival/scan.mojo (per
subject, then over subjects in caller order by chunks), so the words do not depend on the core count or the column.
The censoring and Kaplan-Meier curves are prefix PRODUCTS over the unique times, in the same fixed chunk-tree order
(survival-2 multiplied them serially: bits change). PARALLEL PLAN: one unit per subject (or per (subject, time)) for
the counts, one per element for each tree level, one per unique time for the curve factors. Every body below runs on
the host cores here and one unit per device thread in survival/survival_device.mojo. No module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, WP, tasks_for, sort_ids, segments, SURV_NAN_WORD, canon_nan
from survival.scan import I8P, seg_scan_words, fixed_column_sums
from survival.cox import stable_by_code, narrow_ids
from survival.w64 import (
    WP64, IP32, BP8, W_ZERO, W_ONE, W_HALF, wadd, wsub, wmul, wdiv, wneg, wlt, wle, wgt, weq, wint, wp, ip, bp,
    w_last_at_or_before,
)
from core.trapezoid_body import tz_term

#: the words of `PairCounts.values`
comptime PC_NUMERATOR = 0
comptime PC_DENOMINATOR = 1
comptime PC_CONCORDANT = 2
comptime PC_DISCORDANT = 3
comptime PC_TIED_RISK = 4
comptime PC_TIED_TIME = 5
comptime PC_WORDS = 6


struct PairCounts(Movable):
    var values: List[Float64]

    def __init__(out self):
        self.values = List[Float64](length=PC_WORDS, fill=0.0)

    def cindex(self) -> Float64:
        var den = self.values[PC_DENOMINATOR]
        return self.values[PC_NUMERATOR] / den if den > 0.0 else 0.0


# ================================================================ the bodies (host and device columns)


@always_inline
def tree_levels(n: Int) -> Int:
    """L with 2^L >= n: the merge-sort tree has levels 0 .. L (level L is one block of every position)."""
    var levels = 0
    while (1 << levels) < n:  # small-loop(log2 n)
        levels += 1
    return levels


@always_inline
def tree_leaf_body(q: Int, order: IP32, risk: WP64, stride: Int, col: Int, tree: WP64):
    """Level 0, position q: the risk of the subject at q (column `col` of a `stride`-wide risk matrix)."""
    tree[unsafe_offset=q] = risk[unsafe_offset=Int(order[unsafe_offset=q]) * stride + col]


@always_inline
def tree_place_body(q: Int, level: Int, n: Int, src: WP64, dst: WP64):
    """Level `level` + 1, the element at position q of level `level`: its place in the merge of its block with the
    sibling block (a left element after the sibling's strictly smaller ones, a right element after the sibling's
    smaller or equal ones: a stable merge)."""
    var half = 1 << level
    var pair = (q >> (level + 1)) << (level + 1)
    var left_hi = min(pair + half, n)
    var right_hi = min(pair + 2 * half, n)
    var v = src[unsafe_offset=q]
    var lo: Int
    var hi: Int
    var local: Int
    if q < left_hi:
        local = q - pair
        lo = left_hi
        hi = right_hi
        while lo < hi:  # small-loop(log2 block: a binary search)
            var mid = (lo + hi) // 2
            if wlt(src[unsafe_offset=mid], v):
                lo = mid + 1
            else:
                hi = mid
        dst[unsafe_offset=pair + local + (lo - left_hi)] = v
    else:
        local = q - left_hi
        lo = pair
        hi = left_hi
        while lo < hi:  # small-loop(log2 block: a binary search)
            var mid = (lo + hi) // 2
            if wle(src[unsafe_offset=mid], v):
                lo = mid + 1
            else:
                hi = mid
        dst[unsafe_offset=pair + local + (lo - pair)] = v


@always_inline
def _block_count[CONC: Bool](block: WP64, size: Int, ri: UInt64, tol: UInt64, ntol: UInt64) -> Int:
    """In one ascending block: how many x have d = ri - x > tol (CONC) or d >= -tol (else); both hold for a prefix."""
    var lo = 0
    var hi = size
    while lo < hi:  # small-loop(log2 block: a binary search)
        var mid = (lo + hi) // 2
        var d = wsub(ri, block[unsafe_offset=mid])
        var holds: Bool
        comptime if CONC:
            holds = wgt(d, tol)
        else:
            holds = not wlt(d, ntol)
        if holds:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def tree_suffix_count[CONC: Bool](tree: WP64, n: Int, levels: Int, s: Int, ri: UInt64, tol: UInt64) -> Int:
    """The count over positions [s, n): the root block's count less the prefix [0, s)'s (its binary blocks)."""
    var ntol = wneg(tol)
    var total = _block_count[CONC](tree.unsafe_offset(levels * n), n, ri, tol, ntol)
    var base = 0
    var level = levels
    while level >= 0:  # small-loop(levels: the binary blocks of the prefix)
        var size = 1 << level
        if (s & size) != 0:
            total -= _block_count[CONC](tree.unsafe_offset(level * n).unsafe_offset(base), size, ri, tol, ntol)
            base += size
        level -= 1
    return total


@always_inline
def _first_after(ts: WP64, n: Int, t: UInt64) -> Int:
    """The first position whose time is > t over ascending `ts`."""
    return w_last_at_or_before(ts, n, t) + 1


@always_inline
def _first_partner(ts: WP64, es: WP64, n: Int, t: UInt64) -> Int:
    """The first position not before an event at t in the (time, events first) order: the first censoring at t, or
    the first time after t."""
    var lo = 0
    var hi = n
    while lo < hi:  # small-loop(log2 n: a binary search)
        var mid = (lo + hi) // 2
        var before = wlt(ts[unsafe_offset=mid], t) or (weq(ts[unsafe_offset=mid], t) and not weq(es[unsafe_offset=mid], W_ZERO))
        if before:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def sorted_take_body(q: Int, order: IP32, t: WP64, e: WP64, ts: WP64, es: WP64, pos: IP32):
    """Position q of the subject order: its time and event, and the subject's position."""
    var i = Int(order[unsafe_offset=q])
    ts[unsafe_offset=q] = t[unsafe_offset=i]
    es[unsafe_offset=q] = e[unsafe_offset=i]
    pos[unsafe_offset=i] = Int32(q)


@always_inline
def pair_row_body(i: Int, e: WP64, risk: WP64, weight: WP64, has_weight: Bool, pos: IP32, ts: WP64, es: WP64,
                  tree: WP64, n: Int, levels: Int, tol: UInt64, part: WP64):
    """Subject i's six words: weighted numerator and denominator, concordant, discordant, tied-in-risk and
    tied-in-time partner counts (zero unless i is an observed event)."""
    var row = part.unsafe_offset(i * PC_WORDS)
    for c in range(PC_WORDS):  # the subject's words
        row[unsafe_offset=c] = W_ZERO
    if weq(e[unsafe_offset=i], W_ZERO):
        return
    var wi = weight[unsafe_offset=i] if has_weight else W_ONE  # a zero weight still counts its pairs (scikit-survival)
    var q = Int(pos[unsafe_offset=i])
    var ti = ts[unsafe_offset=q]
    var s = _first_partner(ts, es, n, ti)
    var u = _first_after(ts, n, ti)
    var ri = risk[unsafe_offset=i]
    var conc = tree_suffix_count[True](tree, n, levels, s, ri, tol)
    var ge = tree_suffix_count[False](tree, n, levels, s, ri, tol)
    var comparable = n - s
    var tied = ge - conc
    row[unsafe_offset=PC_NUMERATOR] = wadd(wmul(wi, wint(conc)), wmul(wmul(W_HALF, wi), wint(tied)))
    row[unsafe_offset=PC_DENOMINATOR] = wmul(wi, wint(comparable))
    row[unsafe_offset=PC_CONCORDANT] = wint(conc)
    row[unsafe_offset=PC_DISCORDANT] = wint(comparable - ge)
    row[unsafe_offset=PC_TIED_RISK] = wint(tied)
    row[unsafe_offset=PC_TIED_TIME] = wint(u - s)


@always_inline
def pair_row_seg_body(i: Int, e: WP64, risk: WP64, owner: IP32, bounds: IP32, pos: IP32, ts: WP64, es: WP64,
                      tree: WP64, n: Int, levels: Int, tol: UInt64, part: WP64):
    """`pair_row_body` (unweighted) with every pair inside subject i's SEGMENT only (lane design-choices, decision 8:
    the stratified Cox concordance in one grouped pass). The rows are sorted by (segment, time, events first, index),
    so segment g holds the sorted positions [bounds[g], bounds[g + 1]) and a partner range is [s, hi) of it: the
    tree's suffix counts at s less those at hi. Each count is the per-segment `pair_row_body`'s exactly (integers)."""
    var row = part.unsafe_offset(i * PC_WORDS)
    for c in range(PC_WORDS):  # the subject's words
        row[unsafe_offset=c] = W_ZERO
    if weq(e[unsafe_offset=i], W_ZERO):
        return
    var g = Int(owner[unsafe_offset=i])
    var lo = Int(bounds[unsafe_offset=g])
    var hi = Int(bounds[unsafe_offset=g + 1])
    var q = Int(pos[unsafe_offset=i])
    var ti = ts[unsafe_offset=q]
    var s = lo + _first_partner(ts.unsafe_offset(lo), es.unsafe_offset(lo), hi - lo, ti)
    var u = lo + _first_after(ts.unsafe_offset(lo), hi - lo, ti)
    var ri = risk[unsafe_offset=i]
    var conc = tree_suffix_count[True](tree, n, levels, s, ri, tol) - tree_suffix_count[True](tree, n, levels, hi, ri,
                                                                                             tol)
    var ge = tree_suffix_count[False](tree, n, levels, s, ri, tol) - tree_suffix_count[False](tree, n, levels, hi, ri,
                                                                                              tol)
    var comparable = hi - s
    var tied = ge - conc
    row[unsafe_offset=PC_NUMERATOR] = wadd(wint(conc), wmul(W_HALF, wint(tied)))
    row[unsafe_offset=PC_DENOMINATOR] = wint(comparable)
    row[unsafe_offset=PC_CONCORDANT] = wint(conc)
    row[unsafe_offset=PC_DISCORDANT] = wint(comparable - ge)
    row[unsafe_offset=PC_TIED_RISK] = wint(tied)
    row[unsafe_offset=PC_TIED_TIME] = wint(u - s)


@always_inline
def auc_cell_body(i: Int, k: Int, e: WP64, t: WP64, risk: WP64, risk_cols: Int, w: WP64, times: WP64, nt: Int,
                  ts: WP64, tree: WP64, n: Int, levels: Int, tol: UInt64, part: WP64):
    """Subject i at evaluation time k: as a case (event, t_i <= time, non-zero weight), its weighted count of the
    controls (t_j > time) ranked below it (ties a half) and its weighted control count."""
    var at = part.unsafe_offset(i * 2 * nt).unsafe_offset(2 * k)
    at[unsafe_offset=0] = W_ZERO
    at[unsafe_offset=1] = W_ZERO
    var tk = times[unsafe_offset=k]
    if weq(e[unsafe_offset=i], W_ZERO) or not wle(t[unsafe_offset=i], tk) or weq(w[unsafe_offset=i], W_ZERO):
        return
    var col = k if risk_cols > 1 else 0
    var ri = risk[unsafe_offset=i * risk_cols + col]
    var s = _first_after(ts, n, tk)
    var below = tree_suffix_count[True](tree, n, levels, s, ri, tol)
    var ge = tree_suffix_count[False](tree, n, levels, s, ri, tol)
    at[unsafe_offset=0] = wadd(wmul(w[unsafe_offset=i], wint(below)), wmul(wmul(W_HALF, w[unsafe_offset=i]), wint(ge - below)))
    at[unsafe_offset=1] = wmul(w[unsafe_offset=i], wint(n - s))


@always_inline
def auc_finish_body(k: Int, sums: WP64, dst: WP64):
    """AUC(t_k), or the one NaN word when t_k has no case with a weight (no event at or before it) or no control.
    lane oracle-G5c (2026-12-04): this wrote 0.0 there, a finite AUC (and mean AUC) where scikit-survival 0.28
    `cumulative_dynamic_auc` returns NaN (0 / 0: true_pos = cumsum_tp / cumsum_tp[-1]); the oracle fixture
    checks/oracle_fixtures/survival/cumulative_dynamic_auc.oracle `no_case_at_first_time` pins it."""
    var den = sums[unsafe_offset=2 * k + 1]
    dst[unsafe_offset=k] = wdiv(sums[unsafe_offset=2 * k], den) if wgt(den, W_ZERO) else SURV_NAN_WORD


@always_inline
def step_factor_body(s: Int, ustart: IP32, order: IP32, t: WP64, e: WP64, n: Int, censored: Bool, factor: WP64,
                     utimes: WP64):
    """Unique time s of a Kaplan-Meier curve (unweighted): 1 - d / at_risk, d its events and at_risk the subjects
    with time >= it (the survival curve), or, for the censoring curve G, d its censorings and at_risk those subjects
    less the time's events (scikit-survival 0.28 nonparametric.py:351-353, `kaplan_meier_estimator(reverse=True)`:
    `n_at_risk -= n_events`); a time with d = 0 is the factor 1 (:361-366); and the time."""
    var lo = Int(ustart[unsafe_offset=s])
    var hi = Int(ustart[unsafe_offset=s + 1])
    var count = 0
    var events = 0
    for q in range(lo, hi):  # the time's subjects
        var ev = not weq(e[unsafe_offset=Int(order[unsafe_offset=q])], W_ZERO)
        if ev != censored:
            count += 1
        if ev:
            events += 1
    var at_risk = n - lo - (events if censored else 0)
    factor[unsafe_offset=s] = wsub(W_ONE, wdiv(wint(count), wint(at_risk))) if count > 0 else W_ONE
    utimes[unsafe_offset=s] = t[unsafe_offset=Int(order[unsafe_offset=lo])]


@always_inline
def curve_at(times: WP64, values: WP64, count: Int, x: UInt64) -> UInt64:
    """A right-continuous step curve at x (1 before its first time)."""
    var j = w_last_at_or_before(times, count, x)
    return W_ONE if j < 0 else values[unsafe_offset=j]


@always_inline
def ipcw_body(i: Int, gt: WP64, gv: WP64, gn: Int, t: WP64, e: WP64, squared: Bool, tau: UInt64, has_tau: Bool,
              dst: WP64, zero: IP32):
    """Test subject i's inverse-probability-of-censoring weight 1 / G(t_i) (squared for Uno's C) for an event with
    t_i < tau, else 0; flags a zero G (1), or a time past the last training time while G is still positive (2:
    scikit-survival 0.28 nonparametric.py:582-584 raises there; G is non-increasing, so the two never meet)."""
    if weq(e[unsafe_offset=i], W_ZERO) or (has_tau and not wlt(t[unsafe_offset=i], tau)):
        dst[unsafe_offset=i] = W_ZERO
        return
    if gn > 0 and wgt(t[unsafe_offset=i], gt[unsafe_offset=gn - 1]) and wgt(gv[unsafe_offset=gn - 1], W_ZERO):
        zero[unsafe_offset=0] = 2
        dst[unsafe_offset=i] = W_ZERO
        return
    var g = curve_at(gt, gv, gn, t[unsafe_offset=i])
    if not wgt(g, W_ZERO):
        zero[unsafe_offset=0] = 1
        dst[unsafe_offset=i] = W_ZERO
        return
    dst[unsafe_offset=i] = wdiv(W_ONE, wmul(g, g)) if squared else wdiv(W_ONE, g)


@always_inline
def g_at_body(k: Int, gt: WP64, gv: WP64, gn: Int, times: WP64, dst: WP64):
    dst[unsafe_offset=k] = curve_at(gt, gv, gn, times[unsafe_offset=k])


@always_inline
def brier_row_body(i: Int, t: WP64, e: WP64, est: WP64, times: WP64, nt: Int, gtk: WP64, gt: WP64, gv: WP64,
                   gn: Int, terms: WP64):
    """Test subject i's Brier terms at every time (module docstring)."""
    var gy = curve_at(gt, gv, gn, t[unsafe_offset=i])
    var event = not weq(e[unsafe_offset=i], W_ZERO)
    for k in range(nt):  # the evaluation times
        var s = est[unsafe_offset=i * nt + k]
        var v = W_ZERO
        if wle(t[unsafe_offset=i], times[unsafe_offset=k]):
            if event and wgt(gy, W_ZERO):
                v = wdiv(wmul(s, s), gy)
        elif wgt(gtk[unsafe_offset=k], W_ZERO):
            var c = wsub(W_ONE, s)
            v = wdiv(wmul(c, c), gtk[unsafe_offset=k])
        terms[unsafe_offset=i * nt + k] = v


@always_inline
def mean_body(k: Int, sums: WP64, n: Int):
    sums[unsafe_offset=k] = wdiv(sums[unsafe_offset=k], wint(n))


@always_inline
def trapezoid_term_body(k: Int, y: WP64, x: WP64, dst: WP64):
    """Term k of NumPy's trapz(y, x): (x_k - x_(k-1)) (y_k + y_(k-1)) / 2 (0 for k = 0); summed in the fixed order.
    The term is core/trapezoid_body.mojo `tz_term`, scipy.integrate.trapezoid's (lane w530-t15 folded the copy here,
    which halved the sum before the product: the same word except where a product underflows or overflows)."""
    if k == 0:
        dst[unsafe_offset=0] = W_ZERO
        return
    dst[unsafe_offset=k] = tz_term(wsub(x[unsafe_offset=k], x[unsafe_offset=k - 1]), y[unsafe_offset=k], y[unsafe_offset=k - 1])


@always_inline
def auc_mean_term_body(k: Int, auc: WP64, surv: WP64, dst: WP64):
    """Term k of the mean AUC: AUC(t_k) times the test data's Kaplan-Meier drop at t_k (scikit-survival)."""
    var before = W_ONE if k == 0 else surv[unsafe_offset=k - 1]
    dst[unsafe_offset=k] = wmul(auc[unsafe_offset=k], wsub(before, surv[unsafe_offset=k]))


# ================================================================ the host column


@always_inline
def _wf(values: List[Float64]) -> WP64:
    return wp(Int(values.unsafe_ptr()))


@always_inline
def _wi(values: List[Int32]) -> IP32:
    return ip(Int(values.unsafe_ptr()))


def subject_order(t: F64P, e: F64P, n: Int) -> List[Int32]:
    """The subjects by (time, events before censorings, index): a stable split by the event flag, then a sort by
    time whose ties keep that split's order (the device sorts the same keys least significant first)."""
    var codes = List[Int32](length=n, fill=Int32(0))
    var ids = List[Int](length=n, fill=0)
    var cp = _wi(codes)
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var ew = wp(Int(e))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def init(unit: Int) {imm cp, imm idp, imm ew, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            idp[unsafe_offset=i] = i
            cp[unsafe_offset=i] = Int32(0) if not weq(ew[unsafe_offset=i], W_ZERO) else Int32(1)

    host_parallelize(init, units)
    var split = stable_by_code(ids, I32P(unsafe_from_address=Int(codes.unsafe_ptr())), 2)
    var keys = List[Float64](length=n, fill=0.0)
    var kp = F64P(unsafe_from_address=Int(keys.unsafe_ptr()))
    var sp = WP(unsafe_from_address=Int(split.unsafe_ptr()))

    def key(unit: Int) {imm kp, imm sp, imm t, imm n, imm chunk}:
        for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            kp[unsafe_offset=q] = t[unsafe_offset=sp[unsafe_offset=q]]

    host_parallelize(key, units)
    var perm = sort_ids(kp, n)  # (time, position in the split)
    var out = List[Int32](length=n, fill=Int32(0))
    var op = _wi(out)
    var pp = WP(unsafe_from_address=Int(perm.unsafe_ptr()))

    def compose(unit: Int) {imm op, imm pp, imm sp, imm n, imm chunk}:
        for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            op[unsafe_offset=q] = Int32(sp[unsafe_offset=pp[unsafe_offset=q]])

    host_parallelize(compose, units)
    _ = len(codes)
    _ = len(keys)
    _ = len(split)
    _ = len(perm)
    return out^


struct SubjectTree(Movable):
    """The subjects in (time, events first, index) order: times, events, positions and the merge-sort tree of a
    risk column."""
    var n: Int
    var levels: Int
    var order: List[Int32]
    var ts: List[Float64]
    var es: List[Float64]
    var pos: List[Int32]
    var tree: List[Float64]

    def __init__(out self, t: F64P, e: F64P, n: Int):
        self.n = n
        self.levels = tree_levels(n)
        self.order = subject_order(t, e, n)
        self.ts = List[Float64](length=n, fill=0.0)
        self.es = List[Float64](length=n, fill=0.0)
        self.pos = List[Int32](length=n, fill=Int32(0))
        self.tree = List[Float64](length=n * (self.levels + 1), fill=0.0)
        var op = _wi(self.order)
        var tw = wp(Int(t))
        var ew = wp(Int(e))
        var tsp = _wf(self.ts)
        var esp = _wf(self.es)
        var pp = _wi(self.pos)
        var units = tasks_for(n, n)
        var chunk = host_predict_chunk(n, units)

        def take(unit: Int) {imm op, imm tw, imm ew, imm tsp, imm esp, imm pp, imm n, imm chunk}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
                sorted_take_body(q, op, tw, ew, tsp, esp, pp)

        host_parallelize(take, units)

    def build(mut self, risk: F64P, stride: Int, col: Int):
        """The tree of column `col` of the risk matrix: the leaves, then every level from the one below."""
        var n = self.n
        var op = _wi(self.order)
        var rw = wp(Int(risk))
        var tw = _wf(self.tree)
        var units = tasks_for(n, n * (self.levels + 1))
        var chunk = host_predict_chunk(n, units)

        def leaves(unit: Int) {imm op, imm rw, imm stride, imm col, imm tw, imm n, imm chunk}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
                tree_leaf_body(q, op, rw, stride, col, tw)

        host_parallelize(leaves, units)
        for level in range(self.levels):  # driver-loop: over the tree's levels (log2 n)
            var src = tw.unsafe_offset(level * n)
            var dst = tw.unsafe_offset((level + 1) * n)

            def place(unit: Int) {imm level, imm n, imm src, imm dst, imm chunk}:
                for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
                    tree_place_body(q, level, n, src, dst)

            host_parallelize(place, units)


def pair_counts(t: F64P, e: F64P, risk: F64P, weight: F64P, has_weight: Bool, n: Int, tol: Float64) -> PairCounts:
    """The comparable, concordant, discordant and tied pairs (module docstring); `weight` (when given) weights each
    pair by its event subject i in the numerator and denominator; the integer counts count every pair."""
    var tr = SubjectTree(t, e, n)
    tr.build(risk, 1, 0)
    var part = List[Float64](length=n * PC_WORDS, fill=0.0)
    var pw = _wf(part)
    var ew = wp(Int(e))
    var rw = wp(Int(risk))
    var ww = wp(Int(weight))
    var pos = _wi(tr.pos)
    var tsp = _wf(tr.ts)
    var esp = _wf(tr.es)
    var tw = _wf(tr.tree)
    var levels = tr.levels
    var tolw = bitcast_tol(tol)
    var units = tasks_for(n, n * (levels + 1) * levels)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm ew, imm rw, imm ww, imm has_weight, imm pos, imm tsp, imm esp, imm tw, imm n, imm levels,
                         imm tolw, imm pw, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            pair_row_body(i, ew, rw, ww, has_weight, pos, tsp, esp, tw, n, levels, tolw, pw)

    host_parallelize(rows, units)
    # smoke-fix-survival (2026-11-30): `rows` reads tr.pos, tr.ts, tr.es and tr.tree through raw pointers; the tree's
    # last named use was `tr.levels` above, so Mojo freed it before the launch (SIGSEGV of concordance_index and of
    # CoxPHFitter.fit's concordance on the host column, L40S smoke of 1a2b017793). Named here to keep it alive.
    _ = tr^
    var out = PairCounts()
    fixed_column_sums(F64P(unsafe_from_address=Int(part.unsafe_ptr())), n, PC_WORDS,
                      F64P(unsafe_from_address=Int(out.values.unsafe_ptr())))
    _ = len(part)
    return out^


@always_inline
def bitcast_tol(tol: Float64) -> UInt64:
    return bitcast[DType.uint64](tol)


struct Censoring(Movable):
    """A Kaplan-Meier step curve (the censoring distribution G, or a survival curve): its unique times and values."""
    var times: List[Float64]
    var values: List[Float64]

    def __init__(out self):
        self.times = List[Float64]()
        self.values = List[Float64]()

    def count(self) -> Int:
        return len(self.times)

    def at(self, x: Float64) -> Float64:
        var v = curve_at(_wf(self.times), _wf(self.values), len(self.times), bitcast[DType.uint64](x))
        return bitcast[DType.float64](v)


def step_curve(t: F64P, e: F64P, n: Int, censored: Bool) -> Censoring:
    """The unweighted Kaplan-Meier curve of (t, e) over its unique times: of the censorings (G, scikit-survival's
    `CensoringDistributionEstimator`) or of the events; the factors, then their prefix product in the fixed order."""
    var ids = sort_ids(t, n)
    var starts = segments(t, ids)
    var u = len(starts) - 1
    var order = narrow_ids(ids)
    var ust = narrow_ids(starts)
    var out = Censoring()
    out.times = List[Float64](length=u, fill=0.0)
    out.values = List[Float64](length=u, fill=0.0)
    var op = _wi(order)
    var usp = _wi(ust)
    var tw = wp(Int(t))
    var ew = wp(Int(e))
    var fw = _wf(out.values)
    var uw = _wf(out.times)
    var units = tasks_for(u, n)
    var chunk = host_predict_chunk(u, units)

    def factors(unit: Int) {imm usp, imm op, imm tw, imm ew, imm n, imm censored, imm fw, imm uw, imm u, imm chunk}:
        for s in range(unit * chunk, min((unit + 1) * chunk, u)):  # this task's unique times
            step_factor_body(s, usp, op, tw, ew, n, censored, fw, uw)

    host_parallelize(factors, units)
    var first = List[Int8](length=max(u, 1), fill=Int8(0))
    first[0] = Int8(1)
    seg_scan_words[True](fw, u, 1, 0, 1, bp(Int(first.unsafe_ptr())))
    _ = len(order)
    _ = len(ust)
    _ = len(first)
    return out^


def censoring_estimate(t: F64P, e: F64P, n: Int) -> Censoring:
    """G(t) = prod over unique times u <= t of (1 - censored(u) / at_risk(u)), unweighted."""
    return step_curve(t, e, n, True)


def ipcw_weights(g: Censoring, t: F64P, e: F64P, n: Int, squared: Bool, tau: Float64, has_tau: Bool,
                 dst: F64P) raises:
    """dst[i] = 1 / G(t_i) (squared for Uno's C) for an event with t_i < tau, else 0; raises where G is zero."""
    var gt = _wf(g.times)
    var gv = _wf(g.values)
    var gn = g.count()
    var tw = wp(Int(t))
    var ew = wp(Int(e))
    var dw = wp(Int(dst))
    var tauw = bitcast_tol(tau)
    var zero = List[Int32](length=1, fill=Int32(0))
    var zp = _wi(zero)
    var units = tasks_for(n, n * 8)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm gt, imm gv, imm gn, imm tw, imm ew, imm squared, imm tauw, imm has_tau, imm dw, imm zp,
                         imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects: a binary search each
            ipcw_body(i, gt, gv, gn, tw, ew, squared, tauw, has_tau, dw, zp)

    host_parallelize(rows, units)
    if zero[0] == 2:
        raise Error("ValueError: time must be smaller than largest observed time point of the training data")
    if zero[0] != 0:
        raise Error("ValueError: censoring survival function is zero at one or more time points")


def dynamic_auc(t: F64P, e: F64P, risk: F64P, risk_cols: Int, w: F64P, n: Int, times: F64P, n_times: Int,
                tol: Float64, dst: F64P):
    """AUC(times[k]) for every k (module docstring). `risk` is n x risk_cols (one column: the same risk at every
    time; else column k at times[k])."""
    var tr = SubjectTree(t, e, n)
    var part = List[Float64](length=n * 2 * n_times, fill=0.0)
    var pw = _wf(part)
    var ew = wp(Int(e))
    var tw = wp(Int(t))
    var rw = wp(Int(risk))
    var ww = wp(Int(w))
    var xw = wp(Int(times))
    var tsp = _wf(tr.ts)
    var trw = _wf(tr.tree)
    var levels = tr.levels
    var tolw = bitcast_tol(tol)
    var cells = n * n_times
    if risk_cols == 1:
        tr.build(risk, 1, 0)
        var units = tasks_for(cells, cells * (levels + 1) * levels)
        var chunk = host_predict_chunk(cells, units)

        def all_cells(unit: Int) {imm ew, imm tw, imm rw, imm risk_cols, imm ww, imm xw, imm n_times, imm tsp,
                                  imm trw, imm n, imm levels, imm tolw, imm pw, imm cells, imm chunk}:
            for cell in range(unit * chunk, min((unit + 1) * chunk, cells)):  # this task's (subject, time) cells
                auc_cell_body(cell // n_times, cell % n_times, ew, tw, rw, risk_cols, ww, xw, n_times, tsp, trw, n,
                              levels, tolw, pw)

        host_parallelize(all_cells, units)
    else:
        var units = tasks_for(n, n * (levels + 1) * levels)
        var chunk = host_predict_chunk(n, units)
        for k in range(n_times):  # driver-loop: over the evaluation times (each time its own risk column's tree)
            tr.build(risk, risk_cols, k)

            def one_time(unit: Int) {imm ew, imm tw, imm rw, imm risk_cols, imm ww, imm xw, imm n_times, imm tsp,
                                     imm trw, imm n, imm levels, imm tolw, imm pw, imm k, imm chunk}:
                for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
                    auc_cell_body(i, k, ew, tw, rw, risk_cols, ww, xw, n_times, tsp, trw, n, levels, tolw, pw)

            host_parallelize(one_time, units)
    # smoke-fix-survival (2026-11-30): the launches above read tr.ts and tr.tree through raw pointers; in the one-column
    # branch the tree's last named use was `tr.build`, before the launch (the pair_counts defect). Kept alive here.
    _ = tr^
    var sums = List[Float64](length=2 * n_times, fill=0.0)
    fixed_column_sums(F64P(unsafe_from_address=Int(part.unsafe_ptr())), n, 2 * n_times,
                      F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
    var sw = _wf(sums)
    var dw = wp(Int(dst))
    for k in range(n_times):  # small-loop(evaluation times: one division each)
        auc_finish_body(k, sw, dw)
    _ = len(part)


def curve_values_at(c: Censoring, xs: F64P, nx: Int) -> List[Float64]:
    """A step curve at the times xs."""
    var out = List[Float64](length=nx, fill=1.0)
    var gt = _wf(c.times)
    var gv = _wf(c.values)
    var xw = wp(Int(xs))
    var ow = _wf(out)
    var gn = c.count()
    for k in range(nx):  # small-loop(evaluation times: a binary search each)
        g_at_body(k, gt, gv, gn, xw, ow)
    return out^


def fixed_terms_sum(terms: List[Float64]) -> Float64:
    """The fixed-order sum of a term column (survival/scan.mojo)."""
    var s = List[Float64](length=1, fill=0.0)
    fixed_column_sums(F64P(unsafe_from_address=Int(terms.unsafe_ptr())), len(terms), 1,
                      F64P(unsafe_from_address=Int(s.unsafe_ptr())))
    return s[0]


def mean_auc(auc: List[Float64], surv: List[Float64]) -> Float64:
    """scikit-survival's mean AUC: the AUCs weighted by the test data's Kaplan-Meier drops, over the total drop."""
    var nt = len(auc)
    if nt == 1:
        return auc[0]
    var terms = List[Float64](length=nt, fill=0.0)
    var aw = _wf(auc)
    var sw = _wf(surv)
    var tw = _wf(terms)
    for k in range(nt):  # small-loop(evaluation times)
        auc_mean_term_body(k, aw, sw, tw)
    # a NaN AUC (a time without cases) makes the mean NaN, scikit-survival's; one NaN word on every column
    return canon_nan(fixed_terms_sum(terms) / (1.0 - surv[nt - 1]))


def brier_terms(t: F64P, e: F64P, est: F64P, n: Int, times: F64P, n_times: Int, g: Censoring, dst: F64P):
    """The Brier score at every time (module docstring), each a fixed-order mean over the test subjects."""
    var gtk = curve_values_at(g, times, n_times)
    var terms = List[Float64](length=n * n_times, fill=0.0)
    var tw = wp(Int(t))
    var ew = wp(Int(e))
    var sw = wp(Int(est))
    var xw = wp(Int(times))
    var gkw = _wf(gtk)
    var gt = _wf(g.times)
    var gv = _wf(g.values)
    var gn = g.count()
    var tpw = _wf(terms)
    var units = tasks_for(n, n * n_times)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm tw, imm ew, imm sw, imm xw, imm n_times, imm gkw, imm gt, imm gv, imm gn, imm tpw, imm n,
                         imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            brier_row_body(i, tw, ew, sw, xw, n_times, gkw, gt, gv, gn, tpw)

    host_parallelize(rows, units)
    fixed_column_sums(F64P(unsafe_from_address=Int(terms.unsafe_ptr())), n, n_times, dst)
    var dw = wp(Int(dst))
    for k in range(n_times):  # small-loop(evaluation times: the mean)
        mean_body(k, dw, n)
    _ = len(terms)
    _ = len(gtk)


def trapezoid(y: F64P, x: F64P, count: Int) -> Float64:
    """NumPy's trapz(y, x): its terms summed in the fixed order (survival/scan.mojo)."""
    var terms = List[Float64](length=count, fill=0.0)
    var yw = wp(Int(y))
    var xw = wp(Int(x))
    var tw = _wf(terms)
    for k in range(count):  # small-loop(evaluation times)
        trapezoid_term_body(k, yw, xw, tw)
    return fixed_terms_sum(terms)

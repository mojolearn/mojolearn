# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ONE copy of every conformal body (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round), written over
float64 words (core/d64_words.mojo `D64`): the host loops of conformal/*.mojo and the kernels of conformal/device.mojo
call these functions and nothing else for the arithmetic and the decisions.

On the host each word operation is the native IEEE double operation on the bitcast word (the pinned product for
`dmul`); in a kernel it is core/soft_f64.mojo's correctly rounded integer arithmetic. IEEE fixes add, sub, mul and
div in round-to-nearest-even, so both columns publish the same words, and the host column keeps the words it had
before this round (every operation and order below is the one the host bodies used), except where a comment says
"bits change".

Every decision (compare, tie, rank, order) is made on words with the rule written beside it (the family's hazard
rows, conformal/common.mojo). Nothing here allocates, launches or reads Python; no name here holds a host double.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dlt, dle, deq, dabs, dcanon0,
    dfrom_int, dceil_int, dfrom_f32, dexp, dlog,
)
from core.resample_index_map import draw_unit_float, draw_permutation_key
from model_selection.kfold_rows import kf_fold_of as cw_fold_of_position  # the fold of the p-th row in the shuffled order

comptime UP = MutPointer[UInt64, MutAnyOrigin]
comptime IP32 = MutPointer[UInt32, MutAnyOrigin]
comptime BP = MutPointer[UInt8, MutAnyOrigin]
comptime CP32 = MutPointer[Int32, MutAnyOrigin]

#: The class-score kinds and the last-label rules (the same numbers as conformal/classify.mojo).
comptime CW_LAC = 0
comptime CW_APS = 1
comptime CW_RAPS = 2
comptime CW_LAST_FALSE = 0
comptime CW_LAST_TRUE = 1
comptime CW_LAST_RANDOMIZED = 2

#: The fixed chunk of the fixed-order sum (rows per chunk; conformal/common.mojo CONFORMAL_SUM_CHUNK).
comptime CW_SUM_CHUNK = 2048


# ---------------------------------------------------------------- hazard row 1: the rank


@always_inline
def cw_rank(n1: Int, c: D64) -> Int:
    """k = ceil(fl(n1 * c)): one pinned product of the level word, then its ceiling (exact for |n1| < 2^53)."""
    return dceil_int(dmul(dfrom_int(n1), c))


@always_inline
def cw_half_level(c: D64) -> D64:
    """fl(1 + c) * 0.5 (the halving is exact)."""
    return dmul(dadd(D64_ONE, c), D64_HALF)


@always_inline
def cw_rank_half(n1: Int, c: D64) -> Int:
    return dceil_int(dmul(dfrom_int(n1), cw_half_level(c)))


# ---------------------------------------------------------------- hazard rows 2 and 3: the order statistic


@always_inline
def cw_order_stat(sorted: UP, m: Int, k: Int, clip: Bool) -> D64:
    """The k-th smallest of m ascending words (1-based): k <= 0 is -inf; k > m is +inf, or the largest when clip."""
    if k <= 0:
        return D64_NEG_INF
    if k > m:
        if clip and m > 0:
            return sorted[unsafe_offset=m - 1]
        return D64_INF
    return sorted[unsafe_offset=k - 1]


@always_inline
def cw_order_stat_low(sorted: UP, m: Int, k: Int, clip: Bool) -> D64:
    """The lower tail's k-th smallest: k <= 0 is -inf, or the smallest when clip; k > m is +inf."""
    if k <= 0:
        if clip and m > 0:
            return sorted[unsafe_offset=0]
        return D64_NEG_INF
    if k > m:
        return D64_INF
    return sorted[unsafe_offset=k - 1]


@always_inline
def _cw_sift(w: UP, start: Int, end: Int):
    var root = start
    while 2 * root + 1 < end:  # small-loop(log2 n: one sift of a heap)
        var child = 2 * root + 1
        if child + 1 < end and dlt(w[unsafe_offset=child], w[unsafe_offset=child + 1]):
            child += 1
        if dlt(w[unsafe_offset=root], w[unsafe_offset=child]):
            var t = w[unsafe_offset=root]
            w[unsafe_offset=root] = w[unsafe_offset=child]
            w[unsafe_offset=child] = t
            root = child
        else:
            return


def cw_sort_words(w: UP, n: Int):
    """w[0 .. n) ascending in place (a heapsort: no recursion, no scratch, the same code in a thread and on the
    host). The words hold no NaN and no -0 (canonicalized), so the order is total and every algorithm gives the same
    sequence of words: the selected order statistics do not depend on this sort."""
    var start = n // 2 - 1
    while start >= 0:  # small-loop(heap build)
        _cw_sift(w, start, n)
        start -= 1
    var end = n - 1
    while end > 0:  # small-loop(heap drain)
        var t = w[unsafe_offset=0]
        w[unsafe_offset=0] = w[unsafe_offset=end]
        w[unsafe_offset=end] = t
        _cw_sift(w, 0, end)
        end -= 1


# ---------------------------------------------------------------- split regression


@always_inline
def cw_score(y: D64, yhat: D64, sigma: D64, normalized: Bool) -> D64:
    """|y - yhat|, divided by the row's positive scale when normalized (-0 folded to +0)."""
    var r = dabs(dsub(y, yhat))
    if normalized:
        return dcanon0(ddiv(r, sigma))
    return r


#: a residual below it counts as it: 0 has no log (1e-8)
comptime _LEAST_RESIDUAL: D64 = UInt64(0x3E45798EE2308C3A)
#: what a scale's log is kept within, so that no scale is 0 or infinite (700)
comptime _MOST_LOG: D64 = UInt64(0x4085E00000000000)


@always_inline
def cw_log_residual(r: D64) -> D64:
    """The target of the model of the residuals: the log of the residual r >= 0."""
    return dlog(_LEAST_RESIDUAL if dlt(r, _LEAST_RESIDUAL) else r)


@always_inline
def cw_scale_of(told: D64) -> D64:
    """The scale of a row from what that model says of it: above 0 and finite."""
    if dlt(_MOST_LOG, dabs(told)):
        return dexp(_MOST_LOG) if dlt(D64_ZERO, told) else ddiv(D64_ONE, dexp(_MOST_LOG))
    return dexp(told)


@always_inline
def cw_bound(yhat: D64, q: D64, sigma: D64, normalized: Bool, upper: Bool) -> D64:
    """yhat -/+ q (or q * sigma, the pinned product)."""
    var w = dmul(q, sigma) if normalized else q
    if upper:
        return dadd(yhat, w)
    return dsub(yhat, w)


def cw_bounds_row(yhat: D64, sigma: D64, normalized: Bool, q: UP, n_levels: Int, dst: UP):
    """One row's ends at every level into dst[(side, l)] (side 0 lower, 1 upper)."""
    for l in range(n_levels):  # small-loop(confidence levels)
        dst[unsafe_offset=l] = cw_bound(yhat, q[unsafe_offset=l], sigma, normalized, False)
        dst[unsafe_offset=n_levels + l] = cw_bound(yhat, q[unsafe_offset=l], sigma, normalized, True)


# ---------------------------------------------------------------- classification (hazard rows 5 and 6)


@always_inline
def cw_ranks_before(row: UP, a: Int, b: Int) -> Bool:
    """Hazard row 6: class a ranks before class b (probability descending, then class index ascending)."""
    var pa = row[unsafe_offset=a]
    var pb = row[unsafe_offset=b]
    return dlt(pb, pa) or (deq(pa, pb) and a < b)


def cw_rank_order(row: UP, k_classes: Int, ids: IP32):
    """ids[0 .. K): the row's classes in rank order (insertion under hazard row 6, a strict total order: the same
    permutation as any sort under it)."""
    for k in range(k_classes):  # small-loop(classes of one row)
        var j = k
        while j > 0 and cw_ranks_before(row, k, Int(ids[unsafe_offset=j - 1])):  # small-loop(insertion of one class)
            ids[unsafe_offset=j] = ids[unsafe_offset=j - 1]
            j -= 1
        ids[unsafe_offset=j] = UInt32(k)


@always_inline
def cw_true_rank(row: UP, k_classes: Int, y: Int) -> Int:
    """The 1-based rank of class y: one plus the classes that rank before it."""
    var r = 1
    for k in range(k_classes):  # small-loop(classes of one row)
        if k != y and cw_ranks_before(row, k, y):
            r += 1
    return r


@always_inline
def cw_penalty(r: Int, k_reg: Int, lam: D64) -> D64:
    """RAPS' penalty at rank r: lambda * (r - k_reg) past k_reg (the pinned product); 0 for lambda 0."""
    if deq(lam, D64_ZERO) or r <= k_reg:
        return D64_ZERO
    return dmul(lam, dfrom_int(r - k_reg))


@always_inline
def cw_step(p: D64, r: Int, k_reg: Int, lam: D64) -> D64:
    """What rank r adds to v: its probability, plus lambda once r is past k_reg."""
    if not deq(lam, D64_ZERO) and r > k_reg:
        return dadd(p, lam)
    return p


@always_inline
def cw_unit_draw(key: UInt64, i: Int) -> D64:
    """Draw i of the stream `key` (hazard row 5): the float32 uniform widened exactly."""
    return dfrom_f32(draw_unit_float(key, 0, i))


def cw_class_score(row: UP, k_classes: Int, c: Int, kind: Int, k_reg: Int, lam: D64, randomized: Bool, u: D64,
                   ids: IP32) -> D64:
    """One conformalization row's score at its true class c. LAC: 1 - p_c. APS / RAPS: v at the true class's rank
    (probabilities added in rank order from 0), minus u * step there when randomized. `ids` is the row's scratch."""
    if kind == CW_LAC:
        return dcanon0(dsub(D64_ONE, row[unsafe_offset=c]))
    var r = cw_true_rank(row, k_classes, c)
    cw_rank_order(row, k_classes, ids)
    var cum = D64_ZERO
    for j in range(r):  # small-loop(classes of one row, in rank order)
        cum = dadd(cum, row[unsafe_offset=Int(ids[unsafe_offset=j])])
    var v = dadd(cum, cw_penalty(r, k_reg, lam))
    if randomized:
        return dcanon0(dsub(v, dmul(u, cw_step(row[unsafe_offset=c], r, k_reg, lam))))
    return dcanon0(v)


def cw_set_row(row: UP, ids: IP32, k_classes: Int, kind: Int, last: Int, q: D64, k_reg: Int, lam: D64, u: D64,
               n_levels: Int, l: Int, dst: BP):
    """One test row's set at level l into dst[(k, l)] (row stride K * L). `ids` holds the row's class order (APS /
    RAPS)."""
    if kind == CW_LAC:
        for k in range(k_classes):  # small-loop(classes of one row)
            dst[unsafe_offset=k * n_levels + l] = UInt8(1) if dle(dsub(D64_ONE, row[unsafe_offset=k]), q) else UInt8(0)
        return
    for k in range(k_classes):  # small-loop(classes of one row)
        dst[unsafe_offset=k * n_levels + l] = UInt8(0)
    var cum = D64_ZERO
    if last == CW_LAST_FALSE:
        for j in range(k_classes):  # small-loop(classes in rank order)
            cum = dadd(cum, row[unsafe_offset=Int(ids[unsafe_offset=j])])
            if dlt(q, dadd(cum, cw_penalty(j + 1, k_reg, lam))):
                return
            dst[unsafe_offset=Int(ids[unsafe_offset=j]) * n_levels + l] = UInt8(1)
        return
    var stop = k_classes - 1
    var v = D64_ZERO
    for j in range(k_classes):  # small-loop(classes in rank order)
        cum = dadd(cum, row[unsafe_offset=Int(ids[unsafe_offset=j])])
        v = dadd(cum, cw_penalty(j + 1, k_reg, lam))
        dst[unsafe_offset=Int(ids[unsafe_offset=j]) * n_levels + l] = UInt8(1)
        if dle(q, v):
            stop = j
            break
    if last == CW_LAST_RANDOMIZED and dle(q, v):
        var step = cw_step(row[unsafe_offset=Int(ids[unsafe_offset=stop])], stop + 1, k_reg, lam)
        if dlt(D64_ZERO, step) and dle(u, ddiv(dsub(v, q), step)):
            dst[unsafe_offset=Int(ids[unsafe_offset=stop]) * n_levels + l] = UInt8(0)


def cw_sets_row(row: UP, ids: IP32, k_classes: Int, kind: Int, last: Int, q: UP, kreg: UP, lam: D64, u: D64,
                n_levels: Int, dst: BP):
    """One test row's sets at every level (the class order once, then each level): dst[(k, l)]. `kreg` holds each
    level's k_reg as a word (an exact small integer)."""
    if kind != CW_LAC:
        cw_rank_order(row, k_classes, ids)
    for l in range(n_levels):  # small-loop(confidence levels)
        cw_set_row(row, ids, k_classes, kind, last, q[unsafe_offset=l], cw_kreg_int(kreg[unsafe_offset=l]), lam, u, n_levels, l, dst)


@always_inline
def cw_kreg_int(w: D64) -> Int:
    """A level's k_reg word (an exact integer, possibly -1 for APS) as an Int."""
    if dlt(w, D64_ZERO):
        return -dceil_int(dsub(D64_ZERO, w))
    return dceil_int(w)


@always_inline
def cw_kreg_of_star(star: D64, k_classes: Int) -> Int:
    """RAPS' estimated k_reg of a level: the conformal quantile of the true classes' ranks, clipped to K (an infinite
    quantile, too few rows, is K)."""
    if dle(star, dfrom_int(k_classes)):
        return dceil_int(star)
    return k_classes


# ---------------------------------------------------------------- metrics


@always_inline
def cw_covered(y: D64, lo: D64, hi: D64) -> Bool:
    """y inside the closed interval [lo, hi]."""
    return dle(lo, y) and dle(y, hi)


@always_inline
def cw_reg_covered_count(y: UP, intervals: UP, n_levels: Int, l: Int, i0: Int, i1: Int) -> Int:
    """Rows i0 .. i1 whose y lies in its level-l interval (intervals[(i, side, l)])."""
    var c = 0
    for i in range(i0, i1):  # one chunk of rows
        if cw_covered(y[unsafe_offset=i], intervals[unsafe_offset=(2 * i) * n_levels + l], intervals[unsafe_offset=(2 * i + 1) * n_levels + l]):
            c += 1
    return c


@always_inline
def cw_class_covered_count(y: UP, sets: BP, k_classes: Int, n_levels: Int, l: Int, i0: Int, i1: Int) -> Int:
    """Rows i0 .. i1 whose true class (an exact integer word) is in its level-l set."""
    var c = 0
    for i in range(i0, i1):  # one chunk of rows
        if sets[unsafe_offset=(i * k_classes + dceil_int(y[unsafe_offset=i])) * n_levels + l] != 0:
            c += 1
    return c


@always_inline
def cw_class_size_count(sets: BP, k_classes: Int, n_levels: Int, l: Int, i0: Int, i1: Int) -> Int:
    """The classes in the level-l sets of rows i0 .. i1."""
    var c = 0
    for i in range(i0, i1):  # one chunk of rows
        for k in range(k_classes):  # small-loop(classes of one row)
            if sets[unsafe_offset=(i * k_classes + k) * n_levels + l] != 0:
                c += 1
    return c


@always_inline
def cw_share(count: Int, n: Int) -> D64:
    """count / n, one IEEE division of two exact words."""
    return ddiv(dfrom_int(count), dfrom_int(n))


@always_inline
def cw_width_chunk(intervals: UP, n_levels: Int, l: Int, i0: Int, i1: Int) -> D64:
    """The widths hi - lo of rows i0 .. i1 at level l, added ascending from 0 (one chunk of the fixed sum)."""
    var s = D64_ZERO
    for i in range(i0, i1):  # one chunk of rows, ascending
        s = dadd(s, dsub(intervals[unsafe_offset=(2 * i + 1) * n_levels + l], intervals[unsafe_offset=(2 * i) * n_levels + l]))
    return s


@always_inline
def cw_fold_totals(totals: UP, chunks: Int) -> D64:
    """The chunk totals added ascending from 0 (the fixed sum's second stage)."""
    var s = D64_ZERO
    for c in range(chunks):  # small-loop(chunk totals, ascending)
        s = dadd(s, totals[unsafe_offset=c])
    return s


@always_inline
def cw_mean(total: D64, n: Int) -> D64:
    return ddiv(total, dfrom_int(n))


# ---------------------------------------------------------------- folds (hazard row 4)


@always_inline
def cw_fold_key(key: UInt64, i: Int) -> D64:
    """Row i's ordering key: the 52 high bits of its Philox position key, as the exact word of that integer."""
    return dfrom_int(Int(draw_permutation_key(key, 0, i) >> UInt64(12)))


# ---------------------------------------------------------------- cross-conformal


def cw_plus_row(resid: UP, folds: UP, n: Int, mu: UP, n_test: Int, j: Int, levels: UP, n_levels: Int, clip: Bool,
                lo_words: UP, hi_words: UP, dst: UP):
    """CV+ / jackknife+ ends of test row j into dst[(side, l)]: the two lists of n words (mu_{-f_i}(x_j) -/+ R_i,
    -0 folded), each sorted, the lower end the ((n + 1) - k)-th, the upper the k-th smallest."""
    for i in range(n):  # the training rows of this test row
        var m = mu[unsafe_offset=dceil_int(folds[unsafe_offset=i]) * n_test + j]
        lo_words[unsafe_offset=i] = dcanon0(dsub(m, resid[unsafe_offset=i]))
        hi_words[unsafe_offset=i] = dcanon0(dadd(m, resid[unsafe_offset=i]))
    cw_sort_words(lo_words, n)
    cw_sort_words(hi_words, n)
    for l in range(n_levels):  # small-loop(confidence levels)
        var k = cw_rank(n + 1, levels[unsafe_offset=l])
        dst[unsafe_offset=l] = cw_order_stat_low(lo_words, n, (n + 1) - k, clip)
        dst[unsafe_offset=n_levels + l] = cw_order_stat(hi_words, n, k, clip)


def cw_minmax_row(mu: UP, n_test: Int, n_folds: Int, j: Int, q: UP, n_levels: Int, dst: UP):
    """CV-minmax ends of test row j: [min_f mu - Q, max_f mu + Q]. The running min / max keeps the earlier fold on
    a tie (bits change on the host only where -0 and +0 tie; the old `min` / `max` could keep either zero)."""
    var lo = mu[unsafe_offset=j]
    var hi = mu[unsafe_offset=j]
    for f in range(1, n_folds):  # small-loop(folds)
        var w = mu[unsafe_offset=f * n_test + j]
        if dlt(w, lo):
            lo = w
        if dlt(hi, w):
            hi = w
    for l in range(n_levels):  # small-loop(confidence levels)
        dst[unsafe_offset=l] = dsub(lo, q[unsafe_offset=l])
        dst[unsafe_offset=n_levels + l] = dadd(hi, q[unsafe_offset=l])


def cw_aggregate_row(mu: UP, n_test: Int, n_folds: Int, j: Int, how: Int, words: UP) -> D64:
    """Test row j's fold models' prediction: the mean (added in fold order from 0, divided once) or the median
    (sorted; the middle word, or the pinned half-sum of the two middle words). `words` is n_folds of scratch."""
    if how == 0:
        var s = D64_ZERO
        for f in range(n_folds):  # small-loop(folds, in order)
            s = dadd(s, mu[unsafe_offset=f * n_test + j])
        return ddiv(s, dfrom_int(n_folds))
    for f in range(n_folds):  # small-loop(folds)
        words[unsafe_offset=f] = dcanon0(mu[unsafe_offset=f * n_test + j])
    cw_sort_words(words, n_folds)
    if n_folds % 2 == 1:
        return words[unsafe_offset=n_folds // 2]
    return dmul(dadd(words[unsafe_offset=n_folds // 2 - 1], words[unsafe_offset=n_folds // 2]), D64_HALF)


# ---------------------------------------------------------------- conformalized quantile regression


@always_inline
def cw_cqr_low(y: D64, lo: D64) -> D64:
    return dcanon0(dsub(lo, y))


@always_inline
def cw_cqr_high(y: D64, hi: D64) -> D64:
    return dcanon0(dsub(y, hi))


@always_inline
def cw_cqr_sym(a: D64, b: D64) -> D64:
    """max(a, b) of two canonical words (equal words are one word: no tie rule needed)."""
    return b if dlt(a, b) else a


def cw_cqr_q(s_low: UP, s_high: UP, s_sym: UP, m: Int, c: D64, symmetric: Bool, clip: Bool, q: UP):
    """The two corrections q[0] (lower tail), q[1] (upper tail): the symmetric score's k-th smallest at the two-sided
    rank ceil((m + 1) c) for both, or each tail's own at the one-tail rank ceil((m + 1) fl(1 + c) / 2)."""
    if symmetric:
        var w = cw_order_stat(s_sym, m, cw_rank(m + 1, c), clip)
        q[unsafe_offset=0] = w
        q[unsafe_offset=1] = w
        return
    var k = cw_rank_half(m + 1, c)
    q[unsafe_offset=0] = cw_order_stat(s_low, m, k, clip)
    q[unsafe_offset=1] = cw_order_stat(s_high, m, k, clip)


@always_inline
def cw_cqr_lower(lo: D64, q: D64) -> D64:
    """The corrected lower end lo - Q_lo."""
    return dsub(lo, q)


@always_inline
def cw_cqr_upper(hi: D64, q: D64) -> D64:
    """The corrected upper end hi + Q_hi."""
    return dadd(hi, q)


# ---------------------------------------------------------------- adaptive conformal inference


@always_inline
def cw_fen_add(tree: CP32, n: Int, position: Int, delta: Int):
    """A Fenwick tree of counts over n sorted positions (tree[1 .. n]): position (0-based) += delta."""
    var i = position + 1
    while i <= n:  # small-loop(log2 n)
        tree[unsafe_offset=i] = tree[unsafe_offset=i] + Int32(delta)
        i += i & (-i)


@always_inline
def cw_fen_kth(tree: CP32, n: Int, top: Int, k: Int) -> Int:
    """The 0-based position of the k-th present item (1 <= k <= the count present); `top` the largest power of two
    <= n."""
    var at = 0
    var rest = k
    var step = top
    while step > 0:  # small-loop(log2 n)
        var probe = at + step
        if probe <= n and Int(tree[unsafe_offset=probe]) < rest:
            at = probe
            rest -= Int(tree[unsafe_offset=probe])
        step //= 2
    return at


def cw_aci_steps(scores: UP, sorted: UP, position: CP32, yhat: UP, n: Int, c: D64, gamma: D64, window: Int,
                 tree: CP32, dst: UP, alpha_out: UP):
    """The sequential steps of adaptive conformal inference (conformal/aci.mojo's docstring): `sorted` the n scores
    ascending, position[t] the sorted position of step t's score, `tree` n + 1 zeroed counts. Sequential by
    definition: alpha_{t+1} reads step t's miss."""
    var top = 1
    while top * 2 <= n:  # small-loop(log2 n)
        top *= 2
    var target = dsub(D64_ONE, c)
    var alpha = target
    var held = 0
    for t in range(n):  # sequential by nature: alpha_{t+1} reads step t's miss
        var k = cw_rank(held + 1, dsub(D64_ONE, alpha))
        var q = D64_ZERO
        if k <= 0:
            q = D64_NEG_INF
        elif k > held:
            q = D64_INF
        else:
            q = sorted[unsafe_offset=cw_fen_kth(tree, n, top, k)]
        dst[unsafe_offset=2 * t] = dsub(yhat[unsafe_offset=t], q)
        dst[unsafe_offset=2 * t + 1] = dadd(yhat[unsafe_offset=t], q)
        alpha_out[unsafe_offset=t] = alpha
        var err = D64_ONE if dlt(q, scores[unsafe_offset=t]) else D64_ZERO
        alpha = dadd(alpha, dmul(gamma, dsub(target, err)))
        cw_fen_add(tree, n, Int(position[unsafe_offset=t]), 1)
        held += 1
        if window > 0 and held > window:
            cw_fen_add(tree, n, Int(position[unsafe_offset=t - window]), -1)
            held -= 1


# ---------------------------------------------------------------- a label's class


@always_inline
def cw_label_code(classes: UP, k_classes: Int, x: D64) -> Int:
    """The index of the label `x` among the ascending, distinct `classes`, by binary search on the exact number (either zero
    is the class 0), or -1: no class."""
    var lo = 0
    var hi = k_classes
    while lo < hi:  # small-loop(log2 K: binary search)
        var mid = (lo + hi) // 2
        if dlt(classes[unsafe_offset=mid], x):
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < k_classes and deq(classes[unsafe_offset=lo], x) else -1

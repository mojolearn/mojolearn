# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Split conformal classification (lane nf-conformal, 2026-12-01): the LAC, APS and RAPS conformity scores of the
conformalization rows, the pinned quantile per confidence level, and the prediction sets of the test rows.

SCORES (MAPIE's names). Row probabilities p_1 .. p_K (a classifier's predict_proba), true class y.
- "lac": s = 1 - p_y. A test class k is in the set when 1 - p_k <= Q (the same expression, the same word).
- "aps": the classes ranked by probability, highest first (hazard row 6 below); v_r = p_(1) + ... + p_(r), summed
  in that rank order. s = v_{rank(y)}.
- "raps": v_r plus the penalty lambda * max(0, r - k_reg) (the pinned product). k_reg given, or estimated per level
  as the conformal quantile (hazard row 1) of the true classes' ranks on the conformalization rows.
- include_last_label (APS, RAPS): True: the set is ranks 1 .. L, L the first rank with v_L >= Q (all K when none);
  False: the ranks with v_r <= Q; "randomized": the True set, whose last rank L is dropped when U <= (v_L - Q) /
  step_L (step_L = p_(L), plus lambda when L > k_reg), U the test row's uniform draw; the conformalization score is
  then v_{rank(y)} - U_i * step_{rank(y)} with the row's own draw (hazard row 5).

HAZARD ROW 6 (THE CLASS ORDER): classes are ranked by (probability descending, class index ascending): a total
order, so equal probabilities never rank by arrival. The rank of the true class is counted (the classes strictly
before it) without a sort; the sums walk the same order after a per-row sort under the same comparator.

Every row is independent (across the cores); a task sorts its rows' classes in its own scratch (one buffer per
task, not per row). One body per operation: `rank_order`, `true_rank_body`, `cum_to_rank` and `set_row_body`.
"""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.resample_index_map import resample_key
from conformal.common import (
    F64P, U8P, WP, mul, canon0, tasks_for, sorted_words, order_stat, rank_at_least, unit_draw,
    CONFORMAL_KIND_CALIBRATION, CONFORMAL_KIND_TEST,
)

comptime CLASS_LAC = 0
comptime CLASS_APS = 1
comptime CLASS_RAPS = 2

comptime LAST_FALSE = 0
comptime LAST_TRUE = 1
comptime LAST_RANDOMIZED = 2


@always_inline
def ranks_before(row: F64P, a: Int, b: Int) -> Bool:
    """Hazard row 6: class a ranks before class b."""
    var pa = row[a]
    var pb = row[b]
    return pa > pb or (pa == pb and a < b)


def rank_order(row: F64P, k_classes: Int, ids: WP):
    """ids[0 .. K-1]: the classes of one row in rank order (hazard row 6)."""
    for k in range(k_classes):  # small-loop(classes of one row)
        ids[k] = k
    var part = Span(unsafe_ptr=ids, length=k_classes)

    def less(a: Int, b: Int) {imm row} -> Bool:
        return ranks_before(row, a, b)

    sort(part, less)


@always_inline
def true_rank_body(row: F64P, k_classes: Int, y: Int) -> Int:
    """The 1-based rank of class y in its row: one plus the classes that rank before it."""
    var r = 1
    for k in range(k_classes):  # small-loop(classes of one row)
        if k != y and ranks_before(row, k, y):
            r += 1
    return r


@always_inline
def penalty_body(r: Int, k_reg: Int, lam: Float64) -> Float64:
    """RAPS' penalty at rank r: lambda * max(0, r - k_reg) (the pinned product); 0 for APS (lambda 0)."""
    if lam == 0.0 or r <= k_reg:
        return 0.0
    return mul(lam, Float64(r - k_reg))


@always_inline
def step_body(p: Float64, r: Int, k_reg: Int, lam: Float64) -> Float64:
    """What rank r adds to v: its probability, plus lambda once r is past k_reg."""
    if lam != 0.0 and r > k_reg:
        return p + lam
    return p


def cum_to_rank(row: F64P, ids: WP, r: Int) -> Float64:
    """p_(1) + ... + p_(r), added in rank order (the order the test sets walk)."""
    var cum = 0.0
    for j in range(r):  # small-loop(classes of one row, in rank order)
        cum += row[ids[j]]
    return cum


@always_inline
def aps_score_body(cum: Float64, p_y: Float64, r: Int, k_reg: Int, lam: Float64, u: Float64,
                   randomized: Bool) -> Float64:
    """APS / RAPS conformity score of one row at its true class's rank r."""
    var v = cum + penalty_body(r, k_reg, lam)
    if randomized:
        return canon0(v - mul(u, step_body(p_y, r, k_reg, lam)))
    return canon0(v)


struct ClassCalibration(Movable):
    """Per level l: the quantile Q_l, RAPS' k_reg of that level, and the m conformalization scores (one set of
    scores shared by every level unless RAPS estimates a k_reg per level)."""
    var q: List[Float64]
    var k_reg: List[Int]
    var scores: List[Float64]

    def __init__(out self):
        self.q = List[Float64]()
        self.k_reg = List[Int]()
        self.scores = List[Float64]()


def true_ranks(proba: F64P, y: F64P, m: Int, k_classes: Int) -> List[Float64]:
    """The rank of each conformalization row's true class, as float64 words (for the order statistic)."""
    var out = List[Float64](length=m, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(m, m * k_classes)
    var chunk = host_predict_chunk(m, units)

    def body(unit: Int) {imm chunk, imm m, imm proba, imm y, imm k_classes, imm op}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            op[i] = Float64(true_rank_body(proba + i * k_classes, k_classes, Int(y[i])))

    host_parallelize(body, units)
    return out^


def class_scores(proba: F64P, y: F64P, m: Int, k_classes: Int, kind: Int, k_reg: Int, lam: Float64,
                 randomized: Bool, cal_key: UInt64, dst: F64P):
    """The m conformity scores at one k_reg (rows across the cores; one class-order scratch per task)."""
    var units = tasks_for(m, m * k_classes * 4)
    var chunk = host_predict_chunk(m, units)
    var scratch = List[Int](length=(k_classes if kind != CLASS_LAC else 1) * units, fill=0)
    var sp = WP(unsafe_from_address=Int(scratch.unsafe_ptr()))

    def body(unit: Int) {imm chunk, imm m, imm proba, imm y, imm k_classes, imm kind, imm k_reg, imm lam,
                         imm randomized, imm cal_key, imm dst, imm sp}:
        var ids = sp + unit * k_classes
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            var row = proba + i * k_classes
            var c = Int(y[i])
            if kind == CLASS_LAC:
                dst[i] = canon0(1.0 - row[c])
                continue
            var r = true_rank_body(row, k_classes, c)
            rank_order(row, k_classes, ids)
            var cum = cum_to_rank(row, ids, r)
            var u = unit_draw(cal_key, i) if randomized else 0.0
            dst[i] = aps_score_body(cum, row[c], r, k_reg, lam, u, randomized)

    host_parallelize(body, units)
    _ = len(scratch)


def class_calibrate(proba: F64P, y: F64P, m: Int, k_classes: Int, kind: Int, k_reg_given: Int, lam: Float64,
                    last: Int, seed: UInt64, levels: F64P, n_levels: Int) -> ClassCalibration:
    """The quantile of every level. `k_reg_given` < 0 asks RAPS to estimate k_reg per level (hazard row 1 over the
    true classes' ranks, clipped to K)."""
    var cal = ClassCalibration()
    cal.q = List[Float64](length=n_levels, fill=0.0)
    cal.k_reg = List[Int](length=n_levels, fill=0)
    var randomized = kind != CLASS_LAC and last == LAST_RANDOMIZED
    var cal_key = resample_key(seed, CONFORMAL_KIND_CALIBRATION)
    var lam_used = lam if kind == CLASS_RAPS else 0.0
    var per_level = kind == CLASS_RAPS and k_reg_given < 0
    if per_level:
        var ranks = true_ranks(proba, y, m, k_classes)
        var sorted_ranks = sorted_words(F64P(unsafe_from_address=Int(ranks.unsafe_ptr())), m)
        var rp = F64P(unsafe_from_address=Int(sorted_ranks.unsafe_ptr()))
        for l in range(n_levels):  # small-loop(confidence levels)
            var star = order_stat(rp, m, rank_at_least(m + 1, levels[l]), False)
            cal.k_reg[l] = Int(star) if star <= Float64(k_classes) else k_classes
        _ = len(ranks)
        _ = len(sorted_ranks)
    else:
        for l in range(n_levels):  # small-loop(confidence levels)
            cal.k_reg[l] = k_reg_given if kind == CLASS_RAPS else 0
    var passes = n_levels if per_level else 1
    cal.scores = List[Float64](length=passes * m, fill=0.0)
    var base = F64P(unsafe_from_address=Int(cal.scores.unsafe_ptr()))
    for l in range(passes):  # driver-loop: over the levels whose k_reg differs (one pass each; usually one)
        var dst = base + l * m
        class_scores(proba, y, m, k_classes, kind, cal.k_reg[l], lam_used, randomized, cal_key, dst)
        var sorted = sorted_words(dst, m)
        var sp = F64P(unsafe_from_address=Int(sorted.unsafe_ptr()))
        if per_level:
            cal.q[l] = order_stat(sp, m, rank_at_least(m + 1, levels[l]), False)
        else:
            for j in range(n_levels):  # small-loop(confidence levels)
                cal.q[j] = order_stat(sp, m, rank_at_least(m + 1, levels[j]), False)
        _ = len(sorted)
    return cal^


@always_inline
def set_row_body(row: F64P, ids: WP, k_classes: Int, kind: Int, last: Int, q: Float64, k_reg: Int, lam: Float64,
                 u: Float64, n_levels: Int, l: Int, dst: U8P):
    """One test row's set at one level into dst[(k, l)] (row stride K * L). `ids` holds the row's class order."""
    if kind == CLASS_LAC:
        for k in range(k_classes):  # small-loop(classes of one row)
            dst[k * n_levels + l] = UInt8(1) if (1.0 - row[k]) <= q else UInt8(0)
        return
    for k in range(k_classes):  # small-loop(classes of one row)
        dst[k * n_levels + l] = UInt8(0)
    var cum = 0.0
    if last == LAST_FALSE:
        for j in range(k_classes):  # small-loop(classes in rank order)
            cum += row[ids[j]]
            if cum + penalty_body(j + 1, k_reg, lam) > q:
                return
            dst[ids[j] * n_levels + l] = UInt8(1)
        return
    var stop = k_classes - 1
    var v = 0.0
    for j in range(k_classes):  # small-loop(classes in rank order)
        cum += row[ids[j]]
        v = cum + penalty_body(j + 1, k_reg, lam)
        dst[ids[j] * n_levels + l] = UInt8(1)
        if v >= q:
            stop = j
            break
    if last == LAST_RANDOMIZED and v >= q:
        var step = step_body(row[ids[stop]], stop + 1, k_reg, lam)
        if step > 0.0 and u <= (v - q) / step:
            dst[ids[stop] * n_levels + l] = UInt8(0)


def class_sets(proba: F64P, n: Int, k_classes: Int, kind: Int, last: Int, lam: Float64, seed: UInt64,
               cal: ClassCalibration, dst: U8P):
    """dst[(i, k, l)] (C order, shape (n, K, L)): 1 when class k is in test row i's set at level l."""
    var n_levels = len(cal.q)
    var qp = F64P(unsafe_from_address=Int(cal.q.unsafe_ptr()))
    var kp = WP(unsafe_from_address=Int(cal.k_reg.unsafe_ptr()))
    var lam_used = lam if kind == CLASS_RAPS else 0.0
    var randomized = kind != CLASS_LAC and last == LAST_RANDOMIZED
    var test_key = resample_key(seed, CONFORMAL_KIND_TEST)
    var units = tasks_for(n, n * k_classes * (4 + n_levels))
    var chunk = host_predict_chunk(n, units)
    var scratch = List[Int](length=(k_classes if kind != CLASS_LAC else 1) * units, fill=0)
    var sp = WP(unsafe_from_address=Int(scratch.unsafe_ptr()))

    def body(unit: Int) {imm chunk, imm n, imm proba, imm k_classes, imm kind, imm last, imm lam_used, imm randomized,
                         imm test_key, imm qp, imm kp, imm n_levels, imm dst, imm sp}:
        var ids = sp + unit * k_classes
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's test rows
            var row = proba + i * k_classes
            if kind != CLASS_LAC:
                rank_order(row, k_classes, ids)
            var u = unit_draw(test_key, i) if randomized else 0.0
            for l in range(n_levels):  # small-loop(confidence levels)
                set_row_body(row, ids, k_classes, kind, last, qp[l], kp[l], lam_used, u, n_levels, l,
                             dst + i * k_classes * n_levels)

    host_parallelize(body, units)
    _ = len(scratch)
    _ = len(cal.q)
    _ = len(cal.k_reg)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

Every row is independent (across the cores); a task orders its rows' classes in its own scratch (one buffer per
task, not per row). One body per operation, shared with the device kernels: conformal/words.mojo `cw_rank_order`
(insertion under the total order: the same permutation the old per-row sort gave), `cw_true_rank`, `cw_class_score`
and `cw_sets_row`.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.resample_index_map import resample_key
from core.d64_words import dw, dv
from conformal.common import (
    F64P, U8P, WP, up, tasks_for, sorted_words, order_stat, rank_at_least, CONFORMAL_KIND_CALIBRATION,
    CONFORMAL_KIND_TEST,
)
from conformal.words import (
    UP, IP32, BP, cw_true_rank, cw_class_score, cw_sets_row, cw_kreg_of_star, cw_unit_draw, CW_LAC, CW_APS, CW_RAPS,
    CW_LAST_FALSE, CW_LAST_TRUE, CW_LAST_RANDOMIZED,
)

comptime CLASS_LAC = CW_LAC
comptime CLASS_APS = CW_APS
comptime CLASS_RAPS = CW_RAPS

comptime LAST_FALSE = CW_LAST_FALSE
comptime LAST_TRUE = CW_LAST_TRUE
comptime LAST_RANDOMIZED = CW_LAST_RANDOMIZED

comptime _I32SCRATCH = MutPointer[UInt32, MutUntrackedOrigin]


@always_inline
def _ids(p: _I32SCRATCH) -> IP32:
    return IP32(unsafe_from_address=Int(p))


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
            op[unsafe_offset=i] = Float64(cw_true_rank(up(proba.unsafe_offset(i * k_classes)), k_classes, Int(y[unsafe_offset=i])))

    host_parallelize(body, units)
    return out^


def class_scores(proba: F64P, y: F64P, m: Int, k_classes: Int, kind: Int, k_reg: Int, lam: Float64,
                 randomized: Bool, cal_key: UInt64, dst: F64P):
    """The m conformity scores at one k_reg (rows across the cores; one class-order scratch per task). The body is
    conformal/words.mojo `cw_class_score`, the device kernel's too."""
    var units = tasks_for(m, m * k_classes * 4)
    var chunk = host_predict_chunk(m, units)
    var scratch = List[UInt32](length=max(k_classes * units, 1), fill=0)
    var sp = _I32SCRATCH(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var lw = dw(lam)

    def body(unit: Int) {imm chunk, imm m, imm proba, imm y, imm k_classes, imm kind, imm k_reg, imm lw,
                         imm randomized, imm cal_key, imm dst, imm sp}:
        var ids = _ids(sp.unsafe_offset(unit * k_classes))
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            var u = cw_unit_draw(cal_key, i) if randomized else UInt64(0)
            dst[unsafe_offset=i] = dv(cw_class_score(up(proba.unsafe_offset(i * k_classes)), k_classes, Int(y[unsafe_offset=i]), kind, k_reg, lw, randomized,
                                       u, ids))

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
            var star = order_stat(rp, m, rank_at_least(m + 1, levels[unsafe_offset=l]), False)
            cal.k_reg[l] = cw_kreg_of_star(dw(star), k_classes)
        _ = len(ranks)
        _ = len(sorted_ranks)
    else:
        for l in range(n_levels):  # small-loop(confidence levels)
            cal.k_reg[l] = k_reg_given if kind == CLASS_RAPS else 0
    var passes = n_levels if per_level else 1
    cal.scores = List[Float64](length=passes * m, fill=0.0)
    var base = F64P(unsafe_from_address=Int(cal.scores.unsafe_ptr()))
    for l in range(passes):  # driver-loop: over the levels whose k_reg differs (one pass each; usually one)
        var dst = base.unsafe_offset(l * m)
        class_scores(proba, y, m, k_classes, kind, cal.k_reg[l], lam_used, randomized, cal_key, dst)
        var sorted = sorted_words(dst, m)
        var sp = F64P(unsafe_from_address=Int(sorted.unsafe_ptr()))
        if per_level:
            cal.q[l] = order_stat(sp, m, rank_at_least(m + 1, levels[unsafe_offset=l]), False)
        else:
            for j in range(n_levels):  # small-loop(confidence levels)
                cal.q[j] = order_stat(sp, m, rank_at_least(m + 1, levels[unsafe_offset=j]), False)
        _ = len(sorted)
    return cal^


def class_sets(proba: F64P, n: Int, k_classes: Int, kind: Int, last: Int, lam: Float64, seed: UInt64,
               cal: ClassCalibration, dst: U8P):
    """dst[(i, k, l)] (C order, shape (n, K, L)): 1 when class k is in test row i's set at level l. The row body is
    conformal/words.mojo `cw_sets_row`, the device kernel's too."""
    var n_levels = len(cal.q)
    var kw = List[Float64](length=max(n_levels, 1), fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels: each level's k_reg as an exact word)
        kw[l] = Float64(cal.k_reg[l])
    class_sets_words(proba, n, k_classes, kind, last, lam, seed, F64P(unsafe_from_address=Int(cal.q.unsafe_ptr())),
                     F64P(unsafe_from_address=Int(kw.unsafe_ptr())), n_levels, dst)
    _ = len(kw)
    _ = len(cal.q)


def class_sets_words(proba: F64P, n: Int, k_classes: Int, kind: Int, last: Int, lam: Float64, seed: UInt64,
                     q: F64P, kreg: F64P, n_levels: Int, dst: U8P):
    """`class_sets` from each level's quantile and k_reg words (the request form: conformal/run.mojo)."""
    var lw = dw(lam if kind == CLASS_RAPS else 0.0)
    var randomized = kind != CLASS_LAC and last == LAST_RANDOMIZED
    var test_key = resample_key(seed, CONFORMAL_KIND_TEST)
    var units = tasks_for(n, n * k_classes * (4 + n_levels))
    var chunk = host_predict_chunk(n, units)
    var scratch = List[UInt32](length=max(k_classes * units, 1), fill=0)
    var sp = _I32SCRATCH(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var qp = up(q)
    var kp = up(kreg)
    var bp = BP(unsafe_from_address=Int(dst))

    def body(unit: Int) {imm chunk, imm n, imm proba, imm k_classes, imm kind, imm last, imm lw, imm randomized,
                         imm test_key, imm qp, imm kp, imm n_levels, imm bp, imm sp}:
        var ids = _ids(sp.unsafe_offset(unit * k_classes))
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's test rows
            var u = cw_unit_draw(test_key, i) if randomized else UInt64(0)
            cw_sets_row(up(proba.unsafe_offset(i * k_classes)), ids, k_classes, kind, last, qp, kp, lw, u, n_levels,
                        bp.unsafe_offset(i * k_classes * n_levels))

    host_parallelize(body, units)
    _ = len(scratch)

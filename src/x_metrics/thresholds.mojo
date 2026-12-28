# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LANE w550-a6 (2026-12-20): THE THRESHOLD, CALIBRATION AND BICLUSTER UNITS OF THE METRIC PROGRAM.

Units of the x_metrics program model (x_metrics/common.mojo: one function per work item; the host column,
x_metrics/host/program.mojo, runs them over its cores and every GPU vendor runs one device thread per item, so every
column writes the same words). All of them (ops 90 .. 107) are the caller's (x_metrics/plan.mojo `is_user_op`, passed through the
planner unchanged); binary64 results are written as two words, low first (x_metrics/tail.mojo `st64`), computed by the
correctly rounded binary64 operations of core/soft_f64.mojo (the Apple GPU has no float64).

ONE BODY: the counts every threshold unit reads are THE curve body of roc_curve / precision_recall_curve / det_curve,
x_metrics/ranking.mojo `bin_curve_unit` (the stable descending sort of the scores and the cumulative true and false
positive counts, binary64 words, at each distinct score; rows of zero weight dropped), planned into its wide stages
(x_metrics/par.mojo) exactly as for those curves. The bin sums of calibration_curve are THE grouped reduction of
every counting metric, `group_sort` / `group_sum64` (x_metrics/sum64.mojo, the bincount of the lane); its quantile
edges are THE plain-array quantile body, x_prep/order_quantile.mojo `order_quantile` (numpy's 'linear' method,
np.percentile's default), over the scores sorted by `col_sort`.

  OP_CMT_EMIT (90)   confusion_matrix_at_thresholds: q = [n, FPS, TPS, THR, CNT, OUT, LEN]; unit t <= n. Point t of
                     the c distinct thresholds (decreasing) gives tns = F - fps, fps, fns = T - tps, tps and the
                     threshold (F, T the last fps and tps), five binary64 arrays at OUT + 2 k (n + 1), k = 0 .. 4.
                     Unit 0 writes LEN = [c, status (0 ok, 1 empty), F, T] (as curve_out's LEN).
  OP_MAT_EMIT + m    metric_at_thresholds (ops 91 .. 101, one per metric m = MAT_*, a compile-time parameter: AGENTS.md
                     part 6, no kernel chooses among float formulas by a run-time code): q = [n, FPS, TPS, THR, CNT,
                     OUT, LEN, unused, P]; unit t <= n. Metric m of the thresholded predictions (score >= threshold t:
                     predicted 1) from the same four counts, binary64 at OUT + 2 t, the threshold at
                     OUT + 2 (n + 1) + 2 t; P: beta (binary64), zero_division (binary64), the flags word (MAT_FLAG_*).
                     LEN as above.
  OP_CAL_GATHER (102) calibration_curve, quantile edges: q = [V, ORD, n, SV]; unit t < n: SV[t] = V[ORD[t]] (the
                     scores in ascending order; ORD from col_sort), copied raw.
  OP_CAL_EDGES (103) q = [SV, n, QW, NB, E]; unit t <= NB: edge t = order_quantile of the n ascending scores at the
                     float64 q of QW (two words per q, high then low: order_quantile's form), widened to binary64 at
                     E + 2 t.
  OP_CAL_BIN (104)   q = [V, POS, n, E, NB, K]; unit t < n: K[t] = 2 b + POS[t], b = numpy's searchsorted(edges[1:-1],
                     v, side='left') (the number of inner edges below the score), so one group_sort over 2 NB keys
                     gives every bin's positive and negative counts exactly.
  OP_CAL_OUT (105)   q = [OFF, SUMS, NB, OUT, LEN]; unit 0: over the bins in order (model structure, NB words), each
                     bin holding a row gives prob_true = positives / count and prob_pred = (sum of its scores) / count
                     (binary64, OUT and OUT + 2 NB); LEN[0] = the number of such bins.
  OP_BIC_SIZE (106)  consensus_score: q = [AR, AC, BR, BC, KA, KB, NR, NC, SZ]; unit t < KA + KB: the row and column
                     sums of bicluster t of a (t < KA) or t - KA of b, float32 PairSums at SZ + 2 t.
  OP_BIC_PAIR (107)  q = [AR, AC, BR, BC, KA, KB, NR, NC, SZ, J]; unit t = i KB + j: scikit-learn's `_jaccard` of a's
                     bicluster i and b's j: (rows . rows) (cols . cols) / (|a| + |b| - that), |x| = rows sum x cols
                     sum, binary64 at J + 2 t.

Every float operand a unit loads is flushed (`ld`, DEVIATION 6104), every float32 product rounded once
(`identical_mul`); the counts are bin_curve's binary64 words: exact integers when unweighted, weighted its blocked prefix
(DEVIATION 6107). ON in both numeric modes: this is the only route.
"""
from x_metrics.common import FP, IP, p, ld, ldi, sti, ldu, stu, PairSum
from x_metrics.tail import st64, ld64, is0
from x_metrics.curve_out import w64, CO_OK, CO_EMPTY
from checks.numerics import identical_mul
from core.soft_f64 import (
    SF64_NAN, SF64_ZERO, SF64_ONE, SF64_INF, sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_sqrt, sf64_lt,
    sf64_from_f32, sf64_from_int, sf64_is_nan,
)
from x_prep.order_quantile import order_quantile, ORDER_LINEAR

comptime OP_CMT_EMIT = 90
#: metric_at_thresholds: one op per metric, OP_MAT_EMIT + MAT_* (91 .. 101)
comptime OP_MAT_EMIT = 91
comptime OP_CAL_GATHER = 102
comptime OP_CAL_EDGES = 103
comptime OP_CAL_BIN = 104
comptime OP_CAL_OUT = 105
comptime OP_BIC_SIZE = 106
comptime OP_BIC_PAIR = 107
#: the first and last op of this file (x_metrics/plan.mojo `is_user_op`)
comptime OP_THRESHOLDS_FIRST = OP_CMT_EMIT
comptime OP_THRESHOLDS_LAST = OP_BIC_PAIR

#: metric_at_thresholds' metrics (the schema's metric_func spellings, core/schema/functions/metrics.json)
comptime MAT_ACCURACY = 0
comptime MAT_BALANCED_ACCURACY = 1
comptime MAT_COHEN_KAPPA = 2
comptime MAT_F1 = 3
comptime MAT_FBETA = 4
comptime MAT_HAMMING = 5
comptime MAT_JACCARD = 6
comptime MAT_MATTHEWS = 7
comptime MAT_PRECISION = 8
comptime MAT_RECALL = 9
comptime MAT_ZERO_ONE = 10
comptime MAT_METRICS = 11
#: the flags word of P (P + 4): accuracy_score / zero_one_loss normalize, balanced_accuracy_score adjusted
comptime MAT_FLAG_NORMALIZE = 1
comptime MAT_FLAG_ADJUSTED = 2
#: audit w550-a6a: metric_params' pos_label 0 (precision / recall / F / Jaccard of class 0): the positive class is the
#: thresholded prediction 0, so the counts' roles swap (tp <-> tn, fp <-> fn, the negatives <-> the positives)
comptime MAT_FLAG_POS_ZERO = 4
#: P's words: beta (2), zero_division (2), flags (1)
comptime MAT_P_WORDS = 5

#: binary64 2.0 (numpy's mean of two per-class recalls)
comptime _SF64_TWO = UInt64(0x4000000000000000)


@always_inline
def _len_words(f: FP, LEN: Int, c: Int, fps: Int, tps: Int):
    """LEN = [c, status, F, T] (curve_out's LEN: x_metrics/curve_out.mojo `co_emit_unit`)."""
    sti(f, LEN, c if c > 0 else 0)
    sti(f, LEN + 1, CO_EMPTY if c <= 0 else CO_OK)
    if c > 0:
        st64(f, LEN + 2, ld64(f, fps + 2 * (c - 1)))
        st64(f, LEN + 4, ld64(f, tps + 2 * (c - 1)))


def cmt_emit_unit(t: Int, f: FP, q: IP):
    """confusion_matrix_at_thresholds' five arrays (module note)."""
    var n = p(q, 0)
    if t > n:
        return
    var fps = p(q, 1)
    var tps = p(q, 2)
    var thr = p(q, 3)
    var c = ldi(f, p(q, 4))
    var OUT = p(q, 5)
    if t == 0:
        _len_words(f, p(q, 6), c, fps, tps)
    if t >= c:
        return
    var F = ld64(f, fps + 2 * (c - 1))
    var T = ld64(f, tps + 2 * (c - 1))
    var fp = ld64(f, fps + 2 * t)
    var tp = ld64(f, tps + 2 * t)
    var stride = 2 * (n + 1)
    st64(f, OUT + 2 * t, sf64_sub(F, fp))
    st64(f, OUT + stride + 2 * t, fp)
    st64(f, OUT + 2 * stride + 2 * t, sf64_sub(T, tp))
    st64(f, OUT + 3 * stride + 2 * t, tp)
    st64(f, OUT + 4 * stride + 2 * t, w64(f, thr + t))


@always_inline
def _ratio(num: UInt64, den: UInt64, zd: UInt64) -> UInt64:
    """scikit-learn's `_prf_divide`: num / den, `zd` (zero_division) where den is zero."""
    if is0(den):
        return zd
    return sf64_div(num, den)


@always_inline
def mat_value[CODE: Int](tp: UInt64, fp: UInt64, tn: UInt64, fneg: UInt64, F: UInt64, T: UInt64, beta: UInt64,
                         zd: UInt64, flags: Int) -> UInt64:
    """Metric CODE of the 2 x 2 confusion matrix [[tn, fp], [fn, tp]] (F = tn + fp the negatives, T = fn + tp the
    positives; the false negatives are `fneg`: `fn` is a removed keyword), in scikit-learn 1.9.1's operation order
    (sklearn/metrics/_classification.py), each operation one correctly rounded binary64 operation. CODE is a
    compile-time parameter (AGENTS.md part 6: a kernel never chooses among many float formulas by a run-time code):
    each metric is its own op (OP_MAT_EMIT + CODE)."""
    var total = sf64_add(F, T)
    var correct = sf64_add(tp, tn)
    comptime if CODE == MAT_ACCURACY:
        # `_average(y_true == y_pred, weights, normalize)`
        if (flags & MAT_FLAG_NORMALIZE) != 0:
            return sf64_div(correct, total)
        return correct
    elif CODE == MAT_ZERO_ONE:
        # 1 - accuracy_score(normalize=True), or the samples less the correct ones
        if (flags & MAT_FLAG_NORMALIZE) != 0:
            return sf64_sub(SF64_ONE, sf64_div(correct, total))
        return sf64_sub(total, correct)
    elif CODE == MAT_HAMMING:
        # `_average(y_true != y_pred, weights, normalize=True)`
        return sf64_div(sf64_add(fp, fneg), total)
    elif CODE == MAT_PRECISION:
        return _ratio(tp, sf64_add(tp, fp), zd)
    elif CODE == MAT_RECALL:
        return _ratio(tp, T, zd)
    elif CODE == MAT_F1 or CODE == MAT_FBETA:
        var b = SF64_ONE if CODE == MAT_F1 else beta
        if b == SF64_INF:
            return _ratio(tp, T, zd)  # np.isposinf(beta): the recall
        if is0(b):
            return _ratio(tp, sf64_add(tp, fp), zd)  # beta == 0: the precision
        var beta2 = sf64_mul(b, b)
        var denom = sf64_add(sf64_mul(beta2, T), sf64_add(tp, fp))
        return _ratio(sf64_mul(sf64_add(SF64_ONE, beta2), tp), denom, zd)
    elif CODE == MAT_JACCARD:
        return _ratio(tp, sf64_add(sf64_add(tp, fp), fneg), zd)
    elif CODE == MAT_BALANCED_ACCURACY:
        # per class: the diagonal over the row sums, a class absent from y_true dropped (its NaN), then the mean
        var have_neg = not is0(F)
        var have_pos = not is0(T)
        var score: UInt64
        var k = 0
        if have_neg and have_pos:
            score = sf64_div(sf64_add(sf64_div(tn, F), sf64_div(tp, T)), _SF64_TWO)
            k = 2
        elif have_pos:
            score = sf64_div(tp, T)
            k = 1
        else:
            score = sf64_div(tn, F)
            k = 1
        if (flags & MAT_FLAG_ADJUSTED) != 0:
            var chance = sf64_div(SF64_ONE, sf64_from_int(k))
            score = sf64_div(sf64_sub(score, chance), sf64_sub(SF64_ONE, chance))
        return score
    elif CODE == MAT_MATTHEWS:
        # t_sum = [F, T], p_sum = [tn + fn, fp + tp], the trace tn + tp, n_samples = p_sum's sum
        var p0 = sf64_add(tn, fneg)
        var p1 = sf64_add(fp, tp)
        var n_correct = sf64_add(tn, tp)
        var n_samples = sf64_add(p0, p1)
        var cov_ytyp = sf64_sub(sf64_mul(n_correct, n_samples), sf64_add(sf64_mul(F, p0), sf64_mul(T, p1)))
        var n2 = sf64_mul(n_samples, n_samples)
        var cov_ypyp = sf64_sub(n2, sf64_add(sf64_mul(p0, p0), sf64_mul(p1, p1)))
        var cov_ytyt = sf64_sub(n2, sf64_add(sf64_mul(F, F), sf64_mul(T, T)))
        var prod = sf64_mul(cov_ytyt, cov_ypyp)
        if is0(prod):
            return SF64_ZERO
        return sf64_div(cov_ytyp, sf64_sqrt(prod))
    else:
        # MAT_COHEN_KAPPA: sum0 = cm.sum(axis=0) = [tn + fn, fp + tp], sum1 = cm.sum(axis=1) = [F, T];
        # expected = outer(sum0, sum1) / sum(sum0); 1 - (fp + fn) / (expected[0, 1] + expected[1, 0])
        var s00 = sf64_add(tn, fneg)
        var s01 = sf64_add(fp, tp)
        var whole = sf64_add(s00, s01)
        var e01 = sf64_div(sf64_mul(s00, T), whole)
        var e10 = sf64_div(sf64_mul(s01, F), whole)
        var den = sf64_add(e01, e10)
        if is0(den) or sf64_is_nan(den):
            return SF64_NAN  # replace_undefined_by's default (np.nan)
        return sf64_sub(SF64_ONE, sf64_div(sf64_add(fp, fneg), den))


def mat_emit_unit[CODE: Int](t: Int, f: FP, q: IP):
    """metric_at_thresholds' values and thresholds (module note), metric CODE (op OP_MAT_EMIT + CODE)."""
    var n = p(q, 0)
    if t > n:
        return
    var fps = p(q, 1)
    var tps = p(q, 2)
    var thr = p(q, 3)
    var c = ldi(f, p(q, 4))
    var OUT = p(q, 5)
    if t == 0:
        _len_words(f, p(q, 6), c, fps, tps)
    if t >= c:
        return
    var P = p(q, 8)
    var F = ld64(f, fps + 2 * (c - 1))
    var T = ld64(f, tps + 2 * (c - 1))
    var fp = ld64(f, fps + 2 * t)
    var tp = ld64(f, tps + 2 * t)
    var tn = sf64_sub(F, fp)
    var fneg = sf64_sub(T, tp)
    var flags = ldi(f, P + 4)
    var v: UInt64
    if (flags & MAT_FLAG_POS_ZERO) != 0:
        # pos_label 0: the same formula over the swapped roles (a choice of operands, not of formulas)
        v = mat_value[CODE](tn, fneg, tp, fp, T, F, ld64(f, P), ld64(f, P + 2), flags)
    else:
        v = mat_value[CODE](tp, fp, tn, fneg, F, T, ld64(f, P), ld64(f, P + 2), flags)
    st64(f, OUT + 2 * t, v)
    st64(f, OUT + 2 * (n + 1) + 2 * t, w64(f, thr + t))


def cal_gather_unit(t: Int, f: FP, q: IP):
    """SV[t] = V[ORD[t]], raw (module note)."""
    if t >= p(q, 2):
        return
    stu(f, p(q, 3) + t, ldu(f, p(q, 0) + ldi(f, p(q, 1) + t)))


def cal_edges_unit(t: Int, f: FP, q: IP):
    """Edge t of the quantile strategy (module note)."""
    var NB = p(q, 3)
    if t > NB:
        return
    var QW = p(q, 2)
    var qb = (UInt64(ldu(f, QW + 2 * t)) << UInt64(32)) | UInt64(ldu(f, QW + 2 * t + 1))
    var e = order_quantile(f, p(q, 0), p(q, 1), qb, ORDER_LINEAR)
    st64(f, p(q, 4) + 2 * t, sf64_from_f32(e))


def cal_bin_unit(t: Int, f: FP, q: IP):
    """K[t] = 2 * searchsorted(edges[1:-1], v, 'left') + POS[t] (module note)."""
    var n = p(q, 2)
    if t >= n:
        return
    var v = sf64_from_f32(ld(f, p(q, 0) + t))
    var E = p(q, 3)
    var inner = p(q, 4) - 1
    # the first inner edge not below v (edges ascending): the number of inner edges below v
    var lo = 0
    var hi = inner
    while lo < hi:
        var mid = (lo + hi) // 2
        if sf64_lt(ld64(f, E + 2 * (mid + 1)), v):
            lo = mid + 1
        else:
            hi = mid
    var pos = 1 if ldi(f, p(q, 1) + t) == 1 else 0
    sti(f, p(q, 5) + t, 2 * lo + pos)


def cal_out_unit(t: Int, f: FP, q: IP):
    """The non-empty bins' prob_true and prob_pred (module note). One unit: a walk over the bins (model structure)."""
    if t != 0:
        return
    var OFF = p(q, 0)
    var SUMS = p(q, 1)
    var NB = p(q, 2)
    var OUT = p(q, 3)
    var m = 0
    for b in range(NB):  # driver-loop: over the bins (model structure), in order
        var lo = ldi(f, OFF + 2 * b)
        var mid = ldi(f, OFF + 2 * b + 1)
        var hi = ldi(f, OFF + 2 * b + 2)
        if hi <= lo:
            continue
        var total = sf64_from_int(hi - lo)
        st64(f, OUT + 2 * m, sf64_div(sf64_from_int(hi - mid), total))
        var s = sf64_add(ld64(f, SUMS + 4 * b), ld64(f, SUMS + 4 * b + 2))
        st64(f, OUT + 2 * NB + 2 * m, sf64_div(s, total))
        m += 1
    sti(f, p(q, 4), m)


@always_inline
def _row_sum(f: FP, X: Int, row: Int, width: Int) -> Float32:
    """The PairSum of row `row` of a row-major (?, width) float32 matrix, ascending."""
    var acc = PairSum()
    for k in range(width):
        acc.add(ld(f, X + row * width + k))
    return acc.result()


@always_inline
def _row_dot(f: FP, X: Int, i: Int, Y: Int, j: Int, width: Int) -> Float32:
    """The PairSum of row i of X times row j of Y (each product rounded once), ascending."""
    var acc = PairSum()
    for k in range(width):
        acc.add(identical_mul(ld(f, X + i * width + k), ld(f, Y + j * width + k)))
    return acc.result()


def bic_size_unit(t: Int, f: FP, q: IP):
    """The row and column sums of one bicluster (module note)."""
    var KA = p(q, 4)
    var KB = p(q, 5)
    if t >= KA + KB:
        return
    var NR = p(q, 6)
    var NC = p(q, 7)
    var SZ = p(q, 8)
    var rows: Float32
    var cols: Float32
    if t < KA:
        rows = _row_sum(f, p(q, 0), t, NR)
        cols = _row_sum(f, p(q, 1), t, NC)
    else:
        rows = _row_sum(f, p(q, 2), t - KA, NR)
        cols = _row_sum(f, p(q, 3), t - KA, NC)
    f.unsafe_store(SZ + 2 * t, rows)
    f.unsafe_store(SZ + 2 * t + 1, cols)


def bic_pair_unit(t: Int, f: FP, q: IP):
    """The Jaccard coefficient of one bicluster pair (module note)."""
    var KA = p(q, 4)
    var KB = p(q, 5)
    if t >= KA * KB:
        return
    var i = t // KB
    var j = t - i * KB
    var NR = p(q, 6)
    var NC = p(q, 7)
    var SZ = p(q, 8)
    var r = sf64_from_f32(_row_dot(f, p(q, 0), i, p(q, 2), j, NR))
    var c = sf64_from_f32(_row_dot(f, p(q, 1), i, p(q, 3), j, NC))
    var intersection = sf64_mul(r, c)
    var a_size = sf64_mul(sf64_from_f32(f.unsafe_load(SZ + 2 * i)), sf64_from_f32(f.unsafe_load(SZ + 2 * i + 1)))
    var b_at = SZ + 2 * (KA + j)
    var b_size = sf64_mul(sf64_from_f32(f.unsafe_load(b_at)), sf64_from_f32(f.unsafe_load(b_at + 1)))
    st64(f, p(q, 9) + 2 * t, sf64_div(intersection, sf64_sub(sf64_add(a_size, b_size), intersection)))

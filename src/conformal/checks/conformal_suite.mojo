# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal family's native checks (lane nf-conformal, 2026-12-01): hand-solved cases and invariants, exact
words, no external oracle. The standalone wrapper is conformal/checks/conformal_native_check.mojo (moved to
checks/native_tests/conformal_suite_check.mojo by the integrator).

Each case is independent: they run across the host cores (`check_cases`), each building its own inputs.
"""
from checks.native_tests.testsuite_cases import require, check_cases
from conformal.common import (
    F64P, U8P, I32P, rank_at_least, rank_half_upper, half_level, sorted_words, order_stat, order_stat_low,
    fixed_sum, assign_folds, fold_of_position, codes_from_labels, mul, CONFORMAL_SUM_CHUNK,
)
from conformal.split import SplitCalibration, split_calibrate, split_intervals, level_quantiles
from conformal.classify import (
    ClassCalibration, class_calibrate, class_sets, CLASS_LAC, CLASS_APS, CLASS_RAPS, LAST_FALSE, LAST_TRUE,
    LAST_RANDOMIZED,
)
from conformal.metrics import regression_coverage, regression_width, class_coverage, class_width
from conformal.cqr import cqr_calibrate, cqr_intervals, cqr_quantile_levels
from conformal.aci import aci_run
from conformal.words import CP32, cw_fen_add, cw_fen_kth
from conformal.cross import (
    cross_run, group_by_fold, complement_rows, fold_rows, aggregate_folds, METHOD_PLUS, METHOD_MINMAX, METHOD_BASE,
    AGG_MEAN, AGG_MEDIAN,
)


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _u8(values: List[UInt8]) -> U8P:
    return U8P(unsafe_from_address=Int(values.unsafe_ptr()))


def check_ranks() raises:
    """Hazard row 1: the textbook ranks of decimal levels, and the defining inequality everywhere."""
    require(rank_at_least(10, 0.9) == 9, "ceil(10 * 0.9) must be 9 (fl(10 * 0.9) is 9.0 exactly)")
    require(rank_at_least(20, 0.95) == 19, "ceil(20 * 0.95) must be 19")
    require(rank_at_least(101, 0.9) == 91, "ceil(101 * 0.9) must be 91")
    require(rank_at_least(5, 0.5) == 3, "ceil(2.5) must be 3")
    require(rank_at_least(4, 0.5) == 2, "ceil(2.0) must be 2")
    require(rank_at_least(1, 0.5) == 1, "ceil(0.5) must be 1")
    require(rank_at_least(4, -0.25) == -1, "ceil(-1.0) must be -1")
    require(rank_at_least(4, -0.3) == -1, "ceil(-1.2) must be -1")
    require(half_level(0.9) == 0.95, "fl(1.9) * 0.5 must be the word 0.95")
    require(rank_half_upper(20, 0.9) == 19, "ceil(20 * 0.95) must be 19")
    var levels: List[Float64] = [0.05, 0.1, 0.25, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999]
    for n1 in range(1, 400):  # small-loop(check sizes)
        for l in range(len(levels)):  # small-loop(check levels)
            var p = mul(Float64(n1), levels[l])
            var k = rank_at_least(n1, levels[l])
            require(Float64(k) >= p and Float64(k - 1) < p,
                    "rank_at_least(" + String(n1) + ", " + String(levels[l]) + ") = " + String(k))


def check_order_stat() raises:
    """Hazard rows 2 and 3: the k-th smallest; infinities or the clipped end outside 1 .. m; ties are one word."""
    var v: List[Float64] = [3.0, 1.0, 2.0, 2.0, 0.0]
    var s = sorted_words(_p(v), 5)
    _ = v^
    var want: List[Float64] = [0.0, 1.0, 2.0, 2.0, 3.0]
    for i in range(5):  # small-loop(5 words)
        require(s[i] == want[i], "sorted_words position " + String(i))
    var sp = _p(s)
    require(order_stat(sp, 5, 3, False) == 2.0, "3rd smallest")
    require(order_stat(sp, 5, 6, False) > 1.0e308, "k > m is +inf")
    require(order_stat(sp, 5, 6, True) == 3.0, "k > m clipped is the largest")
    require(order_stat(sp, 5, 0, True) < -1.0e308, "k = 0 is -inf")
    require(order_stat_low(sp, 5, 0, True) == 0.0, "low k = 0 clipped is the smallest")
    _ = len(s)  # sp reads it above
    var big = List[Float64](length=10000, fill=0.0)
    for i in range(10000):  # small-loop(check input)
        big[i] = Float64((i * 7919) % 10000)
    var bs = sorted_words(_p(big), 10000)
    _ = big^
    for i in range(10000):  # small-loop(check output)
        require(bs[i] == Float64(i), "a permutation of 0 .. 9999 sorts to the identity")


def check_split_regression() raises:
    """Split conformal regression on a hand-solved case: scores [0.5, 0, 1, 1]; m = 4."""
    var y: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var yh: List[Float64] = [1.5, 2.0, 2.0, 5.0]
    var levels: List[Float64] = [0.5, 0.9]
    var cal = split_calibrate(_p(y), _p(yh), _p(yh), 4, False, _p(levels), 2)
    require(cal.scores[0] == 0.5 and cal.scores[1] == 0.0 and cal.scores[2] == 1.0 and cal.scores[3] == 1.0,
            "absolute scores")
    require(cal.ranks[0] == 3 and cal.ranks[1] == 5, "ranks ceil(2.5) = 3 and ceil(4.5) = 5")
    var q = level_quantiles(_p(cal.sorted), 4, cal.ranks, True)
    require(q[0] == 1.0 and q[1] == 1.0, "Q at 0.5 is 1.0; at 0.9 the clipped largest, 1.0")
    var q_inf = level_quantiles(_p(cal.sorted), 4, cal.ranks, False)
    require(q_inf[1] > 1.0e308, "Q at 0.9 unclipped is +inf")
    var test: List[Float64] = [10.0]
    var out = List[Float64](length=4, fill=0.0)
    split_intervals(_p(test), _p(test), 1, False, q_inf, _p(out))
    require(out[0] == 9.0 and out[2] == 11.0, "level 0.5: [9, 11]")
    require(out[1] < -1.0e308 and out[3] > 1.0e308, "level 0.9 unclipped: (-inf, +inf)")
    # normalized: sigma [0.5, 1, 2, 1] gives scores [1, 0, 0.5, 1]; Q at 0.5 = 1; test sigma 2 gives [8, 12]
    var sg: List[Float64] = [0.5, 1.0, 2.0, 1.0]
    var one: List[Float64] = [0.5]
    var cal_n = split_calibrate(_p(y), _p(yh), _p(sg), 4, True, _p(one), 1)
    _ = one^
    _ = sg^
    _ = y^
    _ = yh^
    require(cal_n.scores[0] == 1.0 and cal_n.scores[2] == 0.5, "normalized scores")
    var qn = level_quantiles(_p(cal_n.sorted), 4, cal_n.ranks, True)
    var ts: List[Float64] = [2.0]
    var outn = List[Float64](length=2, fill=0.0)
    split_intervals(_p(test), _p(ts), 1, True, qn, _p(outn))
    _ = test^
    _ = ts^
    require(outn[0] == 8.0 and outn[1] == 12.0, "normalized interval [8, 12]")
    # the order of the conformalization rows moves nothing
    var y2: List[Float64] = [4.0, 3.0, 2.0, 1.0]
    var yh2: List[Float64] = [5.0, 2.0, 2.0, 1.5]
    var cal2 = split_calibrate(_p(y2), _p(yh2), _p(yh2), 4, False, _p(levels), 2)
    _ = levels^
    _ = y2^
    _ = yh2^
    for i in range(4):  # small-loop(4 words)
        require(cal2.sorted[i] == cal.sorted[i], "sorted scores independent of row order")


def check_split_classification() raises:
    """LAC, APS and RAPS on hand-solved dyadic probabilities (every sum exact)."""
    # LAC: scores 1 - p_y = [0.25, 0.5, 0.875]; m = 3, c = 0.5: k = 2, Q = 0.5
    var pc: List[Float64] = [0.75, 0.25, 0.5, 0.5, 0.875, 0.125]
    var yc: List[Float64] = [0.0, 1.0, 1.0]
    var lv: List[Float64] = [0.5]
    var lac = class_calibrate(_p(pc), _p(yc), 3, 2, CLASS_LAC, -1, 0.0, LAST_TRUE, 0, _p(lv), 1)
    _ = pc^
    _ = yc^
    require(lac.q[0] == 0.5, "LAC Q = 0.5")
    var pt: List[Float64] = [0.625, 0.375, 0.5, 0.5]
    var sets = List[UInt8](length=4, fill=0)
    class_sets(_p(pt), 2, 2, CLASS_LAC, LAST_TRUE, 0.0, 0, lac, _u8(sets))
    _ = pt^
    require(sets[0] == 1 and sets[1] == 0, "LAC row 0: 1 - 0.625 <= 0.5, 1 - 0.375 > 0.5")
    require(sets[2] == 1 and sets[3] == 1, "LAC row 1: 1 - 0.5 <= 0.5 for both (the bound is inclusive)")
    # APS: rows [0.5, 0.25, 0.25] y=1 (rank 2, tie broken by index: cum 0.75), [0.125, 0.625, 0.25] y=0 (rank 3,
    # cum 1.0), [0.75, 0.125, 0.125] y=0 (rank 1, cum 0.75); scores [0.75, 1.0, 0.75], k = 2: Q = 0.75
    var pa: List[Float64] = [0.5, 0.25, 0.25, 0.125, 0.625, 0.25, 0.75, 0.125, 0.125]
    var ya: List[Float64] = [1.0, 0.0, 0.0]
    var aps = class_calibrate(_p(pa), _p(ya), 3, 3, CLASS_APS, -1, 0.0, LAST_TRUE, 0, _p(lv), 1)
    require(aps.scores[0] == 0.75 and aps.scores[1] == 1.0 and aps.scores[2] == 0.75, "APS scores")
    require(aps.q[0] == 0.75, "APS Q = 0.75")
    var ta: List[Float64] = [0.5, 0.25, 0.25, 0.25, 0.25, 0.5]
    var sa = List[UInt8](length=6, fill=0)
    class_sets(_p(ta), 2, 3, CLASS_APS, LAST_TRUE, 0.0, 0, aps, _u8(sa))
    require(sa[0] == 1 and sa[1] == 1 and sa[2] == 0, "APS row 0: {0, 1} (v = 0.5, then 0.75 reaches Q)")
    require(sa[3] == 1 and sa[4] == 0 and sa[5] == 1, "APS row 1: {2, 0} (class 0 ranks before class 1 on the tie)")
    var sf = List[UInt8](length=6, fill=0)
    class_sets(_p(ta), 2, 3, CLASS_APS, LAST_FALSE, 0.0, 0, aps, _u8(sf))
    require(sf[0] == 1 and sf[1] == 1 and sf[2] == 0, "APS False row 0: v <= Q keeps {0, 1}")
    # RAPS k_reg 1, lambda 0.25: scores [1.0, 1.5, 0.75], Q = 1.0; row 0: v = 0.5, then 0.75 + 0.25 = 1.0: {0, 1}
    var raps = class_calibrate(_p(pa), _p(ya), 3, 3, CLASS_RAPS, 1, 0.25, LAST_TRUE, 0, _p(lv), 1)
    require(raps.scores[0] == 1.0 and raps.scores[1] == 1.5 and raps.scores[2] == 0.75, "RAPS scores")
    require(raps.q[0] == 1.0, "RAPS Q = 1.0")
    var sr = List[UInt8](length=6, fill=0)
    class_sets(_p(ta), 2, 3, CLASS_RAPS, LAST_TRUE, 0.25, 0, raps, _u8(sr))
    require(sr[0] == 1 and sr[1] == 1 and sr[2] == 0, "RAPS row 0: {0, 1}")
    # RAPS with k_reg estimated: true ranks [2, 3, 1], c = 0.5: k = 2, k_reg = 2
    var raps_e = class_calibrate(_p(pa), _p(ya), 3, 3, CLASS_RAPS, -1, 0.25, LAST_TRUE, 0, _p(lv), 1)
    require(raps_e.k_reg[0] == 2, "estimated k_reg = 2")
    # randomized: a fixed seed gives the same sets twice, each the True set or it without its last class
    var rnd = class_calibrate(_p(pa), _p(ya), 3, 3, CLASS_APS, -1, 0.0, LAST_RANDOMIZED, 7, _p(lv), 1)
    _ = lv^
    _ = pa^
    _ = ya^
    var r1 = List[UInt8](length=6, fill=0)
    var r2 = List[UInt8](length=6, fill=0)
    class_sets(_p(ta), 2, 3, CLASS_APS, LAST_RANDOMIZED, 0.0, 7, rnd, _u8(r1))
    class_sets(_p(ta), 2, 3, CLASS_APS, LAST_RANDOMIZED, 0.0, 7, rnd, _u8(r2))
    _ = ta^
    for i in range(6):  # small-loop(6 cells)
        require(r1[i] == r2[i], "randomized sets repeat under one seed")
    for k in range(3):  # small-loop(3 classes)
        require(r1[k] == 0 or (k == 0 or k == 1), "randomized row 0 is a subset of the True set {0, 1}")


def check_metrics() raises:
    """Coverage and width on hand-made intervals and sets."""
    var y: List[Float64] = [1.0, 5.0]
    var iv: List[Float64] = [0.0, 2.0, 0.0, 2.0]
    var cov = regression_coverage(_p(y), 2, _p(iv), 1)
    _ = iv^
    _ = y^
    require(cov[0] == 0.5, "regression coverage 0.5")
    var iw: List[Float64] = [0.0, 2.0, 1.0, 2.0]
    var wid = regression_width(_p(iw), 2, 1)
    _ = iw^
    require(wid[0] == 1.5, "mean width 1.5")
    var yc: List[Float64] = [0.0, 1.0]
    var st: List[UInt8] = [1, 0, 1, 0]
    var cc = class_coverage(_p(yc), 2, _u8(st), 2, 1)
    _ = st^
    _ = yc^
    require(cc[0] == 0.5, "class coverage 0.5")
    var sw: List[UInt8] = [1, 1, 1, 0]
    var cw = class_width(_u8(sw), 2, 2, 1)
    _ = sw^
    require(cw[0] == 1.5, "mean set size 1.5")


def check_fixed_sum() raises:
    """`fixed_sum` folds fixed chunks ascending, then the totals: the same words as that fold written out."""
    var n = 3 * CONFORMAL_SUM_CHUNK + 17
    var v = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(check input)
        v[i] = 0.1 * Float64(i % 13) + 1.0e-3
    var want = 0.0
    var c = 0
    while c * CONFORMAL_SUM_CHUNK < n:  # small-loop(chunks of the reference fold)
        var part = 0.0
        for i in range(c * CONFORMAL_SUM_CHUNK, min((c + 1) * CONFORMAL_SUM_CHUNK, n)):  # small-loop(one chunk)
            part += v[i]
        want += part
        c += 1
    require(fixed_sum(_p(v), n) == want, "fixed_sum is the chunked ascending fold")
    _ = v^


def check_labels() raises:
    """Labels to column indices by exact binary search; an unknown label is reported by its first row."""
    var classes: List[Float64] = [-1.0, 2.5, 7.0]
    var labels: List[Float64] = [7.0, -1.0, 2.5, 2.5]
    var codes = List[Float64](length=4, fill=-9.0)
    require(codes_from_labels(_p(labels), 4, _p(classes), 3, _p(codes)) == -1, "every label known")
    _ = labels^
    require(codes[0] == 2.0 and codes[1] == 0.0 and codes[2] == 1.0 and codes[3] == 1.0, "codes")
    var bad: List[Float64] = [7.0, 3.0, 4.0]
    require(codes_from_labels(_p(bad), 3, _p(classes), 3, _p(codes)) == 1, "row 1 holds an unknown label")
    _ = bad^
    _ = classes^
    _ = codes^


def check_folds() raises:
    """Hazard row 4: KFold sizes, a pure function of the seed (two calls agree, another seed differs), leave-one-out
    without a draw, and the fold tables (buckets ascending, complements ascending)."""
    var n = 103
    var a = List[Int32](length=n, fill=-1)
    var b = List[Int32](length=n, fill=-1)
    var c = List[Int32](length=n, fill=-1)
    assign_folds(n, 5, 42, I32P(unsafe_from_address=Int(a.unsafe_ptr())))
    assign_folds(n, 5, 42, I32P(unsafe_from_address=Int(b.unsafe_ptr())))
    assign_folds(n, 5, 43, I32P(unsafe_from_address=Int(c.unsafe_ptr())))
    var sizes = List[Int](length=5, fill=0)
    var differ = 0
    for i in range(n):  # small-loop(check rows)
        require(a[i] == b[i], "folds repeat under one seed")
        require(a[i] >= 0 and a[i] < 5, "fold in range")
        sizes[Int(a[i])] += 1
        if a[i] != c[i]:
            differ += 1
    require(sizes[0] == 21 and sizes[1] == 21 and sizes[2] == 21 and sizes[3] == 20 and sizes[4] == 20,
            "KFold sizes 21, 21, 21, 20, 20")
    require(differ > 0, "another seed gives other folds")
    require(fold_of_position(0, 10, 3) == 0 and fold_of_position(3, 10, 3) == 0 and fold_of_position(4, 10, 3) == 1
            and fold_of_position(9, 10, 3) == 2, "positions to folds: runs of 4, 3, 3")
    var loo = List[Int32](length=7, fill=-1)
    assign_folds(7, 7, 99, I32P(unsafe_from_address=Int(loo.unsafe_ptr())))
    for i in range(7):  # small-loop(7 rows)
        require(Int(loo[i]) == i, "leave-one-out: row i is fold i")
    var words = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(check rows)
        words[i] = Float64(Int(a[i]))
    var table = group_by_fold(_p(words), n, 5)
    for f in range(5):  # small-loop(5 folds)
        var inside = fold_rows(table, f)
        var outside = complement_rows(_p(words), n, f, len(inside))
        require(len(inside) == sizes[f] and len(outside) == n - sizes[f], "fold table sizes")
        for j in range(len(inside)):  # small-loop(fold rows)
            require(Int(a[inside[j]]) == f and (j == 0 or inside[j - 1] < inside[j]), "fold rows ascending")
        for j in range(len(outside)):  # small-loop(training rows)
            require(Int(a[outside[j]]) != f and (j == 0 or outside[j - 1] < outside[j]), "training rows ascending")


def check_cross() raises:
    """CV+, minmax and base on a hand-solved case: residuals [0.5, 0, 1, 1], folds [0, 0, 1, 1], fold models
    predicting 10 and 12; at 0.5 over four rows k = 3 and the lower rank is 2."""
    var y: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var oof: List[Float64] = [1.5, 2.0, 2.0, 5.0]
    var folds: List[Float64] = [0.0, 0.0, 1.0, 1.0]
    var mu: List[Float64] = [10.0, 12.0]
    var full: List[Float64] = [11.0]
    var lv: List[Float64] = [0.5]
    var out = List[Float64](length=2, fill=0.0)
    cross_run(_p(y), _p(oof), _p(folds), 4, _p(mu), 2, 1, _p(full), METHOD_PLUS, _p(lv), 1, True, _p(out))
    require(out[0] == 10.0 and out[1] == 13.0, "CV+: [10, 13]")
    cross_run(_p(y), _p(oof), _p(folds), 4, _p(mu), 2, 1, _p(full), METHOD_MINMAX, _p(lv), 1, True, _p(out))
    require(out[0] == 9.0 and out[1] == 13.0, "minmax: [9, 13]")
    cross_run(_p(y), _p(oof), _p(folds), 4, _p(mu), 2, 1, _p(full), METHOD_BASE, _p(lv), 1, True, _p(out))
    _ = folds^
    _ = full^
    _ = lv^
    _ = oof^
    _ = y^
    require(out[0] == 10.0 and out[1] == 12.0, "base: [10, 12]")
    var agg = List[Float64](length=1, fill=0.0)
    var three: List[Float64] = [4.0, 1.0, 2.5]
    aggregate_folds(_p(three), 1, 3, AGG_MEDIAN, _p(agg))
    require(agg[0] == 2.5, "median of three")
    aggregate_folds(_p(mu), 1, 2, AGG_MEDIAN, _p(agg))
    _ = mu^
    require(agg[0] == 11.0, "median of two is the half-sum")
    aggregate_folds(_p(three), 1, 3, AGG_MEAN, _p(agg))
    _ = three^
    require(agg[0] == 7.5 / 3.0, "mean in fold order")


def check_cqr() raises:
    """Conformalized quantile regression on hand-solved bands: lower model 0, upper model 2 on four rows."""
    var lo: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    var hi: List[Float64] = [2.0, 2.0, 2.0, 2.0]
    var y: List[Float64] = [3.0, 3.5, 1.0, 1.0]
    var cal = cqr_calibrate(_p(y), _p(lo), _p(hi), 4)
    _ = hi^
    _ = lo^
    _ = y^
    require(cal.scores[0] == -3.0 and cal.scores[1] == 1.0 and cal.scores[2] == -3.5 and cal.scores[3] == 1.5,
            "the two tails' scores, row-major")
    var tl: List[Float64] = [0.0]
    var th: List[Float64] = [2.0]
    var out = List[Float64](length=2, fill=0.0)
    var sl = _p(cal.sorted_low)
    var sh = _p(cal.sorted_high)
    var ss = _p(cal.sorted_sym)
    # symmetric: max scores [1, 1.5, -1, -1], k = ceil(2.5) = 3: Q = 1, band [-1, 3]
    cqr_intervals(_p(tl), _p(th), 1, sl, sh, ss, 4, 0.5, True, True, _p(out))
    require(out[0] == -1.0 and out[1] == 3.0, "symmetric CQR band [-1, 3]")
    # asymmetric: one-tail level 0.75, k = ceil(3.75) = 4: Q_lo = -1 (narrows), Q_hi = 1.5: band [1, 3.5]
    cqr_intervals(_p(tl), _p(th), 1, sl, sh, ss, 4, 0.5, False, True, _p(out))
    _ = th^
    _ = tl^
    require(out[0] == 1.0 and out[1] == 3.5, "asymmetric CQR band [1, 3.5]")
    _ = len(cal.sorted_low)  # sl, sh and ss read them above
    _ = len(cal.sorted_high)
    _ = len(cal.sorted_sym)
    var q = cqr_quantile_levels(0.5)
    require(q[0] == 0.25 and q[1] == 0.75, "quantile levels of 0.5")


def check_aci() raises:
    """Adaptive conformal inference on a hand-followed series: residuals [1, 2, 0.5, 3], c = 0.5, gamma = 0.1.
    alpha runs 0.5, 0.55, 0.5, 0.55; the ranks are ceil(1 * 0.5) = 1 > 0 (infinite), ceil(2 * 0.45) = 1, ceil(3 *
    0.5) = 2, ceil(4 * 0.45) = 2."""
    var y: List[Float64] = [1.0, 2.0, 0.5, 3.0]
    var yh: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    var out = List[Float64](length=8, fill=0.0)
    var alpha = List[Float64](length=4, fill=0.0)
    aci_run(_p(y), _p(yh), 4, 0.5, 0.1, 0, _p(out), _p(alpha))
    require(out[0] < -1.0e308 and out[1] > 1.0e308, "the first step is the infinite interval")
    require(out[2] == -1.0 and out[3] == 1.0, "step 1: Q = 1")
    require(out[4] == -2.0 and out[5] == 2.0, "step 2: Q = 2 (the miss at step 1 raised the level)")
    require(out[6] == -1.0 and out[7] == 1.0, "step 3: Q = the 2nd smallest of [1, 2, 0.5]")
    require(alpha[0] == 0.5 and alpha[1] == 0.5 + mul(0.1, 0.5), "the level after a cover")
    var w = List[Float64](length=8, fill=0.0)
    aci_run(_p(y), _p(yh), 4, 0.5, 0.1, 1, _p(w), _p(alpha))
    require(w[6] == -0.5 and w[7] == 0.5, "window 1: step 3 ranks only step 2's residual")
    # a level pushed to alpha >= 1 gives the empty interval: c = 0.5, gamma = 2: the cover at step 0 lifts alpha to
    # 1.5, so step 1 is empty (a miss), which brings alpha back to 0.5
    var e = List[Float64](length=8, fill=0.0)
    aci_run(_p(y), _p(yh), 4, 0.5, 2.0, 0, _p(e), _p(alpha))
    _ = y^
    _ = yh^
    require(alpha[1] == 1.5 and e[2] > 1.0e308 and e[3] < -1.0e308, "alpha >= 1: the empty interval (+inf, -inf)")
    require(alpha[2] == 0.5 and e[4] == -2.0 and e[5] == 2.0, "the miss brings alpha back")
    var counts = List[Int32](length=11, fill=0)
    var f = CP32(unsafe_from_address=Int(counts.unsafe_ptr()))
    cw_fen_add(f, 10, 3, 1)
    cw_fen_add(f, 10, 7, 1)
    cw_fen_add(f, 10, 5, 1)
    require(cw_fen_kth(f, 10, 8, 1) == 3 and cw_fen_kth(f, 10, 8, 2) == 5 and cw_fen_kth(f, 10, 8, 3) == 7,
            "Fenwick k-th")
    cw_fen_add(f, 10, 5, -1)
    require(cw_fen_kth(f, 10, 8, 2) == 7, "Fenwick after a removal")
    _ = len(counts)


def conformal_case(which: Int) raises:
    """One independent case of the suite."""
    if which == 0:
        check_ranks()
    elif which == 1:
        check_order_stat()
    elif which == 2:
        check_split_regression()
    elif which == 3:
        check_split_classification()
    elif which == 4:
        check_metrics()
    elif which == 5:
        check_fixed_sum()
    elif which == 6:
        check_labels()
    elif which == 7:
        check_folds()
    elif which == 8:
        check_cross()
    elif which == 9:
        check_cqr()
    elif which == 10:
        check_aci()


comptime CONFORMAL_CASES = 11


def run_checks() raises:
    check_cases("conformal", CONFORMAL_CASES, conformal_case)

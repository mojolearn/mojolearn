# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal family's native checks (lane nf-conformal, 2026-12-01): hand-solved cases and invariants, exact
words, no external oracle. The standalone wrapper is conformal/checks/conformal_native_check.mojo (moved to
checks/native_tests/conformal.mojo by the integrator).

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
    var want: List[Float64] = [0.0, 1.0, 2.0, 2.0, 3.0]
    for i in range(5):  # small-loop(5 words)
        require(s[i] == want[i], "sorted_words position " + String(i))
    var sp = _p(s)
    require(order_stat(sp, 5, 3, False) == 2.0, "3rd smallest")
    require(order_stat(sp, 5, 6, False) > 1.0e308, "k > m is +inf")
    require(order_stat(sp, 5, 6, True) == 3.0, "k > m clipped is the largest")
    require(order_stat(sp, 5, 0, True) < -1.0e308, "k = 0 is -inf")
    require(order_stat_low(sp, 5, 0, True) == 0.0, "low k = 0 clipped is the smallest")
    var big = List[Float64](length=10000, fill=0.0)
    for i in range(10000):  # small-loop(check input)
        big[i] = Float64((i * 7919) % 10000)
    var bs = sorted_words(_p(big), 10000)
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
    require(cal_n.scores[0] == 1.0 and cal_n.scores[2] == 0.5, "normalized scores")
    var qn = level_quantiles(_p(cal_n.sorted), 4, cal_n.ranks, True)
    var ts: List[Float64] = [2.0]
    var outn = List[Float64](length=2, fill=0.0)
    split_intervals(_p(test), _p(ts), 1, True, qn, _p(outn))
    require(outn[0] == 8.0 and outn[1] == 12.0, "normalized interval [8, 12]")
    # the order of the conformalization rows moves nothing
    var y2: List[Float64] = [4.0, 3.0, 2.0, 1.0]
    var yh2: List[Float64] = [5.0, 2.0, 2.0, 1.5]
    var cal2 = split_calibrate(_p(y2), _p(yh2), _p(yh2), 4, False, _p(levels), 2)
    for i in range(4):  # small-loop(4 words)
        require(cal2.sorted[i] == cal.sorted[i], "sorted scores independent of row order")


def check_split_classification() raises:
    """LAC, APS and RAPS on hand-solved dyadic probabilities (every sum exact)."""
    # LAC: scores 1 - p_y = [0.25, 0.5, 0.875]; m = 3, c = 0.5: k = 2, Q = 0.5
    var pc: List[Float64] = [0.75, 0.25, 0.5, 0.5, 0.875, 0.125]
    var yc: List[Float64] = [0.0, 1.0, 1.0]
    var lv: List[Float64] = [0.5]
    var lac = class_calibrate(_p(pc), _p(yc), 3, 2, CLASS_LAC, -1, 0.0, LAST_TRUE, 0, _p(lv), 1)
    require(lac.q[0] == 0.5, "LAC Q = 0.5")
    var pt: List[Float64] = [0.625, 0.375, 0.5, 0.5]
    var sets = List[UInt8](length=4, fill=0)
    class_sets(_p(pt), 2, 2, CLASS_LAC, LAST_TRUE, 0.0, 0, lac, _u8(sets))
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
    var r1 = List[UInt8](length=6, fill=0)
    var r2 = List[UInt8](length=6, fill=0)
    class_sets(_p(ta), 2, 3, CLASS_APS, LAST_RANDOMIZED, 0.0, 7, rnd, _u8(r1))
    class_sets(_p(ta), 2, 3, CLASS_APS, LAST_RANDOMIZED, 0.0, 7, rnd, _u8(r2))
    for i in range(6):  # small-loop(6 cells)
        require(r1[i] == r2[i], "randomized sets repeat under one seed")
    for k in range(3):  # small-loop(3 classes)
        require(r1[k] == 0 or (k == 0 or k == 1), "randomized row 0 is a subset of the True set {0, 1}")


def check_metrics() raises:
    """Coverage and width on hand-made intervals and sets."""
    var y: List[Float64] = [1.0, 5.0]
    var iv: List[Float64] = [0.0, 2.0, 0.0, 2.0]
    var cov = regression_coverage(_p(y), 2, _p(iv), 1)
    require(cov[0] == 0.5, "regression coverage 0.5")
    var iw: List[Float64] = [0.0, 2.0, 1.0, 2.0]
    var wid = regression_width(_p(iw), 2, 1)
    require(wid[0] == 1.5, "mean width 1.5")
    var yc: List[Float64] = [0.0, 1.0]
    var st: List[UInt8] = [1, 0, 1, 0]
    var cc = class_coverage(_p(yc), 2, _u8(st), 2, 1)
    require(cc[0] == 0.5, "class coverage 0.5")
    var sw: List[UInt8] = [1, 1, 1, 0]
    var cw = class_width(_u8(sw), 2, 2, 1)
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


def check_labels() raises:
    """Labels to column indices by exact binary search; an unknown label is reported by its first row."""
    var classes: List[Float64] = [-1.0, 2.5, 7.0]
    var labels: List[Float64] = [7.0, -1.0, 2.5, 2.5]
    var codes = List[Float64](length=4, fill=-9.0)
    require(codes_from_labels(_p(labels), 4, _p(classes), 3, _p(codes)) == -1, "every label known")
    require(codes[0] == 2.0 and codes[1] == 0.0 and codes[2] == 1.0 and codes[3] == 1.0, "codes")
    var bad: List[Float64] = [7.0, 3.0, 4.0]
    require(codes_from_labels(_p(bad), 3, _p(classes), 3, _p(codes)) == 1, "row 1 holds an unknown label")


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


comptime CONFORMAL_CASES = 7


def run_checks() raises:
    check_cases("conformal", CONFORMAL_CASES, conformal_case)

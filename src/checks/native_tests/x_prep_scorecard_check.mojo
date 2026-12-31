# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The scorecard and inference bodies and their CPU column (lane scorecard-1, 2026-11-29; x_prep/scorecard.mojo,
x_prep/host/scorecard_host.mojo through the table entry `scorecard_ops_host_v1`, the same bodies the device kernels
run one thread per unit), against values worked by hand:

    numpy's round half to even; the key order's inverse
    a table row: WoE = ln(%non-event / %event), IV, a pure row's WoE 0
    the binning of 12 values in three quantile prebins with event rates 1/4, 1/2, 3/4: ascending keeps the three
        bins at splits 14/3 and 25/3 with IV 2 (1/3) ln 3; descending admits one bin only; min_n_bins=2 with
        descending is infeasible; NaN and a special code go to their rows
    the transform: a value equal to a split goes to the bin above it
    the exact two-sample KS of [1..4] against [5..8]: D = 1 at 4, two-sided p = 2 / C(8, 4), greater 1 / C(8, 4)
    PSI with one given edge: 0.3 ln 1.6 + 0.3 ln 2.5
    the intercept-only logit: beta = ln(3/7), se = 1 / sqrt(10 * 0.21), llf = 3 ln 0.3 + 7 ln 0.7
    pdo_odds: factor = 20 / ln 2, offset = 600 - factor ln 50; the normal quantile at 0.975; Q(1) of Kolmogorov
    the table's spans
"""
from std.testing import TestSuite
from std.math import log, sqrt
from checks.native_tests.testsuite_cases import require
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_prep.common import key
from x_prep.prims import add, mul, div
from x_prep.markers import _f32
from x_prep.scorecard import _ks_outside
from std.memory import bitcast
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, SC_OP_IV_SELECT, SC_OP_PADJUST, SC_OP_MULTITEST,
    SC_OPERATION_COUNT,
    sc_ops_check_spans,
)
from x_prep.host.scorecard_host import scorecard_ops_host_v1
from core.contin_laws_integral import _ks_matrix, _ks_modes
from core.d64_words import dw, dv
from x_prep.scorecard import sc_iv_rank_unit, sc_iv_count_unit
from x_prep.scorecard import (
    ScF, ScI, SC_PREBIN_QUANTILE, SC_TREND_ASCENDING, SC_TREND_DESCENDING, SC_STATUS_OPTIMAL, SC_STATUS_INFEASIBLE,
    SCO_NBINS, SCO_NSPLITS, SCO_STATUS, SCO_HEAD, SCF_IV, SCF_HEAD, SC_METRIC_INDICES, SC_PSI_GIVEN, SC_KS_TWO_SIDED,
    SC_KS_LESS, SC_KS_GREATER, SC_KS_EXACT, SC_KS_OF, SC_KS_OI, SC_KS_TILE, sc_ks_k, SC_COV_NONROBUST, SC_LOGIT_SCALARS, SC_SCALE_PDO_ODDS,
    sc_round_half_even, sc_round_split, sc_key_value, sc_row_stats, sc_oi_stride, sc_of_stride, sc_psi_oi_stride, sc_psi_of_stride,
    sc_points_scale_unit, sc_ndtri, sc_logit_conf_int,
)
from x_prep.ks_record import SC_KS_ASYMP, SC_KS_AUTO, SC_KS_AUTO_MAX_N, sc_ks_tail_asked
from x_prep.ks_tail import sc_kstwo_sf


def _near(a: Float32, b: Float64, tol: Float64) -> Bool:
    return abs(Float64(a) - b) <= tol


def _fa(mut v: List[Float32]) -> Int:
    return Int(v.unsafe_ptr())


def _ia(mut v: List[Int32]) -> Int:
    return Int(v.unsafe_ptr())


def test_round_and_keys() raises:
    require(sc_round_half_even(Float32(2.5)) == Float32(2), "2.5 -> 2")
    require(sc_round_half_even(Float32(3.5)) == Float32(4), "3.5 -> 4")
    require(sc_round_half_even(Float32(-2.5)) == Float32(-2), "-2.5 -> -2")
    require(sc_round_half_even(Float32(-1.6)) == Float32(-2), "-1.6 -> -2")
    require(sc_round_half_even(Float32(0.49)) == Float32(0), "0.49 -> 0")
    # split_digits: scale 10^digits, or -k for -k digits (1250 / 100 is a half, to the even 12)
    require(sc_round_split(Float32(4.96), 10) == Float32(5), "4.96 to one decimal -> 5")
    require(sc_round_split(Float32(1250), -2) == Float32(1200), "1250 to -2 digits -> 1200")
    require(sc_round_split(Float32(-17), -1) == Float32(-20), "-17 to -1 digits -> -20")
    require(sc_round_split(Float32(3.0e38), -39) == Float32(0), "3e38 to -39 digits -> 0")
    var vals: List[Float32] = [-3.25, -0.0, 0.0, 1.5, 1.0e-30, 7.0e20]
    for i in range(len(vals)):  # small-loop: six words
        require(sc_key_value(key(vals[i])) == vals[i], "key inverse of value " + String(i))


def test_row_stats() raises:
    var flat = sc_row_stats(10, 40, 50, 150)
    require(_near(flat.woe, 0.0, 1e-6) and _near(flat.iv, 0.0, 1e-6), "equal shares give WoE 0, IV 0")
    var r = sc_row_stats(20, 40, 50, 150)
    require(_near(r.woe, log(1.0 / 3.0), 1e-5), "WoE ln((20/150) / (20/50))")
    require(_near(r.iv, (20.0 / 150.0 - 0.4) * log(1.0 / 3.0), 1e-5), "IV")
    require(_near(r.er, 0.5, 1e-7), "event rate 1/2")
    var pure = sc_row_stats(0, 5, 50, 150)
    # api-gaps-tab (x_prep/scorecard.mojo sc_row_stats): optbinning computes no statistic for a pure row, JS 0 too
    require(pure.woe == Float32(0) and pure.iv == Float32(0) and pure.js == Float32(0) and pure.er == Float32(0),
            "a pure row: WoE, IV, JS and event rate 0")


def _fit(mut x: List[Float32], mut y: List[Int32], n: Int, trend: Int, min_nb: Int, mut special: List[Float32],
         s: Int, mut outi: List[Int32], mut outf: List[Float32]) raises:
    var kinds = List[Int32](length=1, fill=Int32(0))
    var cv = List[Float32](length=1, fill=Float32(0))
    var cb = List[Int32](length=1, fill=Int32(0))
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var addrs: List[Int] = [_fa(x), _ia(y), _ia(kinds), _fa(special), _ia(outi), _fa(outf), _fa(cv), _ia(cb)]
    # n, d, s, method, M, min_prebin, min_bin, max_bin, min_nb, max_nb, trend, min_ev, min_nev, cat_cutoff's low word,
    # has_cat, max_ev, max_nev, cat_cutoff's high word, the tree's leaves
    var ints: List[Int] = [n, 1, s, SC_PREBIN_QUANTILE, 3, 1, 0, 0, min_nb, 3, trend, 0, 0, 0, 0, 0, 0, 0, 3]
    var floats: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    _ = native_descriptor_call(entry, SC_OP_BIN_FIT, addrs, ints, floats)
    _ = kinds^
    _ = cv^
    _ = cb^


def _twelve(mut x: List[Float32], mut y: List[Int32]):
    var ev: List[Int32] = [1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0]
    for i in range(12):  # small-loop: the fixture
        x[i] = Float32(i + 1)
        y[i] = ev[i]


def test_binning_by_hand() raises:
    var x = List[Float32](length=14, fill=Float32(0))
    var y = List[Int32](length=14, fill=Int32(0))
    _twelve(x, y)
    var special = List[Float32](length=1, fill=Float32(-1))
    var outi = List[Int32](length=sc_oi_stride(3), fill=Int32(0))
    var outf = List[Float32](length=sc_of_stride(3), fill=Float32(0))
    _fit(x, y, 12, SC_TREND_ASCENDING, 0, special, 0, outi, outf)
    require(Int(outi[SCO_STATUS]) == SC_STATUS_OPTIMAL and Int(outi[SCO_NBINS]) == 3, "ascending keeps three bins")
    require(Int(outi[SCO_NSPLITS]) == 2, "two splits")
    require(_near(outf[SCF_HEAD], 14.0 / 3.0, 1e-5) and _near(outf[SCF_HEAD + 1], 25.0 / 3.0, 1e-5),
            "the quantile splits 4 + 2/3 and 8 + 1/3")
    require(_near(outf[SCF_IV], 2.0 * (1.0 / 3.0) * log(3.0), 1e-4), "total IV 2 (1/3) ln 3")
    for r in range(3):  # small-loop: three rows
        require(Int(outi[SCO_HEAD + 3 * r]) == 4 and Int(outi[SCO_HEAD + 3 * r + 1]) == r + 1, "bin counts")
    # the transform: 14/3 itself goes to bin 1; 1 to bin 0; 12 to bin 2
    var xa: List[Float32] = [1.0, Float32(14.0 / 3.0), 12.0]
    var kinds = List[Int32](length=1, fill=Int32(0))
    var idx = List[Int32](length=3, fill=Int32(-9))
    var cv = List[Float32](length=1, fill=Float32(0))
    var cb = List[Int32](length=1, fill=Int32(0))
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    xa[1] = outf[SCF_HEAD]
    var addrs: List[Int] = [_fa(xa), _ia(kinds), _fa(special), _ia(outi), _fa(outf), _fa(cv), _ia(cb), 0, 0, _ia(idx)]
    var ints: List[Int] = [3, 1, 0, 3, 0, SC_METRIC_INDICES, 1, 1]
    var floats: List[Float64] = [0.0, 0.0, 0.0]
    _ = native_descriptor_call(entry, SC_OP_BIN_APPLY, addrs, ints, floats)
    require(Int(idx[0]) == 0 and Int(idx[1]) == 1 and Int(idx[2]) == 2, "a value equal to a split goes above it")
    # descending: no two-bin descending partition exists, one bin is optimal; with min_n_bins = 2, infeasible
    _fit(x, y, 12, SC_TREND_DESCENDING, 0, special, 0, outi, outf)
    require(Int(outi[SCO_STATUS]) == SC_STATUS_OPTIMAL and Int(outi[SCO_NBINS]) == 1, "descending: one bin")
    _fit(x, y, 12, SC_TREND_DESCENDING, 2, special, 0, outi, outf)
    require(Int(outi[SCO_STATUS]) == SC_STATUS_INFEASIBLE, "descending with min_n_bins 2 is infeasible")
    # NaN (an event) to the missing row, -1 (a non-event) to the special row
    x[12] = Float32(0.0) / Float32(0.0)
    y[12] = Int32(1)
    x[13] = Float32(-1)
    y[13] = Int32(0)
    _fit(x, y, 14, SC_TREND_ASCENDING, 0, special, 1, outi, outf)
    require(Int(outi[SCO_HEAD + 3 * 3]) == 1 and Int(outi[SCO_HEAD + 3 * 3 + 1]) == 0, "the special row")
    require(Int(outi[SCO_HEAD + 3 * 4]) == 1 and Int(outi[SCO_HEAD + 3 * 4 + 1]) == 1, "the missing row")
    _ = kinds^
    _ = idx^
    _ = cv^
    _ = cb^
    _ = xa^


def _ks(mut a: List[Float32], mut b: List[Float32], alternative: Int, mut outi: List[Int32],
        mut outf: List[Float32]) raises:
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var addrs: List[Int] = [_fa(a), _fa(b), _ia(outi), _fa(outf)]
    var ints: List[Int] = [len(a), len(b), 1, alternative, SC_KS_EXACT, 0, 0, 0]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, SC_OP_KS, addrs, ints, floats)


def test_ks_by_hand() raises:
    var a: List[Float32] = [3.0, 1.0, 4.0, 2.0]
    var b: List[Float32] = [8.0, 5.0, 7.0, 6.0]
    var outi = List[Int32](length=SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=4, fill=Float32(0))
    _ks(a, b, SC_KS_TWO_SIDED, outi, outf)
    require(outf[0] == Float32(1) and outf[2] == Float32(4) and Int(outi[0]) == 1, "D = 1 at 4, sign +1")
    require(_near(outf[1], 2.0 / 70.0, 1e-6), "two-sided p = 2 / 70")
    _ks(a, b, SC_KS_GREATER, outi, outf)
    require(_near(outf[1], 1.0 / 70.0, 1e-6), "greater p = 1 / 70")
    _ks(a, b, SC_KS_LESS, outi, outf)
    require(outf[0] == Float32(0) and outf[1] == Float32(1), "less: D = 0, p = 1")
    var a_again = a.copy()  # the same sample in a second buffer: _ks takes both samples mutably
    _ks(a, a_again, SC_KS_TWO_SIDED, outi, outf)
    require(outf[0] == Float32(0) and outf[1] == Float32(1), "a sample against itself")


def test_ks_lines_and_omit() raises:
    """lane w731a: two tests a row each (axis=1), and NaNs left out of their samples (nan_policy='omit'). By hand: each
    row's first pair lies wholly below its second one: D = 1, two of the C(4, 2) = 6 orders reach it. Read by columns the
    same words would give D = 1/2."""
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var a: List[Float32] = [1.0, 2.0, 5.0, 6.0]
    var b: List[Float32] = [3.0, 4.0, 7.0, 8.0]
    var outi = List[Int32](length=2 * SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=2 * SC_KS_OF, fill=Float32(0))
    var addrs: List[Int] = [_fa(a), _fa(b), _ia(outi), _fa(outf)]
    var rows: List[Int] = [2, 2, 2, SC_KS_TWO_SIDED, SC_KS_EXACT, 0, 0, 1]
    _ = native_descriptor_call(entry, SC_OP_KS, addrs, rows, List[Float64]())
    for j in range(2):
        require(outf[j * SC_KS_OF] == Float32(1), "row by row: D = 1")
        require(_near(outf[j * SC_KS_OF + 1], 1.0 / 3.0, 1e-6), "row by row: p = 1/3")
    var nan = Float32(0.0) / Float32(0.0)
    var c: List[Float32] = [nan, 2.0, 1.0, nan]
    var e: List[Float32] = [4.0, nan, 3.0, nan]
    var one: List[Int] = [4, 4, 1, SC_KS_TWO_SIDED, SC_KS_EXACT, 0, 1, 0]
    addrs = [_fa(c), _fa(e), _ia(outi), _fa(outf)]
    _ = native_descriptor_call(entry, SC_OP_KS, addrs, one, List[Float64]())
    require(outf[0] == Float32(1) and outf[2] == Float32(2) and Int(outi[2]) == 2 and Int(outi[3]) == 2,
            "NaNs left out: two values a sample, D = 1 at 2")
    require(_near(outf[1], 1.0 / 3.0, 1e-6), "NaNs left out: p = 1/3")
    var none: List[Float32] = [nan, nan, nan, nan]
    addrs = [_fa(none), _fa(e), _ia(outi), _fa(outf)]
    _ = native_descriptor_call(entry, SC_OP_KS, addrs, one, List[Float64]())
    require(outf[0] != outf[0] and outf[1] != outf[1], "a sample left empty answers NaN")
    _ = len(a)
    _ = len(b)
    _ = len(c)
    _ = len(e)
    _ = len(none)
    _ = len(outi)
    _ = len(outf)


def test_ks_asymptotic_two_sided() raises:
    """lane w962: the p-value the stage of x_prep/ks_tail.mojo forms behind the statistic, three tests a row each in one call. By
    hand: [1, 2, 3, 4] lies wholly below [5, 6, 7, 8]: D = 1, p = 0. [1, 2, 3, 8] against [4, 5, 6, 7]: D = 3/4 at 3, sign +1, and
    the law of two values (4 * 4 / 8) at 3/4 is twice the chance that both lie below 1/4: 1/8. A NaN that is not left out: the
    third test answers NaN and stays it."""
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var nan = Float32(0.0) / Float32(0.0)
    var a: List[Float32] = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 8.0, 1.0, nan, 3.0, 8.0]
    var b: List[Float32] = [5.0, 6.0, 7.0, 8.0, 4.0, 5.0, 6.0, 7.0, 4.0, 5.0, 6.0, 7.0]
    var outi = List[Int32](length=3 * SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=3 * SC_KS_OF, fill=Float32(0))
    var addrs: List[Int] = [_fa(a), _fa(b), _ia(outi), _fa(outf)]
    var rows: List[Int] = [4, 4, 3, SC_KS_TWO_SIDED, SC_KS_ASYMP, 0, 0, 1]
    _ = native_descriptor_call(entry, SC_OP_KS, addrs, rows, List[Float64]())
    require(outf[0] == Float32(1) and outf[1] == Float32(0), "separated samples: D = 1, p = 0")
    require(outf[SC_KS_OF] == Float32(0.75) and outf[SC_KS_OF + 2] == Float32(3) and Int(outi[SC_KS_OI]) == 1,
            "D = 3/4 at 3, sign +1")
    require(_near(outf[SC_KS_OF + 1], 0.125, 1e-8), "the law of two values at 3/4: p = 1/8")
    require(outf[2 * SC_KS_OF + 1] != outf[2 * SC_KS_OF + 1], "a NaN in a sample: the p-value is NaN")
    # which calls ask for the stage: a two-sided one by 'asymp', or by 'auto' with a sample too large for the exact one
    require(sc_ks_tail_asked(4, 4, SC_KS_TWO_SIDED, SC_KS_ASYMP) and not sc_ks_tail_asked(4, 4, SC_KS_TWO_SIDED, SC_KS_AUTO),
            "'asymp' asks, 'auto' on four values does not")
    require(sc_ks_tail_asked(4, SC_KS_AUTO_MAX_N + 1, SC_KS_TWO_SIDED, SC_KS_AUTO), "'auto' on a large sample asks")
    require(not sc_ks_tail_asked(4, 4, SC_KS_TWO_SIDED, SC_KS_EXACT) and not sc_ks_tail_asked(4, 4, SC_KS_LESS, SC_KS_ASYMP),
            "the exact test and a one-sided one do not")
    _ = len(a)
    _ = len(b)
    _ = len(outi)
    _ = len(outf)


def _ks_serial(n1: Int, n2: Int, k: Int, alternative: Int) -> Float32:
    """The exact p-value's recurrence as ONE serial walk of the lattice (the form before lane gbdt-gaps-1), with
    the same statements: the oracle the tiled stages must equal bit for bit."""
    if k <= 0:
        return Float32(1)
    var w = List[Float32](length=n2 + 1, fill=Float32(0))
    w[0] = Float32(1) if _ks_outside(0, 0, n1, n2, k, alternative) else Float32(0)
    for jj in range(1, n2 + 1):  # small-loop(oracle lattice row 0)
        w[jj] = Float32(1) if _ks_outside(0, jj, n1, n2, k, alternative) else w[jj - 1]
    for i in range(1, n1 + 1):  # small-loop(oracle lattice rows)
        if _ks_outside(i, 0, n1, n2, k, alternative):
            w[0] = Float32(1)
        for jj in range(1, n2 + 1):  # small-loop(oracle lattice columns)
            if _ks_outside(i, jj, n1, n2, k, alternative):
                w[jj] = Float32(1)
            else:
                var s = _f32(i + jj)
                w[jj] = add(mul(div(_f32(i), s), w[jj]), mul(div(_f32(jj), s), w[jj - 1]))
    return min(max(w[n2], Float32(0)), Float32(1))


def test_ks_exact_tiles_are_the_serial_walk() raises:
    """Samples of 150 and 90 values (3 x 2 tiles of SC_KS_TILE, a ragged last tile each way), every alternative:
    the tiled exact p-value is the serial recurrence's bits; and a sample shorter than one tile."""
    require(SC_KS_TILE == 64, "the fixture's tile counts assume 64-point tiles")
    var sizes: List[Int] = [150, 90, 5, 3]
    for c in range(2):  # small-loop(two sample-size cases)
        var n1 = sizes[2 * c]
        var n2 = sizes[2 * c + 1]
        var a = List[Float32](length=n1, fill=Float32(0))
        var b = List[Float32](length=n2, fill=Float32(0))
        for i in range(n1):  # small-loop(fixture values)
            a[i] = Float32((i * 37) % 101) * Float32(0.25)
        for i in range(n2):  # small-loop(fixture values)
            b[i] = Float32((i * 53) % 97) * Float32(0.25) + Float32(1.5)
        var alts: List[Int] = [SC_KS_TWO_SIDED, SC_KS_LESS, SC_KS_GREATER]
        for t in range(3):  # small-loop(the three alternatives)
            var outi = List[Int32](length=SC_KS_OI, fill=Int32(0))
            var outf = List[Float32](length=SC_KS_OF, fill=Float32(0))
            _ks(a, b, alts[t], outi, outf)
            var k = sc_ks_k(ScI(unsafe_from_address=_ia(outi)))
            var want = _ks_serial(n1, n2, k, alts[t])
            require(bitcast[DType.uint32](outf[1]) == bitcast[DType.uint32](want),
                    "tiled exact p " + String(outf[1]) + " is the serial walk's " + String(want) + " (n1 "
                    + String(n1) + ", n2 " + String(n2) + ", alternative " + String(alts[t]) + ")")
            require(Int(outi[2]) == n1 and Int(outi[3]) == n2 and Int(outi[1]) == SC_KS_EXACT, "sizes and method")


def test_psi_by_hand() raises:
    var e: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    var a: List[Float32] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0, 10.0]
    var edges: List[Float32] = [5.5]
    var outi = List[Int32](length=sc_psi_oi_stride(2), fill=Int32(0))
    var outf = List[Float32](length=sc_psi_of_stride(2), fill=Float32(0))
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var addrs: List[Int] = [_fa(e), _fa(a), _fa(edges), _ia(outi), _fa(outf)]
    var ints: List[Int] = [10, 10, 1, 2, SC_PSI_GIVEN, 1]
    var floats: List[Float64] = [1e-4]
    _ = native_descriptor_call(entry, SC_OP_PSI, addrs, ints, floats)
    require(Int(outi[2]) == 5 and Int(outi[3]) == 5 and Int(outi[2 + 3]) == 8 and Int(outi[2 + 3 + 1]) == 2,
            "the counts")
    require(_near(outf[0], 0.3 * log(1.6) + 0.3 * log(2.5), 1e-5), "PSI 0.3 ln 1.6 + 0.3 ln 2.5")
    # addrs holds addresses: each buffer stays alive past the call that reads it
    _ = e^
    _ = a^
    _ = edges^


def test_intercept_only_logit() raises:
    var x = List[Float32](length=1, fill=Float32(0))
    var y: List[Int32] = [1, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    var beta = List[Float32](length=1, fill=Float32(log(3.0 / 7.0)))
    var vec = List[Float32](length=6, fill=Float32(0))
    var cov = List[Float32](length=1, fill=Float32(0))
    var sc = List[Float32](length=SC_LOGIT_SCALARS + 1, fill=Float32(0))
    var status = List[Int32](length=1, fill=Int32(9))
    var entry: NativeDescriptorCall = scorecard_ops_host_v1
    var addrs: List[Int] = [_fa(x), _ia(y), _fa(beta), _fa(vec), _fa(cov), _fa(sc), _ia(status)]
    var ints: List[Int] = [10, 0, 1, SC_COV_NONROBUST]
    var floats: List[Float64] = [0.0, 0.05]
    _ = native_descriptor_call(entry, SC_OP_LOGIT, addrs, ints, floats)
    require(Int(status[0]) == 0, "positive definite")
    require(_near(vec[1], 1.0 / sqrt(2.1), 1e-5), "se 1 / sqrt(10 * 0.21)")
    var llf = 3.0 * log(0.3) + 7.0 * log(0.7)
    require(_near(sc[0], llf, 1e-4) and _near(sc[1], llf, 1e-4), "llf = llnull = 3 ln 0.3 + 7 ln 0.7")
    require(_near(sc[5], -2.0 * llf + 2.0, 1e-3), "AIC")
    # the stage behind the solve (x_prep/score_tail.mojo): z = -ln(7/3) sqrt(2.1) = -1.2278513, erfc(1.2278513 / sqrt 2)
    require(_near(vec[3], 0.2195028, 1e-5), "the intercept's two-sided p-value")
    require(sc[3] != sc[3], "no feature: llr has no degree of freedom and no p-value")
    _ = x^
    _ = y^
    _ = beta^
    _ = cov^


def test_scales_and_tails() raises:
    var scale = List[Float32](length=5, fill=Float32(0))
    var dummy_f = List[Float32](length=1, fill=Float32(0))
    var dummy_i = List[Int32](length=1, fill=Int32(0))
    sc_points_scale_unit(0, 1, SC_SCALE_PDO_ODDS, False, False, False, Float32(0), Float32(20), Float32(50),
                         Float32(600), Float32(0), Float32(0), ScF(unsafe_from_address=_fa(dummy_f)),
                         ScI(unsafe_from_address=_ia(dummy_i)), ScF(unsafe_from_address=_fa(dummy_f)),
                         ScF(unsafe_from_address=_fa(scale)))
    var factor = 20.0 / log(2.0)
    require(_near(scale[0], factor, 1e-3) and _near(scale[1], 600.0 - factor * log(50.0), 1e-2), "pdo_odds")
    require(_near(sc_ndtri(Float32(0.975)), 1.959963985, 2e-5), "the normal quantile at 0.975")
    # ks_2samp's asymptotic two-sided p-value is scipy's kstwo.sf(x, n) (oracle-1, 2026-12-05; it was the Kolmogorov
    # limit Q(z)). The first two are scipy 1.18.1's, exact there (Pomeranz; twice Smirnov's sum at x >= 0.5). The other two are
    # the law itself (Marsaglia, Tsang and Wang's matrix in 80-digit arithmetic, 2026-12-24), where scipy answers an
    # approximation: 0.01416832020019071 (2 smirnov) and 0.3226902143914636 (Pelz-Good).
    var kstwo_n: List[Int] = [86, 20, 500, 1000]
    var kstwo_x: List[Float64] = [0.155, 0.6, 0.07, 0.03]
    var kstwo_want: List[Float64] = [0.028591167314677368, 2.0483011649719853e-07, 0.0141683154644339474,
                                     0.3226902464132999]
    var kstwo_tol: List[Float64] = [1e-9, 1e-9, 1e-12, 1e-12]
    for i in range(len(kstwo_n)):  # small-loop(four literal cases)
        var got = dv(sc_kstwo_sf(kstwo_n[i], dw(kstwo_x[i])))
        require(abs(got - kstwo_want[i]) <= kstwo_tol[i] * kstwo_want[i], "kstwo.sf(" + String(kstwo_x[i]) + ", "
                + String(kstwo_n[i]) + ") = " + String(got) + ", expected " + String(kstwo_want[i]))
    # the law's two bodies, Durbin's matrix and the zeros of the scale function, know nothing of each other: at n x = 15.5 they are
    # the same number to 1e-15 (what the second leaves out there), and so are their slopes in x; at n x^2 = 4.5 the second is one less
    # twice Smirnov's tail and the paths that leave on both sides
    var t = dw(15.5)
    for i in range(2):  # small-loop(two sample sizes)
        var size = 100 if i == 0 else 300
        var n = dw(Float64(size))
        var one = dv(_ks_matrix[False](t, size))
        var other = dv(_ks_modes[False](t, n))
        require(abs(one - other) <= 1e-12 * one, "kstwo's lower tail by its two bodies: " + String(one) + ", " + String(other))
        var rise = dv(_ks_matrix[True](t, size))
        var slope = dv(_ks_modes[True](t, n))
        require(abs(rise - slope) <= 1e-11 * rise, "kstwo's density by its two bodies: " + String(rise) + ", " + String(slope))
    var far = 1.0 - dv(_ks_modes[False](dw(67.0), dw(1000.0)))
    var want = dv(sc_kstwo_sf(1000, dw(0.067)))
    require(abs(far - want) <= 1e-10 * want, "kstwo.sf(0.067, 1000) by its two bodies: " + String(far) + ", " + String(want))
    _ = dummy_f^
    _ = dummy_i^


def test_logit_conf_int_level() raises:
    """lane audit-python: conf_int at another level, b -/+ z(1 - alpha / 2) se (statsmodels' normal interval):
    b = (0.5, -1), se = (1, 0.25) at alpha 0.1, z(0.95) = 1.6448536."""
    var beta: List[Float32] = [0.5, -1.0]
    var bse: List[Float32] = [1.0, 0.25]
    var ci = List[Float32](length=4, fill=Float32(0))
    sc_logit_conf_int(2, Float32(0.1), ScF(unsafe_from_address=_fa(beta)), ScF(unsafe_from_address=_fa(bse)),
                      ScF(unsafe_from_address=_fa(ci)))
    var z = 1.6448536
    require(_near(ci[0], 0.5 - z, 2e-5) and _near(ci[1], 0.5 + z, 2e-5), "the first parameter's 90% interval")
    require(_near(ci[2], -1.0 - 0.25 * z, 2e-5) and _near(ci[3], -1.0 + 0.25 * z, 2e-5),
            "the second parameter's 90% interval")
    _ = beta^
    _ = bse^


def _refused(op: Int, na: Int, np: Int, nf: Int) -> Bool:
    var words = List[Int](length=20, fill=1)
    var aa = Int(words.unsafe_ptr())
    try:
        sc_ops_check_spans(op, aa, na, aa, np, aa, nf, aa)
        _ = words^
        return False
    except:
        return True


def test_table_spans() raises:
    require(SC_OPERATION_COUNT == 12, "twelve operations")
    require(not _refused(SC_OP_BIN_FIT, 8, 19, 4), "BIN_FIT's spans")
    require(_refused(SC_OP_BIN_FIT, 8, 15, 4), "BIN_FIT with 15 integers")
    require(not _refused(SC_OP_LOGIT, 7, 4, 2), "LOGIT's spans")
    require(_refused(SC_OPERATION_COUNT, 0, 0, 0), "an unknown operation")
    require(not _refused(SC_OP_IV_SELECT, 3, 5, 0), "IV_SELECT's spans")
    require(not _refused(SC_OP_PADJUST, 2, 6, 0), "PADJUST's spans")
    require(not _refused(SC_OP_MULTITEST, 4, 8, 0), "MULTITEST's spans")


def test_iv_select_order() raises:
    """lane gpu-owed: the selection body (x_prep/scorecard.mojo `sc_iv_rank_unit`): kept in [lo, hi], highest IV
    first, a tie by the lower index; the count unit agrees."""
    var bmax = 2
    var stride = sc_of_stride(bmax)
    var d = 6
    var ivs: List[Float32] = [0.30, 0.01, 0.50, 0.30, 0.90, 0.20]
    var bf = List[Float32](length=d * stride, fill=0.0)
    for j in range(d):
        bf[j * stride + SCF_IV] = ivs[j]
    var bfp = ScF(unsafe_from_address=Int(bf.unsafe_ptr()))
    var order = List[Int32](length=d, fill=-1)
    var op = ScI(unsafe_from_address=Int(order.unsafe_ptr()))
    var cnt = List[Int32](length=1, fill=0)
    var lo = bitcast[DType.uint64](Float64(0.02))
    var hi = bitcast[DType.uint64](Float64(0.6))
    sc_iv_count_unit(d, bmax, bfp, lo, hi, True, ScI(unsafe_from_address=Int(cnt.unsafe_ptr())))
    for j in range(d):
        sc_iv_rank_unit(j, d, bmax, bfp, lo, hi, True, op)
    require(Int(cnt[0]) == 4, "four kept (0.01 below, 0.90 above)")
    require(order[0] == 2 and order[1] == 0 and order[2] == 3 and order[3] == 5, "0.50, then the 0.30 tie by index, then 0.20")
    _ = len(bf)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

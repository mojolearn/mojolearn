# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE LOCATION, SCALE AND SLOPE TESTS (lane w765, 2026-12-23): SciPy 1.18's
`scipy.stats.ttest_ind_from_stats`, `quantile_test`, `median_test`, `brunnermunzel`, `mood`, `ansari`, `linregress`,
`pointbiserialr`, `theilslopes`, `siegelslopes`, `contingency.expected_freq` and `contingency.association`, on the table
"mojolearn.stats.pairs.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside
the summary statistics' table). core/schema/functions/stats_pairs.json and stats_contingency.json describe the public
functions over the operations below.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: ttest_1samp, ttest_ind, ttest_rel,
mannwhitneyu, wilcoxon, pearsonr, spearmanr, kendalltau and chi2_contingency are served; TheilSenRegressor is
scikit-learn's estimator (a spatial median over random subsets, another answer). None of the names above was. The
contingency table is chi2_contingency's own run (x_prep/stats_measures_entry.mojo `_contingency`), called.

THE OPERATIONS: 0 association, 1 ttest_ind_from_stats, 2 quantile_test, 3 median_test, 4 brunnermunzel, 5 mood, 6 ansari,
7 linregress, 8 pointbiserialr, 9 theilslopes, 10 siegelslopes, 11 expected_freq.
THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by that entry's
functions at the same places):
  addresses (SV_FN_ADDRESSES): 0 the first array, or the sample list (as the measures'), 1 the second (0: not given), 3
    axis's sequence (as the measures'); ttest_ind_from_stats' six arrays at 0 .. 5; quantile_test's p at 1 where it is a
    tensor on the device (its dtype word int 71)
  ints (SV_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 20 alternative (0 'two-sided', 1 'less', 2 'greater'), 21 nan_policy, 22 the method (ansari: 0 'auto', 1
    'asymptotic', 2 'exact'; theilslopes: 0 'separate', 1 'joint'; siegelslopes: 0 'hierarchical', 1 'separate';
    association: 0 'cramer', 1 'tschuprow', 2 'pearson'), 23 brunnermunzel's distribution (0 't', 1 'normal') or
    median_test's ties (0 'below', 1 'above', 2 'ignore'), 24 equal_var, 25 keepdims, 27 correction, 28 lambda_'s form,
    29 its name code (as the measures'), 32 axis's sequence count, 34 the third array's rank, 35 .. 42 its extents, then
    the fourth's from 43, the fifth's from 52, the sixth's from 61, 70 .. 75 the dtype words of the arrays at addresses 0 ..
    5 (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SV_FN_FLOATS): 0 lambda_ (as the measures'), 1 quantile_test's q or theilslopes' alpha, 2 quantile_test's p
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object in its order.

NO SEED: nothing here draws. ansari's exact null counts every choice of the first sample's scores, one stage a score.

THE GPU PATH. One x_prep program a call on this library's x_prep transport (median_test's ends in chi2_contingency's
stages over the table it made), every loop over the data in its units. The host reads summed flags and the answers, and of
median_test's k samples their counts.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, dw, dv
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FnResult, FN_F64, FN_I64, fn_array
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.special_d64 import sd_ndtri
from x_prep.axis_plan import _Plan, _aligned, _broadcast, _count, _src_strides
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_UNLESS
from x_prep.stats_lent import StatsLent
from x_prep.order_quantile import ORDER_MEDIAN, ORDER_OMIT_NAN
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_sorted_pairs
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER, SP_ORDER_QUANTILE
from x_prep.stats_ktests import SK_PLACE
from x_prep.stats_ktests_entry import _fill, _group_starts, _nan64, _pool_size, _segments, _sizes_of, _two_fields
from x_prep.stats_measures import SM_FLAG_INT_BELOW, SM_WIDEN
from x_prep.stats_measures_entry import (
    _axis_form, _contingency, _first_array, _flag_word, _fsum_tree, _laid, _lambda_given, _mint, _read_d,
    _sample_count, _samples_of, _second_array, _single_plan, _sorted_lines, _table_stages, _w32, _words, _NP_OMIT,
    _NP_RAISE, _Request, _TABLE_EXPECTED, _TABLE_PHI,
)
from x_prep.stats_pairs import (
    SV_AB_AUTO, SV_AB_START, SV_AB_STEP, SV_ANSARI, SV_ANSARI_EXACT, SV_ANSARI_SUM, SV_BRUNNER, SV_COUNT_MISSING, SV_LINREGRESS, SV_MOOD, SV_MOOD_SUM,
    SV_PAIR_CROSS, SV_PAIR_MASK, SV_PAIR_MEAN, SV_PAIR_REC, SV_PAIR_SUM, SV_PLACEMENTS, SV_PLACE_REC, SV_POINTBISERIAL,
    SV_QUANTILE, SV_RANK_REC, SV_RESIDUAL, SV_SIDES, SV_SIEGEL, SV_SLOPE_PAIRS, SV_SLOPE_ROWS, SV_T_STATS, SV_TABLE,
    SV_THEIL, SV_TIE_SUM,
)
from core.msel_split_words import StResample
from core.seam_split import seam_split_resample_of_handle
from x_prep.stats_nulls import SN_NEAR_END, SN_RANK, SN_VALID, SNN_SUM
from x_prep.stats_nulls_run import NullOf, observed, permuted_tail, sorted_lines64, widened
from x_prep.stats_summary import SU_HIGH, SU_HIGH_OPEN, SUT_SUM
from x_prep.stats_summary_entry import _Reduction, _blocks_of, _paired_plan, _raise_nan, _two_plans

comptime SV_FN_ABI = "mojolearn.stats.pairs.v1"
comptime SV_FN_ASSOCIATION = 0
comptime SV_FN_T_STATS = 1
comptime SV_FN_QUANTILE_TEST = 2
comptime SV_FN_MEDIAN_TEST = 3
comptime SV_FN_BRUNNERMUNZEL = 4
comptime SV_FN_MOOD = 5
comptime SV_FN_ANSARI = 6
comptime SV_FN_LINREGRESS = 7
comptime SV_FN_POINTBISERIALR = 8
comptime SV_FN_THEILSLOPES = 9
comptime SV_FN_SIEGELSLOPES = 10
comptime SV_FN_EXPECTED_FREQ = 11
comptime SV_FN_OPERATION_COUNT = 12
comptime SV_FN_OPERATIONS = "0 association lambda_;1 ttest_ind_from_stats -;2 quantile_test q;3 median_test lambda_;4 brunnermunzel -;5 mood -;6 ansari -;7 linregress -;8 pointbiserialr -;9 theilslopes alpha;10 siegelslopes -;11 expected_freq -"
comptime SV_FN_ADDRESSES = 6
comptime SV_FN_INTS = 76
comptime SV_FN_FLOATS = 3

comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_WORD = 23
comptime _Q_EQUAL_VAR = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_CORRECTION = 27
#: the third array's rank word; the fourth's, fifth's and sixth's 9 words on each
comptime _Q_THIRD = 34
#: the dtype words of the arrays at addresses 0 .. 5
comptime _Q_DTYPES = 70
comptime _F_LEVEL = 1
comptime _F_PROB = 2

#: ansari: the most values the exact null is counted for (the count of choices stays below the largest binary64 number)
#: and the most cells of its table
comptime _AB_VALUES = 1000
comptime _AB_CELLS = 4194304
#: the most slopes a call may sort
comptime _MAX_SLOPES = 268435456


# ---------------------------------------------------------------- shared pieces


def _shape_of(q: FnIntPtr, pl: _Plan) -> List[Int]:
    return pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()


def _fields_of(var names: List[String]) -> FnResult:
    """A result of float64 fields."""
    var dtypes = List[Int](length=len(names), fill=FN_F64)
    return FnResult(names^, dtypes^)


def _all_nan(mut fields: FnResult, count: Int, shape: List[Int], d: Int, result: Int) raises:
    """The first `count` fields NaN for every slice (no value to test, SciPy's too-small rule; no data read)."""
    for k in range(count):  # small-loop(the answer's fields)
        _fill(fields.alloc(k, shape), d, _nan64())
    _mint(result, fields)


def _flags_of(mut prog: EncProgram, rec: Int, count: Int, stride: Int, word: Int) -> Int:
    """A host word above 0 where the integer `word` of some of `count` records (`stride` 64-bit words each) is."""
    var fl = prog.work(count)
    prep_program_stage(prog.program, SV_COUNT_MISSING, count, rec, stride, word, fl)
    return _fsum_tree(prog, fl, count)


def _median_of(mut prog: EncProgram, seg: Int, n: Int, start: Int, d: Int) -> Int:
    """The medians of d sorted lines over their values that are not NaN (numpy's median), d float32 words."""
    var at = prog.work(d)
    prep_program_stage(prog.program, SP_ORDER_QUANTILE, d, seg, n, start, d, 0, ORDER_MEDIAN | ORDER_OMIT_NAN, at)
    return at


# ---------------------------------------------------------------- t tests


def _ttest_from_stats(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.ttest_ind_from_stats(mean1, std1, nobs1, mean2, std2, nobs2, equal_var=True, alternative='two-sided'),
    the six arguments broadcast against each other."""
    var args = List[FnArray]()
    var rank = 0
    for k in range(6):  # small-loop(the six arguments)
        var at = 9 * k if k < 2 else _Q_THIRD + 9 * (k - 2)
        args.append(fn_array(a, q, k, at, -1))
        rank = max(rank, len(args[k].dims))
    var pair = List[List[Int]]()
    for k in range(6):  # small-loop(the six arguments)
        pair.append(_aligned(args[k].dims, rank))
    var shape = List[Int]()
    if rank > 0:
        var none = List[Bool](length=rank, fill=False)
        shape = _broadcast(pair, none, "shape mismatch: objects cannot be broadcast to a single shape")
    var count = _count(shape)
    var fields = _two_fields()
    if count == 0:
        _all_nan(fields, 2, shape, 0, result)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var words = prog.work(12 * count)
    for k in range(6):  # driver-loop: over the six arguments (one gather each, read through their own strides)
        owners.append(a[unsafe_offset=k])
        var xo = enc_input(prog, 2 * args[k].count(), k)
        var strides = _src_strides(args[k].dims, rank)
        var desc: List[Int] = [rank + 1]
        for j in range(rank):  # small-loop(the axes)
            desc.append(shape[j])
        desc.append(2)
        for j in range(rank):  # small-loop(the axes)
            desc.append(0 if pair[k][j] == 1 else 2 * strides[j])
        desc.append(1)
        var dw_ = prog.put_ints(desc)
        prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * count, xo, dw_, words + 2 * count * k)
    var o = prog.alloc(4 * count)
    prep_program_stage(prog.program, SV_T_STATS, count, words, count, q[unsafe_offset=_Q_EQUAL_VAR], q[unsafe_offset=_Q_ALT], o, o + 2 * count)
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o + 2 * count)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- quantile_test, median_test


def _quantile_test(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.quantile_test(x, *, q=0.0, p=0.5, alternative='two-sided', axis=0, keepdims=None): one q and one p for
    every slice; q is compared in float32, as the values are."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var d = pl.d
    var names: List[String] = [String("statistic"), String("statistic_type"), String("pvalue")]
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or pl.n == 0 or f[unsafe_offset=_F_LEVEL] != f[unsafe_offset=_F_LEVEL]:
        _all_nan(fields, 3, shape, d, result)
        return
    var r = _Reduction(a[unsafe_offset=0], 0)
    r.lines(xa.count(), xa.dims, pl)
    var bound = dw(Float64(Float32(f[unsafe_offset=_F_LEVEL])))
    var par: List[D64] = [bound, bound]
    r.put(par^)
    var upto = r.fold(SUT_SUM, SU_HIGH)
    var below = r.fold(SUT_SUM, SU_HIGH | SU_HIGH_OPEN)
    var probw: Int
    if a[unsafe_offset=1] != 0:  # p is a tensor's number on the device, widened there: the program reads it as an input
        r.owners.append(a[unsafe_offset=1])
        probw = enc_input(r.prog, 2, 1)
    else:
        var prob: List[D64] = [dw(f[unsafe_offset=_F_PROB])]
        probw = _words(r.prog, prob)
    var o = r.prog.alloc(6 * d)
    prep_program_stage(r.prog.program, SV_QUANTILE, d, upto, below, r.nb, pl.n, probw, q[unsafe_offset=_Q_ALT], o, o + 2 * d, o + 4 * d)
    for k in range(3):  # small-loop(the answer's fields)
        lent.put(fields, k, shape, o + 2 * d * k)
    var ran = r.run(lent, fields)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _median_test(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.median_test(*samples, ties='below', correction=True, lambda_=1, nan_policy='propagate'): how many values
    of each sample lie above the grand median and below it, and chi2_contingency of that table."""
    var k = _sample_count(a)
    if k < 2:
        raise Error("ValueError: median_test requires two or more samples.")
    var s = _samples_of(a, q, k, False)  # (no axis word: each sample flattened)
    for j in range(k):  # driver-loop: over the samples
        if _count(s.dims[j]) == 0:
            raise Error("ValueError: Sample " + String(j + 1) + " is empty. All samples must contain at least one value.")
        if len(s.dims[j]) != 1:
            raise Error("ValueError: Sample " + String(j + 1) + " has " + String(len(s.dims[j]))
                        + " dimensions. All samples must be one-dimensional sequences.")
    var sizes = _sizes_of(s)
    var n = _pool_size(sizes, "median_test")
    var prog = EncProgram(xprep_r3("work"))
    var pool = prog.work(n)
    var off = 0
    for j in range(k):  # driver-loop: over the samples (one placement each)
        var xo = enc_input(prog, sizes[j], j)
        prep_program_stage(prog.program, SK_PLACE, sizes[j], xo, sizes[j], pool, 1, n, off, 0)
        off += sizes[j]
    var start = prog.work(2)
    var sorted_ = _sorted_lines(prog, pool, n, 1, start)
    var middle = _median_of(prog, sorted_, n, start, 1)
    var o_median = prog.alloc(2)
    prep_program_stage(prog.program, SM_WIDEN, 1, middle, o_median)
    var seg = _segments(sizes, True)
    var nseg = len(seg) // 3
    var segw = prog.put_ints(seg)
    var rec = prog.work(8 * nseg)
    prep_program_stage(prog.program, SV_SIDES, nseg, pool, segw, middle, rec)
    var o = prog.alloc(6 * k)
    var cells = prog.work(2 * k)
    prep_program_stage(prog.program, SV_TABLE, 3 * k, rec, segw, nseg, k, q[unsafe_offset=_Q_WORD], o, cells)
    var table = o
    if lent.lends():
        # (words that stay on the device do not come home, and the refusals below read the counts at o: the answer's own two rows)
        table = prog.alloc(4 * k)
        prep_program_stage(prog.program, SV_TABLE, 2 * k, rec, segw, nseg, k, q[unsafe_offset=_Q_WORD], table, cells)
    var extents: List[Int] = [2, k]
    var at = _table_stages(prog, cells, extents, q[unsafe_offset=_Q_CORRECTION] != 0, _lambda_given(q, f))
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    # the three numbers, NaN where 'propagate' meets a missing value (the counts of them are the table's third row)
    var numbers = prog.alloc(6)
    prep_program_stage(prog.program, FI_BASE + FI_UNLESS, 3, o + 4 * k, 0 if policy == _NP_OMIT else k, numbers, at.o_stat, at.o_p, o_median)
    var names: List[String] = [String("statistic"), String("pvalue"), String("median"), String("table")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    for j in range(3):  # small-loop(the three numbers)
        lent.put(fields, j, scalar, numbers + 2 * j)
    lent.put(fields, 3, extents, table)
    var ran = lent.run(prog, s.addrs, fields)
    var arena = ran.address()
    var median = dv(_read_d(arena, o_median))
    var above = 0
    var below = 0
    var missing = 0
    var empty = -1
    for j in range(k):  # driver-loop: over the samples (the table's columns)
        var up = Int(_read_d(arena, o + 2 * j))
        var down = Int(_read_d(arena, o + 2 * (k + j)))
        above += up
        below += down
        missing += Int(_read_d(arena, o + 2 * (2 * k + j)))
        if up + down == 0 and empty < 0:
            empty = j
    if missing > 0 and policy == _NP_RAISE:
        raise Error("ValueError: The input contains nan values")
    if missing > 0 and policy != _NP_OMIT:
        lent.land(ran)
        fields.drop_last()  # (no table where a NaN propagates: the last field made)
        _ = ran^  # read above
        _ = len(s.addrs)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    if above == 0:
        raise Error("ValueError: All values are below the grand median (" + String(median) + ").")
    if below == 0:
        raise Error("ValueError: All values are above the grand median (" + String(median) + ").")
    if empty >= 0:
        raise Error("ValueError: All values in sample " + String(empty + 1) + " are equal to the grand median ("
                    + String(median) + "), so they are ignored, resulting in an empty sample.")
    # (every row and column of the table counts something now: no expected count is 0)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(s.addrs)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the rank tests of two samples


def _brunnermunzel(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.brunnermunzel(x, y, alternative='two-sided', distribution='t', nan_policy='propagate', *, axis=0,
    keepdims=False)."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var two = _two_plans(a, q, xa.dims, ya.dims, "Array shapes are incompatible for broadcasting.")
    var nx = two.x.n
    var ny = two.y.n
    var d = two.x.d
    var fields = _two_fields()
    var shape = _shape_of(q, two.x)
    if d == 0 or nx == 0 or ny == 0:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [nx, ny]
    _ = _pool_size(sizes, "brunnermunzel")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var normal = q[unsafe_offset=_Q_WORD] != 0
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x = _laid(prog, xo, xa.dims, two.x, True)
    var y = _laid(prog, yo, ya.dims, two.y, True)
    var pairs_x = sp_sorted_pairs(prog, x, -1, nx, d, 0)
    var start_x = _group_starts(prog, x, nx, d, pairs_x)
    var pairs_y = sp_sorted_pairs(prog, y, -1, ny, d, 0)
    var start_y = _group_starts(prog, y, ny, d, pairs_y)
    var nbx = _blocks_of(nx)
    var nby = _blocks_of(ny)
    var rec_x = prog.work(2 * SV_PLACE_REC * d * nbx)
    var rec_y = prog.work(2 * SV_PLACE_REC * d * nby)
    prep_program_stage(prog.program, SV_PLACEMENTS, d * nbx, x, nx, nbx, y, ny, pairs_y, start_y, rec_x)
    prep_program_stage(prog.program, SV_PLACEMENTS, d * nby, y, ny, nby, x, nx, pairs_x, start_x, rec_y)
    var o = prog.alloc(4 * d)
    var fl = prog.work(d)
    prep_program_stage(prog.program, SV_BRUNNER, d, rec_x, nbx, rec_y, nby, nx, ny, 1 if policy == _NP_OMIT else 0,
                       1 if normal else 0, q[unsafe_offset=_Q_ALT], o, o + 2 * d, fl)
    var undefined = _fsum_tree(prog, fl, d)
    var nanx = _flag_word(prog, start_x + 1, 2, nx, d, SM_FLAG_INT_BELOW)
    var nany = _flag_word(prog, start_y + 1, 2, ny, d, SM_FLAG_INT_BELOW)
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o + 2 * d)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _raise_nan(arena, nanx)
        _raise_nan(arena, nany)
    if _w32(arena, undefined) > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, "p-value cannot be estimated with `distribution='t' because degrees "
                      + "of freedom parameter is undefined (0/0). Try using `distribution='normal'")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _ab_exact(mut prog: EncProgram, nx: Int, n: Int, sums: Int, every: Bool, d: Int, null: Int, alt: Int, o_stat: Int,
              o_p: Int):
    """The exact p-values of Ansari and Bradley's statistic. The table: for k = 0 .. nx, the ways to choose k of the scores
    with each sum below `sums` ((nx + 1) x sums binary64 words), one stage a score between two tables. The scores 1, 2, ..,
    2, 1 are taken in the order 1, 1, 2, 2, 3, ..: the first m of them are the scores of m pooled values, so the table
    after m stages is the null of a test that keeps m values, read there by the tests that do (`every`: any m may be some
    test's; else only n is)."""
    var cells = (nx + 1) * sums
    var old = prog.work(2 * cells)
    var new = prog.work(2 * cells)
    prep_program_stage(prog.program, SV_AB_START, cells, old)
    for i in range(n):  # driver-loop: over the scores (one stage each)
        prep_program_stage(prog.program, SV_AB_STEP, cells, old, new, sums, i // 2 + 1)
        var held = old
        old = new
        new = held
        if i + 1 == n or (every and i > 0):
            prep_program_stage(prog.program, SV_ANSARI_EXACT, d, null, i + 1, old, sums, alt, o_stat, o_p)


def _rank_test(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.mood(x, y, axis=0, alternative='two-sided', *, nan_policy='propagate', keepdims=False) and ansari(x, y,
    alternative='two-sided', *, axis=0, method='auto', nan_policy='propagate', keepdims=False): one pass over the pooled
    ranks of each test and a finish."""
    var ansari = operation == SV_FN_ANSARI
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var two = _two_plans(a, q, xa.dims, ya.dims, "Array shapes are incompatible for broadcasting.")
    var nx = two.x.n
    var ny = two.y.n
    var n = nx + ny
    var d = two.x.d
    var fields = _two_fields()
    var shape = _shape_of(q, two.x)
    if d == 0 or nx == 0 or ny == 0:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [nx, ny]
    _ = _pool_size(sizes, "ansari" if ansari else "mood")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = 1 if policy == _NP_OMIT else 0
    # ansari's method word: -1 'auto', -2 'asymptotic', -3 'exact', else a PermutationMethod's handle (lane w810)
    var handle = max(q[unsafe_offset=_Q_METHOD], 0) if ansari else 0
    # the exact null: always, or where both samples (of what 'omit' leaves) are small and nothing ties
    var exact = 0
    var sums = 1
    var most_x = nx
    var most = n
    if ansari and handle == 0:
        var method = -1 - q[unsafe_offset=_Q_METHOD]
        if method == 2:
            exact = 2
        elif method == 0 and (omit != 0 or (nx < SV_AB_AUTO and ny < SV_AB_AUTO)):
            exact = 1
            most_x = min(nx, SV_AB_AUTO - 1)
            most = most_x + min(ny, SV_AB_AUTO - 1)
        if exact != 0:
            # one past the largest sum: the most_x scores of the middle
            for i in range(min(most_x, _AB_VALUES)):  # small-loop(the scores from the middle out)
                sums += (most + 1) // 2 - i // 2 if (most & 1) == 0 else (most + 1) // 2 - (i + 1) // 2
            if most > _AB_VALUES or (most_x + 1) * sums > _AB_CELLS:
                raise Error("ValueError: ansari: method='exact' counts at most " + String(_AB_VALUES) + " values and "
                            + String(_AB_CELLS) + " table cells, got " + String(n) + " values; use method='asymptotic'")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x = _laid(prog, xo, xa.dims, two.x, True)
    var y = _laid(prog, yo, ya.dims, two.y, True)
    var pool = prog.work(d * n)
    prep_program_stage(prog.program, SK_PLACE, d * nx, x, nx, pool, 1, n, 0, 0)
    prep_program_stage(prog.program, SK_PLACE, d * ny, y, ny, pool, 1, n, nx, 0)
    var pairs = sp_sorted_pairs(prog, pool, -1, n, d, 0)
    var start = _group_starts(prog, pool, n, d, pairs)
    var nb = _blocks_of(n)
    var rec = prog.work(2 * SV_RANK_REC * d * nb)
    prep_program_stage(prog.program, SV_ANSARI_SUM if ansari else SV_MOOD_SUM, d * nb, pool, n, pairs, start, nx, nb, rec)
    var o = prog.alloc(4 * d)
    if ansari:
        var null = prog.work(4 * d)
        prep_program_stage(prog.program, SV_ANSARI, d, rec, nb, n, omit, q[unsafe_offset=_Q_ALT], exact, o, o + 2 * d, null)
        if exact != 0:
            _ab_exact(prog, most_x, most, sums, omit != 0, d, null, q[unsafe_offset=_Q_ALT], o, o + 2 * d)
    else:
        prep_program_stage(prog.program, SV_MOOD, d, rec, nb, n, omit, q[unsafe_offset=_Q_ALT], o, o + 2 * d)
    var o_p = o + 2 * d
    if handle != 0:
        # (lane w810) the p-value over the splits of the pool: AB is the smaller where the first sample's scale is the larger, so
        # 'greater' asks for the null at or below it, as SciPy turns the alternative
        var rs: StResample = seam_split_resample_of_handle(handle, False, "ansari")
        var wide = widened(prog, pool, d * n)
        var valid = prog.work(2 * d)
        var ordered = sorted_lines64(prog, wide, n, d)
        prep_program_stage(prog.program, SN_VALID, d, ordered, n, 0, valid, -1)
        var ranks = prog.work(2 * d * n)
        prep_program_stage(prog.program, SN_RANK, d * n, wide, ordered, n, valid, ranks)
        var scores = prog.work(2 * d * n)
        prep_program_stage(prog.program, SN_NEAR_END, d * n, ranks, n, scores)
        var w = NullOf(SNN_SUM, scores, 0, n, nx, d, 0, 0, 0, 0)
        var stat = observed(prog, w, -1)
        var turned = 1 if q[unsafe_offset=_Q_ALT] == 2 else (2 if q[unsafe_offset=_Q_ALT] == 1 else 0)
        o_p = permuted_tail(prog, w, stat, turned, rs, False, "ansari").pvalue
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o_p)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _raise_nan(arena, nanw)
    if handle != 0 and omit != 0 and _w32(arena, nanw) != Float32(0):
        raise Error("ValueError: ansari: a PermutationMethod splits samples of one size for every slice: leave the NaNs out of x and y "
                    + "before the call")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- linregress, pointbiserialr


def _regressions(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.linregress(x, y, alternative='two-sided', *, axis=0, nan_policy='propagate', keepdims=False) and
    pointbiserialr(x, y, *, axis=0, nan_policy='propagate', keepdims=False): the sums about the means of the pairs."""
    var line = operation == SV_FN_LINREGRESS
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, ya.dims)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("statistic"), String("pvalue")]
    if line:
        names = [String("slope"), String("intercept"), String("rvalue"), String("pvalue"), String("stderr"),
                 String("intercept_stderr")]
    var count = len(names)
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or n == 0:
        _all_nan(fields, count, shape, d, result)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = 1 if policy == _NP_OMIT else 0
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x = _laid(prog, xo, xa.dims, pl, True)
    var y = _laid(prog, yo, ya.dims, pl, True)
    var nb = _blocks_of(n)
    var rec = prog.work(2 * SV_PAIR_REC * d * nb)
    prep_program_stage(prog.program, SV_PAIR_SUM, d * nb, x, y, n, nb, rec, 0)
    var means = prog.work(4 * d)
    prep_program_stage(prog.program, SV_PAIR_MEAN, d, rec, nb, means)
    var cross = prog.work(2 * SV_PAIR_REC * d * nb)
    prep_program_stage(prog.program, SV_PAIR_CROSS, d * nb, x, y, n, nb, cross, means)
    var o = prog.alloc(2 * count * d)
    if line:
        prep_program_stage(prog.program, SV_LINREGRESS, d, cross, nb, means, omit, q[unsafe_offset=_Q_ALT], o, o + 2 * d, o + 4 * d,
                           o + 6 * d, o + 8 * d, o + 10 * d)
    else:
        prep_program_stage(prog.program, SV_POINTBISERIAL, d, cross, nb, omit, o, o + 2 * d)
    var nanw = _flags_of(prog, rec, d * nb, SV_PAIR_REC, 1) if policy == _NP_RAISE else -1
    for k in range(count):  # small-loop(the answer's fields)
        lent.put(fields, k, shape, o + 2 * d * k)
    var ran = lent.run(prog, owners, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- theilslopes, siegelslopes


def _slopes(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.theilslopes(y, x=None, alpha=0.95, method='separate', *, axis=None, nan_policy='propagate',
    keepdims=False): the median of the slopes of all pairs of points, its interval, and the intercept; siegelslopes(y,
    x=None, method='hierarchical', *, axis=None, ...): the median over the points of the median slope to the others."""
    var theil = operation == SV_FN_THEILSLOPES
    var ya = _first_array(a, q)
    var xa = _second_array(a, q)
    var given = xa.given()
    var pl = _paired_plan(a, q, ya.dims, xa.dims) if given else _single_plan(a, q, ya.dims)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("slope"), String("intercept")]
    if theil:
        names.append(String("low_slope"))
        names.append(String("high_slope"))
    var count = len(names)
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or n < 2:
        _all_nan(fields, count, shape, d, result)
        return
    var width = n * (n - 1) // 2 if theil else n * n
    if n > 23170 or d * width > _MAX_SLOPES:
        raise Error("ValueError: " + String("theilslopes" if theil else "siegelslopes") + ": at most "
                    + String(_MAX_SLOPES) + " slopes are sorted in one call; " + String(n) + " points a line and "
                    + String(d) + " lines have " + String(d * width))
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = 1 if policy == _NP_OMIT else 0
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var yo = enc_input(prog, ya.count(), 0)
    var y0 = _laid(prog, yo, ya.dims, pl, True)
    var x0 = y0
    if given:
        owners.append(a[unsafe_offset=1])
        var xo = enc_input(prog, xa.count(), 1)
        x0 = _laid(prog, xo, xa.dims, pl, True)
    var x = prog.work(d * n)
    var y = prog.work(d * n)
    prep_program_stage(prog.program, SV_PAIR_MASK, d * n, x0, y0, n, x, y, 0 if given else 1)
    var start_x = prog.work(2 * d)
    var sorted_x = _sorted_lines(prog, x, n, d, start_x)
    var slope: Int
    var level: Int
    var start = prog.work(2 * d)
    var o = prog.alloc(2 * count * d)
    var method = q[unsafe_offset=_Q_METHOD]
    if theil:
        var raw_ = prog.work(d * width)
        prep_program_stage(prog.program, SV_SLOPE_PAIRS, d * width, x, y, n, width, raw_)
        var seg = _sorted_lines(prog, raw_, width, d, start)
        slope = _median_of(prog, seg, width, start, d)
        var start_y = prog.work(2 * d)
        var sorted_y = _sorted_lines(prog, y, n, d, start_y)
        var middle_x = -1
        if method == 1:
            level = _residual_median(prog, x, y, n, d, slope)
        else:
            level = _median_of(prog, sorted_y, n, start_y, d)
            middle_x = _median_of(prog, sorted_x, n, start_x, d)
        var nb = _blocks_of(n)
        var ties_x = prog.work(2 * d * nb)
        var ties_y = prog.work(2 * d * nb)
        prep_program_stage(prog.program, SV_TIE_SUM, d * nb, sorted_x, n, start_x, nb, ties_x)
        prep_program_stage(prog.program, SV_TIE_SUM, d * nb, sorted_y, n, start_y, nb, ties_y)
        var alpha = f[unsafe_offset=_F_LEVEL]
        if alpha > 0.5:
            alpha = 1.0 - alpha
        var z: List[D64] = [sd_ndtri(dw(alpha / 2.0))]
        var zw = _words(prog, z)
        prep_program_stage(prog.program, SV_THEIL, d, seg, d, start, n, start_x, ties_x, ties_y, nb, zw, slope, level,
                           middle_x, o, omit)
    else:
        slope = _repeated_median(prog, x, y, n, d, False)
        if method == 1:
            level = _repeated_median(prog, x, y, n, d, True)
        else:
            level = _residual_median(prog, x, y, n, d, slope)
        prep_program_stage(prog.program, SV_SIEGEL, d, slope, level, start_x, n, omit, o, o + 2 * d)
    var nanw = _flag_word(prog, start_x + 1, 2, n, d, SM_FLAG_INT_BELOW)
    for k in range(count):  # small-loop(the answer's fields)
        lent.put(fields, k, shape, o + 2 * d * k)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _residual_median(mut prog: EncProgram, x: Int, y: Int, n: Int, d: Int, slope: Int) -> Int:
    """Each line's median of y - slope x, d float32 words."""
    var rest = prog.work(d * n)
    prep_program_stage(prog.program, SV_RESIDUAL, d * n, x, y, n, slope, rest)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, rest, n, d, start)
    return _median_of(prog, seg, n, start, d)


def _repeated_median(mut prog: EncProgram, x: Int, y: Int, n: Int, d: Int, intercepts: Bool) -> Int:
    """Siegel's repeated median: for each point the median over the others of the slope (or the intercept) of the line
    through both, then the median over the points, d float32 words."""
    var rows = prog.work(d * n * n)
    prep_program_stage(prog.program, SV_SLOPE_ROWS, d * n * n, x, y, n, rows, 1 if intercepts else 0)
    var start = prog.work(2 * d * n)
    var seg = _sorted_lines(prog, rows, n, d * n, start)
    var inner = _median_of(prog, seg, n, start, d * n)
    var start2 = prog.work(2 * d)
    var seg2 = _sorted_lines(prog, inner, n, d, start2)
    return _median_of(prog, seg2, n, start2, d)


# ---------------------------------------------------------------- contingency tables


def _expected_freq(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.contingency.expected_freq(observed): chi2_contingency's expected counts, without its refusals."""
    var oa = _first_array(a, q)
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    var c = _contingency(lent, fields, a[unsafe_offset=0], oa.dims, False, 1.0, _TABLE_EXPECTED, False)
    _ = c^
    _mint(result, fields)


def _association(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.contingency.association(observed, method='cramer', correction=False, lambda_=None): from chi2_contingency's
    statistic over the total, by the program's last stage (x_prep/stats_finish.mojo `fi_phi_unit`)."""
    var oa = _first_array(a, q)
    if len(oa.dims) != 2:
        raise Error("ValueError: method only accepts 2d arrays")
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    var c = _contingency(lent, fields, a[unsafe_offset=0], oa.dims, q[unsafe_offset=_Q_CORRECTION] != 0, _lambda_given(q, f),
                         _TABLE_PHI + q[unsafe_offset=_Q_METHOD])
    _ = c^
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_pairs_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.pairs.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SV_FN_ADDRESSES or np != SV_FN_INTS or nf != SV_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats pairs entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var f = r.f
        var lent = StatsLent()
        if operation == SV_FN_MEDIAN_TEST:
            lent.samples(r.a, SV_FN_ADDRESSES, 0)
        else:
            var stats = operation == SV_FN_T_STATS
            for k in range(6 if stats else 2):  # small-loop(the call's arrays)
                lent.array(r.a, q, SV_FN_ADDRESSES, k, 9 * k if k < 2 else _Q_THIRD + 9 * (k - 2), _Q_DTYPES + k,
                           stats or (k == 1 and operation == SV_FN_QUANTILE_TEST))  # (quantile_test's p: a number, read as binary64)
        var a = lent.words(r.a)
        if operation == SV_FN_T_STATS:
            _ttest_from_stats(lent, a, q, result)
        elif operation == SV_FN_QUANTILE_TEST:
            _quantile_test(lent, a, q, f, result)
        elif operation == SV_FN_MEDIAN_TEST:
            _median_test(lent, a, q, f, result)
        elif operation == SV_FN_BRUNNERMUNZEL:
            _brunnermunzel(lent, a, q, result)
        elif operation == SV_FN_MOOD or operation == SV_FN_ANSARI:
            _rank_test(lent, operation, a, q, result)
        elif operation == SV_FN_LINREGRESS or operation == SV_FN_POINTBISERIALR:
            _regressions(lent, operation, a, q, result)
        elif operation == SV_FN_THEILSLOPES or operation == SV_FN_SIEGELSLOPES:
            _slopes(lent, operation, a, q, f, result)
        elif operation == SV_FN_EXPECTED_FREQ:
            _expected_freq(lent, a, q, result)
        elif operation == SV_FN_ASSOCIATION:
            _association(lent, a, q, f, result)
        else:
            raise Error("RuntimeError: unknown stats pairs function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

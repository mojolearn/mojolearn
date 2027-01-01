# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE K-SAMPLE, GOODNESS-OF-FIT, NORMALITY AND EXACT TESTS (lane w731, 2026-12-23): SciPy 1.18's
`scipy.stats.kruskal`, `friedmanchisquare`, `alexandergovern`, `levene`, `bartlett`, `fligner`, `ks_1samp`, `kstest`,
`shapiro`, `normaltest`, `jarque_bera`, `anderson`, `fisher_exact`, `barnard_exact`, `boschloo_exact` and `binomtest`
(with BinomTestResult.proportion_ci as `binomtest_proportion_ci`, the form of `ttest_confidence_interval`), on the table
"mojolearn.stats.ktests.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside
the measures' table). core/schema/functions/stats_tests.json describes the public functions over the operations below.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: mannwhitneyu,
wilcoxon, ranksums, ttest_*, f_oneway, spearmanr, kendalltau, ks_2samp and chi2_contingency are served; none of the
names above was, and no family computed one internally. The bodies they share with what is served are listed in
x_prep/stats_ktests.mojo and x_prep/stats_exact.mojo; the request's arrays, axes, plans and column stages are
x_prep/stats_measures_entry.mojo's functions, called, not copied.

THE OPERATIONS: 0 kruskal, 1 friedmanchisquare, 2 alexandergovern, 3 levene, 4 bartlett, 5 fligner, 6 ks_1samp, 7 kstest,
8 shapiro, 9 normaltest, 10 jarque_bera, 11 anderson, 12 fisher_exact, 13 barnard_exact, 14 boschloo_exact,
15 binomtest, 16 binomtest_proportion_ci, 17 skewtest, 18 kurtosistest (normaltest's unit answering one of its two
z-scores).
THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by that entry's
functions at the same places):
  addresses (SK_FN_ADDRESSES): 0 the first array, or the sample list (as the measures'), 1 the second array
    (the binomial functions' n) or kstest's second sample (float64 elements), 2 the reference distribution's args
    (float64 elements) or binomtest's p (0: 1/2), 3 axis's sequence (as the measures'), 4 the column's scorecard
    operations entry (the route row's companion: ks_2samp's own table, which kstest's two-sample form calls)
  ints (SK_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 20 alternative (0 'two-sided', 1 'less', 2 'greater'), 21 nan_policy, 22 the method (ks: 0 'auto',
    1 'exact', 2 'approx', 3 'asymp'; proportion_ci: 0 'exact', 1 'wilson', 2 'wilsoncc'), 23 the centre (0 'median',
    1 'mean', 2 'trimmed') or the reference distribution (ks: core/special_tails_eval.mojo ST_NORM ..; anderson: AD_*, 4
    the Gumbel of the smallest value, 5 the three-parameter Weibull), 24 the args' count, 25 keepdims, 26
    barnard_exact's pooled, 27 the grid points n, 28 kstest's
    cdf form (1 a name, 2 a sample), 29 that sample's count, 30 fisher_exact's method (a SPLIT state handle, 0 none), 31 fisher_exact's alternative given, 32
    axis's sequence count, 33 the rank of binomtest's p, 34 .. 41 its extents, 42 .. 44 the dtype words of the first array, the
    second and p (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SK_FN_FLOATS): 0 proportiontocut, 1 confidence_level
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object in its order.

DETERMINISM. Nothing here draws from entropy. fisher_exact's r x c p-value (SciPy: 9999 random tables of an unseeded
generator) uses the fixed seed of core/seed_none.mojo's sampler group when no method or a method with no rng is given,
and the rng of a given `MonteCarloMethod` / `PermutationMethod`; a PermutationMethod whose n_resamples reaches the N!
orderings of the table's observations draws nothing (every table is enumerated, SciPy's exact test). Barnard's and
Boschloo's maximum is a fixed grid and a fixed refinement; the Weibull fit a fixed number of rounds.

THE GPU PATH. One x_prep program a call on this library's x_prep transport (fn_select_plan), every loop over the data in
its units. The host reads the summed refusal flags and the answers; for the 2 x 2 tests it also forms the observed
table's own statistic from its four counts and picks the smaller of Boschloo's two one-sided p-values: a few scalars, by
the units' own functions over binary64 words (the same words on every column).

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.nan_canon import nan_f64 as _nan64
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dw, dv, dadd, dmul, ddiv, dsub, dsqrt, dexp, dfrom_int, dto_int, dfloor, dmin, dlt,
)
from core.discrete_d64 import DISC_HYPERGEOM, disc_tail
from core.env_switches import xprep_r3
from core.fn_entry_kit import (
    FnF64Ptr, FnIntPtr, FnResult, FN_F64, FN_I64, fn_array, fn_lent, fn_numbers, fn_table_call,
)
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_COUNTS, FI_DRAWN, FI_MARGINS, FI_WHOLE
from x_prep.stats_lent import StatsLent
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.msel_split_words import StResample
from core.seam_split import seam_split_resample_of_handle
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.special_tails_entry import cont_shape_count
from x_prep.stats_nulls_run import Law, simulated_fit_tail
from core.law_codes import ST_DIST_ROOM
from core.law_kinds import dist_discrete
from core.tails_d64 import _q as _quotient, D_TAIL_LESS, D_TAIL_GREATER
from x_prep.axis_plan import _Plan, _aligned, _broadcast, _count, _src_strides
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.order_quantile import ORDER_MEDIAN, ORDER_OMIT_NAN
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_sorted_pairs
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_GROUP_START, SP_ORDER_QUANTILE
from x_prep.scorecard import SC_KS_AUTO, SC_KS_EXACT, SC_KS_ASYMP, SC_KS_OI, SC_KS_OF
from x_prep.scorecard_table import KsLentSamples, KsTwoSample, SC_OP_KS, ks_sample, ks_there, ks_two_sample_plan
from x_prep.stats_exact import sx_wald
from x_prep.stats_ktests import (
    SK_PLACE, SK_ABSDEV, SK_RANKS, SK_RANKS_ROW, SK_KRUSKAL, SK_FRIEDMAN, SK_TRIM, SK_TRIM_FIN, SK_SCORES, SK_FLIGNER,
    SK_BARTLETT, SK_ALEXGOV, SK_SHAPIRO, SK_SHAPIRO_FIN, SK_NORMALTEST, SK_JARQUE, SK_DIST, SK_DIST_KS, SK_KS_FIN,
    SK_AD_MOMENTS, SK_AD_START, SK_AD_GUMBEL, SK_AD_GUMBEL_STEP, SK_AD_LOGISTIC, SK_AD_LOGISTIC_STEP, SK_AD_SUM,
    SK_AD_FIN, SK_FISHER, SK_RXC, SK_RXC_COUNT, SK_BARNARD, SK_BOSCHLOO, SK_NUISANCE, SK_FOLD, SK_BINOMTEST,
    SK_BINOM_CI, SK_BLOCK, SK_REC, SK_SW_REC, SK_KS_REC, SK_AD_REC, SK_AD_STATE, AD_NORM, AD_EXPON, AD_LOGISTIC,
    AD_GUMBEL, AD_WEIBULL, KS_EXACT, KS_APPROX, KS_ASYMP, SK_WB_SUMS, SK_WB_STEP, SK_WB_NARROW, SK_WB_AD_SUM,
    SK_WB_GRID, SK_WB_PT, SK_WB_REC, sk_round_even,
)
from x_prep.stats_measures import (
    SM_ANOVA, SM_CS_MEAN, SM_CS_ROWS, SM_FIN_F, SM_FLAG_FLOAT_BELOW, SM_FLAG_INT_BELOW, SM_I64_FOLD, SM_M34, SM_M34_FIN,
)
from x_prep.stats_measures_entry import (
    _Samples, _axis_form, _axis_words, _blocks, _col_stats, _copy_words, _first_array, _flag_word, _fsum_tree,
    _laid, _mint, _read_d, _refuse_if, _sample_columns, _sample_count, _samples_of, _second_array,
    _single_plan, _sorted_lines, _words, _AXIS_NONE, _NP_OMIT, _NP_RAISE, _Request,
)

comptime SK_FN_ABI = "mojolearn.stats.ktests.v1"
comptime SK_FN_KRUSKAL = 0
comptime SK_FN_FRIEDMAN = 1
comptime SK_FN_ALEXANDERGOVERN = 2
comptime SK_FN_LEVENE = 3
comptime SK_FN_BARTLETT = 4
comptime SK_FN_FLIGNER = 5
comptime SK_FN_KS_1SAMP = 6
comptime SK_FN_KSTEST = 7
comptime SK_FN_SHAPIRO = 8
comptime SK_FN_NORMALTEST = 9
comptime SK_FN_JARQUE_BERA = 10
comptime SK_FN_ANDERSON = 11
comptime SK_FN_FISHER_EXACT = 12
comptime SK_FN_BARNARD_EXACT = 13
comptime SK_FN_BOSCHLOO_EXACT = 14
comptime SK_FN_BINOMTEST = 15
comptime SK_FN_PROPORTION_CI = 16
comptime SK_FN_SKEWTEST = 17
comptime SK_FN_KURTOSISTEST = 18
comptime SK_FN_OPERATION_COUNT = 19
comptime SK_FN_OPERATIONS = "0 kruskal -;1 friedmanchisquare -;2 alexandergovern -;3 levene proportiontocut;4 bartlett -;5 fligner proportiontocut;6 ks_1samp -;7 kstest -;8 shapiro -;9 normaltest -;10 jarque_bera -;11 anderson -;12 fisher_exact -;13 barnard_exact -;14 boschloo_exact -;15 binomtest -;16 binomtest_proportion_ci confidence_level;17 skewtest -;18 kurtosistest -"
comptime SK_FN_ADDRESSES = 5
comptime SK_FN_INTS = 45
comptime SK_FN_FLOATS = 2

comptime _A_SECOND = 1
comptime _A_ARGS = 2
#: (binomtest) its p
comptime _A_P = 2
#: the scorecard operations entry's address slot (metricsfn/function_rows_f2a.mojo fills it)
comptime SK_FN_TABLE_SLOT = 4
comptime _Q_FIRST_RANK = 0
comptime _Q_SECOND_RANK = 9
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_CODE = 23
comptime _Q_ARGS_COUNT = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_POOLED = 26
comptime _Q_POINTS = 27
comptime _Q_CDF_FORM = 28
comptime _Q_RESAMPLE = 30
comptime _Q_ALT_GIVEN = 31
comptime _Q_P_RANK = 33
comptime _Q_FIRST_DTYPE = 42
comptime _Q_SECOND_DTYPE = 43
comptime _Q_P_DTYPE = 44
comptime _F_CUT = 0
comptime _F_LEVEL = 1

comptime _CENTRE_MEDIAN = 0
comptime _CENTRE_MEAN = 1
#: anderson's code of the Gumbel of the smallest value (the largest value's, over the data with their signs changed)
comptime _AD_GUMBEL_L = 4
#: rounds of the two iterative fits: Newton doubles the digits a round, and a bisection where it leaves the bracket
#: halves it; the last rounds of either move nothing
comptime _GUMBEL_ROUNDS = 40
comptime _LOGISTIC_ROUNDS = 30
#: the Weibull fit: how often the 64 gaps are laid again between two neighbours (each 63 times closer: after seven a
#: relative 1e-13), and the shape's Newton steps at the first gaps (a moment guess) and at the next (their neighbours')
comptime _WEIBULL_NARROWINGS = 7
comptime _WEIBULL_FIRST = 20
comptime _WEIBULL_NEXT = 5
#: the values of one test the exact rank integers take (stats_ktests.mojo's two-word sums stay below 2^53 in each)
comptime _MAX_POOL = 268435456
comptime _POOL_WHY = " (2 GB of float64: the exact sums of ranks and the program's 32-bit word numbers end there)"
#: the largest count a table cell may hold (exact in float64)
comptime _MAX_COUNT = 9007199254740992.0
#: the rows of the 2 x 2 tests' unconditional sums, and the grid points of their maximum
comptime _MAX_UNITS = 1073741823
comptime _TABLES = 9999
#: the indices one enumeration of r x c tables walks (their column sums and masses are arena words)
comptime _MAX_TABLES = 4194304
comptime _COUNT_CHUNK = 1024
comptime _MAX_W = 64

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


# ---------------------------------------------------------------- shared pieces


def _two_fields() -> FnResult:
    var names: List[String] = [String("statistic"), String("pvalue")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    return FnResult(names^, dtypes^)


def _fill(address: Int, count: Int, value: Float64):
    """A constant answer (no data read): slices of no value, SciPy's too-small NaN."""
    var at = _F64P(unsafe_from_address=address)
    for i in range(count):  # driver-loop: over the answer's words (a constant)
        at[unsafe_offset=i] = value


def _segments(sizes: List[Int], pooled: Bool) -> List[Int]:
    """The segment table (stats_ktests.mojo THE LAYOUT): each sample cut into runs of SK_BLOCK positions, `pooled`
    positions counted from the first sample's start, else from each sample's own."""
    var seg = List[Int]()
    var off = 0
    for j in range(len(sizes)):  # driver-loop: over the samples
        var i = 0
        while i < sizes[j]:  # driver-loop: over the sample's segments (sizes only)
            var end = min(i + SK_BLOCK, sizes[j])
            seg.append(j)
            seg.append(off + i)
            seg.append(off + end)
            i = end
        if pooled:
            off += sizes[j]
    return seg^


def _group_starts(mut prog: EncProgram, key: Int, w: Int, lines: Int, pairs: Int) -> Int:
    """START of `lines` lines of w values (word 2 b + 1: the values of line b that are not NaN)."""
    var start = prog.work(2 * lines)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * lines, key, -1, w, 1, start, pairs)
    return start


def _run2(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], policy: Int, nanw: Int, mut fields: FnResult, shape: List[Int],
          o_stat: Int, o_p: Int, result: Int) raises:
    """The program's run, 'raise', and the two answers of the tests, `shape` of them."""
    lent.put(fields, 0, shape, o_stat)
    lent.put(fields, 1, shape, o_p)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _sizes_of(s: _Samples) -> List[Int]:
    var sizes = List[Int](capacity=len(s.plans))
    for j in range(len(s.plans)):  # small-loop(the samples)
        sizes.append(s.plans[j].n)
    return sizes^


def _no_values(s: _Samples, sizes: List[Int], result: Int) raises -> Bool:
    """No test to run (d = 0) or a sample without a value (every answer NaN, SciPy's too-small rule): answered here."""
    var empty = s.d == 0
    for j in range(len(sizes)):  # small-loop(the samples)
        if sizes[j] == 0:
            empty = True
    if not empty:
        return False
    var fields = _two_fields()
    _fill(fields.alloc(0, s.shape), s.d, _nan64())
    _fill(fields.alloc(1, s.shape), s.d, _nan64())
    _mint(result, fields)
    return True


def _pool_size(sizes: List[Int], who: String) raises -> Int:
    var total = 0
    for j in range(len(sizes)):  # small-loop(the samples)
        total += sizes[j]
    if total > _MAX_POOL:
        raise Error("ValueError: " + who + ": at most " + String(_MAX_POOL) + " values a test are ranked, got "
                    + String(total) + _POOL_WHY)
    return total


# ---------------------------------------------------------------- kruskal, friedmanchisquare


def _kruskal(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.kruskal(*samples, nan_policy='propagate', axis=0, keepdims=False)."""
    var k = _sample_count(a)
    if k < 2:
        raise Error("ValueError: Need at least two groups in stats.kruskal()")
    var s = _samples_of(a, q, k, False)
    var sizes = _sizes_of(s)
    if _no_values(s, sizes, result):
        return
    var n = _pool_size(sizes, "kruskal")
    var d = s.d
    var prog = EncProgram(xprep_r3("work"))
    var pool = prog.work(d * n)
    var off = 0
    for j in range(k):  # driver-loop: over the samples (one placement each)
        var xo = enc_input(prog, _count(s.dims[j]), j)
        var lines = _laid(prog, xo, s.srcs[j], s.plans[j], True)
        prep_program_stage(prog.program, SK_PLACE, d * sizes[j], lines, sizes[j], pool, 1, n, off, 0)
        off += sizes[j]
    var pairs = sp_sorted_pairs(prog, pool, -1, n, d, 0)
    var start = _group_starts(prog, pool, n, d, pairs)
    var seg = _segments(sizes, True)
    var nseg = len(seg) // 3
    var segw = prog.put_ints(seg)
    var rec = prog.work(2 * SK_REC * d * nseg)
    prep_program_stage(prog.program, SK_RANKS, d * nseg, pool, n, pairs, segw, nseg, rec, 0, start)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    prep_program_stage(prog.program, SK_KRUSKAL, d, rec, segw, nseg, start, n, k, 1 if policy == _NP_OMIT else 0, o_stat,
                       o_p)
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    var fields = _two_fields()
    _run2(lent, prog, s.addrs, policy, nanw, fields, s.shape, o_stat, o_p, result)


def _friedman(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.friedmanchisquare(*samples, axis=0, nan_policy='propagate', keepdims=False)."""
    var k = _sample_count(a)
    if k < 3:
        raise Error("ValueError: At least 3 samples must be given for Friedman test, got " + String(k) + ".")
    var s = _samples_of(a, q, k, True)
    var sizes = _sizes_of(s)
    if _no_values(s, sizes, result):
        return
    var n = sizes[0]
    _ = _pool_size(sizes, "friedmanchisquare")
    var d = s.d
    var rows = d * n
    var prog = EncProgram(xprep_r3("work"))
    # the d n rows of k values, one a sample: the sort's lines
    var pool = prog.work(rows * k)
    for j in range(k):  # driver-loop: over the samples (one placement each)
        var xo = enc_input(prog, _count(s.dims[j]), j)
        var lines = _laid(prog, xo, s.srcs[j], s.plans[j], True)
        prep_program_stage(prog.program, SK_PLACE, rows, lines, n, pool, k, n * k, j, 0)
    var pairs = sp_sorted_pairs(prog, pool, -1, k, rows, 0)
    var start = _group_starts(prog, pool, k, rows, pairs)
    var seg = _segments(sizes, False)
    var nseg = len(seg) // 3
    var segw = prog.put_ints(seg)
    var rec = prog.work(2 * SK_REC * d * nseg)
    prep_program_stage(prog.program, SK_RANKS_ROW, d * nseg, pool, k, pairs, segw, nseg, rec, n, start)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    prep_program_stage(prog.program, SK_FRIEDMAN, d, rec, segw, nseg, n, k, 1 if policy == _NP_OMIT else 0, o_stat, o_p)
    var nanw = _flag_word(prog, start + 1, 2, k, rows, SM_FLAG_INT_BELOW)
    var fields = _two_fields()
    _run2(lent, prog, s.addrs, policy, nanw, fields, s.shape, o_stat, o_p, result)


# ---------------------------------------------------------------- alexandergovern, bartlett, levene, fligner


def _by_columns(mut lent: StatsLent, kind: Int, a: FnIntPtr, q: FnIntPtr, k: Int, result: Int) raises:
    """scipy.stats.alexandergovern and bartlett(*samples, axis=0, nan_policy='propagate', keepdims=False): SK_ALEXGOV or
    SK_BARTLETT over the samples' column statistics (f_oneway's stages)."""
    var s = _samples_of(a, q, k, False)
    var sizes = _sizes_of(s)
    if _no_values(s, sizes, result):
        return
    var d = s.d
    var prog = EncProgram(xprep_r3("work"))
    var cs = prog.alloc(k * SM_CS_ROWS * d)
    var tab = List[Int](capacity=3 * k)
    var nanf = prog.work(k * d)
    for j in range(k):  # driver-loop: over the samples (one block-statistics pass each)
        var xo = enc_input(prog, _count(s.dims[j]), j)
        var z = _laid(prog, xo, s.srcs[j], s.plans[j], False)
        _sample_columns(prog, z, sizes[j], d, cs + j * SM_CS_ROWS * d, nanf + j * d, tab)
    var tw = prog.put_ints(tab)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var room = prog.work(2 * k * d) if kind == SK_ALEXGOV else 0
    prep_program_stage(prog.program, kind, d, cs, k, d, tw, 1 if policy == _NP_OMIT else 0, o_stat, o_p, room)
    var nanw = _fsum_tree(prog, nanf, k * d)
    var fields = _two_fields()
    _run2(lent, prog, s.addrs, policy, nanw, fields, s.shape, o_stat, o_p, result)


def _cut_check(prop: Float64, sizes: List[Int]) raises:
    """scipy.stats.trim_mean's refusal of a proportion that cuts more than the sample."""
    if not (prop >= 0.0 and prop <= 1.0):
        raise Error("ValueError: proportiontocut must be between 0 and 1.")
    for j in range(len(sizes)):  # small-loop(the samples)
        if 2 * Int(dv(dfloor(dmul(dw(prop), dfrom_int(sizes[j]))))) > sizes[j]:
            raise Error("ValueError: Proportion too big.")


def _centres(mut prog: EncProgram, xo: Int, src: List[Int], pl: _Plan, lines: Int, centre: Int, propw: Int) -> Int:
    """Each line's centre (d float32 words): its median (numpy's), its mean (the blocked column statistics') or its
    trimmed mean, over its values that are not NaN."""
    var n = pl.n
    var d = pl.d
    if centre == _CENTRE_MEAN:
        var z = _laid(prog, xo, src, pl, False)
        return _col_stats(prog, z, n, d) + SM_CS_MEAN * d
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, lines, n, d, start)
    var at = prog.work(d)
    if centre == _CENTRE_MEDIAN:
        prep_program_stage(prog.program, SP_ORDER_QUANTILE, d, seg, n, start, d, 0, ORDER_MEDIAN | ORDER_OMIT_NAN, at)
        return at
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var part = prog.work(d * nb)
    prep_program_stage(prog.program, SK_TRIM, d * nb, seg, n, start, propw, part, nb)
    prep_program_stage(prog.program, SK_TRIM_FIN, d, part, nb, start, propw, at)
    return at


def _about_centres(mut lent: StatsLent, ranked: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.levene (the one-way ANOVA F over the distances from each sample's centre: f_oneway's stages) and
    fligner (`ranked`: the normal scores of those distances' pooled ranks), both (*samples, center='median',
    proportiontocut=0.05, axis=0, nan_policy='propagate', keepdims=False)."""
    var k = _sample_count(a)
    if k < 2:
        raise Error("ValueError: Must provide at least two samples.")
    var s = _samples_of(a, q, k, False)
    var sizes = _sizes_of(s)
    var centre = q[unsafe_offset=_Q_CODE]
    var trimmed = centre != _CENTRE_MEDIAN and centre != _CENTRE_MEAN
    if trimmed:
        _cut_check(f[unsafe_offset=_F_CUT], sizes)
    if _no_values(s, sizes, result):
        return
    var n = _pool_size(sizes, "fligner" if ranked else "levene")
    var d = s.d
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = 1 if policy == _NP_OMIT else 0
    var prog = EncProgram(xprep_r3("work"))
    var cut: List[D64] = [dw(f[unsafe_offset=_F_CUT])]
    var propw = _words(prog, cut) if trimmed else 0
    var pool = prog.work(d * n) if ranked else 0
    var cs = 0 if ranked else prog.alloc(k * SM_CS_ROWS * d)
    var nanf = 0 if ranked else prog.work(k * d)
    var tab = List[Int](capacity=3 * k)
    var off = 0
    for j in range(k):  # driver-loop: over the samples (its centre, then its distances)
        var nj = sizes[j]
        var xo = enc_input(prog, _count(s.dims[j]), j)
        var lines = _laid(prog, xo, s.srcs[j], s.plans[j], True)
        var at = _centres(prog, xo, s.srcs[j], s.plans[j], lines, centre, propw)
        if ranked:
            prep_program_stage(prog.program, SK_ABSDEV, d * nj, lines, nj, pool, 1, n, off, 0, at)
        else:
            var z = prog.work(d * nj)
            prep_program_stage(prog.program, SK_ABSDEV, d * nj, lines, nj, z, d, 1, 0, 0, at)
            _sample_columns(prog, z, nj, d, cs + j * SM_CS_ROWS * d, nanf + j * d, tab)
        off += nj
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var nanw: Int
    if ranked:
        var pairs = sp_sorted_pairs(prog, pool, -1, n, d, 0)
        var start = _group_starts(prog, pool, n, d, pairs)
        var seg = _segments(sizes, True)
        var nseg = len(seg) // 3
        var segw = prog.put_ints(seg)
        var rec = prog.work(6 * d * nseg)
        prep_program_stage(prog.program, SK_SCORES, d * nseg, pool, n, pairs, segw, nseg, rec, start)
        prep_program_stage(prog.program, SK_FLIGNER, d, rec, segw, nseg, start, n, k, omit, o_stat, o_p)
        nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    else:
        var tw = prog.put_ints(tab)
        var res = prog.work(3 * d)
        prep_program_stage(prog.program, SM_ANOVA, d, cs, k, d, tw, 0, omit, res)
        prep_program_stage(prog.program, SM_FIN_F, d, res, d, o_stat, o_p)
        nanw = _fsum_tree(prog, nanf, k * d)
    var fields = _two_fields()
    _run2(lent, prog, s.addrs, policy, nanw, fields, s.shape, o_stat, o_p, result)


# ---------------------------------------------------------------- ks_1samp, kstest


def _reference(a: FnIntPtr, q: FnIntPtr, dist: Int, who: String) raises -> List[D64]:
    """The reference distribution's parameters from SciPy's positional `args` (`law_words`)."""
    return law_words(a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS_COUNT], dist, who, "args")


def law_words(address: Int, count: Int, dist: Int, who: String, name: String) raises -> List[D64]:
    """A named continuous distribution's parameters (shape 1, shape 2, loc, scale, shape 3, shape 4) from the numbers the call lends as
    `name`: its shape parameters in SciPy's order, then loc (0) and scale (1). levy_stable's are its two, in the S1
    parameterization."""
    # (a code of the room that no law has finds no stage: lane w1434)
    if dist < 0 or dist >= ST_DIST_ROOM or dist_discrete(dist):
        raise Error("RuntimeError: stats tests entry: distribution code " + String(dist))
    var shapes = cont_shape_count(dist)
    var given = fn_numbers(address, count)
    if len(given) < shapes or len(given) > shapes + 2:
        raise Error("TypeError: " + who + ": " + name + " holds the distribution's " + String(shapes)
                    + " shape parameter(s), then optionally loc and scale; got " + String(len(given)) + " values")
    var par: List[D64] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE, D64_ZERO, D64_ZERO]
    for i in range(len(given)):  # small-loop(at most six parameters)
        var at = i if i < 2 else i + 2  # (the third and fourth shapes stand after loc and scale)
        par[at if i < shapes else 2 + i - shapes] = dw(given[i])
    return par^


def _ks_fields() -> FnResult:
    var names: List[String] = [String("statistic"), String("pvalue"), String("statistic_location"),
                               String("statistic_sign")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_I64]
    return FnResult(names^, dtypes^)


def _ks_one(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, who: String, result: Int) raises:
    """scipy.stats.ks_1samp(x, cdf, args=(), alternative='two-sided', method='auto', *, axis=0, nan_policy='propagate',
    keepdims=False), `cdf` a served distribution by name."""
    var dist = q[unsafe_offset=_Q_CODE]
    var par = _reference(a, q, dist, who)
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var n = pl.n
    var d = pl.d
    var shape = pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()
    var fields = _ks_fields()
    if d == 0 or n == 0:
        _fill(fields.alloc(0, shape), d, _nan64())
        _fill(fields.alloc(1, shape), d, _nan64())
        _fill(fields.alloc(2, shape), d, _nan64())
        var sign = _I64P(unsafe_from_address=fields.alloc(3, shape))
        for i in range(d):  # driver-loop: over the answer's words (a constant)
            sign[unsafe_offset=i] = 0
        _mint(result, fields)
        return
    if n > _MAX_POOL:
        raise Error("ValueError: " + who + ": at most " + String(_MAX_POOL) + " values a test, got " + String(n)
                    + _POOL_WHY)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, xa.count(), 0)
    var lines = _laid(prog, xo, xa.dims, pl, True)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, lines, n, d, start)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var rec = prog.work(2 * SK_KS_REC * d * nb)
    var parw = _words(prog, par)
    prep_program_stage(prog.program, SK_DIST + dist, d * nb, seg, n, start, nb, parw, rec, SK_DIST_KS)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var o_loc = prog.alloc(2 * d)
    var o_sign = prog.alloc(2 * d)
    var method = KS_EXACT
    if q[unsafe_offset=_Q_METHOD] == 2:
        method = KS_APPROX
    elif q[unsafe_offset=_Q_METHOD] == 3:
        method = KS_ASYMP
    prep_program_stage(prog.program, SK_KS_FIN, d, rec, nb, start, n, 1 if policy == _NP_OMIT else 0, q[unsafe_offset=_Q_ALT], method,
                       o_stat, o_p, o_loc, o_sign)
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    lent.put(fields, 0, shape, o_stat)
    lent.put(fields, 1, shape, o_p)
    lent.put(fields, 2, shape, o_loc)
    lent.put(fields, 3, shape, o_sign)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _kstest(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.kstest(rvs, cdf, args=(), N=20, alternative='two-sided', method='auto', *, axis=0,
    nan_policy='propagate', keepdims=False): ks_1samp against a named distribution, or ks_2samp's own operation (the
    column's scorecard table) for a second sample of any rank."""
    if q[unsafe_offset=_Q_CDF_FORM] != 2:
        _ks_one(lent, a, q, "kstest", result)
        return
    if q[unsafe_offset=_Q_ARGS_COUNT] > 0:
        raise Error("TypeError: kstest: args holds the parameters of a named cdf; it is not taken with a second sample")
    var xa = _first_array(a, q)
    var ya = fn_array(a, q, _A_SECOND, _Q_SECOND_RANK, -1)
    ya.dtype = FN_F64  # a value's elements, as the call lends them
    if xa.count() < 1 or not ya.given() or ya.count() < 1:
        raise Error("ValueError: kstest: the samples must not be empty")
    var axis_none = _axis_form(q) == _AXIS_NONE
    var axes = List[Int]()
    if not axis_none:
        axes = _axis_words(a, q)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var plan = ks_two_sample_plan(xa.dims, ya.dims, axis_none, axes, q[unsafe_offset=_Q_ALT], ks_two_sample_method(q[unsafe_offset=_Q_METHOD]),
                                  policy == _NP_OMIT, q[unsafe_offset=_Q_KEEPDIMS] != 0, "kstest")
    var lines = plan.words[7] != 0
    if lent.lends():
        var fields = _ks_fields()
        var table = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=SK_FN_TABLE_SLOT])[unsafe_offset=0]
        var samples = KsLentSamples()
        samples.sample(xa, plan.first, lines)
        samples.sample(ya, plan.second, lines)
        ks_there(table, samples, plan, lent.there.answers, fields, False,
                 String("ValueError: The input contains nan values") if policy == _NP_RAISE else String(""))
        lent.there.answers.give(fields)
        _mint(result, fields)
        return
    var first = ks_sample(xa, plan.first, lines)
    var second = ks_sample(ya, plan.second, lines)
    ks_two_samples(a[unsafe_offset=SK_FN_TABLE_SLOT], first.address, second.address, plan, policy == _NP_RAISE, result)
    _ = len(first.held)  # the samples, alive past the call
    _ = len(second.held)


def ks_two_sample_method(word: Int) raises -> Int:
    """The two-sample test's method of the request's word (0 'auto', 1 'exact', 2 'approx', 3 'asymp')."""
    if word == 1:
        return SC_KS_EXACT
    if word == 3:
        return SC_KS_ASYMP
    if word == 2:
        raise Error("ValueError: Invalid value for mode: approx")
    return SC_KS_AUTO


def ks_two_samples(table: Int, first: Int, second: Int, plan: KsTwoSample, refuse_nan: Bool, result: Int) raises:
    """ks_2samp's own operation (the column's scorecard entry, lent at `table`) over the samples `plan` lays out, float32 words each at a
    host address or in the slot a hand-off word names, and its RESULT. (Audit w1241a: `_kstest`'s second half, named, for the masked
    samples x_prep/stats_masked_entry.mojo leaves on the device.)"""
    var d = plan.d
    var outi = List[Int32](length=d * SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=d * SC_KS_OF, fill=Float32(0.0))
    var addresses: List[Int] = [first, second, Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    _ = fn_table_call(table, SC_OP_KS, addresses, plan.words, List[Float64]())
    if refuse_nan:
        for j in range(d):  # small-loop(the tests: the NaN words)
            if Int(outi[j * SC_KS_OI + 1]) == -1:
                raise Error("ValueError: The input contains nan values")
    var fields = _ks_fields()
    var f_stat = _F64P(unsafe_from_address=fields.alloc(0, plan.shape))
    var f_p = _F64P(unsafe_from_address=fields.alloc(1, plan.shape))
    var f_loc = _F64P(unsafe_from_address=fields.alloc(2, plan.shape))
    var f_sign = _I64P(unsafe_from_address=fields.alloc(3, plan.shape))
    for j in range(d):  # small-loop(the tests: their answers)
        f_stat[unsafe_offset=j] = Float64(outf[j * SC_KS_OF])
        f_p[unsafe_offset=j] = Float64(outf[j * SC_KS_OF + 1])
        f_loc[unsafe_offset=j] = Float64(outf[j * SC_KS_OF + 2])
        f_sign[unsafe_offset=j] = Int64(outi[j * SC_KS_OI])
    _ = len(outi)  # the answers, alive past the call
    _ = len(outf)
    _mint(result, fields)


# ---------------------------------------------------------------- shapiro, normaltest, jarque_bera, anderson


def _shapiro(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.shapiro(x, *, axis=None, nan_policy='propagate', keepdims=False)."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var n = pl.n
    var d = pl.d
    var shape = pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()
    var fields = _two_fields()
    if d == 0 or n == 0:
        _fill(fields.alloc(0, shape), d, _nan64())
        _fill(fields.alloc(1, shape), d, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, xa.count(), 0)
    var lines = _laid(prog, xo, xa.dims, pl, True)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, lines, n, d, start)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var rec = prog.work(2 * SK_SW_REC * d * nb)
    var scores = -1
    if d > 1:  # (the lines without a NaN share the n normal scores: n quantiles a call, not d n)
        scores = prog.work(2 * n)
        prep_program_stage(prog.program, SK_SHAPIRO, nb, seg, n, start, nb, -1, scores)
    prep_program_stage(prog.program, SK_SHAPIRO, d * nb, seg, n, start, nb, rec, scores)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    prep_program_stage(prog.program, SK_SHAPIRO_FIN, d, seg, n, start, nb, rec, 1 if policy == _NP_OMIT else 0, o_stat,
                       o_p)
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    if n > 5000:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "scipy.stats.shapiro: For N > 5000, computed p-value may not be "
                      + "accurate. Current N is " + String(n) + ".")
    _run2(lent, prog, owners, policy, nanw, fields, shape, o_stat, o_p, result)
    _ = len(owners)  # the caller's words, alive past the run


def _by_moments(mut lent: StatsLent, kind: Int, a: FnIntPtr, q: FnIntPtr, result: Int, which: Int = 0) raises:
    """scipy.stats.normaltest(a, axis=0, nan_policy='propagate', *, keepdims=False), its two halves skewtest (`which` 1) and
    kurtosistest (2), each with alternative='two-sided' after nan_policy, and jarque_bera(x, *, axis=None,
    nan_policy='propagate', keepdims=False): SK_NORMALTEST or SK_JARQUE over describe's moments."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var n = pl.n
    var d = pl.d
    var shape = pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()
    var fields = _two_fields()
    if d == 0 or n == 0:
        _fill(fields.alloc(0, shape), d, _nan64())
        _fill(fields.alloc(1, shape), d, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, xa.count(), 0)
    var z = _laid(prog, xo, xa.dims, pl, False)
    var cs = _col_stats(prog, z, n, d)
    var nb = _blocks(n)
    var part = prog.work(2 * nb * d)
    var mom = prog.work(2 * d)
    prep_program_stage(prog.program, SM_M34, nb * d, z, n, d, cs, part, nb)
    prep_program_stage(prog.program, SM_M34_FIN, d, part, nb, d, mom)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    prep_program_stage(prog.program, kind, d, cs, mom, d, n, 1 if policy == _NP_OMIT else 0, o_stat, o_p, which, q[unsafe_offset=_Q_ALT])
    var nanw = _flag_word(prog, cs, 1, n, d, SM_FLAG_FLOAT_BELOW)
    _run2(lent, prog, owners, policy, nanw, fields, shape, o_stat, o_p, result)
    _ = len(owners)  # the caller's words, alive past the run


def _anderson_tables(code: Int, n: Int, mut crit: List[D64], mut sig: List[Float64]):
    """SciPy's critical values of A^2 (Stephens' tables over the small-sample factor, rounded to 3 places) and their
    significance levels in percent, for sample size n."""
    var nn = dfrom_int(n)
    var thousandths: List[Int] = [561, 631, 752, 873, 1035]
    sig = [15.0, 10.0, 5.0, 2.5, 1.0]
    var factor = dadd(D64_ONE, dadd(ddiv(_quotient(3, 4), nn), ddiv(ddiv(_quotient(9, 4), nn), nn)))
    if code == AD_EXPON:
        thousandths = [916, 1062, 1321, 1591, 1959]
        factor = dadd(D64_ONE, ddiv(_quotient(6, 10), nn))
    elif code == AD_LOGISTIC:
        thousandths = [426, 563, 660, 769, 906, 1010]
        sig = [25.0, 10.0, 5.0, 2.5, 1.0, 0.5]
        factor = dadd(D64_ONE, ddiv(_quotient(1, 4), nn))
    elif code != AD_NORM:
        thousandths = [474, 637, 757, 877, 1038]
        sig = [25.0, 10.0, 5.0, 2.5, 1.0]
        factor = dadd(D64_ONE, ddiv(_quotient(2, 10), dsqrt(nn)))
    var thousand = dfrom_int(1000)
    for i in range(len(thousandths)):  # small-loop(five or six table values)
        crit.append(ddiv(dfrom_int(sk_round_even(ddiv(dfrom_int(thousandths[i]), factor))), thousand))


def _weibull_table() -> List[Int]:
    """SciPy's `_Avals_weibull` in thousandths (Lockhart and Stephens 1994, table 1): a row per reciprocal shape 0, 0.05
    .. 0.5, a column per significance level 50, 25, 15, 10, 5, 2.5, 1 and 0.5 percent."""
    var rows: List[Int] = [
        292, 395, 467, 522, 617, 711, 836, 931,
        295, 399, 471, 527, 623, 719, 845, 941,
        298, 403, 476, 534, 631, 728, 856, 954,
        301, 408, 483, 541, 640, 738, 869, 969,
        305, 414, 490, 549, 650, 751, 885, 986,
        309, 421, 498, 559, 662, 765, 902, 1007,
        314, 429, 508, 570, 676, 782, 923, 1030,
        320, 438, 519, 583, 692, 802, 947, 1057,
        327, 448, 532, 598, 711, 824, 974, 1089,
        334, 469, 547, 615, 732, 850, 1006, 1125,
        342, 472, 563, 636, 757, 879, 1043, 1167,
    ]
    return rows^


def _weibull_fit(mut prog: EncProgram, seg: Int, n: Int, nb: Int, state: Int, o_ok: Int, o_crit: Int):
    """The three-parameter Weibull fit (x_prep/stats_ktests.mojo THE THREE-PARAMETER WEIBULL) into the state, whether it
    exists into the host word `o_ok`, and its critical values into the host words `o_crit`."""
    var pts = prog.work(2 * SK_WB_PT * SK_WB_GRID)
    var sums = prog.work(2 * SK_WB_REC * SK_WB_GRID * nb)
    var tabw = prog.put_ints(_weibull_table())
    prep_program_stage(prog.program, SK_WB_NARROW, 1, seg, n, pts, state, 0, o_ok, tabw, o_crit)
    for r in range(_WEIBULL_NARROWINGS + 1):  # driver-loop: over the fit's fixed rounds
        for _ in range(_WEIBULL_FIRST if r == 0 else _WEIBULL_NEXT):  # driver-loop: over one round's shape steps
            prep_program_stage(prog.program, SK_WB_SUMS, SK_WB_GRID * nb, seg, n, nb, pts, sums)
            prep_program_stage(prog.program, SK_WB_STEP, SK_WB_GRID, n, nb, pts, sums, 0)
        prep_program_stage(prog.program, SK_WB_SUMS, SK_WB_GRID * nb, seg, n, nb, pts, sums)
        prep_program_stage(prog.program, SK_WB_STEP, SK_WB_GRID, n, nb, pts, sums, 1)
        prep_program_stage(prog.program, SK_WB_NARROW, 1, seg, n, pts, state, 2 if r == _WEIBULL_NARROWINGS else 1, o_ok,
                           tabw, o_crit)


def _anderson(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.anderson(x, dist='norm', *, method='interpolate')."""
    var xa = _first_array(a, q)
    if len(xa.dims) != 1:
        raise Error("ValueError: anderson: x must be one sample (a 1-D array)")
    var n = xa.count()
    if n == 0:
        raise Error("ValueError: anderson: x must not be empty")
    if n > _MAX_POOL:
        raise Error("ValueError: anderson: at most " + String(_MAX_POOL) + " values, got " + String(n) + _POOL_WHY)
    var code = q[unsafe_offset=_Q_CODE]
    var family = AD_GUMBEL if code == _AD_GUMBEL_L else code
    var weibull = code == AD_WEIBULL
    if family < AD_NORM or (family > AD_GUMBEL and not weibull):
        raise Error("RuntimeError: stats tests entry: distribution code " + String(code))
    var crit = List[D64]()
    var sig: List[Float64] = [50.0, 25.0, 15.0, 10.0, 5.0, 2.5, 1.0, 0.5]
    if not weibull:
        _anderson_tables(code, n, crit, sig)
    var m = len(sig)
    var levels = List[D64](capacity=m)
    for i in range(m):  # small-loop(the table's levels as fractions)
        levels.append(ddiv(dw(sig[i]), dfrom_int(100)))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var key = xo
    if code == _AD_GUMBEL_L:
        key = prog.work(n)
        prep_program_stage(prog.program, SK_PLACE, n, xo, n, key, 1, n, 0, 1)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, key, n, 1, start)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var rec = prog.work(2 * SK_AD_REC * nb)
    var state = prog.work(2 * SK_AD_STATE)
    prep_program_stage(prog.program, SK_AD_MOMENTS, nb, seg, n, nb, rec)
    prep_program_stage(prog.program, SK_AD_START, 1, seg, n, nb, rec, family, state)
    if family == AD_GUMBEL:
        for i in range(_GUMBEL_ROUNDS + 1):  # driver-loop: over the fit's fixed rounds (the last places the location)
            prep_program_stage(prog.program, SK_AD_GUMBEL, nb, seg, n, nb, rec, state)
            prep_program_stage(prog.program, SK_AD_GUMBEL_STEP, 1, n, nb, rec, state, 1 if i == _GUMBEL_ROUNDS else 0)
    elif family == AD_LOGISTIC:
        for _ in range(_LOGISTIC_ROUNDS):  # driver-loop: over the fit's fixed rounds
            prep_program_stage(prog.program, SK_AD_LOGISTIC, nb, seg, n, nb, rec, state)
            prep_program_stage(prog.program, SK_AD_LOGISTIC_STEP, 1, n, nb, rec, state)
    var o_stat = prog.alloc(2)
    var o_p = prog.alloc(2)
    var o_ok = prog.alloc(2)
    var critw = 0
    if weibull:
        critw = prog.alloc(2 * m)
        _weibull_fit(prog, seg, n, nb, state, o_ok, critw)
        prep_program_stage(prog.program, SK_WB_AD_SUM, nb, seg, n, nb, rec, state)
    else:
        critw = _words(prog, crit)
        prep_program_stage(prog.program, SK_AD_SUM + family, nb, seg, n, nb, rec, state)
    var sigw = _words(prog, levels)
    prep_program_stage(prog.program, SK_AD_FIN, 1, rec, nb, n, start, critw, sigw, m, o_stat, o_p)
    if q[unsafe_offset=_Q_RESAMPLE] > 0:
        # (lane w810) a MonteCarloMethod: the same statistic of drawn samples, each about its own fit
        var rs: StResample = seam_split_resample_of_handle(q[unsafe_offset=_Q_RESAMPLE], True, "anderson")
        if not rs.monte_carlo:
            raise Error("ValueError: `method` must be either 'interpolate' or an instance of `MonteCarloMethod`.")
        if weibull:
            # (the drawn samples of a fitted Weibull mostly have an unbounded likelihood: no fit to compare with)
            raise Error("NotImplementedError: anderson: for `weibull_min`, maximum likelihood estimation is known to be "
                        + "challenging, and each sample of a MonteCarloMethod would need one: use method='interpolate', or "
                        + "consider performing a custom goodness of fit test using stats.monte_carlo_test")
        if n < 2:
            raise Error("ValueError: anderson: a MonteCarloMethod needs at least two values")
        var laws: List[Int] = [0, 13, 19, 21, 22]  # (their codes in core/special_tails_eval.mojo: norm, expon, logistic, gumbel_r, gumbel_l)
        var par: List[D64] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE, D64_ZERO, D64_ZERO]
        var law = Law(laws[code], _words(prog, par))
        o_p = simulated_fit_tail(prog, code, law, n, o_stat, rs.n_resamples, UInt64(rs.seed)).pvalue
    # the fits SciPy's rv_continuous.fit makes refuse a NaN; the closed forms and the logistic's answer NaN
    var fitted = weibull or family == AD_GUMBEL
    var nanw = 0
    if fitted:
        nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var percent = List[D64](capacity=m)
    for i in range(m):  # small-loop(five to eight table values)
        percent.append(dw(sig[i]))
    var percentw = _words(prog, percent)
    var names: List[String] = [String("statistic"), String("pvalue"), String("critical_values"),
                               String("significance_level")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    var table: List[Int] = [m]
    lent.put(fields, 0, scalar, o_stat)
    lent.put(fields, 1, scalar, o_p)
    # (the table's two rows are the program's own words, so they are answered as the statistic is)
    lent.put(fields, 2, table, critw)
    lent.put(fields, 3, table, percentw)
    var ran = lent.run(prog, owners, fields)
    if fitted:
        _refuse_if(ran.address(), nanw, "ValueError: The data contains non-finite values.")
    if weibull and Int(_read_d(ran.address(), o_ok)) != 1:
        raise Error("ValueError: anderson: the three-parameter Weibull likelihood of this sample has no maximum with a "
                    + "location below its smallest value and a shape of at least 1; the published table of critical "
                    + "values does not cover this case")
    lent.land(ran)
    if weibull and n < 10:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "Critical values of the test statistic are given for the asymptotic "
                      + "distribution. These may not be accurate for samples with fewer than 10 observations.")
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the exact tests


def _table_counts(a: FnIntPtr, q: FnIntPtr, mut dims: List[Int], who: String) raises -> List[D64]:
    """A contingency table's cells as counts (float64 as the call lends them; SciPy reads them as int64, so a fraction
    is dropped). They say how many tables the test sums over, so the host reads them: a table on the device comes home, counted."""
    var ta = fn_array(a, q, 0, _Q_FIRST_RANK, -1)
    dims = ta.dims.copy()
    var cells = List[D64](capacity=ta.count())
    var home = StatsLent.home[DType.float64](ta.address, ta.count())
    var src = _F64P(unsafe_from_address=Int(home.unsafe_ptr()) if len(home) > 0 else ta.address)
    for i in range(ta.count()):  # small-loop(the table's cells)
        var v = src[unsafe_offset=i]
        if not (v >= -_MAX_COUNT and v <= _MAX_COUNT):
            raise Error("ValueError: " + who + ": a value in `table` is no count")
        if v <= -1.0:
            raise Error("ValueError: All values in `table` must be nonnegative.")
        cells.append(dfrom_int(Int(v)))
    _ = len(home)  # read above
    return cells^


def _scalars(statistic: Float64, pvalue: Float64, result: Int) raises:
    var fields = _two_fields()
    var scalar = List[Int]()
    _F64P(unsafe_from_address=fields.alloc(0, scalar))[unsafe_offset=0] = statistic
    _F64P(unsafe_from_address=fields.alloc(1, scalar))[unsafe_offset=0] = pvalue
    _mint(result, fields)


def _fisher_exact(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.fisher_exact(table, alternative=None, *, method=None): the 2 x 2 exact test, or for another shape (or a
    given method) the test of an r x c table under fixed margins: over random tables, or over every table for a
    PermutationMethod whose n_resamples reaches the N! orderings of the N observations (SciPy's rule)."""
    var handle = q[unsafe_offset=_Q_RESAMPLE]
    var given = fn_array(a, q, 0, _Q_FIRST_RANK, -1)
    if len(given.dims) == 2 and given.dims[0] == 2 and given.dims[1] == 2 and handle == 0:
        # (lane w1280) the four cells are read, and refused, by the program, where they lie
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [given.address]
        var at = enc_input(prog, 8, 0)
        var cellw = prog.work(8)
        var flags = prog.work(8)
        prep_program_stage(prog.program, FI_BASE + FI_COUNTS, 4, at, cellw, flags, 4)
        var other = _fsum_tree(prog, flags, 4)
        var negative = _fsum_tree(prog, flags + 4, 4)
        var o_stat = prog.alloc(2)
        var o_p = prog.alloc(2)
        prep_program_stage(prog.program, SK_FISHER, 1, cellw, q[unsafe_offset=_Q_ALT], o_stat, o_p)
        var fields = _two_fields()
        var scalar = List[Int]()
        lent.put(fields, 0, scalar, o_stat)
        lent.put(fields, 1, scalar, o_p)
        var ran = lent.run(prog, owners, fields)
        _refuse_if(ran.address(), other, "ValueError: fisher_exact: a value in `table` is no count")
        _refuse_if(ran.address(), negative, "ValueError: All values in `table` must be nonnegative.")
        lent.land(ran)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    if len(given.dims) != 2:
        raise Error("ValueError: The input `table` must have two dimensions.")
    if q[unsafe_offset=_Q_ALT_GIVEN] != 0:
        raise Error("ValueError: `alternative` must be the default (None) unless `table` has shape `(2, 2)` and `method is "
                    + "None`.")
    if given.count() == 0:
        raise Error("ValueError: `table` must have at least one row and one column.")
    var tables = _TABLES
    var seed = UInt64(0)
    if handle == 0:
        seed = seed_of_none(SEED_NONE_SAMPLER, "fisher_exact")
    else:
        var rs: StResample = seam_split_resample_of_handle(handle, True, "fisher_exact")
        tables = rs.n_resamples
        seed = UInt64(rs.seed)
        if not rs.monte_carlo and _fisher_every(a, q, tables, result):
            return
    if tables < 1:
        raise Error("ValueError: fisher_exact: n_resamples must be at least 1")
    _fisher_drawn(lent, given.address, given.dims[0], given.dims[1], tables, seed, result)


def _fisher_drawn(mut lent: StatsLent, table: Int, r: Int, c: Int, tables: Int, seed: UInt64, result: Int) raises:
    """An r x c table compared with `tables` random ones of its margins: the cells read and refused where they lie, the margins, the draws,
    the count and the two answers, all stages of one program. One row or column has one table only of its margins: both are 1."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [table]
    var cells = r * c
    var at = enc_input(prog, 2 * cells, 0)
    var cellw = prog.work(2 * cells)
    var flags = prog.work(2 * cells)
    prep_program_stage(prog.program, FI_BASE + FI_COUNTS, cells, at, cellw, flags, cells)
    var other = _fsum_tree(prog, flags, cells)
    var negative = _fsum_tree(prog, flags + cells, cells)
    var rows = prog.work(2 * r)
    var cols = prog.work(2 * c)
    prep_program_stage(prog.program, FI_BASE + FI_MARGINS, r + c, cellw, r, c, rows, cols)
    var one = r == 1 or c == 1
    var drawn = 1 if one else tables
    var seeds: List[D64] = [seed]
    var seedw = _words(prog, seeds)
    var left = prog.work(2 * c * (drawn + 1))
    var lp = prog.work(2 * (drawn + 1))
    # (a table of one row leaves the unit nothing to draw: every log mass is 0)
    prep_program_stage(prog.program, SK_RXC, drawn + 1, cellw, rows, cols, 1 if one else r, c, drawn, seedw, left, lp, 0)
    var chunks = (drawn + _COUNT_CHUNK - 1) // _COUNT_CHUNK
    var part = prog.work(2 * chunks)
    prep_program_stage(prog.program, SK_RXC_COUNT, chunks, lp, drawn, part, _COUNT_CHUNK, 0)
    var count = prog.work(2)
    prep_program_stage(prog.program, SM_I64_FOLD, 1, part, chunks, count, chunks, 1, 1)
    var o = prog.alloc(4)
    prep_program_stage(prog.program, FI_BASE + FI_DRAWN, 1, lp + 2 * drawn, count, drawn, o)
    var fields = _two_fields()
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o + 2)
    var ran = lent.run(prog, owners, fields)
    _refuse_if(ran.address(), other, "ValueError: fisher_exact: a value in `table` is no count")
    _refuse_if(ran.address(), negative, "ValueError: All values in `table` must be nonnegative.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _fisher_every(a: FnIntPtr, q: FnIntPtr, n_resamples: Int, result: Int) raises -> Bool:
    """A PermutationMethod's exact test, where its n_resamples reaches the orderings of the table's observations: every table with these
    margins, by its probability. False, and no answer, where it does not (`_fisher_drawn` then draws). The table's total decides which,
    and its margins how many tables are walked, so the host reads it."""
    var dims = List[Int]()
    var cells = _table_counts(a, q, dims, "fisher_exact")
    var r = dims[0]
    var c = dims[1]
    var rows = List[D64](length=r, fill=D64_ZERO)
    var cols = List[D64](length=c, fill=D64_ZERO)
    var total = D64_ZERO
    for i in range(r):  # small-loop(the table's rows)
        for j in range(c):  # small-loop(the table's columns)
            rows[i] = dadd(rows[i], cells[i * c + j])
            cols[j] = dadd(cols[j], cells[i * c + j])
        total = dadd(total, rows[i])
    if r == 1 or c == 1 or not dlt(D64_ZERO, total):
        _scalars(1.0, 1.0, result)  # one table only has these margins
        return True
    if not _reaches_factorial(n_resamples, total):
        return False
    var tables = _candidate_tables(rows, cols)
    var owners = List[Int]()
    var prog = EncProgram(xprep_r3("work"))
    var cellw = _words(prog, cells)
    var rowsw = _words(prog, rows)
    var colsw = _words(prog, cols)
    var seeds: List[D64] = [D64_ZERO]  # (no table is drawn)
    var seedw = _words(prog, seeds)
    var left = prog.work(2 * c * (tables + 1))
    var lp = prog.work(2 * (tables + 1))
    prep_program_stage(prog.program, SK_RXC, tables + 1, cellw, rowsw, colsw, r, c, tables, seedw, left, lp, 1)
    var chunks = (tables + _COUNT_CHUNK - 1) // _COUNT_CHUNK
    var part = prog.work(2 * chunks)
    prep_program_stage(prog.program, SK_RXC_COUNT, chunks, lp, tables, part, _COUNT_CHUNK, 1)
    var o_p = _fold_tree(prog, part, chunks, True)
    var o_seen = prog.alloc(2)
    prep_program_stage(prog.program, SK_FOLD, 1, lp + 2 * tables, 1, o_seen, 1, 0)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var tail = _read_d(ran.address(), o_p)
    var stat = dv(dmin(D64_ONE, dexp(_read_d(ran.address(), o_seen))))
    _ = ran^  # read above
    _scalars(stat, dv(tail), result)
    return True


def _reaches_factorial(n_resamples: Int, total: D64) -> Bool:
    """SciPy's size rule of an exact permutation test (`_resampling.py` `_calculate_null_pairings`): n_resamples is at
    least the total! orderings of the table's observations (-1: n_resamples=inf). At most twelve products."""
    if n_resamples < 0:
        return True
    var orderings = 1
    var i = 2
    while orderings <= n_resamples and not dlt(total, dfrom_int(i)):  # small-loop(the factorial, until it passes)
        orderings *= i
        i += 1
    return orderings <= n_resamples


def _candidate_tables(rows: List[D64], cols: List[D64]) raises -> Int:
    """The indices the enumeration walks (stats_exact.mojo sx_rxc_unit EVERY): the product of min(row sum, column sum) + 1
    over the free cells."""
    var tables = 1
    for i in range(len(rows) - 1):  # small-loop(the table's rows)
        for j in range(len(cols) - 1):  # small-loop(the table's columns)
            var most = dto_int(dmin(rows[i], cols[j])) + 1
            if most > _MAX_TABLES or tables * most > _MAX_TABLES:
                raise Error("ValueError: fisher_exact: more than " + String(_MAX_TABLES) + " candidate tables have these "
                            + "margins; give the method a finite n_resamples to draw tables at random")
            tables *= most
    return tables


def _fold_tree(mut prog: EncProgram, src: Int, count: Int, total: Bool) -> Int:
    """The largest of `count` probabilities (float64 words at `src`), or their sum (`total`), one float64 host word."""
    var cur = src
    var c = count
    while True:  # driver-loop: over the fold's levels (log_W count: sizes only)
        var ng = (c + _MAX_W - 1) // _MAX_W
        var dst = prog.alloc(2) if ng == 1 else prog.work(2 * ng)
        prep_program_stage(prog.program, SK_FOLD, ng, cur, c, dst, _MAX_W, 1 if total else 0)
        cur = dst
        c = ng
        if ng == 1:
            break
    return cur


def _nuisance_max(mut prog: EncProgram, h: Int, rows: Int, points: Int) -> Int:
    """The largest P(pi) (stats_exact.mojo) over the grid and its refinements, one float64 host word."""
    var cur = prog.work(2 * (points + 1))
    prep_program_stage(prog.program, SK_NUISANCE, points + 1, h, rows, points, cur)
    return _fold_tree(prog, cur, points + 1, False)


def _unconditional(boschloo: Bool, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.barnard_exact(table, alternative='two-sided', pooled=True, n=32) and boschloo_exact(table,
    alternative='two-sided', n=32)."""
    var dims = List[Int]()
    var who = String("boschloo_exact") if boschloo else String("barnard_exact")
    var cells = _table_counts(a, q, dims, who)
    if len(dims) != 2 or dims[0] != 2 or dims[1] != 2:
        raise Error("ValueError: The input `table` must be of shape (2, 2).")
    var n1 = dadd(cells[0], cells[2])
    var n2 = dadd(cells[1], cells[3])
    if not dlt(D64_ZERO, n1) or not dlt(D64_ZERO, n2):
        _scalars(_nan64(), _nan64() if boschloo else Float64(1.0), result)  # (SciPy: Barnard's p-value is 1 here)
        return
    var total = dadd(n1, n2)
    if not dlt(total, dfrom_int(_MAX_UNITS)):
        raise Error("ValueError: " + who + ": the table's total must be below " + String(_MAX_UNITS))
    var rows = Int(dv(total)) + 1
    var points = 1
    while points < q[unsafe_offset=_Q_POINTS] and points < _MAX_UNITS // 2:  # small-loop(the next power of two)
        points *= 2
    var alt = q[unsafe_offset=_Q_ALT]
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var cellw = _words(prog, cells)
    if not boschloo:
        var pooled = q[unsafe_offset=_Q_POOLED] != 0
        var h = prog.work(4 * rows)
        prep_program_stage(prog.program, SK_BARNARD, rows, cellw, 1 if pooled else 0, alt, h)
        var o_p = _nuisance_max(prog, h, rows, points)
        var ran = fn_prog_run(fn_select_plan().route, prog, owners)
        var pv = dv(_read_d(ran.address(), o_p))
        _ = ran^  # read above
        _scalars(dv(sx_wald(cells[0], cells[1], n1, n2, pooled)), pv, result)
        return
    # Boschloo: the one-sided Fisher p-value of the observed table is the statistic; two-sided takes both sides
    var first_row = dadd(cells[0], cells[1])
    var seen_less = disc_tail[DISC_HYPERGEOM, False](cells[0], total, n1, first_row)
    var seen_greater = disc_tail[DISC_HYPERGEOM, True](dsub(cells[0], D64_ONE), total, n1, first_row)
    var o_less = -1
    var o_greater = -1
    if alt != D_TAIL_GREATER:
        var seen: List[D64] = [seen_less]
        var seenw = _words(prog, seen)
        var h = prog.work(4 * rows)
        prep_program_stage(prog.program, SK_BOSCHLOO, rows, cellw, 0, seenw, h)
        o_less = _nuisance_max(prog, h, rows, points)
    if alt != D_TAIL_LESS:
        var seen: List[D64] = [seen_greater]
        var seenw = _words(prog, seen)
        var h = prog.work(4 * rows)
        prep_program_stage(prog.program, SK_BOSCHLOO, rows, cellw, 1, seenw, h)
        o_greater = _nuisance_max(prog, h, rows, points)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var stat = seen_less
    var pv = D64_ONE
    if o_greater < 0:
        pv = _read_d(ran.address(), o_less)
    elif o_less < 0:
        stat = seen_greater
        pv = _read_d(ran.address(), o_greater)
    else:
        var p_less = _read_d(ran.address(), o_less)
        var p_greater = _read_d(ran.address(), o_greater)
        if not dlt(p_less, p_greater):
            stat = seen_greater
        pv = dmin(D64_ONE, dmul(D64_TWO, p_less if dlt(p_less, p_greater) else p_greater))
    _ = ran^  # read above
    _scalars(dv(stat), dv(pv), result)


def _binomtest(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.binomtest(k, n, p=0.5, alternative='two-sided'), elementwise over the broadcast of k, n and p: NaN
    where they are no counts with 0 <= k <= n, n >= 1 or p is outside [0, 1] (SciPy 1.18's rule). The result's k and n
    are the broadcast ones, integers when the answer is one valid test (SciPy's int(k)), else float64 with NaN where the
    element is not valid."""
    var ka = _first_array(a, q)
    var na = _second_array(a, q)
    var shapes: List[List[Int]] = [ka.dims.copy(), na.dims.copy(), List[Int]()]  # (p 1/2 is one value)
    if a[unsafe_offset=_A_P] != 0:
        shapes[2] = fn_array(a, q, _A_P, _Q_P_RANK, -1).dims.copy()
    var rank = max(max(len(shapes[0]), len(shapes[1])), len(shapes[2]))
    var aligned = List[List[Int]]()
    for k in range(3):  # small-loop(the three operands)
        aligned.append(_aligned(shapes[k], rank))
    var shape = _broadcast(aligned, List[Bool](length=rank, fill=False),
                           "shape mismatch: k, n and p cannot be broadcast to a single shape")
    var count = _count(shape)
    var prog = EncProgram(xprep_r3("work"))
    # the caller's float64 words, two arena words each, read as binary64 words by the unit
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=_A_SECOND]]
    var ko = enc_input(prog, 2 * ka.count(), 0)
    var no = enc_input(prog, 2 * na.count(), 1)
    var po: Int
    if a[unsafe_offset=_A_P] != 0:
        owners.append(a[unsafe_offset=_A_P])
        po = enc_input(prog, 2 * _count(shapes[2]), 2)
    else:
        var half: List[D64] = [D64_HALF]
        po = _words(prog, half)
    var plan = shape.copy()
    for k in range(3):  # small-loop(the three operands' strides)
        var strides = _src_strides(shapes[k], rank)
        for ax in range(rank):  # small-loop(the answer's axes)
            plan.append(0 if aligned[k][ax] == 1 else strides[ax])
    var planw = prog.put_ints(plan)
    var o_all = prog.alloc(8 * max(count, 1))
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_F64]
    if count > 0:
        prep_program_stage(prog.program, SK_BINOMTEST, count, ko, no, po, rank, planw, q[unsafe_offset=_Q_ALT], o_all,
                           o_all + 2 * count, o_all + 4 * count, o_all + 6 * count)
    var names: List[String] = [String("statistic"), String("pvalue"), String("k"), String("n")]
    if count == 0:
        var none = FnResult(names^, dtypes^)
        for o in range(4):  # small-loop(the four fields)
            _ = none.alloc(o, shape)
        _mint(result, none)
        return
    # one test's k and n are integers where the test is valid (SciPy's int(k)): their words, and which they are, by a stage
    var whole = -1
    var counts = o_all + 4 * count
    if rank == 0:
        whole = prog.alloc(1)
        counts = prog.alloc(4)
        prep_program_stage(prog.program, FI_BASE + FI_WHOLE, 2, o_all, o_all + 4, counts, whole)
    var fields = FnResult(names^, dtypes^)
    lent.put(fields, 0, shape, o_all)
    lent.put(fields, 1, shape, o_all + 2 * count)
    lent.put(fields, 2, shape, counts)
    lent.put(fields, 3, shape, counts + 2 * count)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    if whole >= 0 and fn_lent[DType.int32](ran.address() + 4 * whole, 1)[0] != 0:
        # (the dtype word alone: its device bit stands above the code)
        fields.fields[2].dtype += FN_I64 - FN_F64
        fields.fields[3].dtype += FN_I64 - FN_F64
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _proportion_ci(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """BinomTestResult.proportion_ci(confidence_level=0.95, method='exact') as binomtest_proportion_ci(k, n, ...): one
    interval per element of k and n (one shape), fields `low` and `high`."""
    var ka = _first_array(a, q)
    var na = _second_array(a, q)
    var same = len(ka.dims) == len(na.dims)
    if same:
        for i in range(len(ka.dims)):  # small-loop(the axes)
            if ka.dims[i] != na.dims[i]:
                same = False
    if not same:
        raise Error("ValueError: proportion_ci: k and n must have one shape")
    var count = ka.count()
    var names: List[String] = [String("low"), String("high")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    if count == 0:
        _ = fields.alloc(0, ka.dims)
        _ = fields.alloc(1, ka.dims)
    else:
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=_A_SECOND]]
        # the caller's float64 words, two arena words each, read as binary64 words by the unit
        var ko = enc_input(prog, 2 * count, 0)
        var no = enc_input(prog, 2 * count, 1)
        var level: List[D64] = [dw(f[unsafe_offset=_F_LEVEL])]
        var lw = _words(prog, level)
        var o_lo = prog.alloc(2 * count)
        var o_hi = prog.alloc(2 * count)
        prep_program_stage(prog.program, SK_BINOM_CI, count, ko, no, lw, q[unsafe_offset=_Q_ALT], q[unsafe_offset=_Q_METHOD], o_lo, o_hi)
        lent.put(fields, 0, ka.dims, o_lo)
        lent.put(fields, 1, ka.dims, o_hi)
        var ran = lent.run(prog, owners, fields)
        lent.land(ran)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_ktests_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.ktests.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SK_FN_ADDRESSES or np != SK_FN_INTS or nf != SK_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats tests entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var f = r.f
        var lent = StatsLent()
        if operation <= SK_FN_FLIGNER:
            lent.samples(r.a, SK_FN_ADDRESSES, 0)
        else:
            var wide = operation >= SK_FN_FISHER_EXACT and operation <= SK_FN_PROPORTION_CI
            lent.array(r.a, q, SK_FN_ADDRESSES, 0, _Q_FIRST_RANK, _Q_FIRST_DTYPE, wide)
            if wide:
                lent.array(r.a, q, SK_FN_ADDRESSES, _A_SECOND, _Q_SECOND_RANK, _Q_SECOND_DTYPE, True)
                lent.array(r.a, q, SK_FN_ADDRESSES, _A_P, _Q_P_RANK, _Q_P_DTYPE, True)
        var a = lent.words(r.a)
        if operation == SK_FN_KRUSKAL:
            _kruskal(lent, a, q, result)
        elif operation == SK_FN_FRIEDMAN:
            _friedman(lent, a, q, result)
        elif operation == SK_FN_ALEXANDERGOVERN:
            var k = _sample_count(a)
            if k < 2:
                raise Error("TypeError: 2 or more inputs required, got " + String(k))
            _by_columns(lent, SK_ALEXGOV, a, q, k, result)
        elif operation == SK_FN_BARTLETT:
            var k = _sample_count(a)
            if k < 2:
                raise Error("ValueError: Must enter at least two input sample vectors.")
            _by_columns(lent, SK_BARTLETT, a, q, k, result)
        elif operation == SK_FN_LEVENE:
            _about_centres(lent, False, a, q, f, result)
        elif operation == SK_FN_FLIGNER:
            _about_centres(lent, True, a, q, f, result)
        elif operation == SK_FN_KS_1SAMP:
            _ks_one(lent, a, q, "ks_1samp", result)
        elif operation == SK_FN_KSTEST:
            _kstest(lent, a, q, result)
        elif operation == SK_FN_SHAPIRO:
            _shapiro(lent, a, q, result)
        elif operation == SK_FN_NORMALTEST:
            _by_moments(lent, SK_NORMALTEST, a, q, result)
        elif operation == SK_FN_JARQUE_BERA:
            _by_moments(lent, SK_JARQUE, a, q, result)
        elif operation == SK_FN_SKEWTEST:
            _by_moments(lent, SK_NORMALTEST, a, q, result, 1)
        elif operation == SK_FN_KURTOSISTEST:
            _by_moments(lent, SK_NORMALTEST, a, q, result, 2)
        elif operation == SK_FN_ANDERSON:
            _anderson(lent, a, q, result)
        elif operation == SK_FN_FISHER_EXACT:
            _fisher_exact(lent, a, q, result)
        elif operation == SK_FN_BARNARD_EXACT:
            _unconditional(False, a, q, result)
        elif operation == SK_FN_BOSCHLOO_EXACT:
            _unconditional(True, a, q, result)
        elif operation == SK_FN_BINOMTEST:
            _binomtest(lent, a, q, result)
        elif operation == SK_FN_PROPORTION_CI:
            _proportion_ci(lent, a, q, f, result)
        else:
            raise Error("RuntimeError: unknown stats tests function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

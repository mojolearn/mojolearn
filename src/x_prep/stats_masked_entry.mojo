# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE STATISTICS OF MASKED ARRAYS (lane w1241, 2026-12-31): scipy.stats.mstats, on the table
"mojolearn.stats.mstats.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the other
tables of scipy.stats). core/schema/functions/stats_mstats.json describes the functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema for `mstats`, `mask`, `quantiles`, `trim`,
`winsor`, `fourths`, `plotting`: the functions of scipy.stats take no mask; ndimage's and the elementwise functions' masks choose where an
answer is written. scipy.stats.mstats is SciPy's own second module of these names (AGENTS.md "Two references, two names, one body"), and
each name below runs a body the library has.

WHICH BODY EACH NAME RUNS. FILLED (x_prep/stats_masked.mojo): the function of scipy.stats of the same name, by its own entry, over the
array with NaN where it is masked, with nan_policy='omit':
  gmean hmean moment skew kurtosis variation zmap mode      x_prep/stats_summary_entry.mojo (zscore: zmap of the array by itself, in
  zscore                                                    float64)
  tmean tvar tsem tmin tmax                                 the same, what is outside the limits masked first (trima's stage)
  describe sem spearmanr f_oneway                           x_prep/stats_measures_entry.mojo (kendalltau: its counts, by name, in this
                                                            entry's own program, and its finish as a unit of this module's)
  ttest_1samp ttest_rel ttest_ind mannwhitneyu              x_prep/stats_entry.mojo
  pearsonr pointbiserialr linregress theilslopes siegelslopes brunnermunzel    x_prep/stats_pairs_entry.mojo (pearsonr by
                                                            pointbiserialr's stages: r and its two-sided p-value are the same numbers)
  ks_1samp ks_2samp kstest skewtest kurtosistest normaltest kruskal friedmanchisquare    x_prep/stats_ktests_entry.mojo
  chisquare                                                 x_prep/stats_shares_entry.mojo
SORTED, by the library's stages over sorted lines:
  mquantiles scoreatpercentile mquantiles_cimj              x_prep/stats_nulls.mojo SN_GIVEN: scipy.stats.quantile's value between two
                                                            sorted ones, at the place two plotting positions give
  hdquantiles hdmedian                                      SN_DAVIS (scipy.stats.quantile's 'harrell-davis')
  mjci                                                      the same sum under Maritz and Jarrett's beta law (SN_JARRETT)
  hdquantiles_sd idealfourths median_cihs compare_medians_ms rsh plotting_positions meppf find_repeats count_tied_groups rankdata
  stde_median sen_seasonal_slopes trimr trimboth trimtail winsorize     the units of x_prep/stats_masked.mojo
WEIGHTED: trimmed_mean trimmed_var trimmed_std trimmed_stde trimmed_mean_ci over SN_SUM's sums; kendalltau_seasonal's sums of signs.
SECOND NAMES, as SciPy has them: meppf of plotting_positions, kruskalwallis of kruskal, ks_twosamp of ks_2samp, ttest_onesamp of ttest_1samp.
OTHERS: obrientransform x_prep/stats_transforms_entry.mojo `obrien_stages`; trima, msign and argstoarray one pass over the values.

THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by
x_prep/stats_measures_entry.mojo's functions at the same places):
  addresses (MA_FN_ADDRESSES): 0 the first array, or the sample list; 1 the second array, or the list of the samples' masks; 2 numbers:
    the probabilities, popmean's float32 values or a law's `args`; 3 axis's sequence (as the measures'); 4 the first array's mask;
    5 the second's; 6 moment's orders; 7 the column's scorecard operations entry (the route row's companion: ks_2samp's)
  ints (MA_FN_INTS): 0 .. 8 the first array's rank and extents, 9 .. 17 the second's, 18 axis's form, 19 axis, 20 alternative, 21
    nan_policy, 22 the method, 23 and 24 a function's own words (`_Q_ONE`, `_Q_TWO`), 25 keepdims, 26 and 27 a lower and an upper limit given,
    28 and 29 each inclusive, 30 how many numbers address 2 (moment: 6) has, 31 popmean's second extent, 32 axis's sequence count, 33 relative, or the
    law's code, 34 tail, or the form of moment's order or of prob (1 a number, 2 an array) or of kstest's data2 (1 a name, 2 a sample), 35 .. 43 and 44 .. 52 the two masks' ranks and extents, 53 .. 56 the dtype words of the
    first array, its mask, the second array and its mask, and 57 popmean's (core/device_write.mojo DEVICE_ARRAY_BIT: lent on the device)
  floats (MA_FN_FLOATS): 0 the lower limit, 1 the upper, 2 ddof, 3 and 4 a function's own numbers, 5 moment's order, scoreatpercentile's per
    or a prob that is one number
THE RESULT: a RESULT this entry mints, or the one the function of scipy.stats minted. Where SciPy answers a masked array the fields are
its values and its mask, a float32 1 or 0 a value.

A NaN THAT IS NOT MASKED counts. A slice that has one answers NaN, as SciPy's sums do, unless the function's own words below say
another thing. An answer SciPy masks (a slice whose every value is masked) is NaN, and where SciPy's function answers a masked array the
answer's own `mask` is 1 there: moment skew kurtosis variation sem tmean tvar tsem tmin tmax trimmed_mean trimmed_var trimmed_std mquantiles
scoreatpercentile hdquantiles hdmedian.

THE GPU PATH. One x_prep program reads the arrays; a filled array stays on the device for the function that reads it
(x_prep/stats_masked_run.mojo), ks_2samp's two for the scorecard's entry too. An array lent on the device is read there: the entry gives
every function a hand-off word for it (x_prep/stats_lent.mojo; float32 widened there for a function of binary64), and its answers stay
there (`MaskedCall.lends`, `_Ask.give`), but for mannwhitneyu's, which the host puts together from two tests' numbers, and the mapping
that count_tied_groups answers, whose keys are numbers it found.

CARE: everything here runs once per call. State: none: a second binary compiling this file holds nothing."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dmul, dsub, dw
from core.device_lent import is_lent_word, lent_address
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_field_dims, fn_ints, fn_item_bytes, fn_lent, fn_numbers,
    fn_table_call,
)
from core.prep_stage_words import FI_BASE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.result_array import RESULT_LAYOUT_DEVICE, ResultArray, ResultNesting
from core.result_store import result_at, result_field, result_release
from core.special_d64 import sd_ndtri
from core.tails64 import TAIL_TWO_SIDED, normal_p
from x_prep.axis_plan import _Plan, _count, _plan_of
from x_prep.fn_prog_run import fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_sel
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER
from x_prep.stats_entry import (
    STATS_FN_ADDRESSES, STATS_FN_FLOATS, STATS_FN_INTS, STATS_FN_MANNWHITNEYU, STATS_FN_METHOD_ASYMPTOTIC, STATS_FN_TTEST_1SAMP,
    STATS_FN_TTEST_IND, STATS_FN_TTEST_REL, stats_fn_entry_v1,
)
from x_prep.ks_there import KsRecords
from x_prep.scorecard_table import SC_OP_KS, ks_two_sample_plan
from x_prep.stats_finish import FI_ANY, FI_GATE
from x_prep.stats_lent import StatsLent
from x_prep.stats_ktests_entry import (
    _ks_fields, SK_FN_ADDRESSES, SK_FN_FLOATS, SK_FN_FRIEDMAN, SK_FN_INTS, SK_FN_KRUSKAL, SK_FN_KS_1SAMP, SK_FN_KURTOSISTEST, SK_FN_NORMALTEST,
    SK_FN_SKEWTEST, _fill, _nan64, ks_two_sample_method, ks_two_samples, stats_ktests_fn_v1,
)
from x_prep.stats_masked import (
    MA_APART, MA_BLANK, MA_BOUND, MA_CUT, MA_DAVIS_VAR, MA_ENDS, MA_FILL_WIDE, MA_FOURTHS, MA_GROUPS, MA_HIGH, MA_HIGH_OPEN,
    MA_HISTOGRAM, MA_HOLE, MA_JARRETT_FIN, MA_LEAVE, MA_LEAVE_FIN, MA_LEAVE_MIX, MA_LEAVE_TERMS, MA_LOW, MA_LOW_OPEN, MA_MEAN, MA_MEDIAN_CI,
    MA_MEDIAN_ERROR, MA_MEDIANS, MA_NAN_OUTSIDE, MA_POSITION, MA_RANK, MA_REPLACE, MA_ROUND_HIGH, MA_ROUND_LOW, MA_ROW, MA_RUNS,
    MA_RUN_TAKE, MA_SEASON, MA_SEASON_ALL, MA_SEASON_COV, MA_SEASON_FIN, MA_SEASON_PAIR, MA_SIGN, MA_SLOPE, MA_SPREAD, MA_STD, MA_STDE,
    MA_TIES, MA_TILE, MA_VAR, MA_FILL, MA_KENDALL, MA_MIDDLE, MA_TRIM_ENDS, MA_NO_NUMBER, MA_NONE,
)
from x_prep.stats_masked_run import (
    Lines, Masked, MaskedCall, Sorted, lines_of, masks_agree, masks_there, medians_of, moments_of, nan_there, sorted_keys, sorted_of,
    spread_over, unlaid,
)
from x_prep.stats_measures_entry import (
    SM_FN_ADDRESSES, SM_FN_DESCRIBE, SM_FN_FLOATS, SM_FN_F_ONEWAY, SM_FN_INTS, SM_FN_SEM, SM_FN_SPEARMANR,
    _LIST_WORDS, _Request, _axis_form, _copy_words, _first_array, _laid, _list_count, _list_item, _mint,
    _read_d, _refuse_if, _second_array, _single_plan, _words, _AXIS_NONE, _MAX_LINE, _NP_OMIT, _NP_RAISE, kendall_counts, kendall_flags,
    kendall_workspace, stats_measures_fn_v1,
)
from x_prep.stats_measures import SM_KT_PLAIN
from x_prep.stats_nulls import SN_CUM, SN_DAVIS, SN_DAVIS_FIN, SN_GIVEN, SN_JARRETT, SN_MASKED, SN_SUM
from x_prep.stats_nulls_run import line_sums, widened
from x_prep.stats_pairs_entry import (
    SV_FN_ADDRESSES, SV_FN_BRUNNERMUNZEL, SV_FN_FLOATS, SV_FN_INTS, SV_FN_LINREGRESS, SV_FN_POINTBISERIALR, SV_FN_SIEGELSLOPES,
    SV_FN_THEILSLOPES, stats_pairs_fn_v1,
)
from x_prep.stats_shares_entry import SW_FN_ADDRESSES, SW_FN_CHISQUARE, SW_FN_FLOATS, SW_FN_INTS, stats_shares_fn_v1
from x_prep.stats_summary import SU_FORM, SU_REC, SUF_MEAN, SUT_SUM
from core.prep_stage_words import SU_BASE
from x_prep.stats_summary_entry import (
    SU_FN_ADDRESSES, SU_FN_FLOATS, SU_FN_GMEAN, SU_FN_HMEAN, SU_FN_INTS, SU_FN_KURTOSIS, SU_FN_MODE, SU_FN_MOMENT, SU_FN_SKEW,
    SU_FN_TMAX, SU_FN_TMEAN, SU_FN_TMIN, SU_FN_TSEM, SU_FN_TVAR, SU_FN_VARIATION, SU_FN_ZMAP, _blocks_of, _paired_plan, _two_plans,
    stats_summary_fn_v1,
)
from x_prep.stats_transforms_entry import obrien_stages

comptime MA_FN_ABI = "mojolearn.stats.mstats.v1"
comptime MA_FN_GMEAN = 0
comptime MA_FN_HMEAN = 1
comptime MA_FN_MOMENT = 2
comptime MA_FN_SKEW = 3
comptime MA_FN_KURTOSIS = 4
comptime MA_FN_VARIATION = 5
comptime MA_FN_TMEAN = 6
comptime MA_FN_TVAR = 7
comptime MA_FN_TSEM = 8
comptime MA_FN_TMIN = 9
comptime MA_FN_TMAX = 10
comptime MA_FN_ZMAP = 11
comptime MA_FN_ZSCORE = 12
comptime MA_FN_DESCRIBE = 13
comptime MA_FN_SEM = 14
comptime MA_FN_MODE = 15
comptime MA_FN_TTEST_1SAMP = 16
comptime MA_FN_TTEST_REL = 17
comptime MA_FN_TTEST_IND = 18
comptime MA_FN_MANNWHITNEYU = 19
comptime MA_FN_PEARSONR = 20
comptime MA_FN_POINTBISERIALR = 21
comptime MA_FN_LINREGRESS = 22
comptime MA_FN_THEILSLOPES = 23
comptime MA_FN_SIEGELSLOPES = 24
comptime MA_FN_BRUNNERMUNZEL = 25
comptime MA_FN_SPEARMANR = 26
comptime MA_FN_KENDALLTAU = 27
comptime MA_FN_KS_1SAMP = 28
comptime MA_FN_KS_2SAMP = 29
comptime MA_FN_SKEWTEST = 30
comptime MA_FN_KURTOSISTEST = 31
comptime MA_FN_NORMALTEST = 32
comptime MA_FN_CHISQUARE = 33
comptime MA_FN_KRUSKAL = 34
comptime MA_FN_F_ONEWAY = 35
comptime MA_FN_FRIEDMAN = 36
comptime MA_FN_OBRIEN = 37
comptime MA_FN_ARGSTOARRAY = 38
comptime MA_FN_TRIM = 39
comptime MA_FN_TRIMA = 40
comptime MA_FN_TRIMR = 41
comptime MA_FN_TRIMBOTH = 42
comptime MA_FN_TRIMTAIL = 43
comptime MA_FN_WINSORIZE = 44
comptime MA_FN_TRIMMED_MEAN = 45
comptime MA_FN_TRIMMED_VAR = 46
comptime MA_FN_TRIMMED_STD = 47
comptime MA_FN_TRIMMED_STDE = 48
comptime MA_FN_MQUANTILES = 49
comptime MA_FN_SCOREATPERCENTILE = 50
comptime MA_FN_HDQUANTILES = 51
comptime MA_FN_HDMEDIAN = 52
comptime MA_FN_HDQUANTILES_SD = 53
comptime MA_FN_IDEALFOURTHS = 54
comptime MA_FN_PLOTTING_POSITIONS = 55
comptime MA_FN_MEPPF = 56
comptime MA_FN_RANKDATA = 57
comptime MA_FN_MEDIAN_CIHS = 58
comptime MA_FN_MJCI = 59
comptime MA_FN_MQUANTILES_CIMJ = 60
comptime MA_FN_COMPARE_MEDIANS = 61
comptime MA_FN_RSH = 62
comptime MA_FN_FIND_REPEATS = 63
comptime MA_FN_COUNT_TIED = 64
comptime MA_FN_MSIGN = 65
comptime MA_FN_SEN = 66
comptime MA_FN_KT_SEASONAL = 67
comptime MA_FN_KSTEST = 68
comptime MA_FN_TRIMMED_MEAN_CI = 69
comptime MA_FN_STDE_MEDIAN = 70
#: SciPy's second names (kruskal, ks_2samp, ttest_1samp): the first one's operation from the entry's first line on
comptime MA_FN_KRUSKALWALLIS = 71
comptime MA_FN_KS_TWOSAMP = 72
comptime MA_FN_TTEST_ONESAMP = 73
comptime MA_FN_OPERATION_COUNT = 74
comptime MA_FN_OPERATIONS = "0 gmean -;1 hmean -;2 moment moment;3 skew -;4 kurtosis -;5 variation ddof;6 tmean limits;7 tvar limits;8 tsem limits;9 tmin lowerlimit;10 tmax upperlimit;11 zmap ddof;12 zscore ddof;13 describe ddof;14 sem ddof;15 mode -;16 ttest_1samp -;17 ttest_rel -;18 ttest_ind -;19 mannwhitneyu -;20 pearsonr -;21 pointbiserialr -;22 linregress -;23 theilslopes alpha;24 siegelslopes -;25 brunnermunzel -;26 spearmanr -;27 kendalltau -;28 ks_1samp -;29 ks_2samp -;30 skewtest -;31 kurtosistest -;32 normaltest -;33 chisquare ddof;34 kruskal -;35 f_oneway -;36 friedmanchisquare -;37 obrientransform -;38 argstoarray -;39 trim limits;40 trima limits;41 trimr limits;42 trimboth proportiontocut;43 trimtail proportiontocut;44 winsorize limits;45 trimmed_mean limits;46 trimmed_var limits;47 trimmed_std limits;48 trimmed_stde limits;49 mquantiles alphap;50 scoreatpercentile per;51 hdquantiles -;52 hdmedian -;53 hdquantiles_sd -;54 idealfourths -;55 plotting_positions alpha;56 meppf alpha;57 rankdata -;58 median_cihs alpha;59 mjci -;60 mquantiles_cimj alpha;61 compare_medians_ms -;62 rsh -;63 find_repeats -;64 count_tied_groups -;65 msign -;66 sen_seasonal_slopes -;67 kendalltau_seasonal -;68 kstest -;69 trimmed_mean_ci limits;70 stde_median -;71 kruskalwallis -;72 ks_twosamp -;73 ttest_onesamp -"
comptime MA_FN_ADDRESSES = 8
comptime MA_FN_INTS = 58
comptime MA_FN_FLOATS = 6
#: the scorecard operations entry's address slot (metricsfn/function_rows_f2a.mojo fills it)
comptime MA_FN_TABLE_SLOT = 7

comptime _A_NUMBERS = 2
comptime _A_AXES = 3
comptime _A_MASK = 4
comptime _A_ORDERS = 6
comptime _Q_AXIS_FORM = 18
comptime _Q_AXIS = 19
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_ONE = 23
comptime _Q_TWO = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_LOW = 26
comptime _Q_HIGH = 27
comptime _Q_LOW_CLOSED = 28
comptime _Q_HIGH_CLOSED = 29
comptime _Q_NUMBERS = 30
comptime _Q_AXES_COUNT = 32
comptime _Q_CODE = 33
comptime _Q_WORD = 34
comptime _Q_DTYPE = 53
comptime _Q_NUMBERS_DTYPE = 57
comptime _Q_MASKS = 35
#: where the other tables of scipy.stats have the dtype words of their first two arrays: the summaries', the measures', x_prep/stats_entry
#: .mojo's (ttest_1samp's popmean is its second array), the pairs', the k-sample tests' and the shares'
comptime _SU_DTYPES = 37
comptime _SM_DTYPES = 34
comptime _TT_DTYPES = 14
comptime _SV_DTYPES = 70
comptime _SK_DTYPES = 42
comptime _SW_DTYPES = 52
comptime _F_LOW = 0
comptime _F_HIGH = 1
comptime _F_DDOF = 2
comptime _F_FIRST = 3
comptime _F_SECOND = 4
comptime _F_ORDER = 5

#: the words the other tables of scipy.stats have at one place (as the measures'): the alternative, nan_policy, the method, keepdims
comptime _T_ALT = 20
comptime _T_POLICY = 21
comptime _T_METHOD = 22
comptime _T_KEEPDIMS = 25
#: the summaries' word for a zmap of an array by itself (x_prep/stats_summary_entry.mojo)
comptime _SU_ITSELF = 26
#: the summaries' and the measures' words for a skewness and a kurtosis of 0 where the values are all equal
comptime _SU_LEVEL = 28
comptime _SM_LEVEL = 23
#: x_prep/stats_entry.mojo's nan_policy
comptime _TT_POLICY = 7
#: kendalltau's method word (as the measures')
comptime _KT_EXACT = 2
#: the most slopes sen_seasonal_slopes sorts, as theilslopes
comptime _MOST_SLOPES = 268435456

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


# ================================================================================================ another entry's request


struct _Ask(Movable):
    """The request of a function of another table of scipy.stats, its words 0 until they are written."""
    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]
    #: the int word of its first array's dtype, the second's behind it
    var dtypes: Int

    def __init__(out self, addresses: Int, ints: Int, floats: Int, dtypes: Int):
        self.a = List[Int](length=addresses, fill=0)
        self.q = List[Int](length=ints, fill=0)
        self.f = List[Float64](length=floats, fill=0.0)
        self.dtypes = dtypes

    def give(mut self, there: Bool, k: Int, word: Int, words: Int, wide: Bool) raises:
        """Array k (0 or 1), `words` 4-byte words at address word `word`. `there`: the call was lent an array, so one on the device is
        lent on with its device address, and the function's answers stay there."""
        self.a[k] = word
        if there and is_lent_word(word):
            self.a[k] = lent_address(word, words)
            self.q[self.dtypes + k] = (FN_F64 if wide else FN_F32) | DEVICE_ARRAY_BIT

    def shared(mut self, a: FnIntPtr, q: FnIntPtr):
        """What this request and the asked one have at the same places: both arrays' extents, the axis, the alternative, nan_policy."""
        for k in range(18):  # small-loop(two ranks and their extents)
            self.q[k] = q[unsafe_offset=k]
        self.q[_Q_AXIS_FORM] = q[unsafe_offset=_Q_AXIS_FORM]
        self.q[_Q_AXIS] = q[unsafe_offset=_Q_AXIS]
        self.q[_Q_ALT] = q[unsafe_offset=_Q_ALT]
        self.q[_Q_NAN_POLICY] = q[unsafe_offset=_Q_NAN_POLICY]
        self.q[_Q_AXES_COUNT] = q[unsafe_offset=_Q_AXES_COUNT]
        self.a[_A_AXES] = a[unsafe_offset=_A_AXES]


@always_inline
def _holds_f64(x: ResultArray) -> Bool:
    """Whether a RESULT's field is of float64, on the host or on the device."""
    return (x.dtype & ~RESULT_LAYOUT_DEVICE) == FN_F64


def _missing_everywhere(handle: Int) raises:
    """Every float64 answer of a RESULT NaN: the few numbers of one test with a NaN in its samples."""
    var held = result_at(handle)
    for k in range(len(held[].arrays)):  # small-loop(the answer's fields)
        if held[].arrays[k].on_device():
            if _holds_f64(held[].arrays[k]):
                nan_there(held[].arrays[k].device_word(0), held[].arrays[k].count())
        elif held[].arrays[k].dtype == FN_F64:
            _fill(Int(held[].arrays[k].data.unsafe_ptr()), held[].arrays[k].count(), _nan64())


struct _Blanks(Movable):
    """By which slices an answer of one value a slice is NaN where a NaN counts: each array's plan. `scores`: the answer has a value for
    every one of the first array's instead, and the slices are those of the last array (what the scores are taken by; a NaN among the
    scored values is one score's)."""
    var plans: List[_Plan]
    var scores: Bool

    def __init__(out self, var plans: List[_Plan], scores: Bool = False):
        self.plans = plans^
        self.scores = scores

    def reads(self, k: Int) -> Bool:
        """Whether a NaN of array k makes a slice of the answer NaN."""
        return not self.scores or k == len(self.plans) - 1


def _blanked(handle: Int, a: FnIntPtr, q: FnIntPtr, union: Bool, wide: Bool, b: _Blanks) raises:
    """The float64 answers of `handle` with NaN for every slice that has a NaN that counts (only a call that has one comes here): the
    mean of each slice's words of MA_HOLE, NaN there and 0 elsewhere, by the summary statistics' stages. `wide`: the call's arrays are
    binary64."""
    var d = b.plans[0].d
    if d == 1:
        _missing_everywhere(handle)
        return
    var m = MaskedCall()
    var arrays = List[Masked]()
    for k in range(len(b.plans)):  # small-loop(the call's arrays: at most two)
        arrays.append(m.array(a, q, k, wide))
    var bad = List[Int]()
    for k in range(len(arrays)):  # small-loop(as above)
        if not b.reads(k):
            continue
        var beside = arrays[1 - k].mask if union and len(arrays) == 2 else -1
        var hole = m.prog.work(arrays[k].count)
        prep_program_stage(m.prog.program, SN_MASKED + MA_HOLE, arrays[k].count, arrays[k].x, arrays[k].mask, beside, 1 if wide else 0, hole)
        var n = b.plans[k].n
        var lines = _laid(m.prog, hole, arrays[k].dims, b.plans[k], True)
        var nb = _blocks_of(n)
        var par = _words(m.prog, List[D64](length=7, fill=D64_ZERO))
        var rec = m.prog.work(2 * SU_REC * d * nb)
        prep_program_stage(m.prog.program, SU_BASE + SUT_SUM, d * nb, lines, n, nb, -1, rec, 0, par, 0, 0, 1)
        var means = m.prog.work(2 * d)
        prep_program_stage(m.prog.program, SU_FORM + SUF_MEAN, d, rec, nb, 0, par, 0, means)
        bad.append(means)
    var tests = d
    if b.scores:
        # (the kept axes of both arrays are the same)
        tests = _count(b.plans[0].tgt)
        var over = m.prog.work(2 * tests)
        spread_over(m.prog, bad[0], b.plans[0], over)
        bad[0] = over
    if len(bad) < 2:
        bad.append(-1)
    var held = result_at(handle)
    var ats = List[Int]()
    var tos = List[Int]()
    var words = List[Int]()
    for k in range(len(held[].arrays)):  # small-loop(the answer's fields)
        var count = held[].arrays[k].count()
        if not _holds_f64(held[].arrays[k]) or count == 0:
            continue
        var there = held[].arrays[k].on_device()
        var to = held[].arrays[k].device_word(0) if there else Int(held[].arrays[k].data.unsafe_ptr())
        var src = m.own(to, 2 * count, FN_F64 | DEVICE_ARRAY_BIT if there else 0)
        var o = m.prog.alloc(2 * count)
        prep_program_stage(m.prog.program, SN_MASKED + MA_BLANK, count, src, bad[0], bad[1], o, tests)
        if there:  # (the answer's own device words again, once the program has run)
            m.lent.kept.append(o)
            m.lent.kept.append(2 * count)
            m.lent.kept.append(m.lent.slots.slot(to, 2 * count))
            continue
        ats.append(o)
        tos.append(to)
        words.append(2 * count)
    var ran = fn_prog_run_kept(fn_select_plan().route, m.prog, m.owners, m.lent.sources, m.lent.kept)
    for k in range(len(ats)):  # small-loop(the answer's fields)
        _copy_words(tos[k], ran.address(), ats[k], words[k])
    _ = ran^  # read above
    m.keep()


comptime _MISSING_TEXT = "ValueError: The input contains nan values"


def _raise_missing() raises:
    raise Error(String(_MISSING_TEXT))


struct _Marks(Movable):
    """The mask of an answer of one value a slice, where SciPy answers a masked array: 1 for a slice without a value that counts, or with
    no more of them than `ddof`. `wanted`: the call answers one. Of a call whose answers stay on the device its words may lie there: `word`
    (0: none) names them, and `held` is the program that made them."""
    var wanted: Bool
    var ddof: Float64
    var each: List[Float32]
    var word: Int
    var held: List[MaskedCall]

    def __init__(out self, wanted: Bool, ddof: Float64 = 0.0):
        self.wanted = wanted
        self.ddof = ddof
        self.each = List[Float32]()
        self.word = 0
        self.held = List[MaskedCall]()

    def alike(mut self, pl: _Plan):
        """Every slice has all of its n values."""
        var none = pl.n < 1 or Float64(pl.n) <= self.ddof
        self.each = List[Float32](length=pl.d, fill=Float32(1) if none else Float32(0))

    def take(mut self, m: MaskedCall, at: Int, d: Int):
        """The d host words at `at` of the run (`MaskedCall.none_left`)."""
        self.each = List[Float32](length=max(d, 1), fill=Float32(0))
        _copy_words(Int(self.each.unsafe_ptr()), m.ran[0].address(), at, d)


def _marked(result: Int, handle: Int, marks: _Marks) raises:
    """The call's RESULT: the function's one answer, and beside it its mask (several moments: the same for each)."""
    var held = result_at(handle)
    var shape = fn_field_dims(held[].arrays[0])
    var count = _count(shape)
    var fields = _two_named("result", "mask", FN_F32)
    if held[].arrays[0].on_device():
        var lent = StatsLent()
        lent.there.answers.there = True
        lent.carry(fields, 0, shape, lent.there.slots.word(held[].arrays[0].device_word(0), 2 * count, True))
        masks_there(lent, fields, 1, shape, marks.word, marks.each[0] if marks.word == 0 else Float32(0), _slices_of(marks, count))
        lent.close(fields)  # (it waits: the function's own answer and the mask's words are read)
        lent.keep()
        _ = len(marks.held)
        result_release(handle)
        _mint(result, fields)
        return
    _copy_words(fields.alloc(0, shape), Int(held[].arrays[0].data.unsafe_ptr()), 0, 2 * count)
    var to = fields.alloc(1, shape)
    var d = len(marks.each)
    if count > 0:
        for k in range(count // d):  # small-loop(the orders of a moment: one but for a list of them)
            _copy_words(to + 4 * k * d, Int(marks.each.unsafe_ptr()), 0, d)
    result_release(handle)
    _mint(result, fields)


def _slices_of(marks: _Marks, count: Int) -> Int:
    """How many slices a mask is of (`count`: the answer's values, where it is the same for all of them)."""
    return len(marks.each) if marks.word != 0 else count


def _filled_call(entry: NativeDescriptorCall, operation: Int, mut ask: _Ask, policy_at: Int, policy: Int, arrays: Int, union: Bool,
                 wide: Bool, a: FnIntPtr, q: FnIntPtr, b: _Blanks) raises -> Int:
    """`_filled_marked` of a function whose answer has no mask."""
    var marks = _Marks(False)
    return _filled_marked(entry, operation, ask, policy_at, policy, arrays, union, wide, a, q, b, marks)


def _filled_marked(entry: NativeDescriptorCall, operation: Int, mut ask: _Ask, policy_at: Int, policy: Int, arrays: Int, union: Bool,
                   wide: Bool, a: FnIntPtr, q: FnIntPtr, b: _Blanks, mut marks: _Marks) raises -> Int:
    """The RESULT of function `operation` of `entry` over the call's first arrays (one or two), filled (module note FILLED). `union`: the
    two are paired value by value, and a masked value takes the one beside it with it. `wide`: the function reads binary64. `marks`:
    the mask of the first array's slices, where it is wanted."""
    var m = MaskedCall()
    if a[unsafe_offset=_A_MASK] == 0 and a[unsafe_offset=_A_MASK + 1] == 0:
        # no mask: the function itself, over the caller's own arrays
        for k in range(arrays):  # small-loop(the arrays)
            var x = fn_array(a, q, k, 9 * k, -1)
            ask.give(True, k, x.address, x.count() * (2 if wide else 1), wide)
        ask.q[policy_at] = policy
        if marks.wanted:
            marks.alike(b.plans[0])
        var plain = native_descriptor_call(entry, operation, ask.a, ask.q, ask.f)
        m.keep()
        return plain
    var given = List[Masked]()
    for k in range(arrays):  # small-loop(the arrays)
        given.append(m.array(a, q, k, wide))
    var paired = union and arrays == 2
    if paired:
        masks_agree(given[0].count, given[1].count)
    for k in range(arrays):  # small-loop(the arrays)
        _ = m.filled(given[k], given[1 - k].mask if paired else -1, wide)
    var none = m.none_left(given[0], b.plans[0], marks.ddof) if marks.wanted and given[0].count > 0 else -1
    var stays = m.stays(none, b.plans[0].d) if none >= 0 and m.lends() and b.plans[0].d > 0 else -1
    m.run()
    if stays >= 0:
        marks.word = m.words[stays]
        marks.each = List[Float32](length=b.plans[0].d, fill=Float32(0))  # (how many there are)
    elif none >= 0:
        marks.take(m, none, b.plans[0].d)
    elif marks.wanted:
        marks.alike(b.plans[0])
    var missing = 0
    for k in range(arrays):  # small-loop(the arrays)
        ask.give(m.lends() and given[k].count > 0, k, m.words[k] if given[k].count > 0 else a[unsafe_offset=k],
                 given[k].count * (2 if wide else 1), wide)
        if b.reads(k) or policy == _NP_RAISE:
            missing += m.missing(k)
    if missing > 0 and policy == _NP_RAISE:
        _raise_missing()
    ask.q[policy_at] = _NP_OMIT
    var handle = native_descriptor_call(entry, operation, ask.a, ask.q, ask.f)
    m.keep()
    if missing > 0 and policy != _NP_OMIT:
        _blanked(handle, a, q, paired, wide, b)
    if stays >= 0:
        marks.held.append(m^)  # (its words are read once more)
    return handle


@always_inline
def _give(result: Int, handle: Int):
    """The call's RESULT word."""
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle


# ================================================================================================ the summaries and scores


def _summary(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """gmean(a, axis=0, dtype=None, weights=None, *, nan_policy, keepdims), hmean, moment(a, moment=1, axis=0), skew(a, axis=0,
    bias=True), kurtosis(a, axis=0, fisher=True, bias=True), variation(a, axis=0, ddof=0), mode(a, axis=0) and zmap(scores, compare,
    axis=0, ddof=0, nan_policy='propagate')."""
    var ask = _Ask(SU_FN_ADDRESSES, SU_FN_INTS, SU_FN_FLOATS, _SU_DTYPES)
    ask.shared(a, q)
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var arrays = 2 if ya.given() else 1
    ask.f[3] = f[unsafe_offset=_F_DDOF]
    var asked: Int
    var union = False
    var plans = List[_Plan]()
    if operation == MA_FN_GMEAN or operation == MA_FN_HMEAN:
        asked = SU_FN_GMEAN if operation == MA_FN_GMEAN else SU_FN_HMEAN
        ask.q[_T_KEEPDIMS] = q[unsafe_offset=_Q_KEEPDIMS]
        union = arrays == 2 and _same(xa.dims, ya.dims)
        if arrays == 2:
            plans.append(_paired_plan(a, q, xa.dims, ya.dims))
            plans.append(plans[0].copy())
    elif operation == MA_FN_MOMENT:
        asked = SU_FN_MOMENT
        ask.f[2] = f[unsafe_offset=_F_ORDER]
        ask.a[2] = a[unsafe_offset=_A_ORDERS]
        ask.q[29] = q[unsafe_offset=_Q_WORD]
        ask.q[30] = q[unsafe_offset=_Q_NUMBERS]
    elif operation == MA_FN_SKEW or operation == MA_FN_KURTOSIS:
        asked = SU_FN_SKEW if operation == MA_FN_SKEW else SU_FN_KURTOSIS
        ask.q[26] = q[unsafe_offset=_Q_ONE]
        ask.q[27] = q[unsafe_offset=_Q_TWO]
        ask.q[_SU_LEVEL] = 1
    elif operation == MA_FN_VARIATION:
        asked = SU_FN_VARIATION
    elif operation == MA_FN_MODE:
        asked = SU_FN_MODE
        ask.q[_T_KEEPDIMS] = 0 if _axis_form(q) == _AXIS_NONE else 1
    else:
        asked = SU_FN_ZMAP
        var two = _two_plans(a, q, xa.dims, ya.dims, "operands could not be broadcast together", True)
        plans.append(two.x.copy())
        plans.append(two.y.copy())
    if len(plans) == 0:
        plans.append(_single_plan(a, q, xa.dims))
    if operation == MA_FN_MOMENT or operation == MA_FN_SKEW or operation == MA_FN_KURTOSIS or operation == MA_FN_VARIATION:
        var marks = _Marks(True, f[unsafe_offset=_F_DDOF] if operation == MA_FN_VARIATION else 0.0)
        var answer = _filled_marked(stats_summary_fn_v1, asked, ask, _T_POLICY, q[unsafe_offset=_Q_NAN_POLICY], 1, False, False, a, q,
                                    _Blanks(plans^), marks)
        _marked(result, answer, marks)
        return
    var handle = _filled_call(stats_summary_fn_v1, asked, ask, _T_POLICY, q[unsafe_offset=_Q_NAN_POLICY], arrays, union, False, a, q,
                              _Blanks(plans^, operation == MA_FN_ZMAP))
    _give(result, handle)


def _same(x: List[Int], y: List[Int]) -> Bool:
    if len(x) != len(y):
        return False
    for k in range(len(x)):  # small-loop(the axes)
        if x[k] != y[k]:
            return False
    return True


def _measures(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """describe(a, axis=0, ddof=0, bias=True), sem(a, axis=0, ddof=1) and spearmanr(x, y=None, use_ties=True, axis=None,
    nan_policy='propagate', alternative='two-sided')."""
    var ask = _Ask(SM_FN_ADDRESSES, SM_FN_INTS, SM_FN_FLOATS, _SM_DTYPES)
    ask.shared(a, q)
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var arrays = 2 if ya.given() else 1
    ask.f[3] = f[unsafe_offset=_F_DDOF]
    var asked: Int
    var plans = List[_Plan]()
    var union = False
    if operation == MA_FN_SPEARMANR:
        # one test, or the matrix of every pair: a NaN that counts makes the whole answer NaN, as SciPy's does
        var every: List[Bool] = [True]
        plans.append(_plan_of([xa.count()], every, -1))
        if arrays == 2:
            plans.append(_plan_of([ya.count()], every, -1))
            union = _same(xa.dims, ya.dims)
        asked = SM_FN_SPEARMANR
    else:
        plans.append(_single_plan(a, q, xa.dims))
        asked = SM_FN_SEM
        if operation == MA_FN_DESCRIBE:
            asked = SM_FN_DESCRIBE
            ask.q[24] = q[unsafe_offset=_Q_ONE]
            ask.q[_SM_LEVEL] = 1
        else:
            var marks = _Marks(True, f[unsafe_offset=_F_DDOF])
            var answer = _filled_marked(stats_measures_fn_v1, asked, ask, _T_POLICY, q[unsafe_offset=_Q_NAN_POLICY], 1, False, False, a, q,
                                        _Blanks(plans^), marks)
            _marked(result, answer, marks)
            return
    var handle = _filled_call(stats_measures_fn_v1, asked, ask, _T_POLICY, q[unsafe_offset=_Q_NAN_POLICY], arrays, union, False, a, q,
                              _Blanks(plans^))
    _give(result, handle)


def _kendalltau(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """kendalltau(x, y, use_ties=True, use_missing=False, method='auto', alternative='two-sided') of two flattened samples: the counts
    of stats.kendalltau (`kendall_counts`) over the pairs that are not masked, in this call's one program. use_missing: every masked
    pair has the mean rank in both samples, so with each other pair it agrees where that one lies on one side of the mean rank in
    both (MA_MIDDLE) and disagrees where it lies on two; n and the ties stay those of the pairs that are not masked, as SciPy's."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, False)
    var y = m.array(a, q, 1, False)
    _need_pairs(x.count, y.count, "kendalltau")
    var n = x.count
    if n > _MAX_LINE:
        raise Error("ValueError: kendalltau: at most " + String(_MAX_LINE) + " pairs are counted, got " + String(n))
    var names: List[String] = [String("statistic"), String("pvalue"), String("correlation")]
    var fields = FnResult(names^, List[Int](length=3, fill=FN_F64))
    var one = List[Int]()
    if n == 0:
        _no_values(fields, [one.copy(), one.copy(), one.copy()], result)
        return
    var method = q[unsafe_offset=_Q_METHOD]
    var wlen = kendall_workspace(method, n, 1, True)
    var tally = m.tally(x, y.mask)
    var beside = m.tally(y, x.mask)
    var fx = m.prog.work(n)
    var fy = m.prog.work(n)
    prep_program_stage(m.prog.program, SN_MASKED + MA_FILL, n, x.x, x.mask, y.mask, fx)
    prep_program_stage(m.prog.program, SN_MASKED + MA_FILL, n, y.x, x.mask, y.mask, fy)
    var counts = kendall_counts(m.prog, fx, fy, n, 1)
    var sides = -1
    if q[unsafe_offset=_Q_TWO] != 0:
        var rx = _middle_ranks(m.prog, fx, n)
        var ry = _middle_ranks(m.prog, fy, n)
        var each = m.prog.work(4 * n)
        prep_program_stage(m.prog.program, SN_MASKED + MA_MIDDLE, 2 * n, rx.x, ry.x, n, rx.mask, each)
        sides = line_sums(m.prog, each, -1, -1, -1, n, 2, False, -1)
    var ws = m.prog.work(max(2 * wlen, 1))
    var o = m.prog.alloc(4)
    var beyond = m.prog.alloc(1)
    var tied = m.prog.alloc(1)
    var flags = kendall_flags(q[unsafe_offset=_Q_ALT], method, True)
    if q[unsafe_offset=_Q_ONE] == 0:
        flags |= SM_KT_PLAIN
    prep_program_stage(m.prog.program, SN_MASKED + MA_KENDALL, 1, counts.ties, counts.joint, counts.against, counts.kept, n, flags, ws, wlen, o,
                       o + 2, beyond, tied, sides)
    if m.lends():
        _nan_unless_whole(m.prog, tally + 2, beside + 2, o, 2)
        for k in range(3):  # small-loop(the answers, as below)
            _ = m.lent.answer(fields, k, one, o + 2 if k == 1 else o)
    var ran = m.lent.run(fn_select_plan().route, m.prog, m.owners, fields) if m.lends() else fn_prog_run_kept(
        fn_select_plan().route, m.prog, m.owners, m.lent.sources, m.lent.kept)
    var arena = ran.address()
    var missing = Int(_read_d(arena, tally + 2)) + Int(_read_d(arena, beside + 2)) > 0
    if not missing:
        if method == _KT_EXACT:
            _refuse_if(arena, tied, "ValueError: Ties found, exact method cannot be used.")
        _refuse_if(arena, beyond, "ValueError: kendalltau: use_missing=True: the masked pairs count more concordant pairs than the others "
                   + "have in all, which has no exact p-value: use method='asymptotic'")
    for k in range(0 if m.lends() else 3):  # small-loop(the statistic, its p-value, and the statistic under its older name)
        var to = fields.alloc(k, one)
        if missing:
            _fill(to, 1, _nan64())
        else:
            _copy_words(to, arena, o + 2 if k == 1 else o, 2)
    _ = ran^  # read above
    m.keep()
    _mint(result, fields)


def _nan_unless_whole(mut prog: EncProgram, one: Int, other: Int, answers: Int, count: Int):
    """`count` binary64 answers at arena `answers` made NaN where one of the 64-bit counts of missing values at `one` and `other` is not 0:
    what the host does to answers that come home."""
    var flag = prog.work(1)
    prep_program_stage(prog.program, FI_BASE + FI_ANY, 1, one, other, flag)
    prep_program_stage(prog.program, FI_BASE + FI_GATE, count, answers, flag)


def _middle_ranks(mut prog: EncProgram, filled: Int, n: Int) raises -> Masked:
    """The average ranks of n float32 words whose masked ones are NaN, a masked one's 0 (`x`), and the int word that counts the others
    (`mask`)."""
    var wide = Masked(widened(prog, filled, n), -1, n, [n], True)
    var s = sorted_of(prog, Lines(wide.x, _nan_masked(prog, wide), n, 1))
    return Masked(_ranks_of(prog, s, False), s.kept, n, [n], True)


def _own_scores(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """zscore(a, axis=0, ddof=0, nan_policy='propagate'): zmap of the array by itself, over one filled array."""
    var ask = _Ask(SU_FN_ADDRESSES, SU_FN_INTS, SU_FN_FLOATS, _SU_DTYPES)
    ask.shared(a, q)
    for k in range(9):  # small-loop(a rank and its extents)
        ask.q[9 + k] = ask.q[k]
    ask.f[3] = f[unsafe_offset=_F_DDOF]
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var m = MaskedCall()
    var x = m.array(a, q, 0, False)
    _ = m.filled(x, -1, False)
    m.run()
    var missing = m.missing(0)
    if missing > 0 and policy == _NP_RAISE:
        _raise_missing()
    for k in range(2):  # small-loop(the array, and it again as what it is compared with)
        ask.give(m.lends() and x.count > 0, k, m.words[0] if x.count > 0 else a[unsafe_offset=0], x.count, False)
    ask.q[_SU_ITSELF] = 1
    ask.q[_T_POLICY] = _NP_OMIT
    var handle = native_descriptor_call(stats_summary_fn_v1, SU_FN_ZMAP, ask.a, ask.q, ask.f)
    m.keep()
    if missing > 0 and policy != _NP_OMIT:
        var plans: List[_Plan] = [_single_plan(a, q, x.dims)]
        _blanked(handle, a, q, False, False, _Blanks(plans^, True))
    _give(result, handle)


def _limited(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """tmean(a, limits=None, inclusive=(True, True), axis=None), tvar and tsem(..., axis=0, ddof=1), tmin(a, lowerlimit=None, axis=0,
    inclusive=True) and tmax(a, upperlimit=None, axis=0, inclusive=True): the statistic of what trima leaves. The limits are compared
    with the values in float64; the function of scipy.stats reads them in float32. tvar and tsem flatten the array first, as SciPy's
    module does, so their axis is the one the flat array has."""
    var ask = _Ask(SU_FN_ADDRESSES, SU_FN_INTS, SU_FN_FLOATS, _SU_DTYPES)
    ask.shared(a, q)
    ask.f[3] = f[unsafe_offset=_F_DDOF]
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    if operation == MA_FN_TVAR or operation == MA_FN_TSEM:
        var axis = q[unsafe_offset=_Q_AXIS]
        if _axis_form(q) != _AXIS_NONE and axis != 0 and axis != -1:
            raise Error("AxisError: axis " + String(axis) + " is out of bounds for array of dimension 1")
        x.dims = [x.count]
        ask.q[0] = 1
        ask.q[1] = x.count
        ask.q[_Q_AXIS_FORM] = _AXIS_NONE
    if x.count > 0:
        x.mask = _outside(m.prog, x, _Ends(operation, q, f), 0)
    _ = m.filled(x, -1, False)
    var pl = _plan_of(x.dims, [True], -1) if operation == MA_FN_TVAR or operation == MA_FN_TSEM else _single_plan(a, q, x.dims)
    var marks = _Marks(True, f[unsafe_offset=_F_DDOF] if operation == MA_FN_TVAR or operation == MA_FN_TSEM else 0.0)
    var none = m.none_left(x, pl, marks.ddof) if x.count > 0 else -1
    var stays = m.stays(none, pl.d) if none >= 0 and m.lends() and pl.d > 0 else -1
    m.run()
    if stays >= 0:
        marks.word = m.words[stays]
        marks.each = List[Float32](length=pl.d, fill=Float32(0))  # (how many there are)
    elif none >= 0:
        marks.take(m, none, pl.d)
    else:
        marks.alike(pl)
    ask.give(m.lends() and x.count > 0, 0, m.words[0] if x.count > 0 else a[unsafe_offset=0], x.count, False)
    ask.q[_T_POLICY] = _NP_OMIT
    var asked = SU_FN_TMEAN
    if operation == MA_FN_TSEM:
        asked = SU_FN_TSEM
    elif operation == MA_FN_TMIN:
        asked = SU_FN_TMIN
    elif operation == MA_FN_TMAX:
        asked = SU_FN_TMAX
    elif operation == MA_FN_TVAR:
        asked = SU_FN_TVAR
    var handle = native_descriptor_call(stats_summary_fn_v1, asked, ask.a, ask.q, ask.f)
    var missing = m.missing(0)
    m.keep()
    if missing > 0:
        var plans: List[_Plan] = [pl.copy()]
        _blanked(handle, a, q, False, True, _Blanks(plans^))
    if stays >= 0:
        marks.held.append(m^)  # (its words are read once more)
    _marked(result, handle, marks)


# ================================================================================================ tests of one and two samples


def _number_of(handle: Int, name: String) raises -> _F64P:
    """The one float64 of field `name` of a RESULT, where it lies."""
    var held = result_at(handle)
    return _F64P(unsafe_from_address=Int(held[].arrays[result_field(held, name)].data.unsafe_ptr()))


def _need_pairs(x: Int, y: Int, who: String) raises:
    if x != y:
        raise Error("ValueError: " + who + ": x and y must have the same number of values (their masks counted), got " + String(x)
                    + " and " + String(y))


def _t_tests(operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """ttest_1samp(a, popmean, axis=0, alternative='two-sided'), ttest_rel(a, b, axis=0, alternative), ttest_ind(a, b, axis=0,
    equal_var=True, alternative), and mannwhitneyu(x, y, use_continuity=True), the smaller of both samples' U and its normal
    p-value."""
    var ask = _Ask(STATS_FN_ADDRESSES, STATS_FN_INTS, STATS_FN_FLOATS, _TT_DTYPES)
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var one = operation == MA_FN_TTEST_1SAMP
    var whitney = operation == MA_FN_MANNWHITNEYU
    var who = String("ttest_ind")
    if one:
        who = "ttest_1samp"
    elif operation == MA_FN_TTEST_REL:
        who = "ttest_rel"
    var plans = List[_Plan]()
    for k in range(1 if one else 2):  # small-loop(the samples)
        var dims = xa.dims.copy() if k == 0 else ya.dims.copy()
        if whitney:
            dims = [_count(dims)]
        elif len(dims) > 2:
            raise Error("ValueError: " + who + ": a sample has at most two dimensions, got " + String(len(dims)))
        ask.q[2 * k] = dims[0] if len(dims) > 0 else 1
        ask.q[2 * k + 1] = dims[1] if len(dims) == 2 else 1
        ask.q[4 + k] = max(len(dims), 1)
        plans.append(_single_plan(a, q, dims))
    ask.q[6] = q[unsafe_offset=_Q_ALT]
    ask.q[8] = q[unsafe_offset=_Q_AXIS]
    ask.q[13] = 0 if _axis_form(q) == _AXIS_NONE else 1
    var asked = STATS_FN_TTEST_IND
    if one:
        asked = STATS_FN_TTEST_1SAMP
        ask.q[2] = q[unsafe_offset=_Q_NUMBERS] * max(q[unsafe_offset=_Q_NUMBERS + 1], 1)
        ask.give(True, 1, a[unsafe_offset=_A_NUMBERS], ask.q[2], False)
        ask.q[3] = 1
        ask.q[5] = 1
    elif whitney:
        asked = STATS_FN_MANNWHITNEYU
        ask.q[10] = STATS_FN_METHOD_ASYMPTOTIC
        ask.q[11] = q[unsafe_offset=_Q_ONE]
    elif operation == MA_FN_TTEST_REL:
        asked = STATS_FN_TTEST_REL
    else:
        ask.q[11] = q[unsafe_offset=_Q_ONE]
    var union = operation == MA_FN_TTEST_REL and _same(xa.dims, ya.dims)
    if not whitney:
        _give(result, _filled_call(stats_fn_entry_v1, asked, ask, _TT_POLICY, 0, 1 if one else 2, union, False, a, q, _Blanks(plans^)))
        return
    # both samples' counts decide the smaller U: the filling program always runs
    var m = MaskedCall()
    var x = m.array(a, q, 0, False)
    var y = m.array(a, q, 1, False)
    if x.count == 0 or y.count == 0:
        raise Error("ValueError: mannwhitneyu: `x` and `y` must be of nonzero size.")
    _ = m.filled(x, -1, False)
    _ = m.filled(y, -1, False)
    m.run()
    ask.a[0] = m.words[0]
    ask.a[1] = m.words[1]
    ask.q[_TT_POLICY] = _NP_OMIT
    var handle = native_descriptor_call(stats_fn_entry_v1, asked, ask.a, ask.q, ask.f)
    var missing = m.missing(0) + m.missing(1)
    var pairs = Float64(m.counted(0) * m.counted(1))
    if missing > 0:
        _missing_everywhere(handle)
    elif q[unsafe_offset=_Q_ONE] != 0 and _number_of(handle, "statistic")[] == 0.5 * pairs:
        # U is its mean: SciPy's module takes the half off all the same, |0 - 1/2| over the deviation, where stats' continuity term is 0
        # there. The test of the greater alternative has that score: it takes the half off whatever U is
        ask.q[6] = 2
        var beside = native_descriptor_call(stats_fn_entry_v1, asked, ask.a, ask.q, ask.f)
        var score = _number_of(beside, "zstatistic")[]
        _number_of(handle, "zstatistic")[] = score
        _number_of(handle, "pvalue")[] = normal_p(score, TAIL_TWO_SIDED)
        result_release(beside)
    m.keep()
    if missing == 0:
        var u = _number_of(handle, "statistic")
        u[] = min(u[], pairs - u[])
    _give(result, handle)


def _pairs(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """pearsonr(x, y), pointbiserialr(x, y), linregress(x, y=None), theilslopes(y, x=None, alpha=0.95, method='separate'), siegelslopes(y,
    x=None, method='hierarchical') and brunnermunzel(x, y, alternative='two-sided', distribution='t'), each array as one line."""
    var ask = _Ask(SV_FN_ADDRESSES, SV_FN_INTS, SV_FN_FLOATS, _SV_DTYPES)
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var arrays = 2 if ya.given() else 1
    ask.q[0] = 1
    ask.q[1] = xa.count()
    if arrays == 2:
        ask.q[9] = 1
        ask.q[10] = ya.count()
    ask.q[_T_ALT] = q[unsafe_offset=_Q_ALT]
    ask.q[_T_METHOD] = q[unsafe_offset=_Q_METHOD]
    ask.q[_Q_ONE] = q[unsafe_offset=_Q_ONE]
    ask.f[1] = f[unsafe_offset=_F_FIRST]
    var asked = SV_FN_POINTBISERIALR
    var name = String("pearsonr")
    if operation == MA_FN_POINTBISERIALR:
        name = "pointbiserialr"
    elif operation == MA_FN_LINREGRESS:
        asked = SV_FN_LINREGRESS
        name = "linregress"
    elif operation == MA_FN_THEILSLOPES:
        asked = SV_FN_THEILSLOPES
        name = "theilslopes"
    elif operation == MA_FN_SIEGELSLOPES:
        asked = SV_FN_SIEGELSLOPES
        name = "siegelslopes"
    elif operation == MA_FN_BRUNNERMUNZEL:
        asked = SV_FN_BRUNNERMUNZEL
    var paired = operation != MA_FN_BRUNNERMUNZEL
    if operation == MA_FN_LINREGRESS and arrays == 1:
        _give(result, _line_of_rows(a, q, ask))
        return
    if paired and arrays == 2:
        _need_pairs(xa.count(), ya.count(), name)
    var every: List[Bool] = [True]
    var plans: List[_Plan] = [_plan_of([xa.count()], every, -1)]
    if arrays == 2:
        plans.append(_plan_of([ya.count()], every, -1))
    # (pointbiserialr leaves a NaN out as if it were masked: SciPy's fix_invalid)
    var policy = _NP_OMIT if operation == MA_FN_POINTBISERIALR else 0
    var handle = _filled_call(stats_pairs_fn_v1, asked, ask, _T_POLICY, policy, arrays, paired, False, a, q, _Blanks(plans^))
    if operation == MA_FN_POINTBISERIALR:
        # (this module's result has the statistic under its older name)
        var held = result_at(handle)
        held[].arrays[result_field(held, "statistic")].name = String("correlation")
    _give(result, handle)


def _line_of_rows(a: FnIntPtr, q: FnIntPtr, mut ask: _Ask) raises -> Int:
    """linregress of one array of two rows, or of two columns: x and y."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, False)
    if len(x.dims) != 2 or (x.dims[0] != 2 and x.dims[1] != 2):
        raise Error("ValueError: If only `x` is given as input, it has to be of shape (2, N) or (N, 2)")
    var rows = x.dims[0] == 2
    var n = x.count // 2
    for k in range(2):  # small-loop(x, then y)
        # the values and the masks of one row or column, read through its stride, and the mask of the other
        var step = 1 if rows else 2
        var first = k * (n if rows else 1)
        var other = (1 - k) * (n if rows else 1)
        var part = Masked(_strided(m.prog, x.x, first, n, step), -1, n, [n], False)
        var beside = -1
        if x.mask != -1:
            part.mask = _strided(m.prog, x.mask, first, n, step)
            beside = _strided(m.prog, x.mask, other, n, step)
        _ = m.filled(part, beside, False)
    m.run()
    for k in range(2):  # small-loop(x, then y)
        ask.give(m.lends() and n > 0, k, m.words[k] if n > 0 else a[unsafe_offset=0], n, False)
    ask.q[1] = n
    ask.q[9] = 1
    ask.q[10] = n
    ask.q[_T_POLICY] = _NP_OMIT
    var handle = native_descriptor_call(stats_pairs_fn_v1, SV_FN_LINREGRESS, ask.a, ask.q, ask.f)
    var missing = m.missing(0) + m.missing(1)
    m.keep()
    if missing > 0:
        _missing_everywhere(handle)
    return handle


def _strided(mut prog: EncProgram, src: Int, first: Int, n: Int, step: Int) -> Int:
    """The n float32 words at src + first, `step` apart, side by side."""
    var o = prog.work(n)
    if n > 0:
        prep_program_stage(prog.program, SP_ORDER_GATHER, n, src + first, prog.put_ints([1, n, step]), o)
    return o


def _distances(operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """ks_1samp(x, cdf, args=(), alternative='two-sided', method='auto') and ks_2samp(data1, data2, alternative, method), each sample as one
    line; kstest(data1, data2, args=(), alternative, method), the first of a named law and the second of a second sample;
    skewtest(a, axis=0, alternative), kurtosistest(a, axis=0, alternative) and normaltest(a, axis=0)."""
    var named = operation == MA_FN_KS_1SAMP or (operation == MA_FN_KSTEST and q[unsafe_offset=_Q_WORD] != 2)
    if operation != MA_FN_KS_2SAMP and (named or operation != MA_FN_KSTEST):
        var ask = _Ask(SK_FN_ADDRESSES, SK_FN_INTS, SK_FN_FLOATS, _SK_DTYPES)
        var xa = _first_array(a, q)
        ask.q[_T_ALT] = q[unsafe_offset=_Q_ALT]
        ask.q[_T_METHOD] = q[unsafe_offset=_Q_METHOD]
        var asked = SK_FN_KS_1SAMP
        var plans = List[_Plan]()
        if named:
            if a[unsafe_offset=_A_MASK + 1] != 0:
                raise Error("TypeError: kstest: data2_mask is the mask of a second sample; data2 is the name of a distribution")
            ask.a[2] = a[unsafe_offset=_A_NUMBERS]
            ask.q[23] = q[unsafe_offset=_Q_CODE]
            ask.q[24] = q[unsafe_offset=_Q_NUMBERS]
            ask.q[0] = 1
            ask.q[1] = xa.count()
            var every: List[Bool] = [True]
            plans.append(_plan_of([xa.count()], every, -1))
        else:
            asked = SK_FN_NORMALTEST
            if operation == MA_FN_SKEWTEST:
                asked = SK_FN_SKEWTEST
            elif operation == MA_FN_KURTOSISTEST:
                asked = SK_FN_KURTOSISTEST
            ask.shared(a, q)
            plans.append(_single_plan(a, q, xa.dims))
        _give(result, _filled_call(stats_ktests_fn_v1, asked, ask, _T_POLICY, 0, 1, False, False, a, q, _Blanks(plans^)))
        return
    var who = String("kstest") if operation == MA_FN_KSTEST else String("ks_2samp")
    if operation == MA_FN_KSTEST and q[unsafe_offset=_Q_NUMBERS] > 0:
        raise Error("TypeError: kstest: args holds the parameters of a named distribution; it is not taken with a second sample")
    var m = MaskedCall()
    var x = m.array(a, q, 0, False)
    # (kstest's second sample is a value of the call, float64 words; its mask is an array as any other)
    var y = m.array(a, q, 1, operation == MA_FN_KSTEST)
    if x.count == 0 or y.count == 0:
        raise Error("ValueError: " + who + ": data1 and data2 must not be empty")
    _ = m.filled(x, -1, False)
    _ = m.filled(y, -1, False)
    m.run()
    if m.counted(0) == 0 or m.counted(1) == 0:
        raise Error("ValueError: " + who + ": every value of data1 or of data2 is masked")
    # the scorecard's own test over both samples where they were left, float32 words with a NaN for a masked value
    var plan = ks_two_sample_plan([x.count], [y.count], True, List[Int](), q[unsafe_offset=_Q_ALT],
                                  ks_two_sample_method(q[unsafe_offset=_Q_METHOD]), True, False, who)
    if m.lends():
        # (x_prep/ks_there.mojo: the operation's records stay there, and one stage makes the answers of them)
        var lent = StatsLent()
        lent.there.answers.there = True
        var records = KsRecords(lent, plan.d)
        var addresses: List[Int] = [m.words[0], m.words[1], records.words[0], records.words[1]]
        _ = fn_table_call(a[unsafe_offset=MA_FN_TABLE_SLOT], SC_OP_KS, addresses, plan.words, List[Float64]())
        var fields = _ks_fields()
        records.answer(lent, plan, fields, False, "")
        _mint(result, fields)
        lent.keep()
    else:
        ks_two_samples(a[unsafe_offset=MA_FN_TABLE_SLOT], m.words[0], m.words[1], plan, False, result)
    var missing = m.missing(0) + m.missing(1)
    m.keep()
    if missing > 0:
        _missing_everywhere(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[])


def _chisquare(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """chisquare(f_obs, f_exp=None, ddof=0, axis=0, *, sum_check=True, nan_policy='propagate', keepdims=False)."""
    var ask = _Ask(SW_FN_ADDRESSES, SW_FN_INTS, SW_FN_FLOATS, _SW_DTYPES)
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    ask.shared(a, q)
    ask.q[24] = q[unsafe_offset=_Q_ONE]
    ask.q[_T_KEEPDIMS] = q[unsafe_offset=_Q_KEEPDIMS]
    ask.f[1] = f[unsafe_offset=_F_DDOF]
    var arrays = 2 if ya.given() else 1
    var pl = _paired_plan(a, q, xa.dims, ya.dims) if arrays == 2 else _single_plan(a, q, xa.dims)
    var plans: List[_Plan] = [pl.copy()]
    if arrays == 2:
        plans.append(pl.copy())
    # (another array stands at the axis's sequence's place there: this function takes no sequence)
    ask.a[_A_AXES] = 0
    var union = arrays == 2 and _same(xa.dims, ya.dims)
    _give(result, _filled_call(stats_shares_fn_v1, SW_FN_CHISQUARE, ask, _T_POLICY, q[unsafe_offset=_Q_NAN_POLICY], arrays, union, True, a, q,
                               _Blanks(plans^)))


# ================================================================================================ sample lists


struct _Samples(Movable):
    """The arrays of a `*args` call in its program, and their masks."""
    var given: List[Masked]
    var longest: Int

    def __init__(out self):
        self.given = List[Masked]()
        self.longest = 0


def _read_samples(mut m: MaskedCall, a: FnIntPtr, wide: Bool, who: String) raises -> _Samples:
    """Every sample, each one line, with its mask from the second list, which is empty or as long as the first."""
    var k = _list_count(a[unsafe_offset=0])
    var masks = _list_count(a[unsafe_offset=1])
    if masks != 0 and masks != k:
        raise Error("ValueError: " + who + ": masks holds one mask a sample, got " + String(masks) + " for " + String(k) + " samples")
    var s = _Samples()
    for j in range(k):  # driver-loop: over the samples (the call's arrays)
        var dims = List[Int]()
        var address = _list_item(a[unsafe_offset=0], j, FN_F64 if wide else FN_F32, dims)
        var x = FnArray(address, FN_F32, [_count(dims)])
        var mask = FnArray(0, FN_F32, List[Int]())
        if masks != 0:
            var extents = List[Int]()
            var at = _list_item(a[unsafe_offset=1], j, FN_F32, extents)
            mask = FnArray(at, FN_F32, [_count(extents)])
        s.given.append(m.pair(x, mask, 0, 0, wide))
        s.longest = max(s.longest, x.count())
    return s^


def _sample_tests(operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """kruskal(*args), f_oneway(*args) and friedmanchisquare(*args): a masked value left out, and for the last with every sample's value
    of the same row."""
    var who = String("kruskal")
    if operation == MA_FN_F_ONEWAY:
        who = "f_oneway"
    elif operation == MA_FN_FRIEDMAN:
        who = "friedmanchisquare"
    var m = MaskedCall()
    var s = _read_samples(m, a, False, who)
    var k = len(s.given)
    if operation == MA_FN_FRIEDMAN:
        if k < 3:
            raise Error("ValueError: Less than 3 levels.  Friedman test not appropriate")
        for j in range(1, k):  # driver-loop: over the samples
            if s.given[j].count != s.given[0].count:
                raise Error("ValueError: friedmanchisquare: the samples must have one length, their masked values counted")
    for j in range(k):  # driver-loop: over the samples (one filled array each)
        _ = m.filled(s.given[j], -1, False)
    m.run()
    # the sample list again, each sample where it was left
    var shapes = List[Int64]()
    var table = List[Int64](length=1 + k * _LIST_WORDS, fill=Int64(0))
    table[0] = Int64(k)
    for j in range(k):  # driver-loop: over the samples
        shapes.append(1)
        shapes.append(Int64(s.given[j].count))
    var missing = 0
    for j in range(k):  # driver-loop: over the samples
        var at = 1 + j * _LIST_WORDS
        var there = m.lends() and is_lent_word(m.words[j])  # (lent on, so that the test's answers stay there)
        table[at] = Int64(lent_address(m.words[j], s.given[j].count) if there else m.words[j])
        table[at + 1] = 0
        table[at + 2] = Int64(FN_F32 | DEVICE_ARRAY_BIT if there else FN_F32)
        table[at + 3] = Int64(Int(shapes.unsafe_ptr()) + 16 * j)
        missing += m.missing(j)
    var handle: Int
    if operation == MA_FN_F_ONEWAY:
        var ask = _Ask(SM_FN_ADDRESSES, SM_FN_INTS, SM_FN_FLOATS, _SM_DTYPES)
        ask.a[0] = Int(table.unsafe_ptr())
        ask.q[_T_POLICY] = _NP_OMIT
        ask.q[26] = 1
        handle = native_descriptor_call(stats_measures_fn_v1, SM_FN_F_ONEWAY, ask.a, ask.q, ask.f)
    else:
        var ask = _Ask(SK_FN_ADDRESSES, SK_FN_INTS, SK_FN_FLOATS, _SK_DTYPES)
        ask.a[0] = Int(table.unsafe_ptr())
        ask.q[_T_POLICY] = _NP_OMIT
        handle = native_descriptor_call(stats_ktests_fn_v1, SK_FN_KRUSKAL if operation == MA_FN_KRUSKAL else SK_FN_FRIEDMAN, ask.a,
                                        ask.q, ask.f)
    _ = len(table)  # read by the call above, through its address
    _ = len(shapes)
    m.keep()
    if missing > 0:
        _missing_everywhere(handle)
    _give(result, handle)


def _sample_arrays(operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """argstoarray(*args): a row a sample, as long as the longest, what a sample has not and what is no finite number masked; and
    obrientransform(*args): a column a sample, O'Brien's transform of its values."""
    var obrien = operation == MA_FN_OBRIEN
    var who = String("obrientransform") if obrien else String("argstoarray")
    var m = MaskedCall()
    var s = _read_samples(m, a, True, who)
    var k = len(s.given)
    var width = s.longest
    var total = k * width
    var fields = _two_named("result", "mask", FN_F32)
    var shape: List[Int] = [k, width]
    if obrien:
        shape = [width, k]
    var shapes: List[List[Int]] = [shape.copy(), shape.copy()]
    if total == 0:
        _no_values(fields, shapes, result)
        return
    var values = m.prog.alloc(2 * total)
    var masks = m.prog.alloc(total)
    var tallies = List[Int]()
    for j in range(k):  # driver-loop: over the samples (one row or column each)
        var x = s.given[j].copy()
        var at = x.x
        if obrien and x.count > 0:
            tallies.append(m.tally(x, -1))
            var held = m.prog.work(2 * x.count)
            at = m.prog.work(2 * x.count)
            prep_program_stage(m.prog.program, SN_MASKED + MA_FILL_WIDE, x.count, x.x, x.mask, -1, held)
            _ = obrien_stages(m.prog, held, x.count, at)
        prep_program_stage(m.prog.program, SN_MASKED + MA_ROW, width, at, x.mask, x.count, values, masks, j if obrien else j * width,
                           k if obrien else 1, 0 if obrien else 1)
    var ats: List[Int] = [values, masks]
    # (SciPy's check: the transformed values' means are the variances, which a NaN breaks)
    _whole_answer(m, fields, ats, shapes, tallies, "ValueError: Lack of convergence in obrientransform.", result)


# ================================================================================================ the answers of this entry's own programs


def _two_named(first: String, second: String, second_dtype: Int) -> FnResult:
    var names: List[String] = [first.copy(), second.copy()]
    var dtypes: List[Int] = [FN_F64, second_dtype]
    return FnResult(names^, dtypes^)


def _one_named(name: String) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [FN_F64]
    return FnResult(names^, dtypes^)


def _own_answer(mut m: MaskedCall, mut fields: FnResult, ats: List[Int], shapes: List[List[Int]], result: Int) raises:
    """The one run of the call's program, its answers the words at arena `ats`, on the device where an array was lent there."""
    _whole_answer(m, fields, ats, shapes, List[Int](), "", result)


def _whole_answer(mut m: MaskedCall, mut fields: FnResult, ats: List[Int], shapes: List[List[Int]], tallies: List[Int], refusal: String,
                  result: Int) raises:
    """`_own_answer` of a call that `refusal` refuses where one of the `tallies` (`MaskedCall.tally`) has counted a NaN."""
    var tos = List[Int]()
    var words = List[Int]()
    for k in range(len(ats)):  # small-loop(the call's answers)
        words.append(_count(shapes[k]) * fn_item_bytes(fields.dtypes[k]) // 4)
        tos.append(m.lent.answer(fields, k, shapes[k], ats[k]))
    var ran = m.lent.run(fn_select_plan().route, m.prog, m.owners, fields)
    for t in range(len(tallies)):  # driver-loop: over the samples (one integer each)
        if Int(_read_d(ran.address(), tallies[t] + 2)) > 0:
            raise Error(refusal)
    for k in range(len(ats)):  # small-loop(the call's answers)
        m.lent.land(ran, ats[k], tos[k], words[k])
    _ = ran^  # read above
    m.keep()
    _mint(result, fields)


def _no_values(mut fields: FnResult, shapes: List[List[Int]], result: Int) raises:
    """The answers of an array without a value: NaN, or nothing where they have no value either."""
    for k in range(len(shapes)):  # small-loop(the call's answers)
        var to = fields.alloc(k, shapes[k])
        if fields.dtypes[k] == FN_F64:
            _fill(to, _count(shapes[k]), _nan64())
        else:
            var masks = fn_lent[DType.float32](to, _count(shapes[k]))
            for i in range(len(masks)):  # driver-loop: over the answer's words (a constant: no data read)
                masks[i] = 1
    _mint(result, fields)


# ================================================================================================ trims


struct _Ends(Movable):
    """The call's limits: each given or not, and closed (a value equal to it stays; a share rounds down) or not."""
    var low_given: Bool
    var high_given: Bool
    var low_closed: Bool
    var high_closed: Bool
    var low: Float64
    var high: Float64

    def __init__(out self, operation: Int, q: FnIntPtr, f: FnF64Ptr):
        self.low_given = q[unsafe_offset=_Q_LOW] != 0
        self.high_given = q[unsafe_offset=_Q_HIGH] != 0
        self.low_closed = q[unsafe_offset=_Q_LOW_CLOSED] != 0
        self.high_closed = q[unsafe_offset=_Q_HIGH_CLOSED] != 0
        self.low = f[unsafe_offset=_F_LOW]
        self.high = f[unsafe_offset=_F_HIGH]
        if operation == MA_FN_TRIMBOTH or operation == MA_FN_TRIMTAIL:
            # one share, of both ends or of one (word 34: 0 the left)
            self.low_given = operation == MA_FN_TRIMBOTH or q[unsafe_offset=_Q_WORD] == 0
            self.high_given = operation == MA_FN_TRIMBOTH or q[unsafe_offset=_Q_WORD] != 0
            self.low = f[unsafe_offset=_F_FIRST]
            self.high = self.low

    def none(self) -> Bool:
        return not self.low_given and not self.high_given

    def flags(self) -> Int:
        """MA_BOUND's words, or MA_CUT's: one bit says open to the first and to the nearest count to the second."""
        comptime assert MA_LOW_OPEN == MA_ROUND_LOW and MA_HIGH_OPEN == MA_ROUND_HIGH, "x_prep: the flags of a trim's two stages differ"
        var flags = 0
        if self.low_given:
            flags |= MA_LOW if self.low_closed else MA_LOW | MA_LOW_OPEN
        if self.high_given:
            flags |= MA_HIGH if self.high_closed else MA_HIGH | MA_HIGH_OPEN
        return flags

    def check_shares(self) raises:
        """SciPy's refusals of a share that is none."""
        if self.low_given and not (self.low >= 0.0 and self.low <= 1.0):
            raise Error("ValueError: The proportion to cut from the beginning should be between 0. and 1. (got " + String(self.low) + ").")
        if self.high_given and not (self.high >= 0.0 and self.high <= 1.0):
            raise Error("ValueError: The proportion to cut from the end should be between 0. and 1. (got " + String(self.high) + ").")


def _outside(mut prog: EncProgram, x: Masked, e: _Ends, more: Int) raises -> Int:
    """The array's mask with every value outside the call's limits masked too (`more`: further flags of MA_BOUND); its own where no limit
    is given."""
    if e.none():
        return x.mask
    var ends: List[D64] = [dw(e.low), dw(e.high)]
    var o = prog.work(x.count)
    prep_program_stage(prog.program, SN_MASKED + MA_BOUND, x.count, x.x, x.mask, _words(prog, ends), e.flags() | more, o)
    return o


def _cut_lines(mut prog: EncProgram, x: Masked, pl: _Plan, e: _Ends, more: Int) raises -> Lines:
    """The array's lines once the call's shares of each are cut from its ends (MA_CUT; `more`: MA_REPLACE)."""
    var given = lines_of(prog, x, pl)
    return _cut_sorted(prog, given, sorted_of(prog, given), pl, e, more)


def _cut_sorted(mut prog: EncProgram, given: Lines, s: Sorted, pl: _Plan, e: _Ends, more: Int) raises -> Lines:
    """`_cut_lines` of lines whose sorted order is known: trimmed_mean_ci cuts one order twice."""
    var total = pl.d * pl.n
    var flags = e.flags() | more
    var shares: List[D64] = [dw(e.low), dw(e.high)]
    var values = prog.work(2 * total)
    var masks = prog.work(total)
    prep_program_stage(prog.program, SN_MASKED + MA_CUT, total, s.keys, s.places, pl.n, s.kept, _words(prog, shares), flags, given.x, values,
                       masks)
    return Lines(values, masks, pl.n, pl.d)


def _by_shares(operation: Int, q: FnIntPtr) -> Bool:
    """Whether the call's limits are shares of the sorted values, not values."""
    return (operation >= MA_FN_TRIMR and operation <= MA_FN_WINSORIZE or operation == MA_FN_TRIMMED_STDE or operation == MA_FN_TRIMMED_MEAN_CI
            or (operation != MA_FN_TRIMA and q[unsafe_offset=_Q_CODE] != 0))


def _trims(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """trim(a, limits=None, inclusive=(True, True), relative=False, axis=None), trima(a, limits=None, inclusive), trimr(a, limits=None,
    inclusive, axis=None), trimboth(data, proportiontocut=0.2, inclusive, axis=None), trimtail(data, proportiontocut=0.2, tail='left',
    inclusive, axis=None) and winsorize(a, limits=None, inclusive, inplace=False, axis=None, nan_policy='propagate')."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var fields = _two_named("result", "mask", FN_F32)
    var shapes: List[List[Int]] = [x.dims.copy(), x.dims.copy()]
    var shares = _by_shares(operation, q)
    var ends = _Ends(operation, q, f)
    if shares:
        ends.check_shares()
    if x.count == 0:
        _no_values(fields, shapes, result)
        return
    var values = m.prog.alloc(2 * x.count)
    var masks = m.prog.alloc(x.count)
    var winsor = operation == MA_FN_WINSORIZE
    if not shares:
        var one = _plan_of([x.count], [True], -1)
        var kept = Masked(x.x, _outside(m.prog, x, ends, 0), x.count, [x.count], True)
        _copy_masked(m.prog, kept, one, values, masks)
    else:
        var pl = _single_plan(a, q, x.dims)
        var given = x.copy()
        var policy = q[unsafe_offset=_Q_NAN_POLICY]
        if winsor and policy == _NP_OMIT:
            # a NaN takes no part and stays: masked for the sort, and as it was in the answer (its mask is the array's own)
            given.mask = _nan_masked(m.prog, x)
        var cut = _cut_lines(m.prog, given, pl, ends, MA_REPLACE if winsor else 0)
        unlaid(m.prog, cut.x, pl, 2, values)
        if winsor:
            _mask_words(m.prog, x, masks)
        else:
            unlaid(m.prog, cut.mask, pl, 1, masks)
        if winsor and policy == _NP_RAISE:
            var tally = m.tally(x, -1)
            _whole_answer(m, fields, [values, masks], shapes, [tally], String(_MISSING_TEXT), result)
            return
    _own_answer(m, fields, [values, masks], shapes, result)


def _nan_masked(mut prog: EncProgram, x: Masked) raises -> Int:
    """The array's mask with every NaN masked too."""
    var none: List[D64] = [D64_ZERO, D64_ZERO]
    var o = prog.work(x.count)
    prep_program_stage(prog.program, SN_MASKED + MA_BOUND, x.count, x.x, x.mask, _words(prog, none), MA_NAN_OUTSIDE, o)
    return o


def _mask_words(mut prog: EncProgram, x: Masked, dst: Int) raises:
    """The array's mask as 1 and 0, 0 where it has none."""
    var none: List[D64] = [D64_ZERO, D64_ZERO]
    prep_program_stage(prog.program, SN_MASKED + MA_BOUND, x.count, x.x, x.mask, _words(prog, none), 0, dst)


def _copy_masked(mut prog: EncProgram, x: Masked, pl: _Plan, values: Int, masks: Int) raises:
    """A flattened array's values and masks into the answer's words."""
    unlaid(prog, x.x, pl, 2, values)
    _mask_words(prog, x, masks)


def _trimmed(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """trimmed_mean(a, limits=(0.1, 0.1), inclusive=(1, 1), relative=True, axis=None), trimmed_var and trimmed_std(..., ddof=0), and
    trimmed_stde(a, limits=(0.1, 0.1), inclusive=(1, 1), axis=None), the standard error of the trimmed mean by the winsorized values;
    and trimmed_mean_ci(data, limits=(0.2, 0.2), inclusive=(True, True), alpha=0.05, axis=None), the mean less and plus that error times
    Student's quantile on the degrees of freedom of the values left."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var shares = _by_shares(operation, q)
    var ends = _Ends(operation, q, f)
    if shares:
        ends.check_shares()
    var pl = _single_plan(a, q, x.dims)
    var interval = operation == MA_FN_TRIMMED_MEAN_CI
    var error = operation == MA_FN_TRIMMED_STDE or interval
    var fields = _one_named("result") if error else _two_named("result", "mask", FN_F32)
    var shapes: List[List[Int]] = [pl.shape.copy()]
    if interval:
        shapes[0].insert(0, 2)  # (the lower ends, then the upper: numpy's array of the pair)
    if not error:
        shapes.append(pl.shape.copy())
    if x.count == 0 or pl.d == 0:
        _no_values(fields, shapes, result)
        return
    var cut: Lines
    var trimmed = -1  # the trimmed mean and how many values it is of, for the interval
    var left = -1
    if interval:
        var given = lines_of(m.prog, x, pl)
        var s = sorted_of(m.prog, given)
        var kept = moments_of(m.prog, _cut_sorted(m.prog, given, s, pl, ends, 0), False)
        trimmed = kept.mean
        left = kept.count
        cut = _cut_sorted(m.prog, given, s, pl, ends, MA_REPLACE)
    elif shares:
        # (winsorized lines keep their own masks: what counted before counts)
        cut = _cut_lines(m.prog, x, pl, ends, MA_REPLACE if error else 0)
    else:
        x.mask = _outside(m.prog, x, ends, 0)
        cut = lines_of(m.prog, x, pl)
    var o = m.prog.alloc(4 * pl.d if interval else 2 * pl.d)
    var form = MA_MEAN
    var par: List[D64] = [dw(f[unsafe_offset=_F_DDOF]), D64_ZERO]
    if operation == MA_FN_TRIMMED_VAR:
        form = MA_VAR
    elif operation == MA_FN_TRIMMED_STD:
        form = MA_STD
    elif error:
        form = MA_STDE
        par[0] = D64_ONE
        var low = ends.low if ends.low_given else 0.0
        var high = ends.high if ends.high_given else 0.0
        par[1] = dw(-1.0) if ends.none() else dsub(dsub(D64_ONE, dw(low)), dw(high))
        if low + high > 1.0:
            raise Error("ValueError: " + (String("trimmed_mean_ci") if interval else String("trimmed_stde")) + ": limits cut more than every value")
    var sums = moments_of(m.prog, cut, form != MA_MEAN)
    if interval:
        var width = m.prog.work(2 * pl.d)
        prep_program_stage(m.prog.program, SN_MASKED + MA_SPREAD, pl.d, sums.squares, sums.count, _words(m.prog, par), form, width, pl.n)
        var level: List[D64] = [dsub(D64_ONE, dmul(D64_HALF, dw(f[unsafe_offset=_F_FIRST])))]
        prep_program_stage(m.prog.program, SN_MASKED + MA_TRIM_ENDS, pl.d, trimmed, left, width, _words(m.prog, level), o, pl.d)
    elif form == MA_MEAN:
        unlaid(m.prog, sums.mean, _plan_of([pl.d], [True], -1), 2, o)
    else:
        prep_program_stage(m.prog.program, SN_MASKED + MA_SPREAD, pl.d, sums.squares, sums.count, _words(m.prog, par), form, o, pl.n)
    if error:
        _own_answer(m, fields, [o], shapes, result)
        return
    # a slice of which nothing is left (or no degree of freedom) is masked, as SciPy's
    var free: List[D64] = [D64_ZERO if form == MA_MEAN else par[0]]
    var none = m.prog.alloc(pl.d)
    prep_program_stage(m.prog.program, SN_MASKED + MA_NONE, pl.d, sums.count, _words(m.prog, free), none)
    _own_answer(m, fields, [o, none], shapes, result)


# ================================================================================================ quantiles


def _repeated(mut prog: EncProgram, values: List[Float64], d: Int) raises -> Int:
    """The numbers once a line, binary64 words."""
    var one = List[D64](capacity=len(values))
    for v in values:  # small-loop(the probabilities)
        one.append(dw(v))
    var m = len(values)
    var o = prog.work(2 * d * m)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * d * m, _words(prog, one), prog.put_ints([2, d, 2 * m, 0, 1]), o)
    return o


def _reduced_axis(pl: _Plan) -> Int:
    """The axis an answer's own extents stand at, among the kept ones: how many of those come before it."""
    var before = 0
    for k in range(len(pl.tgt)):  # small-loop(the axes)
        if pl.red[k]:
            break
        before += 1
    return before


def _placed(mut prog: EncProgram, src: Int, pl: _Plan, inner: List[Int], strides: List[Int], per_line: Int, mut shape: List[Int]) -> Int:
    """The host words of an answer of `per_line` binary64 values a line at `src`, its own axes `inner` (read at `strides`, in values) in the
    place of the reduced one, as numpy.apply_along_axis leaves them; `shape` its extents."""
    var before = _reduced_axis(pl)
    var kept = List[Int]()
    for k in range(len(pl.tgt)):  # small-loop(the axes)
        if not pl.red[k]:
            kept.append(pl.tgt[k])
    var steps = List[Int](length=len(kept), fill=0)
    var acc = 2 * per_line
    for kk in range(len(kept)):  # small-loop(the axes)
        var k = len(kept) - 1 - kk
        steps[k] = acc
        acc *= kept[k]
    shape = List[Int]()
    var by = List[Int]()
    for k in range(len(kept) + 1):  # small-loop(the kept axes, the answer's own between them)
        if k == before:
            for j in range(len(inner)):  # small-loop(the answer's own axes)
                shape.append(inner[j])
                by.append(2 * strides[j])
        if k < len(kept):
            shape.append(kept[k])
            by.append(steps[k])
    var desc: List[Int] = [len(shape) + 1]
    for k in range(len(shape)):  # small-loop(the axes)
        desc.append(shape[k])
    desc.append(2)
    for k in range(len(by)):  # small-loop(the axes)
        desc.append(by[k])
    desc.append(1)
    var total = 2 * _count(shape)
    var o = prog.alloc(total)
    if total > 0:
        prep_program_stage(prog.program, SP_ORDER_GATHER, total, src, prog.put_ints(desc), o)
    return o


def _line_plan(a: FnIntPtr, q: FnIntPtr, x: Masked, who: String) raises -> _Plan:
    """The lines of a function that takes an array of at most two dimensions and one axis, or None."""
    if len(x.dims) > 2:
        raise Error("ValueError: " + who + ": Array should be 2D at most !")
    return _single_plan(a, q, x.dims)


def _davis_sums(mut prog: EncProgram, s: Sorted, line: Int, valid: Int, d: Int, probs: Int, m: Int) -> Int:
    """Harrell and Davis' quantiles of the d lines of n words at `line` (scipy.stats.quantile's stages)."""
    var nb = _blocks_of(s.n)
    var rec = prog.work(2 * d * m * nb)
    prep_program_stage(prog.program, SN_DAVIS, d * m * nb, line, s.n, valid, probs, m, nb, rec)
    var o = prog.work(2 * d * m)
    prep_program_stage(prog.program, SN_DAVIS_FIN, d * m, rec, nb, valid, probs, m, o)
    return o


def _jarrett(mut prog: EncProgram, s: Sorted, probs: Int, m: Int) -> Int:
    """Maritz and Jarrett's standard errors of the m quantiles of every line (`mjci`)."""
    var nb = _blocks_of(s.n)
    var squares = prog.work(2 * s.d * s.n)
    prep_program_stage(prog.program, SN_MASKED + MA_APART, s.d * s.n, s.values, s.n, -1, 1, squares)
    var one = prog.work(2 * s.d * m * nb)
    var two = prog.work(2 * s.d * m * nb)
    prep_program_stage(prog.program, SN_JARRETT, s.d * m * nb, s.values, s.n, s.valid, probs, m, nb, one)
    prep_program_stage(prog.program, SN_JARRETT, s.d * m * nb, squares, s.n, s.valid, probs, m, nb, two)
    var o = prog.work(2 * s.d * m)
    prep_program_stage(prog.program, SN_MASKED + MA_JARRETT_FIN, s.d * m, one, two, nb, o)
    return o


def _no_numbers(mut prog: EncProgram, answer: Int, count: Int) -> Int:
    """The mask of `count` binary64 answer words: 1 where one is NaN (SciPy's fix_invalid)."""
    var o = prog.alloc(count)
    prep_program_stage(prog.program, SN_MASKED + MA_NO_NUMBER, count, answer, o)
    return o


def _probabilities(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) -> List[Float64]:
    """The call's prob: one number (word 34 is 1: float 5), or a list of them."""
    if q[unsafe_offset=_Q_WORD] == 1:
        var one: List[Float64] = [f[unsafe_offset=_F_ORDER]]
        return one^
    return fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])


def _quantiles(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """mquantiles(a, prob=(.25, .5, .75), alphap=.4, betap=.4, axis=None, limit=()), scoreatpercentile(data, per, limit=(), alphap=.4,
    betap=.4), mjci(data, prob=(.25, .5, .75), axis=None) and mquantiles_cimj(data, prob=(.25, .5, .75), alpha=0.05, axis=None)."""
    var one = operation == MA_FN_SCOREATPERCENTILE
    var who = String("mquantiles")
    if one:
        who = "scoreatpercentile"
    elif operation == MA_FN_MJCI:
        who = "mjci"
    elif operation == MA_FN_MQUANTILES_CIMJ:
        who = "mquantiles_cimj"
    var probs: List[Float64]
    if one:
        var per = f[unsafe_offset=_F_ORDER]
        if not (per >= 0.0 and per <= 100.0):
            raise Error("ValueError: The percentile should be between 0. and 100. ! (got " + String(per) + ")")
        probs = [per / 100.0]
    else:
        probs = _probabilities(a, q, f)
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var pl = _line_plan(a, q, x, who)
    var many = len(probs)
    var interval = operation == MA_FN_MQUANTILES_CIMJ
    var hidden = operation == MA_FN_MQUANTILES or one  # (they answer a mask: SciPy's, of a slice without a value)
    var fields = _two_named("lower", "upper", FN_F64) if interval else (
        _two_named("result", "mask", FN_F32) if hidden else _one_named("result"))
    var inner: List[Int] = [many]
    var steps: List[Int] = [1]
    if one:
        inner = List[Int]()
        steps = List[Int]()
    var shapes = List[List[Int]]()
    if x.count == 0 or pl.d == 0 or many == 0:
        var shape = List[Int]()
        var idle = EncProgram(True)
        _ = _placed(idle, 0, pl, inner, steps, many, shape)
        shapes.append(shape.copy())
        if interval or hidden:
            shapes.append(shape.copy())
        _no_values(fields, shapes, result)
        return
    if operation == MA_FN_MQUANTILES or one:
        # limit=(low, high) leaves what is strictly between them, and no NaN
        x.mask = _outside(m.prog, x, _Ends(operation, q, f), MA_NAN_OUTSIDE)
    var s = sorted_of(m.prog, lines_of(m.prog, x, pl))
    var probw = _repeated(m.prog, probs, pl.d)
    var total = pl.d * many
    var ats = List[Int]()
    var shape = List[Int]()
    if operation == MA_FN_MJCI:
        ats.append(_placed(m.prog, _jarrett(m.prog, s, probw, many), pl, inner, steps, many, shape))
    else:
        var positions: List[D64] = [D64_ZERO, D64_ZERO]
        if not interval:
            positions = [dw(f[unsafe_offset=_F_FIRST]), dw(f[unsafe_offset=_F_SECOND])]
        var o = m.prog.work(2 * total)
        prep_program_stage(m.prog.program, SN_GIVEN, total, s.values, s.n, s.valid, probw, many, _words(m.prog, positions), o)
        if interval:
            var alpha = f[unsafe_offset=_F_FIRST]
            alpha = min(alpha, 1.0 - alpha)
            var z: List[D64] = [sd_ndtri(dsub(D64_ONE, dmul(D64_HALF, dw(alpha))))]
            var ends = m.prog.work(4 * total)
            prep_program_stage(m.prog.program, SN_MASKED + MA_ENDS, total, o, _jarrett(m.prog, s, probw, many), _words(m.prog, z), ends,
                               total)
            ats.append(_placed(m.prog, ends, pl, inner, steps, many, shape))
            ats.append(_placed(m.prog, ends + 2 * total, pl, inner, steps, many, shape))
        else:
            ats.append(_placed(m.prog, o, pl, inner, steps, many, shape))
            ats.append(_no_numbers(m.prog, ats[0], total))
    for _ in range(len(ats)):  # small-loop(the answers)
        shapes.append(shape.copy())
    _own_answer(m, fields, ats, shapes, result)


def _davis(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """hdquantiles(data, prob=(.25, .5, .75), axis=None, var=False), hdmedian(data, axis=-1, var=False) and hdquantiles_sd(data,
    prob=(.25, .5, .75), axis=None)."""
    var middle = operation == MA_FN_HDMEDIAN
    var errors = operation == MA_FN_HDQUANTILES_SD
    var probs: List[Float64] = [0.5]
    if not middle:
        probs = _probabilities(a, q, f)
    var both = not errors and q[unsafe_offset=_Q_ONE] != 0
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var pl = _line_plan(a, q, x, "hdquantiles_sd" if errors else ("hdmedian" if middle else "hdquantiles"))
    var many = len(probs)
    var total = pl.d * many
    var inner = List[Int]()
    var steps = List[Int]()
    if both:
        inner.append(2)
        steps.append(total)
    if not middle:
        inner.append(many)
        steps.append(1)
    var fields = _one_named("result") if errors else _two_named("result", "mask", FN_F32)
    var shape = List[Int]()
    var shapes = List[List[Int]]()
    if x.count == 0 or total == 0:
        var idle = EncProgram(True)
        _ = _placed(idle, 0, pl, inner, steps, many, shape)
        shapes.append(shape.copy())
        if not errors:
            shapes.append(shape.copy())
        _no_values(fields, shapes, result)
        return
    var s = sorted_of(m.prog, lines_of(m.prog, x, pl))
    var probw = _repeated(m.prog, probs, pl.d)
    var tiled = m.prog.work(2 * total)
    prep_program_stage(m.prog.program, SN_MASKED + MA_TILE, total, s.valid, many, tiled)
    var o = m.prog.work(4 * total if both else 2 * total)
    if errors:
        _left_out(m.prog, s, probw, many, tiled, o)
    else:
        var mean = _davis_sums(m.prog, s, s.values, s.valid, pl.d, probw, many)
        var spread = -1
        if both:
            # the weights' sum of the squares about each quantile: a line of squares a quantile, by the same stages
            var squares = m.prog.work(2 * total * pl.n)
            prep_program_stage(m.prog.program, SN_MASKED + MA_APART, total * pl.n, s.values, pl.n, mean, many, squares)
            spread = _davis_sums(m.prog, s, squares, tiled, total, probw, 1)
        prep_program_stage(m.prog.program, SN_MASKED + MA_DAVIS_VAR, total, mean, spread, tiled, probw, o, total, 1 if both else 0)
    var ats: List[Int] = [_placed(m.prog, o, pl, inner, steps, many, shape)]
    shapes.append(shape.copy())
    if not errors:
        ats.append(_no_numbers(m.prog, ats[0], 2 * total if both else total))
        shapes.append(shape.copy())
    _own_answer(m, fields, ats, shapes, result)


def _left_out(mut prog: EncProgram, s: Sorted, probs: Int, m: Int, tiled: Int, dst: Int):
    """hdquantiles_sd: the jackknife's standard error of each quantile, from the quantiles without one value each. The sums of the
    weighted values before and after the one left out are running sums (SN_CUM), so a line costs its length."""
    var n = s.n
    var rows = s.d * m
    var cdf = prog.work(2 * rows * n)
    prep_program_stage(prog.program, SN_MASKED + MA_LEAVE, rows * n, n, tiled, probs, cdf)
    var one = prog.work(2 * rows * n)
    var two = prog.work(2 * rows * n)
    prep_program_stage(prog.program, SN_MASKED + MA_LEAVE_TERMS, rows * n, cdf, s.values, n, m, tiled, one, two)
    var nb = _blocks_of(n)
    var sums = List[Int]()
    for k in range(2):  # small-loop(the terms before, and after)
        var terms = one if k == 0 else two
        var rec = prog.work(2 * rows * nb)
        prep_program_stage(prog.program, SN_SUM, rows * nb, terms, n, nb, rec, -1, -1, -1, -1)
        var cum = prog.work(2 * rows * n)
        prep_program_stage(prog.program, SN_CUM, rows * nb, terms, n, nb, rec, cum)
        sums.append(cum)
    var left = prog.work(2 * rows * n)
    prep_program_stage(prog.program, SN_MASKED + MA_LEAVE_MIX, rows * n, sums[0], sums[1], n, tiled, left)
    var mean = line_sums(prog, left, -1, -1, -1, n, rows, True, tiled)
    var squares = line_sums(prog, left, left, mean, mean, n, rows, False, tiled)
    prep_program_stage(prog.program, SN_MASKED + MA_LEAVE_FIN, rows, squares, tiled, dst)


def _line_pairs(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """idealfourths(data, axis=None) and median_cihs(data, alpha=0.05, axis=None): two numbers a line."""
    var fourths = operation == MA_FN_IDEALFOURTHS
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var pl = _line_plan(a, q, x, "idealfourths" if fourths else "median_cihs")
    var fields = _one_named("result")
    var shape = List[Int]()
    var inner: List[Int] = [2]
    var steps: List[Int] = [pl.d]
    if x.count == 0 or pl.d == 0:
        var idle = EncProgram(True)
        _ = _placed(idle, 0, pl, inner, steps, 1, shape)
        _no_values(fields, [shape.copy()], result)
        return
    var s = sorted_of(m.prog, lines_of(m.prog, x, pl))
    var o = m.prog.work(4 * pl.d)
    if fourths:
        prep_program_stage(m.prog.program, SN_MASKED + MA_FOURTHS, pl.d, s.values, pl.n, s.valid, o, pl.d)
    else:
        var level: List[D64] = [dw(f[unsafe_offset=_F_FIRST])]
        prep_program_stage(m.prog.program, SN_MASKED + MA_MEDIAN_CI, pl.d, s.values, pl.n, s.valid, _words(m.prog, level), o, pl.d)
    var at = _placed(m.prog, o, pl, inner, steps, 1, shape)
    _own_answer(m, fields, [at], [shape.copy()], result)


def _median_of(mut prog: EncProgram, x: Masked, pl: _Plan) raises -> Int:
    """The median of each line, then McKean and Schrader's standard error of each, binary64 words."""
    var s = sorted_of(prog, lines_of(prog, x, pl))
    var o = prog.work(4 * pl.d)
    medians_of(prog, s, _repeated(prog, [0.5], pl.d), o)
    prep_program_stage(prog.program, SN_MASKED + MA_MEDIAN_ERROR, pl.d, s.values, s.n, s.valid, o + 2 * pl.d)
    return o


def _compare_medians(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """compare_medians_ms(group_1, group_2, axis=None)."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var y = m.array(a, q, 1, True)
    var px = _single_plan(a, q, x.dims)
    var py = _single_plan(a, q, y.dims)
    if px.d != py.d:
        raise Error("ValueError: compare_medians_ms: the groups must have the same extents apart from axis")
    var fields = _one_named("result")
    if x.count == 0 or y.count == 0 or px.d == 0:
        _no_values(fields, [px.shape.copy()], result)
        return
    var one = _median_of(m.prog, x, px)
    var two = _median_of(m.prog, y, py)
    var o = m.prog.alloc(2 * px.d)
    prep_program_stage(m.prog.program, SN_MASKED + MA_MEDIANS, px.d, one, one + 2 * px.d, two, two + 2 * px.d, o)
    _own_answer(m, fields, [o], [px.shape.copy()], result)


def _median_errors(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """stde_median(data, axis=None): McKean and Schrader's standard error of each line's median."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var pl = _line_plan(a, q, x, "stde_median")
    var fields = _one_named("result")
    if x.count == 0 or pl.d == 0:
        _no_values(fields, [pl.shape.copy()], result)
        return
    var s = sorted_of(m.prog, lines_of(m.prog, x, pl))
    var o = m.prog.alloc(2 * pl.d)
    prep_program_stage(m.prog.program, SN_MASKED + MA_MEDIAN_ERROR, pl.d, s.values, s.n, s.valid, o)
    _own_answer(m, fields, [o], [pl.shape.copy()], result)


def _histogram(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """rsh(data, points=None)."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    if len(x.dims) != 1:
        raise Error("AttributeError: The input array should be 1D only !")
    var given = _second_array(a, q).given()
    var points = m.array(a, q, 1, True) if given else x.copy()
    var fields = _two_named("result", "mask", FN_F32)
    var shape: List[Int] = [points.count]
    var shapes: List[List[Int]] = [shape.copy(), shape.copy()]
    if x.count == 0 or points.count == 0:
        _no_values(fields, shapes, result)
        return
    var pl = _plan_of([x.count], [True], -1)
    var s = sorted_of(m.prog, lines_of(m.prog, x, pl))
    var fourths = m.prog.work(4)
    prep_program_stage(m.prog.program, SN_MASKED + MA_FOURTHS, 1, s.values, s.n, s.valid, fourths, 1)
    var values = m.prog.alloc(2 * points.count)
    var masks = m.prog.alloc(points.count)
    prep_program_stage(m.prog.program, SN_MASKED + MA_HISTOGRAM, points.count, s.values, s.valid, fourths, points.x, points.mask, values, masks)
    _own_answer(m, fields, [values, masks], shapes, result)


# ================================================================================================ ranks, ties, signs


def _orders(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """rankdata(data, axis=None, use_missing=False), plotting_positions(data, alpha=0.4, beta=0.4) (meppf is SciPy's second name of it) and
    msign(x)."""
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var plot = operation == MA_FN_PLOTTING_POSITIONS or operation == MA_FN_MEPPF
    if operation == MA_FN_MSIGN:
        var fields = _one_named("result")
        if x.count == 0:
            _no_values(fields, [x.dims.copy()], result)
            return
        var o = m.prog.alloc(2 * x.count)
        prep_program_stage(m.prog.program, SN_MASKED + MA_SIGN, x.count, x.x, x.mask, o)
        _own_answer(m, fields, [o], [x.dims.copy()], result)
        return
    if plot:
        var fields = _two_named("result", "mask", FN_F32)
        var shape: List[Int] = [x.count]
        var shapes: List[List[Int]] = [shape.copy(), shape.copy()]
        if x.count == 0:
            _no_values(fields, shapes, result)
            return
        var s = sorted_of(m.prog, lines_of(m.prog, x, _plan_of([x.count], [True], -1)))
        var values = m.prog.alloc(2 * x.count)
        var masks = m.prog.alloc(x.count)
        var pair: List[D64] = [dw(f[unsafe_offset=_F_FIRST]), dw(f[unsafe_offset=_F_SECOND])]
        prep_program_stage(m.prog.program, SN_MASKED + MA_POSITION, x.count, s.places, s.kept, _words(m.prog, pair), values)
        _mask_words(m.prog, x, masks)
        _own_answer(m, fields, [values, masks], shapes, result)
        return
    var fields = _one_named("result")
    if x.count == 0:
        _no_values(fields, [x.dims.copy()], result)
        return
    var pl = _single_plan(a, q, x.dims)
    var ranks = _ranks_of(m.prog, sorted_of(m.prog, lines_of(m.prog, x, pl)), q[unsafe_offset=_Q_ONE] != 0)
    var o = m.prog.alloc(2 * x.count)
    unlaid(m.prog, ranks, pl, 2, o)
    _own_answer(m, fields, [o], [x.dims.copy()], result)


def _ranks_of(mut prog: EncProgram, s: Sorted, filled: Bool) -> Int:
    """The average ranks of the lines' values, in the lines' own order; a masked value's 0, or (`filled`) the mean rank."""
    var ranks = prog.work(2 * s.d * s.n)
    prep_program_stage(prog.program, SN_MASKED + MA_RANK, s.d * s.n, s.keys, s.places, s.n, s.kept, 1 if filled else 0, ranks)
    return ranks


@fieldwise_init
struct _Runs(Copyable, Movable):
    """The runs of equal values of one sorted line: their values and lengths (64-bit words), and the int word that counts them."""
    var values: Int
    var counts: Int
    var found: Int


def _runs_of(mut prog: EncProgram, s: Sorted, least: Int) -> _Runs:
    """The runs of at least `least` equal values, ascending: their first places picked out in order (x_prep/py2mojo.mojo's selection)."""
    var starts = prog.work(s.n)
    prep_program_stage(prog.program, SN_MASKED + MA_RUNS, s.n, s.keys, s.n, s.kept, least, starts)
    var places = prog.work(s.n)
    var found = enc_sel(prog, starts, s.n, 1, 1, places)
    var values = prog.alloc(2 * s.n)
    var counts = prog.alloc(2 * s.n)
    prep_program_stage(prog.program, SN_MASKED + MA_RUN_TAKE, s.n, s.keys, s.n, s.kept, places, found, values, counts)
    return _Runs(values, counts, found)


def _mint_nested(result: Int, mut fields: FnResult, nesting: ResultNesting) raises:
    """`_mint` of an answer with a mapping in it."""
    var forms = nesting.fields()
    for k in range(len(forms)):  # small-loop(the three nesting fields)
        fields.fields.append(forms[k].copy())
    _mint(result, fields)


def _repeats(operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """find_repeats(arr): the values that stand more than once and how often; count_tied_groups(x, use_missing=False): how many groups of
    equal values have each size, the masked ones one more group of theirs with use_missing."""
    var groups = operation == MA_FN_COUNT_TIED
    var m = MaskedCall()
    var x = m.array(a, q, 0, True)
    var names: List[String] = [String("values"), String("counts")]
    var dtypes: List[Int] = [FN_F64, FN_I64]
    if groups:
        names = [String("groups")]
        dtypes = [FN_I64]
    var fields = FnResult(names^, dtypes^)
    var nesting = ResultNesting()
    if groups and x.count == 0:
        nesting.as_empty_mapping("groups")
        _mint_nested(result, fields, nesting)
        return
    if x.count == 0:
        var none: List[Int] = [0]
        _ = fields.alloc(0, none)
        _ = fields.alloc(1, none)
        _mint(result, fields)
        return
    var runs = _runs_of(m.prog, sorted_of(m.prog, lines_of(m.prog, x, _plan_of([x.count], [True], -1))), 2)
    if groups:
        # the same of the sizes found, every one of which counts from the first
        var keys = m.prog.work(2 * (x.count + 1))
        prep_program_stage(m.prog.program, SN_MASKED + MA_GROUPS, x.count + 1, runs.counts, runs.found, _count_masked(m.prog, x),
                           q[unsafe_offset=_Q_ONE], keys, x.count)
        runs = _runs_of(m.prog, sorted_keys(m.prog, keys, x.count + 1, 1), 1)
    elif m.lends():
        # how many values there are is read in the run that writes them, and what stays on the device is copied there
        var one = m.stays(runs.values, 2 * x.count)
        var two = m.stays(runs.counts, 2 * x.count)
        m.run()
        var some: List[Int] = [Int(fn_lent[DType.int32](m.ran[0].address() + 4 * runs.found, 1)[0])]
        var lent = StatsLent()
        lent.there.answers.there = True
        lent.carry(fields, 0, some, m.words[one])
        lent.carry(fields, 1, some, m.words[two])
        lent.close(fields)
        lent.keep()
        m.keep()
        _mint(result, fields)
        return
    var ran = fn_prog_run_kept(fn_select_plan().route, m.prog, m.owners, m.lent.sources, m.lent.kept)
    var many = Int(fn_lent[DType.int32](ran.address() + 4 * runs.found, 1)[0])
    if groups:
        # SciPy's dictionary {size: groups}: a number under each size, whose segment is its digits (core/result_array.mojo THE KEY
        # SEGMENTS)
        var one = List[Int]()
        for i in range(many):  # small-loop(the sizes a tied group has: their sum is at most the values)
            var size = Int(_F64P(unsafe_from_address=ran.address() + 4 * runs.values)[unsafe_offset=i])
            var to = fields.alloc(fields.named(String("groups.") + String(size), FN_I64), one)
            _copy_words(to, ran.address(), runs.counts + 2 * i, 2)
        if many == 0:
            nesting.as_empty_mapping("groups")
        _ = ran^  # read above
        m.keep()
        _mint_nested(result, fields, nesting)
        return
    var shape: List[Int] = [many]
    _copy_words(fields.alloc(0, shape), ran.address(), runs.values, 2 * many)
    _copy_words(fields.alloc(1, shape), ran.address(), runs.counts, 2 * many)
    _ = ran^  # read above
    m.keep()
    _mint(result, fields)


def _count_masked(mut prog: EncProgram, x: Masked) raises -> Int:
    """How many of the array's values are masked, a binary64 word: SN_SUM's sum of the ones among them (exact)."""
    var ones = prog.work(x.count)
    _mask_words(prog, x, ones)
    return line_sums(prog, widened(prog, ones, x.count), -1, -1, -1, x.count, 1, False, -1)


# ================================================================================================ seasons


def _seasons(a: FnIntPtr, q: FnIntPtr, mut m: MaskedCall, who: String) raises -> Masked:
    """A season a column: a vector is one row (numpy's ndmin=2)."""
    var x = m.array(a, q, 0, True)
    if len(x.dims) > 2:
        raise Error("ValueError: " + who + ": x must have at most two dimensions, got " + String(len(x.dims)))
    if len(x.dims) < 2:
        x.dims = [1, x.count]
    return x^


def _sen(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """sen_seasonal_slopes(x): the median of the slopes of every two values of a season, and of all of them."""
    var m = MaskedCall()
    var x = _seasons(a, q, m, "sen_seasonal_slopes")
    var pl = _plan_of(x.dims, [True, False], -1)
    var n = pl.n
    var d = pl.d
    var fields = _two_named("intra_slope", "inter_slope", FN_F64)
    var each: List[Int] = [d]
    var shapes: List[List[Int]] = [each.copy(), List[Int]()]
    if d == 0 or n < 2:
        _no_values(fields, shapes, result)
        return
    var width = n * (n - 1) // 2
    if n > 23170 or d * width > _MOST_SLOPES:
        raise Error("ValueError: sen_seasonal_slopes: at most " + String(_MOST_SLOPES) + " slopes are sorted in one call; " + String(n)
                    + " rows and " + String(d) + " seasons have " + String(d * width))
    var lines = lines_of(m.prog, x, pl)
    var slopes = m.prog.work(2 * d * width)
    var masks = m.prog.work(d * width)
    prep_program_stage(m.prog.program, SN_MASKED + MA_SLOPE, d * width, lines.x, lines.mask, n, width, slopes, masks)
    var ats: List[Int] = [m.prog.alloc(2 * d), m.prog.alloc(2)]
    for k in range(2):  # small-loop(by season, then over every one)
        var rows = d if k == 0 else 1
        var s = sorted_of(m.prog, Lines(slopes, masks, width if k == 0 else d * width, rows))
        medians_of(m.prog, s, _repeated(m.prog, [0.5], rows), ats[k])
    _own_answer(m, fields, ats, shapes, result)


def _kendall_seasonal(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """kendalltau_seasonal(x): Hirsch and Slack's test of a trend in every season (a column) and in all of them."""
    var m = MaskedCall()
    var x = _seasons(a, q, m, "kendalltau_seasonal")
    var pl = _plan_of(x.dims, [True, False], -1)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [
        String("seasonal_tau"), String("seasonal_pvalue"), String("global_tau"), String("global_tau_alt"), String("global_pvalue_indep"),
        String("global_pvalue_dep"), String("chi2_total"), String("chi2_trend"),
    ]
    var fields = FnResult(names^, List[Int](length=8, fill=FN_F64))
    var each: List[Int] = [d]
    var shapes: List[List[Int]] = [each.copy(), each.copy()]
    for _ in range(6):  # small-loop(the six numbers over every season)
        shapes.append(List[Int]())
    if x.count == 0:
        _no_values(fields, shapes, result)
        return
    if d > 4096:
        raise Error("ValueError: kendalltau_seasonal: at most 4096 seasons, got " + String(d))
    var tally = m.tally(x, -1)
    var lines = lines_of(m.prog, x, pl)
    var s = sorted_of(m.prog, lines)
    var ranks = _ranks_of(m.prog, s, True)
    # by season: the sum of the signs, and the ties' correction
    var signs = m.prog.work(2 * d * n)
    prep_program_stage(m.prog.program, SN_MASKED + MA_SEASON, d * n, lines.x, lines.mask, n, signs)
    var sums = line_sums(m.prog, signs, -1, -1, -1, n, d, False, -1)
    var ties = line_sums(m.prog, _ties_of(m.prog, s), -1, -1, -1, n, d, False, -1)
    # by pair of seasons: the covariance of their sums
    var cells = d * d
    var pairs = m.prog.work(2 * cells * n)
    var products = m.prog.work(2 * cells * n)
    prep_program_stage(m.prog.program, SN_MASKED + MA_SEASON_PAIR, cells * n, lines.x, lines.mask, ranks, n, d, pairs, products)
    var together = line_sums(m.prog, pairs, -1, -1, -1, n, cells, False, -1)
    var ranked = line_sums(m.prog, products, -1, -1, -1, n, cells, False, -1)
    var cov = m.prog.work(2 * cells)
    prep_program_stage(m.prog.program, SN_MASKED + MA_SEASON_COV, cells, together, ranked, s.kept, n, d, cov)
    var tau = m.prog.alloc(2 * d)
    var pv = m.prog.alloc(2 * d)
    var under = m.prog.work(2 * d)
    var z = m.prog.work(2 * d)
    var variances = m.prog.work(2 * d)
    prep_program_stage(m.prog.program, SN_MASKED + MA_SEASON_FIN, d, sums, ties, s.kept, cov, d, tau, pv, under, z, variances)
    # over every season
    var flat = Masked(x.x, x.mask, x.count, [x.count], True)
    var every = sorted_of(m.prog, lines_of(m.prog, flat, _plan_of([x.count], [True], -1)))
    var all_ties = line_sums(m.prog, _ties_of(m.prog, every), -1, -1, -1, x.count, 1, False, -1)
    var o = m.prog.alloc(12)
    prep_program_stage(m.prog.program, SN_MASKED + MA_SEASON_ALL, 6, _sum_of(m.prog, sums, -1, d), _sum_of(m.prog, under, -1, d),
                       _sum_of(m.prog, z, -1, d), _sum_of(m.prog, z, z, d), all_ties, every.kept, _sum_of(m.prog, cov, -1, cells),
                       _sum_of(m.prog, variances, -1, d), d, o)
    if m.lends():
        _nan_unless_whole(m.prog, tally + 2, tally + 2, tau, d)
        _nan_unless_whole(m.prog, tally + 2, tally + 2, pv, d)
        _nan_unless_whole(m.prog, tally + 2, tally + 2, o, 6)
        var ats: List[Int] = [tau, pv]
        for k in range(6):  # small-loop(the six numbers over every season)
            ats.append(o + 2 * k)
        _own_answer(m, fields, ats, shapes, result)
        return
    var ran = fn_prog_run_kept(fn_select_plan().route, m.prog, m.owners, m.lent.sources, m.lent.kept)
    var arena = ran.address()
    var missing = Int(_read_d(arena, tally + 2)) > 0
    for k in range(8):  # small-loop(the answers)
        var to = fields.alloc(k, shapes[k])
        var count = d if k < 2 else 1
        if missing:
            _fill(to, count, _nan64())
        else:
            _copy_words(to, arena, tau if k == 0 else (pv if k == 1 else o + 2 * (k - 2)), 2 * count)
    _ = ran^  # read above
    m.keep()
    _mint(result, fields)


def _ties_of(mut prog: EncProgram, s: Sorted) -> Int:
    var o = prog.work(2 * s.d * s.n)
    prep_program_stage(prog.program, SN_MASKED + MA_TIES, s.d * s.n, s.keys, s.n, s.kept, o)
    return o


def _sum_of(mut prog: EncProgram, x: Int, y: Int, n: Int) -> Int:
    """The sum of n words, or of their products with n others."""
    return line_sums(prog, x, y, -1, -1, n, 1, False, -1)


# ================================================================================================ the entry


def _reads_wide(operation: Int) -> Bool:
    """Whether the function's arrays are binary64 (core/schema/functions/stats_mstats.json: "a_wide", "args_wide")."""
    return ((operation >= MA_FN_TMEAN and operation <= MA_FN_TMAX) or operation == MA_FN_CHISQUARE
            or (operation >= MA_FN_OBRIEN and operation != MA_FN_KSTEST))


def _lend(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr) raises:
    """The call's arrays that lie on the device (module note THE GPU PATH)."""
    var wide = _reads_wide(operation)
    if operation >= MA_FN_KRUSKAL and operation <= MA_FN_ARGSTOARRAY:
        lent.samples(a, MA_FN_ADDRESSES, 0, wide)
        lent.samples(a, MA_FN_ADDRESSES, 1)
        return
    lent.array(a, q, MA_FN_ADDRESSES, 0, 0, _Q_DTYPE, wide)
    lent.array(a, q, MA_FN_ADDRESSES, _A_MASK, _Q_MASKS, _Q_DTYPE + 1)
    lent.array(a, q, MA_FN_ADDRESSES, 1, 9, _Q_DTYPE + 2, wide)
    lent.array(a, q, MA_FN_ADDRESSES, _A_MASK + 1, _Q_MASKS + 9, _Q_DTYPE + 3)
    if operation == MA_FN_TTEST_1SAMP:
        lent.given(a, MA_FN_ADDRESSES, _A_NUMBERS, q[unsafe_offset=_Q_NUMBERS] * max(q[unsafe_offset=_Q_NUMBERS + 1], 1),
                   q[unsafe_offset=_Q_NUMBERS_DTYPE], False)


def stats_masked_fn_v1(asked: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                       sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.mstats.v1" (module note)."""
    try:
        if (na != MA_FN_ADDRESSES or np != MA_FN_INTS or nf != MA_FN_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: stats mstats entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var f = r.f
        var operation = asked
        if asked >= MA_FN_KRUSKALWALLIS:
            # SciPy's second names
            if asked == MA_FN_KRUSKALWALLIS:
                operation = MA_FN_KRUSKAL
            elif asked == MA_FN_KS_TWOSAMP:
                operation = MA_FN_KS_2SAMP
            elif asked == MA_FN_TTEST_ONESAMP:
                operation = MA_FN_TTEST_1SAMP
        var lent = StatsLent()
        _lend(lent, operation, r.a, q)
        var a = lent.words(r.a)
        # (a hand-off word says itself where its array lies, and the functions read it as an array of their dtype)
        var plain = List[Int]()
        if lent.lends():
            for k in range(MA_FN_INTS):  # small-loop(the request's ints, in a call that was lent an array)
                plain.append(q[unsafe_offset=k] if k < _Q_DTYPE else 0)
            q = fn_ints(Int(plain.unsafe_ptr()))
        if operation >= MA_FN_TMEAN and operation <= MA_FN_TMAX:
            _limited(operation, a, q, f, result)
        elif operation == MA_FN_DESCRIBE or operation == MA_FN_SEM or operation == MA_FN_SPEARMANR:
            _measures(operation, a, q, f, result)
        elif operation == MA_FN_KENDALLTAU:
            _kendalltau(a, q, result)
        elif operation == MA_FN_ZSCORE:
            _own_scores(a, q, f, result)
        elif operation >= MA_FN_GMEAN and operation <= MA_FN_MODE:
            _summary(operation, a, q, f, result)
        elif operation >= MA_FN_TTEST_1SAMP and operation <= MA_FN_MANNWHITNEYU:
            _t_tests(operation, a, q, result)
        elif operation >= MA_FN_PEARSONR and operation <= MA_FN_BRUNNERMUNZEL:
            _pairs(operation, a, q, f, result)
        elif operation >= MA_FN_KS_1SAMP and operation <= MA_FN_NORMALTEST or operation == MA_FN_KSTEST:
            _distances(operation, a, q, result)
        elif operation == MA_FN_CHISQUARE:
            _chisquare(a, q, f, result)
        elif operation >= MA_FN_KRUSKAL and operation <= MA_FN_FRIEDMAN:
            _sample_tests(operation, a, q, result)
        elif operation == MA_FN_OBRIEN or operation == MA_FN_ARGSTOARRAY:
            _sample_arrays(operation, a, q, result)
        elif operation >= MA_FN_TRIM and operation <= MA_FN_WINSORIZE:
            _trims(operation, a, q, f, result)
        elif operation >= MA_FN_TRIMMED_MEAN and operation <= MA_FN_TRIMMED_STDE or operation == MA_FN_TRIMMED_MEAN_CI:
            _trimmed(operation, a, q, f, result)
        elif operation == MA_FN_STDE_MEDIAN:
            _median_errors(a, q, result)
        elif operation == MA_FN_MQUANTILES or operation == MA_FN_SCOREATPERCENTILE or operation == MA_FN_MJCI or operation == MA_FN_MQUANTILES_CIMJ:
            _quantiles(operation, a, q, f, result)
        elif operation >= MA_FN_HDQUANTILES and operation <= MA_FN_HDQUANTILES_SD:
            _davis(operation, a, q, f, result)
        elif operation == MA_FN_IDEALFOURTHS or operation == MA_FN_MEDIAN_CIHS:
            _line_pairs(operation, a, q, f, result)
        elif operation == MA_FN_COMPARE_MEDIANS:
            _compare_medians(a, q, result)
        elif operation == MA_FN_RSH:
            _histogram(a, q, result)
        elif operation == MA_FN_FIND_REPEATS or operation == MA_FN_COUNT_TIED:
            _repeats(operation, a, q, result)
        elif operation == MA_FN_SEN:
            _sen(a, q, result)
        elif operation == MA_FN_KT_SEASONAL:
            _kendall_seasonal(a, q, result)
        elif operation == MA_FN_PLOTTING_POSITIONS or operation == MA_FN_MEPPF or operation == MA_FN_RANKDATA or operation == MA_FN_MSIGN:
            _orders(operation, a, q, f, result)
        else:
            raise Error("RuntimeError: unknown stats mstats function " + String(asked))
        lent.keep()
        _ = len(plain)  # read through `q` above
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

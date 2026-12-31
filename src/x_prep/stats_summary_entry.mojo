# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE SUMMARY STATISTICS (lane w765, 2026-12-23): SciPy 1.18's `scipy.stats.gmean`, `hmean`,
`pmean`, `tmean`, `tvar`, `tstd`, `tsem`, `tmin`, `tmax`, `moment`, `skew`, `kurtosis`, `variation`, `gstd`, `kstat`,
`kstatvar`, `circmean`, `circvar`, `circstd`, `gzscore`, `zmap`, `mode`, `trim_mean`, `trimboth`, `trim1`,
`median_abs_deviation` and `directional_stats`, on the table "mojolearn.stats.summary.v1", one Python-free
`NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the measures' table).
core/schema/functions/stats_summary.json describes the public functions over the operations below.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: describe, sem, iqr,
zscore and rankdata are served (describe's skewness and kurtosis have no axis tuple, no keepdims and no fisher, and are
fields of a result); none of the names above was. The trimmed mean and the median distances existed inside levene and
fligner: their stages are called here. The axes, plans, gathers, sorts and flags are
x_prep/stats_measures_entry.mojo's functions, called, not copied.

THE OPERATIONS: 0 gmean, 1 hmean, 2 pmean, 3 tmean, 4 tvar, 5 tstd, 6 tsem, 7 tmin, 8 tmax, 9 moment, 10 skew,
11 kurtosis, 12 variation, 13 gstd, 14 kstat, 15 kstatvar, 16 circmean, 17 circvar, 18 circstd, 19 gzscore, 20 zmap,
21 mode, 22 trim_mean, 23 trimboth, 24 trim1, 25 median_abs_deviation, 26 directional_stats.
THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by that entry's
functions at the same places):
  addresses (SU_FN_ADDRESSES): 0 the first array, 1 the weights, or zmap's compare (0: not given), 2 moment's orders
    (float64 elements), 3 axis's sequence (as the measures')
  ints (SU_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 20 the lower limit given, 21 nan_policy, 22 the upper limit given, 23 the lower limit inclusive, 24
    the upper one, 25 keepdims, 26 bias (zmap: scored by itself), 27 fisher, 28 normalize (skew, kurtosis: 0 for equal values), 29 moment's order form (1 a number, 2 an array), 30
    the orders' count, 31 moment's center given, 32 axis's sequence count, 33 kstat's n, 34 trim1's tail (0 right,
    1 left), 35 the scale's form (1 a number, 2 'normal'), 36 the centre (0 median, 1 mean),
    37 and 38 the dtype words of the two arrays (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay
    there)
  floats (SU_FN_FLOATS): 0 the lower limit (circular: low), 1 the upper (circular: high), 2 the power, proportiontocut or
    moment's order, 3 ddof, 4 scale, 5 moment's center
THE RESULT: a RESULT this entry mints: the plain arrays as the field "result", mode's `mode` and `count`,
directional_stats' `mean_direction` and `mean_resultant_length`.

THE GPU PATH. One x_prep program a call on this library's x_prep transport (fn_select_plan), every loop over the data in
its units (x_prep/stats_summary.mojo: one table of terms and one of forms). The host reads summed refusal flags and the
answers. NO SEED: nothing here draws.

CARE: everything here runs once per call: the statistic's term and form, the axes and the plan are resolved before the
first stage. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_ZERO, D64_ONE, dw, ddiv, dmul, dsub, dfrom_int, dfloor, dto_int
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F32, FN_F64, FN_I64, fn_numbers
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from x_prep.axis_plan import _Plan, _aligned, _broadcast, _count, _desc, _plan_of, _src_strides
from x_prep.fn_prog_run import FnProgRun
from x_prep.stats_lent import StatsLent
from x_prep.order_quantile import ORDER_MEDIAN, ORDER_OMIT_NAN
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER, SP_ORDER_QUANTILE
from x_prep.stats_ktests import SK_ABSDEV, SK_BLOCK, SK_TRIM, SK_TRIM_FIN
from x_prep.stats_ktests_entry import _centres, _cut_check, _fill, _nan64
from x_prep.stats_measures import SM_FLAG_INT_BELOW
from x_prep.stats_measures_entry import (
    _axis_form, _axis_set, _first_array, _flag_word, _fsum_tree, _laid, _mint, _refuse_if, _second_array,
    _single_plan, _sorted_lines, _w32, _words, _AXIS_NONE, _NP_OMIT, _NP_RAISE, _Request,
)
from x_prep.stats_summary import (
    SU_BASE, SU_BLOCK, SU_BIASED, SU_COUNT, SU_DIR_FIN, SU_DIR_NORM, SU_DIR_SUM, SU_FISHER, SU_FORM, SU_HIGH, SU_HIGH_OPEN,
    SU_LEVEL, SU_LOGSCORE, SU_LOW, SU_LOW_OPEN, SU_MODE, SU_NORMALIZED, SU_OMIT, SU_REC, SU_RUNS, SU_SCORE, SU_TRIM_TAKE,
    SU_WIDEN_LINE, SU_ZERO, SUF_CIRCMEAN, SUF_CIRCSTD, SUF_CIRCVAR, SUF_EXPMEAN, SUF_GSTD, SUF_INVMEAN, SUF_KSTAT2,
    SUF_KSTAT3, SUF_KSTAT4, SUF_KSTATVAR1, SUF_KSTATVAR2, SUF_KURT, SUF_LINPOW, SUF_MAX, SUF_MEAN, SUF_MIN, SUF_MOMENT,
    SUF_POWMEAN, SUF_SEM, SUF_SKEW, SUF_STD, SUF_VAR, SUF_VARIATION, SUT_CENTRAL, SUT_CIRC, SUT_EXTREME, SUT_INV,
    SUT_LOG, SUT_LOGDEV, SUT_MOMENT, SUT_POW, SUT_SUM,
)

comptime SU_FN_ABI = "mojolearn.stats.summary.v1"
comptime SU_FN_GMEAN = 0
comptime SU_FN_HMEAN = 1
comptime SU_FN_PMEAN = 2
comptime SU_FN_TMEAN = 3
comptime SU_FN_TVAR = 4
comptime SU_FN_TSTD = 5
comptime SU_FN_TSEM = 6
comptime SU_FN_TMIN = 7
comptime SU_FN_TMAX = 8
comptime SU_FN_MOMENT = 9
comptime SU_FN_SKEW = 10
comptime SU_FN_KURTOSIS = 11
comptime SU_FN_VARIATION = 12
comptime SU_FN_GSTD = 13
comptime SU_FN_KSTAT = 14
comptime SU_FN_KSTATVAR = 15
comptime SU_FN_CIRCMEAN = 16
comptime SU_FN_CIRCVAR = 17
comptime SU_FN_CIRCSTD = 18
comptime SU_FN_GZSCORE = 19
comptime SU_FN_ZMAP = 20
comptime SU_FN_MODE = 21
comptime SU_FN_TRIM_MEAN = 22
comptime SU_FN_TRIMBOTH = 23
comptime SU_FN_TRIM1 = 24
comptime SU_FN_MAD = 25
comptime SU_FN_DIRECTIONAL = 26
comptime SU_FN_OPERATION_COUNT = 27
comptime SU_FN_OPERATIONS = "0 gmean -;1 hmean -;2 pmean p;3 tmean limits;4 tvar limits;5 tstd limits;6 tsem limits;7 tmin lowerlimit;8 tmax upperlimit;9 moment order;10 skew -;11 kurtosis -;12 variation ddof;13 gstd ddof;14 kstat -;15 kstatvar -;16 circmean high;17 circvar high;18 circstd high;19 gzscore ddof;20 zmap ddof;21 mode -;22 trim_mean proportiontocut;23 trimboth proportiontocut;24 trim1 proportiontocut;25 median_abs_deviation scale;26 directional_stats -"
comptime SU_FN_ADDRESSES = 4
comptime SU_FN_INTS = 39
comptime SU_FN_FLOATS = 6

comptime _A_SECOND = 1
comptime _A_ORDERS = 2
comptime _Q_AXIS = 19
comptime _Q_LOW_GIVEN = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_HIGH_GIVEN = 22
comptime _Q_LOW_CLOSED = 23
comptime _Q_HIGH_CLOSED = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_BIAS = 26
#: zmap's: the scores are compare's own values (x_prep/stats_masked_entry.mojo's zscore), whose rule for a deviation of rounding
#: alone holds; 0 in stats.zmap's request, which has no such word
comptime _Q_ITSELF = 26
comptime _Q_FISHER = 27
comptime _Q_NORMALIZE = 28
#: skew's and kurtosis': 1 from x_prep/stats_masked_entry.mojo, where values that are all equal have the moment 0; 0 in stats' requests,
#: which have no such word
comptime _Q_LEVEL = 28
comptime _Q_ORDER_FORM = 29
comptime _Q_ORDERS_COUNT = 30
comptime _Q_CENTER_GIVEN = 31
comptime _Q_KSTAT_N = 33
comptime _Q_TAIL = 34
comptime _Q_SCALE_FORM = 35
comptime _Q_CENTRE = 36
comptime _Q_FIRST_DTYPE = 37
comptime _Q_SECOND_DTYPE = 38
comptime _F_LOW = 0
comptime _F_HIGH = 1
comptime _F_POWER = 2
comptime _F_DDOF = 3
comptime _F_SCALE = 4
comptime _F_CENTER = 5

#: median_abs_deviation's scale 'normal': the normal distribution's upper quartile, the float SciPy holds
comptime _MAD_NORMAL = 0.6744897501960817
#: below it in absolute value pmean's power is SciPy's linearization about 0
comptime _LINEAR_POWER = 2e-6
#: moment's largest order in absolute value (an int32 stage word)
comptime _MAX_ORDER = 1073741824.0


# ---------------------------------------------------------------- shared pieces


def _blocks_of(n: Int) -> Int:
    return (n + SU_BLOCK - 1) // SU_BLOCK


def _one_field(dtype: Int) -> FnResult:
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def _answer_shape(q: FnIntPtr, pl: _Plan) -> List[Int]:
    return pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()


def _no_answer(q: FnIntPtr, pl: _Plan, result: Int) raises -> Bool:
    """No slice (d = 0) or slices without a value (n = 0, SciPy's too-small rule: NaN): answered here, no data read."""
    if pl.d > 0 and pl.n > 0:
        return False
    var fields = _one_field(FN_F64)
    _fill(fields.alloc(0, _answer_shape(q, pl)), pl.d, _nan64())
    _mint(result, fields)
    return True


struct _Reduction(Movable):
    """One call's program and what its stages share: the lines (x: d lines of n values; weights, -1 for none), the blocks,
    the parameter words, the finishing flags."""
    var prog: EncProgram
    var owners: List[Int]
    var x: Int
    var weights: Int
    var d: Int
    var n: Int
    var nb: Int
    var par: Int
    var flags: Int

    def __init__(out self, first: Int, policy: Int):
        self.prog = EncProgram(xprep_r3("work"))
        self.owners = [first]
        self.x = 0
        self.weights = -1
        self.d = 0
        self.n = 0
        self.nb = 0
        self.par = 0
        self.flags = SU_OMIT if policy == _NP_OMIT else 0

    def lines(mut self, count: Int, dims: List[Int], pl: _Plan):
        """The first array's lines, and the sizes."""
        self.d = pl.d
        self.n = pl.n
        self.nb = _blocks_of(pl.n)
        var xo = enc_input(self.prog, count, 0)
        self.x = _laid(self.prog, xo, dims, pl, True)

    def put(mut self, var values: List[D64]):
        """The parameter words (x_prep/stats_summary.mojo PAR; those not given 0)."""
        while len(values) < 7:  # small-loop(the parameter words)
            values.append(D64_ZERO)
        self.par = _words(self.prog, values)

    def fold(mut self, term: Int, limits: Int = 0, centre: Int = 0, order: Int = 0, each: Int = 1) -> Int:
        """The records of `term` over every block of every line; `centre` a word a line, or one for all (`each` 0)."""
        var rec = self.prog.work(2 * SU_REC * self.d * self.nb)
        prep_program_stage(self.prog.program, SU_BASE + term, self.d * self.nb, self.x, self.n, self.nb, self.weights, rec,
                           limits, self.par, centre, order, each)
        return rec

    def form(mut self, which: Int, rec: Int, centre: Int, dst: Int, flags: Int = 0):
        """The statistic `which` of each line's records into the binary64 words at `dst`."""
        prep_program_stage(self.prog.program, SU_FORM + which, self.d, rec, self.nb, self.flags | flags, self.par, centre,
                           dst)

    def count(mut self, rec: Int, word: Int) -> Int:
        """A host word above 0 where some record's count `word` (0 taken, 1 NaN, 2 outside the domain) is."""
        var cnt = self.d * self.nb
        var fl = self.prog.work(cnt)
        prep_program_stage(self.prog.program, SU_COUNT, cnt, rec, fl, word)
        return _fsum_tree(self.prog, fl, cnt)

    def run(mut self, mut lent: StatsLent, mut fields: FnResult) raises -> FnProgRun:
        return lent.run(self.prog, self.owners, fields)


def _raise_nan(arena: Int, word: Int) raises:
    _refuse_if(arena, word, "ValueError: The input contains nan values")


# ---------------------------------------------------------------- the statistics of one pass, or of two


def _paired_plan(a: FnIntPtr, q: FnIntPtr, xd: List[Int], wd: List[Int]) raises -> _Plan:
    """The plan of an array and its weights, broadcast against each other (SciPy's paired samples)."""
    if _axis_form(q) == _AXIS_NONE:
        if _count(xd) != _count(wd):
            raise Error("ValueError: Array shapes are incompatible for broadcasting.")
        return _single_plan(a, q, xd)
    var rank = max(len(xd), len(wd), 1)
    var pair: List[List[Int]] = [_aligned(xd, rank), _aligned(wd, rank)]
    var none = List[Bool](length=rank, fill=False)
    var tgt = _broadcast(pair, none, "Array shapes are incompatible for broadcasting.")
    return _plan_of(tgt, _axis_set(a, q, rank), -1)


def _weighted_mean(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.gmean(a, axis=0, dtype=None, weights=None), hmean(a, axis=0, dtype=None, *, weights=None) and
    pmean(a, p, *, axis=0, dtype=None, weights=None), each with nan_policy and keepdims: the weighted mean of log x, 1 / x
    or x^p, mapped back."""
    var power = f[unsafe_offset=_F_POWER]
    var term = SUT_LOG
    var form = SUF_EXPMEAN
    if operation == SU_FN_HMEAN:
        term = SUT_INV
        form = SUF_INVMEAN
    elif operation == SU_FN_PMEAN and power != 0.0:
        if power != power or power - power != 0.0:
            raise Error("NotImplementedError: Power mean only implemented for finite `p`")
        if abs(power) > _LINEAR_POWER:
            term = SUT_POW
            form = SUF_POWMEAN
        else:
            form = SUF_LINPOW
    var xa = _first_array(a, q)
    var wa = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, wa.dims) if wa.given() else _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _Reduction(a[unsafe_offset=0], policy)
    r.lines(xa.count(), xa.dims, pl)
    if wa.given():
        r.owners.append(a[unsafe_offset=_A_SECOND])
        var wo = enc_input(r.prog, wa.count(), 1)
        r.weights = _laid(r.prog, wo, wa.dims, pl, True)
    var par: List[D64] = [D64_ZERO, D64_ZERO, dw(power), D64_ZERO if power == 0.0 else ddiv(D64_ONE, dw(power))]
    r.put(par^)
    var rec = r.fold(term)
    # SciPy warns of a value outside the domain (gmean does not)
    var warns = operation == SU_FN_HMEAN or (operation == SU_FN_PMEAN and power != 0.0)
    var outside = r.count(rec, 2) if warns else -1
    var nanw = r.count(rec, 1) if policy == _NP_RAISE else -1
    var dst = r.prog.alloc(2 * pl.d)
    if form == SUF_LINPOW:
        var centre = r.prog.work(2 * pl.d)
        r.form(SUF_MEAN, rec, 0, centre)
        var spread = r.fold(SUT_LOGDEV, 0, centre)
        r.form(SUF_LINPOW, spread, centre, dst)
    else:
        r.form(form, rec, 0, dst)
    var fields = _one_field(FN_F64)
    lent.put(fields, 0, _answer_shape(q, pl), dst)
    var ran = r.run(lent, fields)
    var arena = ran.address()
    if nanw >= 0:
        _raise_nan(arena, nanw)
    if outside >= 0 and _w32(arena, outside) > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, String("The harmonic mean" if operation == SU_FN_HMEAN
                      else "The power mean") + " is only defined if all elements are non-negative; otherwise, the result is "
                      + "NaN.")
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _limited(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.tmean(a, limits=None, inclusive=(True, True), axis=None), tvar / tstd / tsem(..., axis=0, ddof=1),
    tmin(a, lowerlimit=None, axis=0, inclusive=True) and tmax(a, upperlimit=None, axis=0, inclusive=True), each with
    nan_policy and keepdims: the mean, the spread or the extremes of the values within the limits. A limit is compared
    as the values are, in float32."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var limits = 0
    if q[unsafe_offset=_Q_LOW_GIVEN] != 0:
        limits |= SU_LOW if q[unsafe_offset=_Q_LOW_CLOSED] != 0 else SU_LOW | SU_LOW_OPEN
    if q[unsafe_offset=_Q_HIGH_GIVEN] != 0:
        limits |= SU_HIGH if q[unsafe_offset=_Q_HIGH_CLOSED] != 0 else SU_HIGH | SU_HIGH_OPEN
    var r = _Reduction(a[unsafe_offset=0], policy)
    r.lines(xa.count(), xa.dims, pl)
    var par: List[D64] = [dw(Float64(Float32(f[unsafe_offset=_F_LOW]))), dw(Float64(Float32(f[unsafe_offset=_F_HIGH]))), D64_ZERO, D64_ZERO,
                          dw(f[unsafe_offset=_F_DDOF])]
    r.put(par^)
    var extreme = operation == SU_FN_TMIN or operation == SU_FN_TMAX
    var rec = r.fold(SUT_EXTREME if extreme else SUT_SUM, limits)
    var taken = r.count(rec, 0) if limits != 0 else -1
    var nanw = r.count(rec, 1) if limits != 0 or policy == _NP_RAISE else -1
    var dst = r.prog.alloc(2 * pl.d)
    if extreme:
        r.form(SUF_MIN if operation == SU_FN_TMIN else SUF_MAX, rec, 0, dst)
    elif operation == SU_FN_TMEAN:
        r.form(SUF_MEAN, rec, 0, dst)
    else:
        var centre = r.prog.work(2 * pl.d)
        r.form(SUF_MEAN, rec, 0, centre)
        var spread = r.fold(SUT_CENTRAL, limits, centre)
        r.form(SUF_VAR if operation == SU_FN_TVAR else (SUF_STD if operation == SU_FN_TSTD else SUF_SEM), spread, centre, dst)
    var fields = _one_field(FN_F64)
    lent.put(fields, 0, _answer_shape(q, pl), dst)
    var ran = r.run(lent, fields)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _raise_nan(arena, nanw)
    if taken >= 0 and _w32(arena, taken) == Float32(0) and (policy == _NP_OMIT or _w32(arena, nanw) == Float32(0)):
        raise Error("ValueError: No array values within given limits")
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _two_pass(mut lent: StatsLent, term: Int, form: Int, flags: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """A statistic of the values' deviations from their mean (or of their logarithms', SUT_LOGDEV): skew, kurtosis,
    variation, gstd, kstat, kstatvar. SUF_MEAN as `form` stops at the mean (kstat of order 1)."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _Reduction(a[unsafe_offset=0], policy)
    r.lines(xa.count(), xa.dims, pl)
    var par: List[D64] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, dw(f[unsafe_offset=_F_DDOF])]
    r.put(par^)
    var rec = r.fold(SUT_LOG if term == SUT_LOGDEV else SUT_SUM)
    var nanw = r.count(rec, 1) if policy == _NP_RAISE else -1
    var outside = -1
    var dst = r.prog.alloc(2 * pl.d)
    if form == SUF_MEAN:
        r.form(SUF_MEAN, rec, 0, dst)
    else:
        var centre = r.prog.work(2 * pl.d)
        r.form(SUF_MEAN, rec, 0, centre)
        var spread = r.fold(term, 0, centre)
        r.form(form, spread, centre, dst, flags)
        if term == SUT_LOGDEV:  # SciPy warns of a value at or below 0
            outside = r.count(spread, 2)
    var fields = _one_field(FN_F64)
    lent.put(fields, 0, _answer_shape(q, pl), dst)
    var ran = r.run(lent, fields)
    var arena = ran.address()
    if nanw >= 0:
        _raise_nan(arena, nanw)
    if outside >= 0 and _w32(arena, outside) > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, "The geometric standard deviation is only defined if all elements "
                      + "are greater than or equal to zero; otherwise, the result is NaN.")
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _kstat(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, variance: Bool, result: Int) raises:
    """scipy.stats.kstat(data, n=2, *, axis=None, nan_policy='propagate', keepdims=False) and kstatvar."""
    var n = q[unsafe_offset=_Q_KSTAT_N]
    if variance:
        if n != 1 and n != 2:
            raise Error("ValueError: Only n=1 or n=2 supported.")
        _two_pass(lent, SUT_CENTRAL, SUF_KSTATVAR1 if n == 1 else SUF_KSTATVAR2, 0, a, q, f, result)
        return
    if n < 1 or n > 4:
        raise Error("ValueError: k-statistics only supported for 1<=n<=4")
    var form = SUF_MEAN
    if n == 2:
        form = SUF_KSTAT2
    elif n == 3:
        form = SUF_KSTAT3
    elif n == 4:
        form = SUF_KSTAT4
    _two_pass(lent, SUT_CENTRAL, form, 0, a, q, f, result)


def _moment(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.moment(a, order=1, axis=0, nan_policy='propagate', *, center=None, keepdims=False): the mean of
    (x - center)^order, one stage an order; an array of orders adds a leading axis (one order of an array keeps it)."""
    var orders: List[Float64] = [f[unsafe_offset=_F_POWER]]
    var listed = q[unsafe_offset=_Q_ORDER_FORM] == 2
    if listed:
        orders = fn_numbers(a[unsafe_offset=_A_ORDERS], q[unsafe_offset=_Q_ORDERS_COUNT])
        if len(orders) == 0:
            raise Error("ValueError: `order` must be a scalar or a non-empty 1D array.")
    for k in range(len(orders)):  # small-loop(the orders asked for)
        if not (abs(orders[k]) <= _MAX_ORDER) or Float64(Int(orders[k])) != orders[k]:
            raise Error("ValueError: All elements of `order` must be integral.")
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var shape = _answer_shape(q, pl)
    if listed:
        var lead: List[Int] = [len(orders)]
        for k in range(len(shape)):  # small-loop(the answer's axes)
            lead.append(shape[k])
        shape = lead^
    var fields = _one_field(FN_F64)
    var d = pl.d
    if d == 0 or pl.n == 0:
        _fill(fields.alloc(0, shape), d * len(orders), _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var given = q[unsafe_offset=_Q_CENTER_GIVEN] != 0
    var r = _Reduction(a[unsafe_offset=0], policy)
    r.lines(xa.count(), xa.dims, pl)
    r.put(List[D64]())
    var centre: Int
    var nanw = -1
    if given:
        var one: List[D64] = [dw(f[unsafe_offset=_F_CENTER])]
        centre = _words(r.prog, one)
    else:
        centre = r.prog.work(2 * d)
        var sums = r.fold(SUT_SUM)
        r.form(SUF_MEAN, sums, 0, centre)
    var dst = r.prog.alloc(2 * d * len(orders))
    for k in range(len(orders)):  # driver-loop: over the orders (one pass each)
        var order = Int(orders[k])
        var rec = r.fold(SUT_MOMENT, 0, centre, order, 0 if given else 1)
        if k == 0 and policy == _NP_RAISE:
            nanw = r.count(rec, 1)
        # the first moment about the mean is 0, not its rounding (SciPy's rule)
        r.form(SUF_MOMENT, rec, centre, dst + 2 * d * k, SU_ZERO if order == 1 and not given else 0)
    lent.put(fields, 0, shape, dst)
    var ran = r.run(lent, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _circular(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.circmean, circvar and circstd(samples, high=2*pi, low=0, axis=None, nan_policy='propagate', *,
    normalize=False (circstd), keepdims=False): the direction, or the length, of the mean of the unit vectors at the
    angles 2 pi x / (high - low)."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _Reduction(a[unsafe_offset=0], policy)
    r.lines(xa.count(), xa.dims, pl)
    var period = dsub(dw(f[unsafe_offset=_F_HIGH]), dw(f[unsafe_offset=_F_LOW]))
    var turn = dw(6.283185307179586)
    var par: List[D64] = [D64_ZERO, D64_ZERO, ddiv(turn, period), D64_ZERO, D64_ZERO, period, dw(f[unsafe_offset=_F_LOW])]
    r.put(par^)
    var rec = r.fold(SUT_CIRC)
    var nanw = r.count(rec, 1) if policy == _NP_RAISE else -1
    var dst = r.prog.alloc(2 * pl.d)
    var form = SUF_CIRCMEAN
    if operation == SU_FN_CIRCVAR:
        form = SUF_CIRCVAR
    elif operation == SU_FN_CIRCSTD:
        form = SUF_CIRCSTD
    r.form(form, rec, 0, dst, SU_NORMALIZED if q[unsafe_offset=_Q_NORMALIZE] != 0 else 0)
    var fields = _one_field(FN_F64)
    lent.put(fields, 0, _answer_shape(q, pl), dst)
    var ran = r.run(lent, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


# ---------------------------------------------------------------- gzscore, zmap


def _unlaid_lines(pl: _Plan) -> List[Int]:
    """SP_ORDER_GATHER's descriptor reading d lines of n binary64 answers (two words each) back in the target's own axis
    order: a reduced axis's stride is its C-order stride among the reduced axes, a kept axis's that among the kept ones
    times n, both doubled, and a last axis of the two words."""
    var rank = len(pl.tgt)
    var desc: List[Int] = [rank + 1]
    for k in range(rank):  # small-loop(the axes)
        desc.append(pl.tgt[k])
    desc.append(2)
    var strides = List[Int](length=rank, fill=0)
    var acc_r = 2
    var acc_k = 2 * pl.n
    for kk in range(rank):  # small-loop(the axes)
        var k = rank - 1 - kk
        if pl.red[k]:
            strides[k] = acc_r
            acc_r *= pl.tgt[k]
        else:
            strides[k] = acc_k
            acc_k *= pl.tgt[k]
    for k in range(rank):  # small-loop(the axes)
        desc.append(strides[k])
    desc.append(1)
    return desc^


struct _TwoPlans(Movable):
    """Two samples planned along one axis request: the kept axes broadcast, each its own extent along the reduced ones
    (SciPy's `_axis_nan_policy` decorator for samples that are not paired)."""
    var x: _Plan
    var y: _Plan

    def __init__(out self, var x: _Plan, var y: _Plan):
        self.x = x^
        self.y = y^


def _two_plans(a: FnIntPtr, q: FnIntPtr, xd: List[Int], yd: List[Int], who: String,
               of_second: Bool = False) raises -> _TwoPlans:
    """The plans of samples of extents xd and yd; `who` the refusal of shapes that do not broadcast. The axis names one of
    the longer shape's axes, or (`of_second`) one of the second sample's own."""
    if _axis_form(q) == _AXIS_NONE:
        var every: List[Bool] = [True]
        var ones = max(len(xd), len(yd))
        var fx: List[Int] = [_count(xd)]
        var fy: List[Int] = [_count(yd)]
        return _TwoPlans(_plan_of(fx, every, ones), _plan_of(fy, every, ones))
    var rank = max(len(xd), len(yd), 1)
    var red: List[Bool]
    if of_second:
        # (the axes the first sample has in front of the second's are kept)
        var own = _axis_set(a, q, max(len(yd), 1))
        red = List[Bool](length=rank - len(own), fill=False)
        for k in range(len(own)):  # small-loop(the axes)
            red.append(own[k])
    else:
        red = _axis_set(a, q, rank)
    var pair: List[List[Int]] = [_aligned(xd, rank), _aligned(yd, rank)]
    var tx = _broadcast(pair, red, who)
    var ty = tx.copy()
    for k in range(rank):  # small-loop(the axes)
        if red[k]:
            tx[k] = pair[0][k]
            ty[k] = pair[1][k]
    return _TwoPlans(_plan_of(tx, red, -1), _plan_of(ty, red, -1))


def _scores(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.zmap(scores, compare, axis=0, ddof=0, nan_policy='propagate') and gzscore(a, *, axis=0, ddof=0,
    nan_policy='propagate'): (score - mean) / std, the mean and deviation compare's (gzscore: of log a, its own), in the
    scores' shape broadcast with compare's kept axes."""
    var own = operation == SU_FN_GZSCORE
    var sa = _first_array(a, q)
    var ca = _first_array(a, q) if own else _second_array(a, q)
    var two = _two_plans(a, q, sa.dims, ca.dims, "operands could not be broadcast together", True)
    var ps = two.x.copy()
    var pc = two.y.copy()
    var shape = ps.tgt.copy()
    if _axis_form(q) == _AXIS_NONE:
        # (the mean keeps compare's axes with extent one: more axes than the scores' own lead the answer's shape)
        shape = _aligned(sa.dims, max(len(sa.dims), len(ca.dims)))
    var total = ps.d * ps.n
    var fields = _one_field(FN_F64)
    if total == 0 or pc.n == 0:
        _fill(fields.alloc(0, shape), total, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _Reduction(a[unsafe_offset=0] if own else a[unsafe_offset=_A_SECOND], policy)
    r.lines(ca.count(), ca.dims, pc)
    var par: List[D64] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, dw(f[unsafe_offset=_F_DDOF])]
    r.put(par^)
    var lines = r.x
    if not own:
        r.owners.append(a[unsafe_offset=0])
        var so = enc_input(r.prog, sa.count(), 1)
        lines = _laid(r.prog, so, sa.dims, ps, True)
    var rec = r.fold(SUT_LOG if own else SUT_SUM)
    var nanw = r.count(rec, 1) if policy == _NP_RAISE else -1
    var centre = r.prog.work(2 * r.d)
    var std = r.prog.work(2 * r.d)
    r.form(SUF_MEAN, rec, 0, centre)
    var spread = r.fold(SUT_LOGDEV if own else SUT_CENTRAL, 0, centre)
    r.form(SUF_STD, spread, centre, std)
    var identity = False
    _ = _desc(ps.tgt, ps, True, identity)
    var dst = r.prog.alloc(2 * total)
    var z = dst if identity else r.prog.work(2 * total)
    prep_program_stage(r.prog.program, SU_LOGSCORE if own else SU_SCORE, total, lines, ps.n, centre, std, z,
                       1 if own or q[unsafe_offset=_Q_ITSELF] != 0 else 0)
    if not identity:
        var back = r.prog.put_ints(_unlaid_lines(ps))
        prep_program_stage(r.prog.program, SP_ORDER_GATHER, 2 * total, z, back, dst)
    lent.put(fields, 0, shape, dst)
    var ran = r.run(lent, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


# ---------------------------------------------------------------- the statistics of the sorted values


def _mode(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.mode(a, axis=0, nan_policy='propagate', keepdims=False): the smallest of the most frequent values and
    its count."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var names: List[String] = [String("mode"), String("count")]
    var dtypes: List[Int] = [FN_F64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var shape = _answer_shape(q, pl)
    if pl.d == 0 or pl.n == 0:
        _fill(fields.alloc(0, shape), pl.d, _nan64())
        _fill(fields.alloc(1, shape), pl.d, 0.0)  # (the integer 0's words too)
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _Reduction(a[unsafe_offset=0], policy)
    r.lines(xa.count(), xa.dims, pl)
    var start = r.prog.work(2 * r.d)
    var seg = _sorted_lines(r.prog, r.x, r.n, r.d, start)
    var rec = r.prog.work(4 * r.d * r.nb)
    prep_program_stage(r.prog.program, SU_RUNS, r.d * r.nb, seg, r.n, start, r.nb, rec)
    var w_mode = r.prog.alloc(2 * r.d)
    var w_count = r.prog.alloc(2 * r.d)
    prep_program_stage(r.prog.program, SU_MODE, r.d, rec, r.nb, seg, r.n, start, 1 if policy == _NP_OMIT else 0, w_mode,
                       w_count)
    var nanw = _flag_word(r.prog, start + 1, 2, r.n, r.d, SM_FLAG_INT_BELOW) if policy == _NP_RAISE else -1
    lent.put(fields, 0, shape, w_mode)
    lent.put(fields, 1, shape, w_count)
    var ran = r.run(lent, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _sorted_centre(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.trim_mean(a, proportiontocut, axis=0, *, nan_policy='propagate', keepdims=False) (levene's trimmed
    centre) and median_abs_deviation(x, axis=0, center=None, scale=1.0, nan_policy='propagate', *, keepdims=False) (the
    median of levene's distances from the median)."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var trimmed = operation == SU_FN_TRIM_MEAN
    if trimmed:
        var sizes: List[Int] = [pl.n]
        _cut_check(f[unsafe_offset=_F_POWER], sizes)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _Reduction(a[unsafe_offset=0], policy)
    var xo = enc_input(r.prog, xa.count(), 0)
    var x = _laid(r.prog, xo, xa.dims, pl, True)
    var n = pl.n
    var d = pl.d
    var start = r.prog.work(2 * d)
    var at = r.prog.work(d)
    var scale = D64_ONE
    var nanw = -1
    if trimmed:
        var seg = _sorted_lines(r.prog, x, n, d, start)
        var cut: List[D64] = [dw(f[unsafe_offset=_F_POWER])]
        var propw = _words(r.prog, cut)
        var nb = (n + SK_BLOCK - 1) // SK_BLOCK
        var part = r.prog.work(d * nb)
        prep_program_stage(r.prog.program, SK_TRIM, d * nb, seg, n, start, propw, part, nb)
        prep_program_stage(r.prog.program, SK_TRIM_FIN, d, part, nb, start, propw, at)
    else:
        scale = dw(_MAD_NORMAL if q[unsafe_offset=_Q_SCALE_FORM] == 2 else f[unsafe_offset=_F_SCALE])
        var centres = _centres(r.prog, xo, xa.dims, pl, x, q[unsafe_offset=_Q_CENTRE], 0)
        var far = r.prog.work(d * n)
        if policy == _NP_RAISE:
            # (counted among the values: a distance from an infinite centre is NaN without one of them being)
            r.x = x
            r.d = d
            r.n = n
            r.nb = _blocks_of(n)
            r.put(List[D64]())
            var sums = r.fold(SUT_SUM)
            nanw = r.count(sums, 1)
        prep_program_stage(r.prog.program, SK_ABSDEV, d * n, x, n, far, 1, n, 0, 0, centres)
        var seg = _sorted_lines(r.prog, far, n, d, start)
        prep_program_stage(r.prog.program, SP_ORDER_QUANTILE, d, seg, n, start, d, 0, ORDER_MEDIAN | ORDER_OMIT_NAN, at)
    var by: List[D64] = [scale]
    var dst = r.prog.alloc(2 * d)
    prep_program_stage(r.prog.program, SU_WIDEN_LINE, d, at, start, n, 1 if policy == _NP_OMIT else 0,
                       _words(r.prog, by), dst)
    if policy == _NP_RAISE and trimmed:
        nanw = _flag_word(r.prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    var fields = _one_field(FN_F64)
    lent.put(fields, 0, _answer_shape(q, pl), dst)
    var ran = r.run(lent, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _trims(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.trimboth(a, proportiontocut, axis=0) and trim1(a, proportiontocut, tail='right', axis=0): the values
    left along axis once int(proportiontocut n) are cut from both ends of the sorted values or from one, ascending (SciPy
    leaves their order open); numpy's rule sorts NaNs last."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var part = f[unsafe_offset=_F_POWER]
    if not (part >= 0.0):
        raise Error("ValueError: proportiontocut must be a number of at least 0.")
    var fields = _one_field(FN_F32)
    var both = operation == SU_FN_TRIMBOTH
    if xa.count() == 0 and both:
        _ = fields.alloc(0, dims)
        _mint(result, fields)
        return
    if part >= 1.0 and not both:
        var nothing: List[Int] = [0]
        _ = fields.alloc(0, nothing)
        _mint(result, fields)
        return
    if _axis_form(q) == _AXIS_NONE or len(dims) == 0:
        dims = [xa.count()]
    var pl: _Plan
    if _axis_form(q) == _AXIS_NONE:
        var every: List[Bool] = [True]
        pl = _plan_of(dims, every, -1)
    else:
        pl = _plan_of(dims, _axis_set(a, q, len(dims)), -1)
    var n = pl.n
    var cut = dto_int(dfloor(dmul(dw(part), dfrom_int(n)))) if part < 1.0 else n
    var low = cut if both or q[unsafe_offset=_Q_TAIL] == 1 else 0
    var high = n - cut if both or q[unsafe_offset=_Q_TAIL] == 0 else n
    if both and low >= high:
        raise Error("ValueError: Proportion too big.")
    # the answer's extents, and the stride of each axis among the d sorted lines of n
    var rank = len(dims)
    var strides = List[Int](length=rank, fill=0)
    var acc = n
    var total = 1
    for kk in range(rank):  # small-loop(the axes)
        var k = rank - 1 - kk
        if pl.red[k]:
            strides[k] = 1
            dims[k] = high - low
        else:
            strides[k] = acc
            acc *= dims[k]
        total *= dims[k]
    if total == 0:
        _ = fields.alloc(0, dims)
        _mint(result, fields)
        return
    var desc: List[Int] = [rank]
    for k in range(rank):  # small-loop(the axes)
        desc.append(dims[k])
    for k in range(rank):  # small-loop(the axes)
        desc.append(strides[k])
    var r = _Reduction(a[unsafe_offset=0], 0)
    var src = xa.dims.copy()
    r.lines(xa.count(), src, pl)
    var start = r.prog.work(2 * r.d)
    var seg = _sorted_lines(r.prog, r.x, n, r.d, start)
    var dw_ = r.prog.put_ints(desc)
    var o = r.prog.alloc(total)
    prep_program_stage(r.prog.program, SU_TRIM_TAKE, total, seg, n, start, dw_, low, o)
    lent.put(fields, 0, dims, o)
    var ran = r.run(lent, fields)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


# ---------------------------------------------------------------- directional_stats


def _directional(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.directional_stats(samples, *, axis=0, normalize=True): the vectors run along the last axis (of what is
    left once axis is moved to the front), the observations along axis; their mean over its length, and that length."""
    var xa = _first_array(a, q)
    var rank = len(xa.dims)
    if rank < 2:
        var got = String("(")
        if rank == 1:
            got += String(xa.dims[0]) + ","
        raise Error("ValueError: samples must at least be two-dimensional. Instead samples has shape: " + got + ")")
    var axis = q[unsafe_offset=_Q_AXIS]
    var ax = axis + rank if axis < 0 else axis
    if ax < 0 or ax >= rank:
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
    var strides = _src_strides(xa.dims, rank)
    var order = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        if k != ax:
            order.append(k)
    var direction = List[Int]()
    for k in range(rank - 1):  # small-loop(the axes)
        direction.append(xa.dims[order[k]])
    var length = List[Int]()
    var groups = 1
    for k in range(rank - 2):  # small-loop(the axes)
        length.append(direction[k])
        groups *= direction[k]
    var last = order[rank - 2]
    order[rank - 2] = ax
    order.append(last)
    var n = xa.dims[ax]
    var w = xa.dims[last]
    var names: List[String] = [String("mean_direction"), String("mean_resultant_length")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    if groups * w * n == 0:
        _fill(fields.alloc(0, direction), groups * w, _nan64())
        _fill(fields.alloc(1, length), groups, _nan64() if n == 0 else 0.0)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, xa.count(), 0)
    var straight = True
    var desc: List[Int] = [rank]
    for k in range(rank):  # small-loop(the axes)
        desc.append(xa.dims[order[k]])
        if order[k] != k:
            straight = False
    for k in range(rank):  # small-loop(the axes)
        desc.append(strides[order[k]])
    if not straight:
        var dw_ = prog.put_ints(desc)
        var moved = prog.work(xa.count())
        prep_program_stage(prog.program, SP_ORDER_GATHER, xa.count(), x, dw_, moved)
        x = moved
    var norms = -1
    if q[unsafe_offset=_Q_NORMALIZE] != 0:
        norms = prog.work(2 * groups * n)
        prep_program_stage(prog.program, SU_DIR_NORM, groups * n, x, w, norms)
    var nb = _blocks_of(n)
    var rec = prog.work(2 * groups * w * nb)
    prep_program_stage(prog.program, SU_DIR_SUM, groups * w * nb, x, n, w, nb, norms, rec)
    var w_dir = prog.alloc(2 * groups * w)
    var w_len = prog.alloc(2 * groups)
    prep_program_stage(prog.program, SU_DIR_FIN, groups, rec, n, w, nb, w_dir, w_len)
    lent.put(fields, 0, direction, w_dir)
    lent.put(fields, 1, length, w_len)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_summary_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.summary.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SU_FN_ADDRESSES or np != SU_FN_INTS or nf != SU_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats summary entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var f = r.f
        var lent = StatsLent()
        lent.array(r.a, q, SU_FN_ADDRESSES, 0, 0, _Q_FIRST_DTYPE)
        lent.array(r.a, q, SU_FN_ADDRESSES, _A_SECOND, 9, _Q_SECOND_DTYPE)
        var a = lent.words(r.a)
        if operation == SU_FN_GMEAN or operation == SU_FN_HMEAN or operation == SU_FN_PMEAN:
            _weighted_mean(lent, operation, a, q, f, result)
        elif operation >= SU_FN_TMEAN and operation <= SU_FN_TMAX:
            _limited(lent, operation, a, q, f, result)
        elif operation == SU_FN_MOMENT:
            _moment(lent, a, q, f, result)
        elif operation == SU_FN_SKEW:
            _two_pass(lent, SUT_CENTRAL, SUF_SKEW, (SU_BIASED if q[unsafe_offset=_Q_BIAS] != 0 else 0)
                      | (SU_LEVEL if q[unsafe_offset=_Q_LEVEL] != 0 else 0), a, q, f, result)
        elif operation == SU_FN_KURTOSIS:
            _two_pass(lent, SUT_CENTRAL, SUF_KURT, (SU_BIASED if q[unsafe_offset=_Q_BIAS] != 0 else 0)
                      | (SU_LEVEL if q[unsafe_offset=_Q_LEVEL] != 0 else 0)
                      | (SU_FISHER if q[unsafe_offset=_Q_FISHER] != 0 else 0), a, q, f, result)
        elif operation == SU_FN_VARIATION:
            _two_pass(lent, SUT_CENTRAL, SUF_VARIATION, 0, a, q, f, result)
        elif operation == SU_FN_GSTD:
            _two_pass(lent, SUT_LOGDEV, SUF_GSTD, 0, a, q, f, result)
        elif operation == SU_FN_KSTAT or operation == SU_FN_KSTATVAR:
            _kstat(lent, a, q, f, operation == SU_FN_KSTATVAR, result)
        elif operation >= SU_FN_CIRCMEAN and operation <= SU_FN_CIRCSTD:
            _circular(lent, operation, a, q, f, result)
        elif operation == SU_FN_GZSCORE or operation == SU_FN_ZMAP:
            _scores(lent, operation, a, q, f, result)
        elif operation == SU_FN_MODE:
            _mode(lent, a, q, result)
        elif operation == SU_FN_TRIM_MEAN or operation == SU_FN_MAD:
            _sorted_centre(lent, operation, a, q, f, result)
        elif operation == SU_FN_TRIMBOTH or operation == SU_FN_TRIM1:
            _trims(lent, operation, a, q, f, result)
        elif operation == SU_FN_DIRECTIONAL:
            _directional(lent, a, q, result)
        else:
            raise Error("RuntimeError: unknown stats summary function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

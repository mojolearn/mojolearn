# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE BINNED AND EMPIRICAL STATISTICS (lane w765b, 2026-12-23): SciPy 1.18's
`scipy.stats.scoreatpercentile`, `cumfreq`, `relfreq`, `ecdf` (with its functions' `evaluate` and `confidence_interval` as
`ecdf_evaluate` and `ecdf_confidence_interval`), `binned_statistic`, `binned_statistic_2d` and `binned_statistic_dd`, on the
table "mojolearn.stats.bins.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside
the summary statistics' table). core/schema/functions/stats_bins.json describes the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: numpy's percentile family
takes other interpolation words and no limits; ndimage.histogram counts an image's values between two bounds; KBinsDiscretizer
bins the features of an estimator; Kaplan and Meier's estimator is survival's, of censored times; none of the names above was
served.

THE OPERATIONS: 0 scoreatpercentile, 1 cumfreq, 2 relfreq, 3 ecdf, 4 ecdf_evaluate, 5 ecdf_confidence_interval,
6 binned_statistic, 7 binned_statistic_2d, 8 binned_statistic_dd.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SB_FN_ADDRESSES): 0 .. 2 and 3 the arrays (scoreatpercentile: a, per; the frequencies: a, weights; the
    evaluation: quantiles, probabilities, x; the interval: probabilities, sf, n, d; the binned statistics: x or sample, y,
    values), 4 a list of numbers (scoreatpercentile's limit, the frequencies' limits, the binned statistics' range), 5 the
    binned statistics' bins (float64 elements), 6 their list of edges (an array list), 7 an earlier result's (another)
  ints (SB_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's, 10 .. 17 its extents, 18 axis given, 19
    axis, 20 the method or statistic word (scoreatpercentile: 0 'fraction', 1 'lower', 2 'higher'; the interval: 0
    'linear', 1 'log-log'; the binned statistics: SBS_*), 21 a flag (the evaluation: sf; the interval: cdf; the binned
    statistics: expand_binnumbers), 22 .. 30 the third array's rank and extents, 31 .. 39 the fourth's, 40 the count of the
    numbers at address 4, 41 the count at 5, 42 numbins, or bins' form (0 a number, at 43; 1 a list), 44 .. 47 the dtype words of the
    arrays at addresses 0 .. 3 (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SB_FN_FLOATS): 0 confidence_level
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object in its order.

NO SEED: nothing here draws. THE GPU PATH: one x_prep program a call on this library's x_prep transport, every loop over the
data in its units; the host reads summed flags, counts and the answers.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, dfrom_int, dmul, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FnResult, FN_F64, FN_I64, fn_array, fn_numbers
from core.special_d64 import sd_ndtri
from x_prep.axis_plan import _Plan, _axes_reduced, _count, _plan_of
from core.device_lent import is_lent_word
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_WITHIN
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_rank_pairs_stages
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_GROUP_START, SP_SCATTER
from x_prep.stats_bins import (
    SB_CELL, SB_CELL_SUM, SB_CODE, SB_COPY, SB_DIGIT, SB_ECDF, SB_EDGES, SB_EVALUATE, SB_FREQ, SB_FREQ_FIN, SB_HAZARD,
    SB_LIMIT, SB_REACH, SB_ROUND, SB_RUN_SQUARE, SB_RUN_SUM, SB_SCORE, SB_STEP, SB_WIDTH, SBS_COUNT, SBS_N, SBS_STD,
)
from x_prep.stats_ktests import SK_PLACE
from x_prep.stats_ktests_entry import _fill, _nan64
from x_prep.stats_measures import SM_FLAG_INT_BELOW, SM_WIDEN
from x_prep.stats_measures_entry import (
    _first_array, _flag_word, _fsum_tree, _laid, _mint, _refuse_if, _sample_count, _samples_of, _second_array, _sorted_lines, _w32,
    _words, _Request,
)
from x_prep.stats_ranks import SR_HEAD, SR_KEPT, SR_SCAN, SR_SCAN_SUM, SR_WHOLE
from x_prep.stats_ranks_entry import _int_scan, _int_word
from x_prep.stats_shares_entry import _sample
from x_prep.stats_summary_entry import _blocks_of, _one_field

comptime SB_FN_ABI = "mojolearn.stats.bins.v1"
comptime SB_FN_SCORE = 0
comptime SB_FN_CUMFREQ = 1
comptime SB_FN_RELFREQ = 2
comptime SB_FN_ECDF = 3
comptime SB_FN_EVALUATE = 4
comptime SB_FN_ECDF_CI = 5
comptime SB_FN_BINNED = 6
comptime SB_FN_BINNED_2D = 7
comptime SB_FN_BINNED_DD = 8
comptime SB_FN_OPERATION_COUNT = 9
comptime SB_FN_OPERATIONS = "0 scoreatpercentile -;1 cumfreq -;2 relfreq -;3 ecdf -;4 ecdf_evaluate -;5 ecdf_confidence_interval confidence_level;6 binned_statistic -;7 binned_statistic_2d -;8 binned_statistic_dd -"
comptime SB_FN_ADDRESSES = 8
comptime SB_FN_INTS = 48
comptime SB_FN_FLOATS = 1

comptime _A_NUMBERS = 4
comptime _A_BINS = 5
comptime _A_EDGES = 6
comptime _A_EARLIER = 7
comptime _Q_AXIS_GIVEN = 18
comptime _Q_AXIS = 19
comptime _Q_WORD = 20
comptime _Q_FLAG = 21
comptime _Q_THIRD = 22
comptime _Q_FOURTH = 31
comptime _Q_NUMBERS = 40
comptime _Q_BINS_COUNT = 41
comptime _Q_BINS_FORM = 42
comptime _Q_BINS = 43
#: the dtype words of the arrays at addresses 0 .. 3
comptime _Q_DTYPES = 44

comptime _PERCENT_TEXT = "ValueError: percentile must be in the range [0, 100]"

#: the cells a whole float32 numbers one by one, the outer ones included
comptime _MAX_CELLS = 16777216
comptime _MAX_BINS = 16777215


def _one_axis_plan(q: FnIntPtr, dims: List[Int]) raises -> _Plan:
    """The operand's lines along the call's one axis (None: flattened)."""
    if q[unsafe_offset=_Q_AXIS_GIVEN] == 0 or len(dims) == 0:
        var flat: List[Int] = [_count(dims)]
        var every: List[Bool] = [True]
        return _plan_of(flat, every, -1)
    var one: List[Int] = [q[unsafe_offset=_Q_AXIS]]
    var red = _axes_reduced(one, len(dims))
    return _plan_of(dims, red, -1)


def _score(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.scoreatpercentile(a, per, limit=(), interpolation_method='fraction', axis=None)."""
    var xa = _first_array(a, q)
    var pa = _second_array(a, q)
    var limits = fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])
    if len(limits) != 0 and len(limits) != 2:
        raise Error("ValueError: scoreatpercentile: limit must be empty or a pair (lower, upper)")
    var limited = len(limits) == 2
    var count = pa.count()
    var there = is_lent_word(pa.address)  # (percentiles on the device: the program tests them)
    if not there:
        var per = fn_numbers(pa.address, count)
        for j in range(count):  # driver-loop: over the percentiles asked for
            if not (per[j] >= 0.0 and per[j] <= 100.0):
                raise Error(_PERCENT_TEXT)
    var pl: _Plan
    if limited:
        # (SciPy selects the values within the limits from the whole array: one line, whatever the axis)
        var flat: List[Int] = [xa.count()]
        var every: List[Bool] = [True]
        pl = _plan_of(flat, every, -1)
    else:
        pl = _one_axis_plan(q, xa.dims)
    var shape = pa.dims.copy()
    if xa.count() > 0:
        for k in range(len(pl.shape)):  # small-loop(the kept axes)
            shape.append(pl.shape[k])
    var total = _count(shape)
    var fields = _one_field(FN_F64)
    if xa.count() == 0 or total == 0:
        _fill(fields.alloc(0, shape), total, _nan64())
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var pw = enc_input(prog, 2 * count, 1)
    var outside = -1
    if there:
        var ends: List[D64] = [D64_ZERO, dw(100.0)]
        var held = prog.work(2 * count)
        var fl = prog.work(count)
        prep_program_stage(prog.program, FI_BASE + FI_WITHIN, count, pw, _words(prog, ends), held, fl)
        outside = _fsum_tree(prog, fl, count)
        pw = held
    var x = xo
    if limited:
        var par: List[D64] = [dw(limits[0]), dw(limits[1])]
        x = prog.work(pl.n)
        prep_program_stage(prog.program, SB_LIMIT, pl.n, xo, _words(prog, par), x)
    else:
        x = _laid(prog, xo, xa.dims, pl, True)
    var start = prog.work(2 * pl.d)
    var seg = _sorted_lines(prog, x, pl.n, pl.d, start)
    var o = prog.alloc(2 * total)
    prep_program_stage(prog.program, SB_SCORE, total, seg, pl.n, start, pl.d, pw, q[unsafe_offset=_Q_WORD], 1 if limited else 0, o)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    if outside >= 0:
        _refuse_if(ran.address(), outside, _PERCENT_TEXT)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _freq(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.cumfreq and relfreq(a, numbins=10, defaultreallimits=None, weights=None)."""
    var relative = operation == SB_FN_RELFREQ
    var who = String("relfreq" if relative else "cumfreq")
    var xa = _first_array(a, q)
    var wa = _second_array(a, q)
    var n = xa.count()
    var bins = q[unsafe_offset=_Q_BINS]
    if bins < 1 or bins > _MAX_BINS:
        raise Error("ValueError: " + who + ": numbins must be from 1 to " + String(_MAX_BINS) + ", got " + String(bins))
    var limits = fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])
    var given = len(limits) > 0
    if given and (len(limits) != 2 or not (limits[0] < limits[1])):
        raise Error("ValueError: If specified, `defaultreallimits` must be given as an iterable in the order (lower limit, "
                    + "upper limit).")
    if n == 0:
        raise Error("ValueError: " + who + ": a must hold at least one value")
    if wa.given() and wa.count() != n:
        raise Error("ValueError: " + who + ": weights must be of the size of a")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, n, 0)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, x, n, 1, start)
    var before = -1
    var bad = -1
    var one: List[D64] = [dfrom_int(n)]
    var total = _words(prog, one)
    if wa.given():
        owners.append(a[unsafe_offset=1])
        var w = enc_input(prog, n, 1)
        var s = _sample(prog, x, n, w)
        before = s.cum
        bad = s.bad
        total = s.total
    var par: List[D64] = [dw(limits[0]) if given else D64_ZERO, dw(limits[1]) if given else D64_ONE]
    var edges = prog.work(2 * (bins + 1))
    prep_program_stage(prog.program, SB_EDGES, bins + 1, seg, start, _words(prog, par), 1 if given else 0, bins, 1, edges)
    var hist = prog.work(2 * bins)
    var inside = prog.work(2 * bins)
    prep_program_stage(prog.program, SB_FREQ, bins, seg, start, edges, bins, before, hist, inside)
    var o = prog.alloc(2 * bins + 6)
    prep_program_stage(prog.program, SB_FREQ_FIN, 1, hist, inside, edges, bins, 1 if relative else 0, total, n, o,
                       o + 2 * bins, o + 2 * bins + 2, o + 2 * bins + 4)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var names: List[String] = [String("frequency" if relative else "cumcount"), String("lowerlimit"), String("binsize"),
                               String("extrapoints")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var many: List[Int] = [bins]
    var scalar = List[Int]()
    lent.put(fields, 0, many, o)
    for u in range(3):  # small-loop(the answer's numbers)
        lent.put(fields, 1 + u, scalar, o + 2 * bins + 2 * u)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, nanw) > Float32(0):
        raise Error("ValueError: " + who + ": a must hold no NaN")
    if bad >= 0 and _w32(arena, bad) > Float32(0):
        raise Error("ValueError: All `weights` must be non-negative.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- ecdf


def _ecdf(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.ecdf(sample) of a sample without censoring: the different values, the distribution function and the
    survival function at them, the observations at risk and the events. How many values differ is read in the run that writes them."""
    var xa = _first_array(a, q)
    var n = xa.count()
    if len(xa.dims) != 1:
        raise Error("ValueError: `sample` must be a one-dimensional sequence.")
    if n == 0:
        raise Error("ValueError: ecdf: `sample` must hold at least one value")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, n, 0)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, x, n, 1, start)
    var head = prog.work(n)
    prep_program_stage(prog.program, SR_HEAD, n, seg, start, head)
    var scan = _int_scan(prog, head, n)
    var o = prog.alloc(10 * n)
    prep_program_stage(prog.program, SB_ECDF, n, seg, head, Int(scan[0]), n, o, o + 2 * n, o + 4 * n, o + 6 * n, o + 8 * n)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var regions: List[Int] = [o]
    var sizes: List[Int] = [10 * n]
    var there = List[Int]()
    var ran = lent.run_between(prog, owners, regions, sizes, there)
    var arena = ran.address()
    if _w32(arena, nanw) > Float32(0):
        raise Error("ValueError: ecdf: `sample` must hold no NaN")
    var names: List[String] = [String("quantiles"), String("cdf"), String("sf"), String("n"), String("d")]
    var dtypes = List[Int](length=5, fill=FN_F64)
    var fields = FnResult(names^, dtypes^)
    var shape: List[Int] = [_int_word(arena, Int(scan[1]))]
    for u in range(5):  # small-loop(the answer's fields)
        lent.carry(fields, u, shape, there[0], 2 * n * u)
    lent.close(fields)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _evaluate(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """EmpiricalDistributionFunction.evaluate(x) of an ecdf result's cdf, or (sf) of its sf."""
    var qa = _first_array(a, q)
    var ya = _second_array(a, q)
    var xa = fn_array(a, q, 2, _Q_THIRD, -1)
    var count = qa.count()
    if len(qa.dims) != 1 or ya.count() != count or count == 0:
        raise Error("ValueError: ecdf_evaluate: quantiles and probabilities are two fields of one ecdf result")
    var n = xa.count()
    var fields = _one_field(FN_F64)
    if n == 0:
        _ = fields.alloc(0, xa.dims)
    else:
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2]]
        var quantiles = enc_input(prog, 2 * count, 0)
        var values = enc_input(prog, 2 * count, 1)
        var x = enc_input(prog, 2 * n, 2)
        var o = prog.alloc(2 * n)
        var rounded = prog.work(2 * count)
        prep_program_stage(prog.program, SB_COPY, count, quantiles, rounded, 1)
        prep_program_stage(prog.program, SB_EVALUATE, n, rounded, count, values, 1 if q[unsafe_offset=_Q_FLAG] != 0 else 0, x, o)
        lent.put(fields, 0, xa.dims, o)
        var ran = lent.run(prog, owners, fields)
        lent.land(ran)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _ecdf_ci(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """EmpiricalDistributionFunction.confidence_interval(confidence_level=0.95, *, method='linear') over the fields of an
    ecdf result: the bounds at its quantiles."""
    if not (f[unsafe_offset=0] >= 0.0 and f[unsafe_offset=0] <= 1.0):
        raise Error("ValueError: `confidence_level` must be a scalar between 0 and 1.")
    var arrays: List[FnArray] = [_first_array(a, q), _second_array(a, q), fn_array(a, q, 2, _Q_THIRD, -1),
                                 fn_array(a, q, 3, _Q_FOURTH, -1)]
    var n = arrays[0].count()
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var at = List[Int]()
    for u in range(4):  # small-loop(the result's fields)
        if arrays[u].count() != n or n == 0:
            raise Error("ValueError: ecdf_confidence_interval: probabilities, sf, n and d are fields of one ecdf result")
        owners.append(a[unsafe_offset=u])
        at.append(enc_input(prog, 2 * n, u))
    var hazard = prog.work(2 * n)
    prep_program_stage(prog.program, SB_HAZARD, n, at[2], at[3], hazard)
    var start = prog.work(2)
    prep_program_stage(prog.program, SR_WHOLE, 2, n, start)
    var nb = _blocks_of(n)
    var sums = prog.work(2 * nb)
    var before = prog.work(2 * n)
    prep_program_stage(prog.program, SR_SCAN_SUM, nb, hazard, n, start, nb, sums)
    prep_program_stage(prog.program, SR_SCAN, nb, hazard, n, start, nb, sums, before)
    var z: List[D64] = [sd_ndtri(dadd(D64_HALF, dmul(D64_HALF, dw(f[unsafe_offset=0]))))]
    var o = prog.alloc(4 * n)
    prep_program_stage(prog.program, SB_REACH, n, at[0], at[1], hazard, before, _words(prog, z), q[unsafe_offset=_Q_WORD],
                       1 if q[unsafe_offset=_Q_FLAG] != 0 else 0, o, o + 2 * n)
    var names: List[String] = [String("low"), String("high")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var shape: List[Int] = [n]
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o + 2 * n)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the binned statistics


struct _Binning(Movable):
    """The bins of a call: how many in each dimension, and where the edges given for them stand, `lent` the address of a
    dimension's float32 edges (0: none) or `numbers` every dimension's (none: evenly spaced ones)."""
    var bins: List[Int]
    var lent: List[Int]
    var numbers: List[Float64]

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, dims: Int, both: Bool) raises:
        """`both`: more than two numbers are the edges of both dimensions (binned_statistic_2d's form)."""
        self.bins = List[Int]()
        self.lent = List[Int](length=dims, fill=0)
        self.numbers = List[Float64]()
        var given = List[Float64]()
        if q[unsafe_offset=_Q_BINS_FORM] != 0:
            given = fn_numbers(a[unsafe_offset=_A_BINS], q[unsafe_offset=_Q_BINS_COUNT])
        # (lane w844) binned_statistic_result: an earlier result's edges, which SciPy takes before bins and range
        var lists = a.unsafe_offset(_A_EARLIER if _sample_count(a.unsafe_offset(_A_EARLIER)) > 0 else _A_EDGES)
        var k = _sample_count(lists)
        var edged = (dims == 1 and len(given) > 1) or (both and len(given) > 2)
        if (k > 0 and k != dims) or (k == 0 and not edged and q[unsafe_offset=_Q_BINS_FORM] != 0 and len(given) != dims):
            raise Error("ValueError: The dimension of bins must be equal to the dimension of the sample x.")
        if k > 0:
            var s = _samples_of(lists, q, k, False)  # (no axis word: each sequence flattened)
            for j in range(k):  # driver-loop: over the dimensions
                self.lent[j] = s.addrs[j]
                self.bins.append(_count(s.dims[j]) - 1)
        elif edged:
            # SciPy: a sequence of more than one number is the edges, of one number the number of bins; for two coordinates one
            # of more than two is the edges of both
            for e in range(1, len(given)):  # driver-loop: over the edges
                if not (given[e] > given[e - 1]):
                    raise Error("ValueError: The smallest edge difference is numerically 0.")
            for _ in range(dims):  # small-loop(the one or two dimensions)
                self.bins.append(len(given) - 1)
            self.numbers = given.copy()
        else:
            for j in range(dims):  # driver-loop: over the dimensions
                var one = given[j] if len(given) > 0 else Float64(q[unsafe_offset=_Q_BINS])
                if Float64(Int(one)) != one:
                    raise Error("TypeError: a number of bins must be an integer")
                self.bins.append(Int(one))
        for j in range(dims):  # driver-loop: over the dimensions
            if self.bins[j] < 1:
                raise Error("ValueError: at least one bin a dimension is needed, got " + String(self.bins[j]))


def _binned(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.binned_statistic(x, values, statistic='mean', bins=10, range=None), binned_statistic_2d(x, y, values, ..,
    expand_binnumbers=False) and binned_statistic_dd(sample, values, ..)."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var va = fn_array(a, q, 2, _Q_THIRD, -1)
    var many = operation == SB_FN_BINNED_DD
    var n = xa.count()
    var dims = 2 if operation == SB_FN_BINNED_2D else 1
    if many:
        if len(xa.dims) != 2 or xa.dims[1] < 1 or xa.dims[1] > 7:
            raise Error("ValueError: binned_statistic_dd: sample must be an (N, D) array, D from 1 to 7")
        n = xa.dims[0]
        dims = xa.dims[1]
    elif len(xa.dims) != 1 or (dims == 2 and (len(ya.dims) != 1 or ya.count() != n)):
        raise Error("ValueError: the points' coordinates must be 1-D sequences of one length")
    if n == 0 or n > _MAX_CELLS:
        raise Error("ValueError: the binned statistics take 1 to " + String(_MAX_CELLS) + " points, got " + String(n))
    var word = q[unsafe_offset=_Q_WORD]
    if word < 0 or word >= SBS_N:
        raise Error("RuntimeError: stats bins entry: statistic word " + String(word))
    var rank = len(va.dims)
    # (a count reads no value: SciPy asks for their number only of the other statistics)
    if rank < 1 or rank > 2 or (word != SBS_COUNT and va.dims[rank - 1] != n):
        raise Error("AttributeError: The number of `values` elements must match the length of each `sample` dimension.")
    var sets = va.dims[0] if rank == 2 else 1
    var b = _Binning(a, q, dims, operation == SB_FN_BINNED_2D)
    var cells = 1
    var inner = 1
    var widths = List[Int]()
    for j in range(dims):  # driver-loop: over the dimensions
        widths.append(b.bins[j] + 2)
        if widths[j] > _MAX_CELLS // cells:
            raise Error("ValueError: the bins and the outer ones may be at most " + String(_MAX_CELLS) + " cells")
        cells *= widths[j]
        inner *= b.bins[j]
    var bounds = fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])
    if len(bounds) != 0 and len(bounds) != 2 * dims:
        raise Error("ValueError: range given for " + String(len(bounds) // 2) + " dimensions; " + String(dims) + " required")
    for j in range(len(bounds) // 2):  # driver-loop: over the dimensions
        if bounds[2 * j + 1] < bounds[2 * j]:
            raise Error("ValueError: In range, start must be <= stop")
    # the coordinates as lines
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var lines = enc_input(prog, xa.count(), 0)
    if many:
        var turned = prog.work(dims * n)
        prep_program_stage(prog.program, SK_PLACE, dims * n, lines, dims, turned, n, 1, 0, 0)
        lines = turned
    elif dims == 2:
        owners.append(a[unsafe_offset=1])
        var second = enc_input(prog, n, 1)
        var both = prog.work(2 * n)
        prep_program_stage(prog.program, SK_PLACE, n, lines, n, both, 1, n, 0, 0)
        prep_program_stage(prog.program, SK_PLACE, n, second, n, both, 1, n, n, 0)
        lines = both
    var held_ = prog.work(dims * n)
    prep_program_stage(prog.program, SR_KEPT, dims * n, lines, held_)
    var nanw = _flag_word(prog, held_, 1, 1, dims * n, SM_FLAG_INT_BELOW)
    var values = 0
    if word != SBS_COUNT:
        owners.append(a[unsafe_offset=2])
        values = enc_input(prog, sets * n, len(owners) - 1)
    # each dimension's edges, and each point's bin in it
    var spread = q[unsafe_offset=_Q_FLAG] != 0 and dims > 1  # (the answer is these; else the cells' numbers, and these stay scratch)
    var digits = prog.alloc(2 * dims * n) if spread else prog.work(2 * dims * n)
    var edges = List[Int]()
    var steps = List[Int]()
    for j in range(dims):  # driver-loop: over the dimensions (one sort and one search each)
        var count = b.bins[j] + 1
        var at = prog.alloc(2 * count)
        if b.lent[j] != 0:
            owners.append(b.lent[j])
            var given = enc_input(prog, count, len(owners) - 1)
            prep_program_stage(prog.program, SM_WIDEN, count, given, at)
            var fl = prog.work(b.bins[j])
            prep_program_stage(prog.program, SB_STEP, b.bins[j], at, fl)
            steps.append(_fsum_tree(prog, fl, b.bins[j]))
        elif len(b.numbers) > 0:
            var words = List[D64]()
            for e in range(count):  # driver-loop: over the edges given
                words.append(dw(b.numbers[e]))
            prep_program_stage(prog.program, SB_COPY, count, _words(prog, words), at)
        else:
            var start = prog.work(2)
            var given = len(bounds) > 0
            var seg = 0
            if not given:
                seg = _sorted_lines(prog, lines + j * n, n, 1, start)
            var par: List[D64] = [dw(bounds[2 * j]) if given else D64_ZERO, dw(bounds[2 * j + 1]) if given else D64_ZERO]
            prep_program_stage(prog.program, SB_EDGES, count, seg, start, _words(prog, par), 1 if given else 0, b.bins[j], 0,
                               at)
        var wb = _blocks_of(b.bins[j])
        var least = prog.work(2 * wb)
        var power = prog.work(2)
        prep_program_stage(prog.program, SB_WIDTH, wb, at, b.bins[j], least)
        prep_program_stage(prog.program, SB_ROUND, 1, least, wb, power)
        var rounded = prog.work(2 * count)
        prep_program_stage(prog.program, SB_COPY, count, at, rounded, 1)
        prep_program_stage(prog.program, SB_DIGIT, n, lines + j * n, rounded, count, power, digits + 2 * j * n)
        edges.append(at)
    # the cells, and the values sorted within them
    var widthw = prog.put_ints(widths)
    var number = prog.work(2 * n) if spread else prog.alloc(2 * n)
    var group = prog.work(sets * n)
    var code = prog.work(n)
    prep_program_stage(prog.program, SB_CODE, n, digits, dims, n, widthw, number, group, code, sets)
    var held = prog.work(2)
    var codes = _sorted_lines(prog, code, n, 1, held)
    var seg = 0
    var start = 0
    var sums = 0
    var squares = 0
    var nb = _blocks_of(n)
    if word != SBS_COUNT:
        var ranks = prog.work(sets * n)
        var pairs = sp_rank_pairs_stages(prog, values, group, n, sets, 0, ranks)
        start = prog.work(sets * (cells + 1))
        prep_program_stage(prog.program, SP_GROUP_START, sets * (cells + 1), values, group, n, cells, start, pairs)
        seg = prog.work(sets * n)
        prep_program_stage(prog.program, SP_SCATTER, sets * n, values, group, ranks, n, cells, start, seg)
        var blocks = prog.work(2 * sets * nb)
        prep_program_stage(prog.program, SB_RUN_SUM, sets * nb, seg, n, start, cells, nb, blocks)
        sums = prog.work(2 * sets * cells)
        prep_program_stage(prog.program, SB_CELL_SUM, sets * cells, seg, n, start, cells, nb, blocks, sums)
        if word == SBS_STD:
            squares = prog.work(2 * sets * nb)
            prep_program_stage(prog.program, SB_RUN_SQUARE, sets * nb, seg, n, start, cells, nb, sums, squares)
    var o = prog.alloc(2 * sets * inner)
    prep_program_stage(prog.program, SB_CELL + word, sets * inner, seg, n, start, cells, nb, sums, squares, codes, held,
                       widthw, dims, inner, o)
    var names: List[String] = [String("statistic"), String("binnumber")]
    var dtypes: List[Int] = [FN_F64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var shape = List[Int]()
    if rank == 2:
        shape.append(sets)
    for j in range(dims):  # driver-loop: over the dimensions
        shape.append(b.bins[j])
        var one: List[Int] = [b.bins[j] + 1]
        var name = String("bin_edges")
        if many:
            name = "bin_edges_" + String(j)
        elif dims == 2:
            name = String("x_edge" if j == 0 else "y_edge")
        lent.put(fields, fields.named(name^, FN_F64), one, edges[j])
    lent.put(fields, 0, shape, o)
    var points: List[Int] = [n]
    if spread:
        points = [dims, n]
    lent.put(fields, 1, points, digits if spread else number)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, nanw) > Float32(0):
        raise Error("ValueError: The sample on which `values` is to be binned contains at least one NaN, and the meaning is "
                    + "ambiguous. Consider removing or replacing with numerical outliers.")
    for u in range(len(steps)):  # driver-loop: over the dimensions whose edges were given
        if _w32(arena, steps[u]) > Float32(0):
            raise Error("ValueError: The smallest edge difference is numerically 0.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_bins_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.bins.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SB_FN_ADDRESSES or np != SB_FN_INTS or nf != SB_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats bins entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var lent = StatsLent()
        var fields = operation == SB_FN_EVALUATE or operation == SB_FN_ECDF_CI  # (an ecdf result's fields are binary64)
        lent.array(r.a, q, SB_FN_ADDRESSES, 0, 0, _Q_DTYPES, fields)
        lent.array(r.a, q, SB_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1, fields or operation == SB_FN_SCORE)
        lent.array(r.a, q, SB_FN_ADDRESSES, 2, _Q_THIRD, _Q_DTYPES + 2, fields)
        lent.array(r.a, q, SB_FN_ADDRESSES, 3, _Q_FOURTH, _Q_DTYPES + 3, fields)
        if operation >= SB_FN_BINNED:
            lent.samples(r.a, SB_FN_ADDRESSES, _A_EDGES)
            lent.samples(r.a, SB_FN_ADDRESSES, _A_EARLIER)
        var a = lent.words(r.a)
        if operation == SB_FN_SCORE:
            _score(lent, a, q, result)
        elif operation == SB_FN_CUMFREQ or operation == SB_FN_RELFREQ:
            _freq(lent, operation, a, q, result)
        elif operation == SB_FN_ECDF:
            _ecdf(lent, a, q, result)
        elif operation == SB_FN_EVALUATE:
            _evaluate(lent, a, q, result)
        elif operation == SB_FN_ECDF_CI:
            _ecdf_ci(lent, a, q, r.f, result)
        elif operation >= SB_FN_BINNED and operation <= SB_FN_BINNED_DD:
            _binned(lent, operation, a, q, result)
        else:
            raise Error("RuntimeError: unknown stats bins function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

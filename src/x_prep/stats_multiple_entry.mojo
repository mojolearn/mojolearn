# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE MULTIPLE COMPARISONS (lane w765b, 2026-12-23): SciPy 1.18's `scipy.stats.tukey_hsd` and `dunnett`
and the `confidence_interval` of their results (as `tukey_hsd_confidence_interval` and `dunnett_confidence_interval`), on
the table "mojolearn.stats.multiple.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it
beside the summary statistics' table). core/schema/functions/stats_multiple.json describes the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: f_oneway tests all means
at once, ttest_ind one pair, multipletests and false_discovery_control correct given p-values; none compares all pairs, or
all samples with a control, by the joint distribution.

THE OPERATIONS: 0 tukey_hsd, 1 dunnett, 2 tukey_hsd_confidence_interval, 3 dunnett_confidence_interval.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SQ_FN_ADDRESSES): 0 the sample list (x_prep/stats_measures_entry.mojo reads it) or the differences, 1 the
    control or the standard errors, 2 the degrees of freedom, 3 the samples' sizes, 4 the control's size (float64)
  ints (SQ_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's, 10 .. 17 its extents, 20 alternative (0
    'two-sided', 1 'less', 2 'greater'), 21 equal_var, 22 .. 48 the ranks and extents of the arrays at 2, 3 and 4, 49 .. 53 the dtype
    words of the arrays at addresses 0 .. 4 (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SQ_FN_FLOATS): 0 confidence_level
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object, then those its confidence_interval takes back.

NO SEED: SciPy draws for dunnett's integral; here it is a quadrature (x_prep/stats_multiple.mojo THE TWO INTEGRALS), so
dunnett's `rng` is a seed that changes no answer, as its doc says.

THE GPU PATH. One x_prep program a call on this library's x_prep transport, every loop over the data and every quadrature in
its units; the host reads the answers, and for an interval compares the degrees of freedom given (on the device where they lie there, by
a small program before it, which says whether they are equal: one bound then serves every pair).

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_ZERO, ddiv, dsqrt, dv, dw
from core.device_lent import is_lent_word
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_array, fn_numbers
from core.prep_stage_words import FI_BASE
from x_prep.axis_plan import _count
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_finish import FI_TAKE, FI_WITHIN
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import (
    _first_array, _fsum_tree, _mint, _sample_count, _samples_of, _second_array, _w32, _words, _Request,
)
from x_prep.stats_multiple import (
    SQ_AGAINST, SQ_BOUNDS, SQ_NODE, SQ_NODES, SQ_PAIRS, SQ_ROUNDS, SQ_START, SQ_STEP, SQ_TAIL, SQK_ONE_SIDED, SQK_RANGE,
    SQK_TWO_SIDED,
)
from x_prep.stats_pairs_entry import _fields_of
from x_prep.stats_space import SJ_SPECIAL
from x_prep.stats_summary import SU_BASE, SU_FORM, SU_REC, SUF_MEAN, SUF_MOMENT, SUT_CENTRAL, SUT_SUM
from x_prep.stats_summary_entry import _blocks_of

comptime SQ_FN_ABI = "mojolearn.stats.multiple.v1"
comptime SQ_FN_TUKEY = 0
comptime SQ_FN_DUNNETT = 1
comptime SQ_FN_TUKEY_CI = 2
comptime SQ_FN_DUNNETT_CI = 3
comptime SQ_FN_OPERATION_COUNT = 4
comptime SQ_FN_OPERATIONS = "0 tukey_hsd -;1 dunnett -;2 tukey_hsd_confidence_interval confidence_level;3 dunnett_confidence_interval confidence_level"
comptime SQ_FN_ADDRESSES = 5
comptime SQ_FN_INTS = 54
comptime SQ_FN_FLOATS = 1

comptime _Q_ALT = 20
comptime _Q_EQUAL_VAR = 21
comptime _Q_THIRD = 22
comptime _Q_FOURTH = 31
comptime _Q_FIFTH = 40
#: the dtype words of the arrays at addresses 0 .. 4
comptime _Q_DTYPES = 49

#: the most samples of one call (the comparisons are its square)
comptime _MAX_SAMPLES = 1000
#: the places of the inner integral: step 1/8 of [-8.5, 8.5], or finer by the root of the largest sample's size over the
#: control's (`_loads`), which may be this at most
comptime _PLACES = 137
comptime _MAX_RATIO = 1000000.0
#: the problems integrated in one stage: a hundred megabytes of places (a thousand samples have a million pairs)
comptime _TOGETHER = 16384


struct _Spreads(Copyable, Movable):
    """Where the samples' means, mean squares about them (binary64) and sizes (int words) stand, and the host word that counts
    their infinite values (-1: not counted)."""
    var mean: Int
    var square: Int
    var sizes: Int
    var infinite: Int

    def __init__(out self, mean: Int, square: Int, sizes: Int, infinite: Int):
        self.mean = mean
        self.square = square
        self.sizes = sizes
        self.infinite = infinite


def _spreads(mut prog: EncProgram, sizes: List[Int], finite: Bool) -> _Spreads:
    """The stages of the summary statistics' means and central sums over the samples (owners 0 .., in order); `finite`: their
    infinite values are counted."""
    var k = len(sizes)
    var total = 0
    for j in range(k):  # small-loop(the samples)
        total += sizes[j]
    var flags = prog.work(2 * total) if finite else -1
    var before = 0
    var mean = prog.work(2 * k)
    var second = prog.work(2 * k)
    var none = List[D64](length=7, fill=D64_ZERO)
    var par = _words(prog, none)
    for j in range(k):  # driver-loop: over the samples (two passes each)
        var x = enc_input(prog, sizes[j], j)
        if finite:
            prep_program_stage(prog.program, SJ_SPECIAL, sizes[j], x, total, flags + before)
        before += sizes[j]
        var nb = _blocks_of(sizes[j])
        var sums = prog.work(2 * SU_REC * nb)
        prep_program_stage(prog.program, SU_BASE + SUT_SUM, nb, x, sizes[j], nb, -1, sums, 0, par, 0, 0, 1)
        prep_program_stage(prog.program, SU_FORM + SUF_MEAN, 1, sums, nb, 0, par, 0, mean + 2 * j)
        var central = prog.work(2 * SU_REC * nb)
        prep_program_stage(prog.program, SU_BASE + SUT_CENTRAL, nb, x, sizes[j], nb, -1, central, 0, par, mean + 2 * j, 0, 1)
        prep_program_stage(prog.program, SU_FORM + SUF_MOMENT, 1, central, nb, 0, par, 0, second + 2 * j)
    return _Spreads(mean, second, prog.put_ints(sizes), _fsum_tree(prog, flags, total) if finite else -1)


def _pooled(mut prog: EncProgram, s: _Spreads, samples: Int) -> Int:
    """The samples' sum of squares about their means and its degrees of freedom, once a call (binary64 words)."""
    var o = prog.work(4)
    prep_program_stage(prog.program, SQ_PAIRS, 1, s.mean, s.square, s.sizes, samples, 2, o)
    return o


def _places(mut prog: EncProgram, nz: Int) -> Int:
    """The nz places of z with their densities and probabilities, once a call (three binary64 words each)."""
    var o = prog.work(6 * nz)
    prep_program_stage(prog.program, SQ_START, nz, o, 0, nz)
    return o


def _tails(mut prog: EncProgram, kind: Int, problems: Int, c: Int, df: Int, k: Int, loads: Int, nz: Int, dst: Int, side: Int):
    """The probabilities beyond the bounds at `c`, one a problem; `side`: the problems are the cells of a square of that side, each
    pair's once (0: no square)."""
    var z = _places(prog, nz)
    var rec = prog.work(4 * SQ_NODES * min(problems, _TOGETHER))
    for first in range(0, problems, _TOGETHER):  # driver-loop: over the groups of problems that share the places' words
        var some = min(problems - first, _TOGETHER)
        prep_program_stage(prog.program, SQ_NODE + kind, SQ_NODES * some, c + 2 * first, df + 2 * first, k, loads, nz, rec, z)
        prep_program_stage(prog.program, SQ_TAIL, some, rec, dst, first, side)


def _critical(mut prog: EncProgram, kind: Int, problems: Int, df: Int, k: Int, loads: Int, nz: Int, level: Float64) -> Int:
    """The bounds with probability `level` within them, one a problem (binary64 words)."""
    var state = prog.work(4 * problems)
    var c = prog.work(2 * problems)
    var rec = prog.work(4 * SQ_NODES * problems)
    var one: List[D64] = [dw(level)]
    var levelw = _words(prog, one)
    prep_program_stage(prog.program, SQ_START, problems, state, c, 0)
    var z = _places(prog, nz)
    for _ in range(SQ_ROUNDS):  # driver-loop: over the halvings (a fixed count)
        prep_program_stage(prog.program, SQ_NODE + kind, SQ_NODES * problems, c, df, k, loads, nz, rec, z)
        prep_program_stage(prog.program, SQ_STEP, problems, rec, state, c, levelw)
    return c


def _loads(mut prog: EncProgram, sizes: List[Float64], control: Float64, mut nz: Int) raises -> Int:
    """Dunnett's (l_i, r_i) of the samples' sizes against the control's, binary64 words; `nz` the places of z they need."""
    var pairs = List[D64]()
    var most = 0.0
    for i in range(len(sizes)):  # small-loop(the samples)
        var both = sizes[i] + control
        pairs.append(dsqrt(ddiv(dw(sizes[i]), dw(both))))
        pairs.append(dsqrt(ddiv(dw(control), dw(both))))
        most = max(most, sizes[i] / control)
    if not (most <= _MAX_RATIO):
        raise Error("ValueError: dunnett: a sample may hold at most 1000000 times as many values as the control")
    # the integrand turns over r_i / l_i = sqrt(control / size): eight places in that length
    var fine = dv(dsqrt(dw(most)))
    nz = _PLACES if fine <= 1.0 else Int(136.0 * fine) + 2
    return _words(prog, pairs)


def _sizes_checked(a: FnIntPtr, q: FnIntPtr, k: Int, least: Int, one_d: String, few: String,
                   mut addrs: List[Int]) raises -> List[Int]:
    var s = _samples_of(a, q, k, False)  # (no axis word: each sample flattened)
    var sizes = List[Int]()
    for j in range(k):  # driver-loop: over the samples
        if len(s.dims[j]) != 1:
            raise Error(one_d)
        var n = _count(s.dims[j])
        if n < least:
            raise Error(few)
        sizes.append(n)
        addrs.append(s.addrs[j])
    return sizes^


def _tukey(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.tukey_hsd(*samples, equal_var=True)."""
    var k = _sample_count(a)
    if k < 2:
        raise Error("ValueError: There must be more than 1 treatment.")
    if k > _MAX_SAMPLES:
        raise Error("ValueError: tukey_hsd: at most " + String(_MAX_SAMPLES) + " samples, got " + String(k))
    var owners = List[Int]()
    var sizes = _sizes_checked(a, q, k, 2, "ValueError: Input samples must be one-dimensional.",
                               "ValueError: Input sample size must be greater than one.", owners)
    var equal = q[unsafe_offset=_Q_EQUAL_VAR] != 0
    var prog = EncProgram(xprep_r3("work"))
    var s = _spreads(prog, sizes, True)
    var cells = k * k
    var o = prog.alloc(8 * cells)
    var stat = prog.work(2 * cells)
    prep_program_stage(prog.program, SQ_PAIRS, cells, s.mean, s.square, s.sizes, k, 1 if equal else 0, o, o + 4 * cells,
                       o + 6 * cells, stat, _pooled(prog, s, k) if equal else 0)
    _tails(prog, SQK_RANGE, cells, stat, o + 6 * cells, k, 0, _PLACES, o + 2 * cells, k)
    var names: List[String] = [String("statistic"), String("pvalue"), String("standard_error"), String("df")]
    var fields = _fields_of(names^)
    var shape: List[Int] = [k, k]
    for u in range(4):  # small-loop(the answer's fields)
        lent.put(fields, u, shape, o + 2 * cells * u)
    var ran = lent.run(prog, owners, fields)
    if _w32(ran.address(), s.infinite) > Float32(0):
        raise Error("ValueError: Input samples must be finite.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _dunnett(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.dunnett(*samples, control, alternative='two-sided', rng=None)."""
    var k = _sample_count(a)
    var few = String("ValueError: Control and samples groups must have at least 1 observation")
    var one_d = String("ValueError: Control and samples groups must be 1D arrays")
    if k < 1 or k > _MAX_SAMPLES:
        raise Error("ValueError: dunnett: 1 to " + String(_MAX_SAMPLES) + " samples are compared with the control, got "
                    + String(k))
    var control = _second_array(a, q)
    if len(control.dims) != 1:
        raise Error(one_d)
    if control.count() < 1:
        raise Error(few)
    var owners = List[Int]()
    var sizes = _sizes_checked(a, q, k, 1, one_d, few, owners)
    owners.append(a[unsafe_offset=1])
    var lengths = List[Float64]()
    for j in range(k):  # small-loop(the samples)
        lengths.append(Float64(sizes[j]))
    sizes.append(control.count())
    var alt = q[unsafe_offset=_Q_ALT]
    var prog = EncProgram(xprep_r3("work"))
    var s = _spreads(prog, sizes, False)
    var nz = 0
    var loads = _loads(prog, lengths, Float64(control.count()), nz)
    var o = prog.alloc(10 * k)
    var c = prog.work(2 * k)
    prep_program_stage(prog.program, SQ_AGAINST, k, s.mean, s.square, s.sizes, k, alt, o + 4 * k, o + 6 * k, o, c, o + 8 * k,
                       _pooled(prog, s, k + 1))
    _tails(prog, SQK_TWO_SIDED if alt == 0 else SQK_ONE_SIDED, k, c, o + 8 * k, k, loads, nz, o + 2 * k, 0)
    var counts = List[D64]()  # the samples' sizes, then the control's: two fields of the answer
    for j in range(k):  # small-loop(the samples' sizes)
        counts.append(dw(lengths[j]))
    counts.append(dw(Float64(control.count())))
    var countw = _words(prog, counts)
    var names: List[String] = [String("statistic"), String("pvalue"), String("difference"), String("standard_error"),
                               String("df"), String("n_samples"), String("n_control")]
    var fields = _fields_of(names^)
    var shape: List[Int] = [k]
    var scalar = List[Int]()
    for u in range(4):  # small-loop(the answer's fields)
        lent.put(fields, u, shape, o + 2 * k * u)
    lent.put(fields, 4, scalar, o + 8 * k)
    lent.put(fields, 5, shape, countw)
    lent.put(fields, 6, scalar, countw + 2 * k)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _level(f: FnF64Ptr) raises -> Float64:
    if not (f[unsafe_offset=0] > 0.0 and f[unsafe_offset=0] < 1.0):
        raise Error("ValueError: Confidence level must be between 0 and 1.")
    return f[unsafe_offset=0]


def _apart(lent: StatsLent, word: Int, count: Int) raises -> Bool:
    """Whether the `count` binary64 numbers of the slot that hand-off word `word` names are not all equal to the first."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [word]
    var x = enc_input(prog, 2 * count, 0)
    var ends = prog.work(4)
    prep_program_stage(prog.program, FI_BASE + FI_TAKE, 2, x, 0, ends, -1, 0)  # (stride 0: the first number twice)
    var held = prog.work(2 * count)
    var fl = prog.work(count)
    prep_program_stage(prog.program, FI_BASE + FI_WITHIN, count, x, ends, held, fl)
    var other = _fsum_tree(prog, fl, count)
    var ran = lent.run_for_words(prog, owners)
    var some = _w32(ran.address(), other) > Float32(0)
    _ = ran^  # read above
    _ = len(owners)
    return some


def _interval(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """TukeyHSDResult.confidence_interval and DunnettResult.confidence_interval(confidence_level=0.95) over the fields of
    the results."""
    var level = _level(f)
    var tukey = operation == SQ_FN_TUKEY_CI
    var who = String("tukey_hsd" if tukey else "dunnett") + "_confidence_interval"
    var gaps = _first_array(a, q)
    var errors = _second_array(a, q)
    var free = fn_array(a, q, 2, _Q_THIRD, -1)
    var cells = gaps.count()
    var k = gaps.dims[0] if len(gaps.dims) > 0 else 0
    var square = len(gaps.dims) == 2 and gaps.dims[1] == k and k > 1
    if errors.count() != cells or (tukey and (not square or free.count() != cells)) or (
            not tukey and (len(gaps.dims) != 1 or k < 1 or free.count() != 1)):
        raise Error("ValueError: " + who + ": the arrays are the fields of one result")
    var problems = 1
    if is_lent_word(free.address):
        if free.count() > 1 and _apart(lent, free.address, free.count()):
            problems = free.count()
    else:
        var dfs = fn_numbers(a[unsafe_offset=2], free.count())
        for u in range(1, len(dfs)):  # driver-loop: over the comparisons (their degrees of freedom: one bound serves equal ones)
            if dfs[u] != dfs[0]:
                problems = len(dfs)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2]]
    var gap = enc_input(prog, 2 * cells, 0)
    var error = enc_input(prog, 2 * cells, 1)
    var df = enc_input(prog, 2 * problems, 2)
    var alt = 0 if tukey else q[unsafe_offset=_Q_ALT]
    var c: Int
    if tukey:
        c = _critical(prog, SQK_RANGE, problems, df, k, 0, _PLACES, level)
    else:
        var sizes = fn_array(a, q, 3, _Q_FOURTH, -1)
        var control = fn_array(a, q, 4, _Q_FIFTH, -1)
        if sizes.count() != k or control.count() != 1:
            raise Error("ValueError: " + who + ": the arrays are the fields of one result")
        var nz = 0
        var n0 = fn_numbers(a[unsafe_offset=4], 1)[0]
        var each = fn_numbers(a[unsafe_offset=3], k)
        for j in range(k):  # small-loop(the samples)
            if not (each[j] >= 1.0) or not (n0 >= 1.0):
                raise Error("ValueError: " + who + ": a sample has at least one value")
        var loads = _loads(prog, each, n0, nz)
        c = _critical(prog, SQK_TWO_SIDED if alt == 0 else SQK_ONE_SIDED, 1, df, k, loads, nz, level)
    var o = prog.alloc(4 * cells)
    prep_program_stage(prog.program, SQ_BOUNDS, cells, gap, error, c, 1 if problems > 1 else 0, alt, o, o + 2 * cells)
    var names: List[String] = [String("low"), String("high")]
    var fields = _fields_of(names^)
    lent.put(fields, 0, gaps.dims, o)
    lent.put(fields, 1, gaps.dims, o + 2 * cells)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def stats_multiple_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.multiple.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SQ_FN_ADDRESSES or np != SQ_FN_INTS or nf != SQ_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats multiple entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var lent = StatsLent()
        var interval = operation == SQ_FN_TUKEY_CI or operation == SQ_FN_DUNNETT_CI
        if interval:
            lent.array(r.a, q, SQ_FN_ADDRESSES, 0, 0, _Q_DTYPES, True)
            lent.array(r.a, q, SQ_FN_ADDRESSES, 2, _Q_THIRD, _Q_DTYPES + 2, True)
        else:
            lent.samples(r.a, SQ_FN_ADDRESSES, 0)
        lent.array(r.a, q, SQ_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1, interval)
        var a = lent.words(r.a)
        if operation == SQ_FN_TUKEY:
            _tukey(lent, a, q, result)
        elif operation == SQ_FN_DUNNETT:
            _dunnett(lent, a, q, result)
        elif interval:
            _interval(lent, operation, a, q, r.f, result)
        else:
            raise Error("RuntimeError: unknown stats multiple function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE SAMPLE QUANTILES AND THE SIMULATED TESTS (lane w810, 2026-12-23): SciPy 1.18's `scipy.stats.quantile`,
`estimated_cdf`, `spearmanrho`, `bws_test`, `monte_carlo_test` and `power`, on the table "mojolearn.stats.nulls.v1", one Python-free
`NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the summary statistics' table).
core/schema/functions/stats_nulls.json describes the functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). iqr, expectile, trimmed means and quantile_test read one order
statistic each, of float32; `quantile` answers in float64, any probability a line, by SciPy's sixteen definitions, with weights.
spearmanr is the matrix form of scipy.stats.spearmanr; `spearmanrho` is SciPy's own second name for the broadcasting form.
permutation_test and bootstrap resample a float32 statistic; monte_carlo_test draws from a named law.

THE OPERATIONS: 0 quantile, 1 estimated_cdf, 2 spearmanrho, 3 bws_test, 4 monte_carlo_test, 5 power,
6 multiscale_graphcorr (x_prep/stats_graphcorr_entry.mojo), 7 fit and 8 its result's nllf (x_prep/stats_fit_bounds_entry.mojo).
THE REQUEST (descriptor; every array float64, borrowed for the call; the words named "as the measures'" are read by
x_prep/stats_measures_entry.mojo's functions at the same places):
  addresses (SX_FN_ADDRESSES): 0 the first array, or the sample list; 1 the second (p, y; power: n_observations); 2 a law's parameters
    (`args`); 3 axis's sequence (as the measures'); 4 quantile's weights, power's significance levels; 5 the second sample's law
    parameters
  ints (SX_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 .. 17 the second's, 18 axis's form, 19 axis, 20 alternative, 21
    nan_policy, 25 keepdims (as the measures'), 22 the method, the statistic or the test, 23 the law, 24 args' count, 26 .. 34 the third
    array's rank and extents, 32 axis's sequence count (no function takes both), 35 a method object's handle, or the
    UserObjective given for monte_carlo_test's statistic or power's test (lane w1287; 0: a named one), 36 n_resamples, 37 the
    seed, 38 whether it is given, 39 keepdims' form (0: None), 40 the second parameters' count, 41 and 42 power's kwargs: how
    many numbers (address 6) and the bytes of their joined keys (address 7), 43 .. 45 the dtype words of the arrays at addresses 0, 1
    and 4 (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SX_FN_FLOATS): 0 popmean, 1 unused
THE RESULT: a RESULT this entry mints.

THE GPU PATH: one x_prep program a call on this library's x_prep transport (fn_select_plan), every loop over the data, the
replicates or the drawn samples in its units; the host reads flags and the answers.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.d64_words import D64, D64_ONE, D64_ZERO, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64, fn_array, fn_numbers
from core.lent_options import lent_options
from core.msel_split_words import StResample
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.seam_split import seam_split_resample_of_handle
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.law_codes import ST_NORM
from x_prep.axis_plan import _Plan, _aligned, _broadcast, _count, _plan_of
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER
from x_prep.stats_fit_bounds_entry import fit_bounds_fn, fit_nllf_fn
from x_prep.stats_graphcorr_entry import multiscale_graphcorr_fn
from x_prep.stats_ktests_entry import _fill, _nan64, _pool_size, law_words
from x_prep.stats_measures import SM_FLAG_INT_BELOW
from x_prep.stats_measures_entry import (
    _axis_form, _first_array, _flag_word, _mint, _sample_count, _samples_of, _second_array, _words, _AXIS_NONE, _NP_OMIT,
    _NP_RAISE, _Request,
)
from x_prep.stats_nulls import (
    SN_CORR_P, SN_CUM, SN_DAVIS, SN_DAVIS_FIN, SN_ECDF, SN_BELOW, SN_MASK, SN_PLACE, SN_QUANTILE, SN_RANK, SN_ROW, SN_SPLIT,
    SN_SUM, SN_TAKE, SN_TEST, SN_VALID, SN_WEIGHTS, SNN_BWS, SNN_BWS_SIGNED, SNQ_DAVIS, SNQ_NORMAL, SNR_DIFF_MEANS, SNR_N, SNR_PEARSON,
    SNT_IND, SNT_N, SNT_ONE, SNT_PEARSON, SNT_REL, SNT_WELCH,
)
from x_prep.stats_nulls_run import (
    Law, NullOf, _pvalues, bws_places, centred, drawn_room, line_sums, merged_with_places, observed, permuted_tail, resampled_correlation, simulated_lines, simulated_tail, sorted_lines64,
)
from x_prep.stats_pairs_entry import _all_nan, _fields_of, _shape_of
from x_prep.stats_program_lines import LineAnswers, LineProgram, drawn_answers, line_answers, placed_lines
from x_prep.stats_shares_entry import _lines64
from x_prep.stats_summary_entry import _blocks_of, _paired_plan, _raise_nan, _two_plans, _unlaid_lines
from x_prep.stats_transforms import SY_KEY, SY_UNKEY

comptime SX_FN_ABI = "mojolearn.stats.nulls.v1"
comptime SX_FN_OPERATION_COUNT = 9
comptime SX_FN_OPERATIONS = "0 quantile -;1 estimated_cdf -;2 spearmanrho -;3 bws_test -;4 monte_carlo_test -;5 power popmean;6 multiscale_graphcorr -;7 fit -;8 fit_nllf -"
comptime SX_FN_ADDRESSES = 8
comptime SX_FN_INTS = 46
comptime SX_FN_FLOATS = 2

comptime _A_ARGS = 2
comptime _A_THIRD = 4
comptime _A_ARGS2 = 5
comptime _A_KW = 6
comptime _A_KW_KEYS = 7
comptime _Q_AXIS = 19
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_DIST = 23
comptime _Q_ARGS = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_THIRD_RANK = 26
comptime _Q_HANDLE = 35
comptime _Q_RESAMPLES = 36
comptime _Q_SEED = 37
comptime _Q_SEED_GIVEN = 38
comptime _Q_KEEP_FORM = 39
comptime _Q_ARGS2 = 40
comptime _Q_KW = 41
comptime _Q_KW_KEYS = 42
#: the dtype words of the arrays at addresses 0, 1 and _A_THIRD
comptime _Q_DTYPES = 43

#: power: the most sample sizes one call simulates, and the most p-values it answers
comptime _MOST_SIZES = 4096
comptime _MOST_PVALUES = 268435456


# ---------------------------------------------------------------- quantile, estimated_cdf


def _line_plan(batch: List[Int], k: Int, extent: Int) -> _Plan:
    """The lines along axis k, `extent` values each, of an array broadcast to `batch` apart from it."""
    var tgt = batch.copy()
    tgt[k] = extent
    var red = List[Bool](length=len(batch), fill=False)
    red[k] = True
    return _plan_of(tgt, red, -1)


def _sorted_with_places(mut prog: EncProgram, x: Int, n: Int, d: Int, mut places: Int) -> Int:
    """`sorted_lines64` with each value's place before the sort (int words at `places`)."""
    var count = n * d
    var cur = prog.work(2 * count)
    prep_program_stage(prog.program, SY_KEY, count, x, cur)
    var spare = 0
    var keys = merged_with_places(prog, cur, n, d, places, spare)
    prep_program_stage(prog.program, SY_UNKEY, count, keys, spare)
    return spare


def _quantile(mut lent: StatsLent, cdf: Bool, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.quantile(x, p, *, method='linear', axis=0, nan_policy='propagate', keepdims=None, weights=None) and
    estimated_cdf(x, y, *, method, axis, nan_policy, keepdims)."""
    var xa = _first_array(a, q)
    var pa = _second_array(a, q)
    var wa = fn_array(a, q, _A_THIRD, _Q_THIRD_RANK, -1)
    var method = q[unsafe_offset=_Q_METHOD]
    if wa.given() and method > SNQ_NORMAL:
        raise Error("ValueError: `method` does not support `weights`: only the nine definitions from 'inverted_cdf' to 'normal_unbiased' do.")
    var flat = _axis_form(q) == _AXIS_NONE
    var ndim = max(len(xa.dims), len(pa.dims))
    var xd = xa.dims.copy()
    var pd = pa.dims.copy()
    var wd = wa.dims.copy()
    var k = 0
    if flat:
        xd = [xa.count()]
        pd = [pa.count()]
        wd = [wa.count()]
    else:
        k = q[unsafe_offset=_Q_AXIS]
        if ndim == 0:
            ndim = 1
        if k >= ndim or k < -ndim:
            raise Error("ValueError: `axis` is not compatible with the shapes of the inputs.")
        if k < 0:
            k += ndim
    var rank = 1 if flat else ndim
    if wa.given():
        # SciPy broadcasts x and weights against each other whole, before anything else
        var wide = max(len(xd), len(wd))
        var both: List[List[Int]] = [_aligned(xd, wide), _aligned(wd, wide)]
        var none = List[Bool](length=wide, fill=False)
        _ = _broadcast(both, none, "Array shapes are incompatible for broadcasting.")
        if wide > rank:
            raise Error("ValueError: `axis` is not compatible with the shapes of the inputs.")
    var xs = _aligned(xd, rank)
    var ps = _aligned(pd, rank)
    var shapes: List[List[Int]] = [xs.copy(), ps.copy()]
    var n = xs[k]
    var ws = List[Int]()
    if wa.given():
        ws = _aligned(wd, rank)
        shapes.append(ws.copy())
        n = max(n, ws[k]) if n != 0 and ws[k] != 0 else 0
    var red = List[Bool](length=rank, fill=False)
    red[k] = True
    var batch = _broadcast(shapes, red, "Array shapes are incompatible for broadcasting.")
    var m = ps[k]
    var form = q[unsafe_offset=_Q_KEEP_FORM]
    var keep = m != 1 if form == 0 else q[unsafe_offset=_Q_KEEPDIMS] != 0
    if form != 0 and not keep and m != 1:
        raise Error("ValueError: `keepdims` may be False only if the length of `" + String("y" if cdf else "p") + "` along `axis` is 1.")
    var px = _line_plan(batch, k, n)
    var pp = _line_plan(batch, k, m)
    var shape = List[Int]()
    if flat and keep:
        for _ in range(ndim - 1):  # small-loop(the axes)
            shape.append(1)
    for j in range(rank):  # small-loop(the axes)
        if j != k or keep:
            shape.append(pp.tgt[j])
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    var d = pp.d
    var total = d * m
    if total == 0 or n == 0:
        _fill(fields.alloc(0, shape), total, _nan64())
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, 2 * xa.count(), 0)
    var po = enc_input(prog, 2 * pa.count(), 1)
    var x = _lines64(prog, xo, xs, px)
    var probs = _lines64(prog, po, ps, pp)
    var omit = 1 if q[unsafe_offset=_Q_NAN_POLICY] == _NP_OMIT else 0
    var line: Int
    var zeros = -1
    var cum = -1
    if wa.given():
        owners.append(a[unsafe_offset=_A_THIRD])
        var wo = enc_input(prog, 2 * wa.count(), 2)
        var w = _lines64(prog, wo, ws, px)
        var counted = prog.work(2 * d * n)
        var none = prog.work(2 * d * n)
        prep_program_stage(prog.program, SN_WEIGHTS, d * n, x, w, counted, none)
        zeros = line_sums(prog, none, -1, -1, -1, n, d, False, -1)
        var places = 0
        line = _sorted_with_places(prog, counted, n, d, places)
        var sorted_w = prog.work(2 * d * n)
        prep_program_stage(prog.program, SN_TAKE, d * n, line, w, n, places, sorted_w)
        var nb = _blocks_of(n)
        var rec = prog.work(2 * d * nb)
        prep_program_stage(prog.program, SN_SUM, d * nb, sorted_w, n, nb, rec, -1, -1, -1, -1)
        cum = prog.work(2 * d * n)
        prep_program_stage(prog.program, SN_CUM, d * nb, sorted_w, n, nb, rec, cum)
    else:
        line = sorted_lines64(prog, x, n, d)
    var valid = prog.work(2 * d)
    prep_program_stage(prog.program, SN_VALID, d, line, n, omit, valid, zeros)
    var o = prog.work(2 * total)
    if cdf:
        prep_program_stage(prog.program, SN_ECDF, total, line, n, valid, probs, m, method, o)
    elif method == SNQ_DAVIS:
        var nb = _blocks_of(n)
        var rec = prog.work(2 * total * nb)
        prep_program_stage(prog.program, SN_DAVIS, total * nb, line, n, valid, probs, m, nb, rec)
        prep_program_stage(prog.program, SN_DAVIS_FIN, total, rec, nb, valid, probs, m, o)
    else:
        prep_program_stage(prog.program, SN_QUANTILE, total, line, n, valid, probs, m, method, cum, o)
    var answer = prog.alloc(2 * total)
    var back = prog.put_ints(_unlaid_lines(pp))
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * total, o, back, answer)
    var nanw = _flag_word(prog, valid + 1, 2, 1, d, SM_FLAG_INT_BELOW) if q[unsafe_offset=_Q_NAN_POLICY] == _NP_RAISE else -1
    lent.put(fields, 0, shape, answer)
    var ran = lent.run(prog, owners, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- spearmanrho


def _normal_law(mut prog: EncProgram) -> Law:
    var par: List[D64] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE, D64_ZERO, D64_ZERO]
    return Law(ST_NORM, _words(prog, par))


def _spearmanrho(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.spearmanrho(x, y, *, alternative='two-sided', method=None, axis=0, nan_policy='propagate', keepdims=False): Pearson's r of
    the average ranks."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, ya.dims)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("statistic"), String("pvalue")]
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or n < 2:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [n]
    _ = _pool_size(sizes, "spearmanrho")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, 2 * xa.count(), 0)
    var yo = enc_input(prog, 2 * ya.count(), 1)
    var x0 = _lines64(prog, xo, xa.dims, pl)
    var y0 = _lines64(prog, yo, ya.dims, pl)
    var x1 = prog.work(2 * d * n)
    var y1 = prog.work(2 * d * n)
    prep_program_stage(prog.program, SN_MASK, d * n, x0, y0, x1, y1)
    # the pairs in x's order: those with a NaN come last, so the ones that count are a line's first
    var places = 0
    var x = _sorted_with_places(prog, x1, n, d, places)
    var ys = sorted_lines64(prog, y1, n, d)
    var valid = prog.work(2 * d)
    prep_program_stage(prog.program, SN_VALID, d, x, n, 1 if policy == _NP_OMIT else 0, valid, -1)
    var u = prog.work(2 * d * n)
    var v = prog.work(2 * d * n)
    prep_program_stage(prog.program, SN_RANK, d * n, x, x, n, valid, u)
    prep_program_stage(prog.program, SN_RANK, d * n, y1, ys, n, valid, v)
    # (y's ranks in the order of the sorted x)
    var ranks = prog.work(2 * d * n)
    prep_program_stage(prog.program, SN_TAKE, d * n, x, v, n, places, ranks)
    var o_stat: Int
    var o_p: Int
    if q[unsafe_offset=_Q_HANDLE] == 0:
        var cu = centred(prog, u, n, d, valid)
        var cv = centred(prog, ranks, n, d, valid)
        var r = line_sums(prog, cu, cv, -1, -1, n, d, False, valid)
        o_stat = prog.alloc(2 * d)
        o_p = prog.alloc(2 * d)
        prep_program_stage(prog.program, SN_CORR_P, d, r, n, q[unsafe_offset=_Q_ALT], o_stat, o_p, valid)
    else:
        var rs: StResample = seam_split_resample_of_handle(q[unsafe_offset=_Q_HANDLE], True, "spearmanrho")
        o_stat = 0
        var normal = _normal_law(prog)
        o_p = resampled_correlation(prog, u, ranks, n, d, valid, q[unsafe_offset=_Q_ALT], rs, normal, o_stat, "spearmanrho").pvalue
    var nanw = _flag_word(prog, valid + 1, 2, 1, d, SM_FLAG_INT_BELOW) if policy == _NP_RAISE else -1
    lent.put(fields, 0, shape, o_stat)
    lent.put(fields, 1, shape, o_p)
    var ran = lent.run(prog, owners, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- bws_test


def _null_fields() -> FnResult:
    var names: List[String] = [String("statistic"), String("pvalue"), String("null_distribution")]
    return _fields_of(names^)


def _null_shape(reps: Int, shape: List[Int]) -> List[Int]:
    """SciPy's null distribution: the replicates, then the answer's axes."""
    var full: List[Int] = [reps]
    for e in shape:  # small-loop(the axes)
        full.append(e)
    return full^


def _turned(mut prog: EncProgram, null: Int, reps: Int, d: Int) -> Int:
    """The null's d lines of `reps` values as `reps` rows of d (host words)."""
    if d == 1:
        return null
    var o = prog.alloc(2 * reps * d)
    var desc: List[Int] = [3, reps, d, 2, 2, 2 * reps, 1]
    var descw = prog.put_ints(desc)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * reps * d, null, descw, o)
    return o


def _bws_test(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.bws_test(x, y, *, alternative='two-sided', axis=0, method=None): Baumgartner, Weiss and Schindler's statistic of the
    average ranks, its p-value over the splits of the pool."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var two = _two_plans(a, q, xa.dims, ya.dims, "Array shapes are incompatible for broadcasting.")
    var nx = two.x.n
    var ny = two.y.n
    var n = nx + ny
    var d = two.x.d
    if nx < 2 or ny < 2:
        raise Error("ValueError: `x` and `y` must contain at least two observations each.")
    var sizes: List[Int] = [nx, ny]
    _ = _pool_size(sizes, "bws_test")
    var rs = StResample(False, 9999, Int(seed_of_none(SEED_NONE_SAMPLER, "bws_test")))
    if q[unsafe_offset=_Q_HANDLE] != 0:
        rs = seam_split_resample_of_handle(q[unsafe_offset=_Q_HANDLE], False, "bws_test")
    var fields = _null_fields()
    var shape = _shape_of(q, two.x)
    if d == 0:
        _ = fields.alloc(0, shape)
        _ = fields.alloc(1, shape)
        _ = fields.alloc(2, _null_shape(0, shape))
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, 2 * xa.count(), 0)
    var yo = enc_input(prog, 2 * ya.count(), 1)
    var x = _lines64(prog, xo, xa.dims, two.x)
    var y = _lines64(prog, yo, ya.dims, two.y)
    var raw_ = prog.work(2 * d * n)
    prep_program_stage(prog.program, SN_PLACE, d * nx, x, nx, raw_, n, 0)
    prep_program_stage(prog.program, SN_PLACE, d * ny, y, ny, raw_, n, nx)
    var pool = sorted_lines64(prog, raw_, n, d)
    var valid = prog.work(2 * d)
    prep_program_stage(prog.program, SN_VALID, d, pool, n, 0, valid, -1)
    var ranks = prog.work(2 * d * n)
    prep_program_stage(prog.program, SN_RANK, d * n, pool, pool, n, valid, ranks)
    var alt = q[unsafe_offset=_Q_ALT]
    var w = NullOf(SNN_BWS if alt == 0 else SNN_BWS_SIGNED, ranks, prog.work(4 * n), n, nx, d, 0, 0, 0, 0)
    bws_places(prog, w)
    # the observed split of each line's pool, its statistic one line at a time (each has a row of its own)
    var lines = prog.work(2 * d * n)
    var xs = sorted_lines64(prog, x, nx, d)
    var ys = sorted_lines64(prog, y, ny, d)
    prep_program_stage(prog.program, SN_PLACE, d * nx, xs, nx, lines, n, 0)
    prep_program_stage(prog.program, SN_PLACE, d * ny, ys, ny, lines, n, nx)
    var tab: List[Int] = [0, nx, nx, ny]
    var tabw = prog.put_ints(tab)
    var split = prog.work(d * n)
    prep_program_stage(prog.program, SN_SPLIT, d * n, pool, n, lines, tabw, split)
    var stat = observed(prog, w, split)
    var tail = permuted_tail(prog, w, stat, 1 if alt == 1 else 2, rs, True, "bws_test")
    var null = _turned(prog, tail.null, tail.reps, d)
    lent.put(fields, 0, shape, stat)
    lent.put(fields, 1, shape, tail.pvalue)
    lent.put(fields, 2, _null_shape(tail.reps, shape), null)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- monte_carlo_test, power


def _laws(mut prog: EncProgram, a: FnIntPtr, q: FnIntPtr, who: String, pair: Bool) raises -> List[Law]:
    """The two samples' laws: one name, `args` for the first and `args2` (`args` where it is not given) for the second,
    which only a pair has."""
    var dist = q[unsafe_offset=_Q_DIST]
    var laws = List[Law]()
    laws.append(Law(dist, _words(prog, law_words(a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS], dist, who, "args"))))
    if a[unsafe_offset=_A_ARGS2] == 0 or q[unsafe_offset=_Q_ARGS2] == 0:
        laws.append(laws[0].copy())
    elif not pair:
        # (SciPy's words of a second rvs beside one sample, which args2 is)
        raise Error("ValueError: If `rvs` is a sequence, `len(rvs)` must equal `len("
                    + ("n_observations" if who == "power" else "data") + ")`.")
    else:
        laws.append(Law(dist, _words(prog, law_words(a[unsafe_offset=_A_ARGS2], q[unsafe_offset=_Q_ARGS2], dist, who, "args2"))))
    return laws^


def _seed_of(q: FnIntPtr, who: String) raises -> UInt64:
    return UInt64(q[unsafe_offset=_Q_SEED]) if q[unsafe_offset=_Q_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, who)


def _monte_carlo_test(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.monte_carlo_test(data, rvs, statistic, *, vectorized, n_resamples=9999, batch, alternative='two-sided', axis=0): a named
    statistic of the data against that of samples drawn from a named law."""
    var code = q[unsafe_offset=_Q_METHOD]
    if code < 0 or code >= SNR_N:
        raise Error("RuntimeError: stats nulls entry: statistic " + String(code))
    var program = q[unsafe_offset=_Q_HANDLE]  # (lane w1287: a UserObjective given for the statistic; 0: a named one)
    var paired = program == 0 and code == SNR_PEARSON
    var k = _sample_count(a)
    var need = 2 if paired or code == SNR_DIFF_MEANS else 1
    if program != 0:
        need = min(max(k, 1), 2)  # (the program's own inputs say how many it takes: optimize/program_over.mojo)
    if k != need:
        raise Error("ValueError: monte_carlo_test: this statistic is of " + String(need) + " sample(s), got " + String(k))
    var s = _samples_of(a, q, k, paired, FN_F64)
    var n = s.plans[0].n
    var m = s.plans[1].n if k == 2 else 0
    if n < 1 or (k == 2 and m < 1):
        raise Error("ValueError: monte_carlo_test: every sample must hold at least one value")
    var sizes: List[Int] = [n, max(m, 1)]
    _ = _pool_size(sizes, "monte_carlo_test")
    var d = s.d
    var reps = q[unsafe_offset=_Q_RESAMPLES]
    if reps < 1:
        raise Error("ValueError: `n_resamples` must be a positive integer.")
    var fields = _null_fields()
    var prog = EncProgram(xprep_r3("work"))
    var xo = enc_input(prog, 2 * _count(s.dims[0]), 0)
    var x = _lines64(prog, xo, s.srcs[0], s.plans[0])
    var y = 0
    if k == 2:
        var yo = enc_input(prog, 2 * _count(s.dims[1]), 1)
        y = _lines64(prog, yo, s.srcs[1], s.plans[1])
    if program != 0:
        _monte_carlo_program(lent, a, q, LineProgram(program, String("statistic"), String("mojolearn.stats.monte_carlo_test"), n, m), prog, x, y,
                             d, s.addrs, s.shape, reps, fields)
        _mint(result, fields)
        return
    var stat = prog.alloc(2 * max(d, 1))
    if d > 0:
        prep_program_stage(prog.program, SN_ROW + code, d, x, n, y, m, stat)
    var laws = _laws(prog, a, q, "monte_carlo_test", k == 2)
    var tail = simulated_tail(prog, SN_ROW + code, laws[0], laws[1], n, m, stat, d, q[unsafe_offset=_Q_ALT], reps, _seed_of(q, "monte_carlo_test"), True,
                              "monte_carlo_test")
    lent.put(fields, 0, s.shape, stat)
    lent.put(fields, 1, s.shape, tail.pvalue)
    var many: List[Int] = [reps]
    for _ in range(len(s.shape)):  # small-loop(the answer's axes: SciPy's null distribution broadcasts against them)
        many.append(1)
    lent.put(fields, 2, many, tail.null)
    var ran = lent.run(prog, s.addrs, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(s.addrs)  # the caller's words, alive past the run
    _mint(result, fields)


def _law_parameters(a: FnIntPtr, q: FnIntPtr, who: String, second: Bool) raises -> List[D64]:
    """`_laws`' parameters of one sample's law, before they are words of a program: the second sample's are the first's where args2 is not
    given."""
    var dist = q[unsafe_offset=_Q_DIST]
    if second and a[unsafe_offset=_A_ARGS2] != 0 and q[unsafe_offset=_Q_ARGS2] != 0:
        return law_words(a[unsafe_offset=_A_ARGS2], q[unsafe_offset=_Q_ARGS2], dist, who, "args2")
    return law_words(a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS], dist, who, "args")


def _monte_carlo_program(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, p: LineProgram, mut prog: EncProgram, x: Int, y: Int, d: Int,
                         owners: List[Int], shape: List[Int], reps: Int, mut fields: FnResult) raises:
    """`_monte_carlo_test` of a saved program's statistic (lane w1287; x_prep/stats_program_lines.mojo): the program of the data's d lines,
    already in `prog`, and of the drawn ones; then the p-values as the named statistics' are formed."""
    comptime who = "monte_carlo_test"
    if p.second == 0 and a[unsafe_offset=_A_ARGS2] != 0 and q[unsafe_offset=_Q_ARGS2] != 0:
        raise Error("ValueError: If `rvs` is a sequence, `len(rvs)` must equal `len(data)`.")
    var seen = LineAnswers(d)
    if d > 0:
        line_answers(p, prog, placed_lines(prog, x, p.first, y, p.second, d), d, owners, seen)
    var null = LineAnswers(reps)
    drawn_answers(p, q[unsafe_offset=_Q_DIST], _law_parameters(a, q, who, False), _law_parameters(a, q, who, True), reps, _seed_of(q, who), null)
    var last = EncProgram(xprep_r3("work"))
    var values: List[Int] = [null.owner(), seen.owner()]
    var nullw = enc_input(last, 2 * reps, 0)
    var statw = enc_input(last, 2 * d, 1)
    # (an answer is a region the run writes, not one it was given: a large input is not in the arena)
    var null_out = last.alloc(2 * reps)
    prep_program_stage(last.program, SN_PLACE, reps, nullw, reps, null_out, reps, 0)
    var stat_out = last.alloc(2 * max(d, 1))
    if d > 0:
        prep_program_stage(last.program, SN_PLACE, d, statw, d, stat_out, d, 0)
    var pvalue = _pvalues(last, nullw, reps, statw, d, False, q[unsafe_offset=_Q_ALT], True)
    lent.put(fields, 0, shape, stat_out)
    lent.put(fields, 1, shape, pvalue)
    var many: List[Int] = [reps]
    for _ in range(len(shape)):  # small-loop(the answer's axes: SciPy's null distribution broadcasts against them)
        many.append(1)
    lent.put(fields, 2, many, null_out)
    var ran = lent.run(last, values, fields)
    lent.land(ran)
    _ = ran^  # read above
    null.keep()  # the program's answers, read by the run
    seen.keep()


def _power_keyword(key: String, value: Float64, test: Int, mut mean: Float64, mut trim: Float64, mut single: Bool,
                   unpooled: Bool) raises -> Bool:
    """One of `kwargs`' keywords, which SciPy hands to the test and to rvs where they have it and drops where they do not (a
    distribution's rvs has none by name: its loc and scale are args'). popmean goes to `mean`, ttest_ind's share of values left
    out at each end to `trim`, keepdims to `single`; answers whether ttest_ind is asked not to pool the variances (`unpooled`
    until now)."""
    var pooled_test = test == SNT_IND or test == SNT_WELCH
    if key == "axis":
        raise Error("TypeError: power: kwargs holds axis, which power gives the test itself")
    if key == "popmean":
        if test == SNT_ONE:
            if mean != 0.0:
                raise Error("TypeError: power: popmean is given twice, as an argument and in kwargs")
            mean = value
    elif key == "equal_var" and pooled_test:
        if test == SNT_WELCH and value != 0.0:
            raise Error("ValueError: power: test='welch' is ttest_ind with equal_var=False")
        return value == 0.0
    elif key == "keepdims" and test != SNT_PEARSON:
        single = value != 0.0
    elif key == "trim" and pooled_test:
        if not (value >= 0.0 and value < 0.5):
            raise Error("ValueError: Trimming percentage should be 0 <= `trim` < .5.")
        trim = value
    return unpooled


def _power(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.power(test, rvs, n_observations, *, significance=0.01, vectorized, n_resamples=10000, batch, kwargs): the share of
    drawn samples whose p-value of a named test is below each significance level, for each sample size (or pair of them: the first
    axis of n_observations is then the samples')."""
    var test = q[unsafe_offset=_Q_METHOD]
    if test < 0 or test >= SNT_N:
        raise Error("RuntimeError: stats nulls entry: test " + String(test))
    # lane w1287: a UserObjective given for the test, which answers a p-value; of two samples where the second one has its args2
    var program = q[unsafe_offset=_Q_HANDLE]
    var pair = test != SNT_ONE
    if program != 0:
        pair = a[unsafe_offset=_A_ARGS2] != 0 and q[unsafe_offset=_Q_ARGS2] != 0
        if q[unsafe_offset=_Q_KW] != 0 or f[unsafe_offset=0] != 0.0 or q[unsafe_offset=_Q_ALT] != 0:
            raise Error("ValueError: power: kwargs, popmean and alternative are a named test's; a saved program states its own")
    # popmean for a test that has none is dropped, as SciPy's `_wrap_kwargs` drops a keyword its callable does not have
    var mean = f[unsafe_offset=0]
    var unpooled = False
    var trim = 0.0
    # keepdims: the test answers a line of one p-value a sample, and SciPy's mean over that line is then one sample's
    var single = False
    var kw = lent_options(a[unsafe_offset=_A_KW], a[unsafe_offset=_A_KW_KEYS], q[unsafe_offset=_Q_KW], q[unsafe_offset=_Q_KW_KEYS])
    for k in range(len(kw.keys)):  # small-loop(the caller's keywords)
        unpooled = _power_keyword(kw.keys[k], kw.values[k], test, mean, trim, single, unpooled)
    if test == SNT_IND and unpooled:
        test = SNT_WELCH
    var na = _second_array(a, q)
    var la = fn_array(a, q, _A_THIRD, _Q_THIRD_RANK, -1)
    var grid = na.dims.copy()
    if pair:
        if len(grid) == 0 or grid[0] != 2:
            raise Error("ValueError: If `rvs` is a sequence, `len(rvs)` must equal `len(n_observations)`.")
        _ = grid.pop(0)
    var points = _count(grid)
    if points > _MOST_SIZES:
        raise Error("ValueError: power: at most " + String(_MOST_SIZES) + " sample sizes a call, got " + String(points))
    var reps = q[unsafe_offset=_Q_RESAMPLES]
    if reps < 1:
        raise Error("ValueError: `n_resamples` must be a positive integer.")
    if points * reps > _MOST_PVALUES:
        raise Error("ValueError: power: at most " + String(_MOST_PVALUES) + " p-values a call, got " + String(points) + " sizes of "
                    + String(reps))
    var levels: List[Float64] = [0.01]
    if la.given():
        levels = fn_numbers(la.address, la.count())
    for level in levels:  # small-loop(the significance levels)
        if not (level >= 0.0 and level <= 1.0):
            raise Error("ValueError: All elements of `significance` must be between 0. and 1.")
    var sizes = fn_numbers(na.address, na.count())
    var prog = EncProgram(xprep_r3("work"))
    var answers = LineAnswers(points * reps if program != 0 else 0)  # a program's p-values
    var given = enc_input(prog, 2 * points * reps, 0) if program != 0 else 0
    var laws = _laws(prog, a, q, "power", pair)
    var popmean: List[D64] = [dw(mean)]
    var popw = _words(prog, popmean)
    var seed = _seed_of(q, "power")
    var pv = prog.alloc(2 * max(points * reps, 1))
    var room = prog.scratch_size  # (the drawn lines of one size end with its p-values: every size draws in the same scratch words)
    var most = room
    var parameters = List[List[D64]]()  # of a program's two laws, read and checked once
    if program != 0:
        parameters.append(_law_parameters(a, q, "power", False))
        parameters.append(_law_parameters(a, q, "power", True))
    # what a batch of any size holds, asked once, for the largest size (both samples of it; no size is checked yet)
    var largest = 0.0
    for size in sizes:  # small-loop(the sample sizes)
        if size > largest:
            largest = size
    var drawn = drawn_room(reps * 2 * Int(min(largest, 2147483647.0))) if program == 0 else 0
    for g in range(points):  # driver-loop: over the sample sizes (each a drawing of its own)
        var n = Int(sizes[g])
        var m = Int(sizes[points + g]) if pair else 0
        if Float64(n) != sizes[g] or n < 2 or (pair and (Float64(m) != sizes[points + g] or m < 2)):
            raise Error("ValueError: power: `n_observations` holds whole numbers of at least 2")
        if program == 0 and (test == SNT_REL or test == SNT_PEARSON) and n != m:
            raise Error("ValueError: power: this test is of pairs: both samples must have the same size")
        var both: List[Int] = [n, max(m, 1)]
        _ = _pool_size(both, "power")
        if program != 0:
            drawn_answers(LineProgram(program, String("test"), String("mojolearn.stats.power"), n, m), q[unsafe_offset=_Q_DIST],
                          parameters[0], parameters[1], reps, seed, answers)
            continue
        prog.scratch_size = room
        simulated_lines(prog, SN_TEST + test, laws[0], laws[1], n, m, reps, seed, pv + 2 * g * reps, q[unsafe_offset=_Q_ALT], popw, drawn,
                        Int(Float64(n) * trim), Int(Float64(m) * trim))
        most = max(most, prog.scratch_size)
    prog.scratch_size = most
    if program != 0 and points > 0:  # (an answer is a region the run writes, not one it was given: a large input is not in the arena)
        prep_program_stage(prog.program, SN_PLACE, points * reps, given, points * reps, pv, points * reps, 0)
    var words = List[D64]()
    for level in levels:  # small-loop(the significance levels)
        words.append(dw(level))
    var lines = points * reps if single else points
    if lines * len(levels) > _MOST_PVALUES:
        raise Error("ValueError: power: with keepdims an answer has at most " + String(_MOST_PVALUES) + " values, got "
                    + String(lines) + " samples at " + String(len(levels)) + " significance levels")
    var share = prog.alloc(2 * max(lines * len(levels), 1))
    var levelw = _words(prog, words)
    if lines * len(levels) > 0:
        prep_program_stage(prog.program, SN_BELOW, lines * len(levels), pv, 1 if single else reps, levelw, share, lines)
    var owners: List[Int] = [answers.owner()]  # (read by a program's call alone)
    var names: List[String] = [String("power"), String("pvalues")]
    var fields = _fields_of(names^)
    var shape = la.dims.copy()
    for e in grid:  # small-loop(the sizes' axes)
        shape.append(e)
    grid.append(reps)
    if single:
        shape.append(reps)
        grid.append(1)
    lent.put(fields, 0, shape, share)
    lent.put(fields, 1, grid, pv)
    var ran = lent.run(prog, owners, fields)
    answers.keep()  # the program's p-values, read by the run
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_nulls_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.nulls.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SX_FN_ADDRESSES or np != SX_FN_INTS or nf != SX_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats nulls entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var lent = StatsLent()
        if operation == 4:
            lent.samples(r.a, SX_FN_ADDRESSES, 0, True)
        elif operation != 5:  # (power's two arrays are read on the host: its schema says why)
            # (a fit's data is float32)
            lent.array(r.a, q, SX_FN_ADDRESSES, 0, 0, _Q_DTYPES, operation < 7)
            if operation != 7:  # (fit's bounds and guess are settings of the search, which the host sets up)
                lent.array(r.a, q, SX_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1, True)
            if operation == 0:
                lent.array(r.a, q, SX_FN_ADDRESSES, _A_THIRD, _Q_THIRD_RANK, _Q_DTYPES + 2, True)
        var a = lent.words(r.a)
        if operation == 0 or operation == 1:
            _quantile(lent, operation == 1, a, q, result)
        elif operation == 2:
            _spearmanrho(lent, a, q, result)
        elif operation == 3:
            _bws_test(lent, a, q, result)
        elif operation == 4:
            _monte_carlo_test(lent, a, q, result)
        elif operation == 5:
            _power(lent, a, q, r.f, result)
        elif operation == 6:
            multiscale_graphcorr_fn(lent, a, q, result)
        elif operation == 7:
            fit_bounds_fn(lent, a, q, result)
        elif operation == 8:
            fit_nllf_fn(lent, a, q, result)
        else:
            raise Error("RuntimeError: unknown stats nulls function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

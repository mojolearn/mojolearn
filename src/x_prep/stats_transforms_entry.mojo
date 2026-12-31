# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE POWER TRANSFORMS, THE PROBABILITY PLOTS AND THE ESTIMATES FROM ORDER STATISTICS (lane w803,
2026-12-23): SciPy 1.18's `scipy.stats.boxcox`, `boxcox_llf`, `boxcox_normmax`, `boxcox_normplot`, `yeojohnson`, `yeojohnson_llf`,
`yeojohnson_normmax`, `yeojohnson_normplot`, `probplot`, `ppcc_max`, `ppcc_plot`, `lmoment`, `expectile`, `obrientransform`,
`sigmaclip`, and `stats.contingency`'s `relative_risk` and `odds_ratio` with their results' `confidence_interval`, on the table
"mojolearn.stats.transforms.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the
summary statistics' table). core/schema/functions/stats_transforms.json and stats_contingency.json describe the functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). PowerTransformer fits lambda for the columns of a float32
matrix and standardizes; these answer in float64 for one sample, with SciPy's plots and intervals. special.boxcox is the
elementwise transform, whose body the units call.

THE OPERATIONS: 0 boxcox, 1 boxcox_llf, 2 boxcox_normmax, 3 boxcox_normplot, 4 yeojohnson, 5 yeojohnson_llf, 6 yeojohnson_normmax,
7 yeojohnson_normplot, 8 probplot, 9 ppcc_max, 10 ppcc_plot, 11 lmoment, 12 expectile, 13 obrientransform, 14 sigmaclip,
15 relative_risk, 16 relative_risk_confidence_interval, 17 odds_ratio, 18 odds_ratio_confidence_interval, 19 poisson_means_test
(its counts at ints 9 and 10, n1, n2 and diff the floats 0 .. 2), 20 logrank (the second sample at the weights' slot; the
top-level logrank_test is lifelines', of durations with event flags, by weights and groups), 21 bayes_mvs (lane w808), 22 mvsdist
(lane w810).
THE REQUEST (descriptor; every array float64, borrowed for the call; the words named "as the measures'" are read by
x_prep/stats_measures_entry.mojo's functions at the same places):
  addresses (SY_FN_ADDRESSES): 0 the sample, the sample list, or the table; 1 the weights; 2 a list of numbers (sparams, brack,
    lmoment's orders); 3 axis's sequence (as the measures')
  ints (SY_FN_INTS): 0 the sample's rank, 1 .. 8 its extents, 9 .. 17 the weights' (relative_risk: its four counts at 9 .. 12), 18 axis's form, 19 axis, 21 nan_policy (as
    the measures'), 20 alternative, 22 the method or kind, 23 the distribution, 24 the list's count, 25 keepdims, 26 N or
    lmoment's order, 27 fit, sorted, or logrank's censored (a sample of two axes is then CensoredData's rows); 28 lmbda given, 29 alpha given, 30 ymax given, 31 standardize, 32 axis's sequence count,
    33 order's form
  floats (SY_FN_FLOATS): 0 lmb or lmbda, 1 alpha, 2 la or a, low, 3 lb or b, high, 4 ymax, 5 confidence_level
THE RESULT: a RESULT this entry mints.

THE GPU PATH: one x_prep program a call on this library's x_prep transport (fn_select_plan), every loop over the data in its
units, the rounds of a search its stages; the host reads flags, a few scalars and the answers. relative_risk is five scalars.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.result_array import ResultNesting
from x_prep.stats_nulls_run import sorted_lines64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dgt, disnan, dlog, dlt,
    dfrom_int, dmul, dneg, dsqrt, dsub, dv, dw,
)
from core.discrete_d64 import DISC_POISSON, disc_quantile
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64, field_i64, fn_numbers, fn_shape_text
from core.special_d64 import sd_ndtri
from core.special_dist_d64 import sx_boxcox
from core.special_tails_entry import cont_shape_count
from core.tails_d64 import d_chdtri, d_gammainccinv, d_gammaincinv, d_log_gamma_ratio, d_stdtrit
from x_prep.axis_plan import _count
from x_prep.fn_prog_run import FnProgRun, fn_prog_run, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ZERO
from x_prep.stats_ktests import SK_DIST, SK_DIST_PPCC, SK_DIST_PPF
from x_prep.stats_ktests_entry import _fill, _nan64, _reference, _two_fields
from x_prep.stats_measures_entry import (
    _copy_words, _first_array, _fsum_tree, _mint, _read_d, _sample_count, _samples_of, _second_array, _single_plan, _w32, _words,
    _NP_OMIT, _NP_RAISE, _Request,
)
from x_prep.stats_logrank import LR_ROWS, LR_SUM  # lane w816
from x_prep.stats_nulls import SN_LOGRANK
from x_prep.stats_ranks_entry import _int_scan, _int_word
from x_prep.stats_shares_entry import _lines64
from x_prep.stats_summary_entry import _answer_shape, _blocks_of, _no_answer, _one_field, _paired_plan
from x_prep.stats_transforms import (
    SY_BOUNDS, SY_CANDS, SY_CLIP, SY_CLIP_FLAG, SY_CLIP_STEP, SY_CLIP_SUM, SY_CLIP_TAKE, SY_CORRELATION, SY_EXPECTILE_STEP,
    SY_EXPECTILE_SUM, SY_ETEST, SY_LOGRANK, SY_LOGRANK_SUM, SY_POISSON, SY_LMOMENT, SY_LMOMENT_SUM, SY_LOGS, SY_MEAN, SY_MEDIANS, SY_OBRIEN, SY_ODDS, SY_POINTS,
    SY_POWER, SY_POWER_FIN, SY_POWER_REC, SY_POWER_SUM, SY_RANGE, SY_RANGE_SUM, SY_REC, SY_ROOT_START, SY_ROOT_STEP, SY_SPREAD,
    SY_SPREAD_SUM, SY_START, SY_STATE, SY_STEP, SYK_BOXCOX, SYK_PLAIN, SYK_YEOJOHNSON,
)

comptime SY_FN_ABI = "mojolearn.stats.transforms.v1"
comptime SY_FN_OPERATION_COUNT = 23
comptime SY_FN_OPERATIONS = "0 boxcox lmbda;1 boxcox_llf lmb;2 boxcox_normmax ymax;3 boxcox_normplot la;4 yeojohnson lmbda;5 yeojohnson_llf lmb;6 yeojohnson_normmax -;7 yeojohnson_normplot la;8 probplot -;9 ppcc_max -;10 ppcc_plot a;11 lmoment -;12 expectile alpha;13 obrientransform -;14 sigmaclip low;15 relative_risk -;16 relative_risk_confidence_interval confidence_level;17 odds_ratio -;18 odds_ratio_confidence_interval confidence_level;19 poisson_means_test diff;20 logrank -;21 bayes_mvs alpha;22 mvsdist -"
comptime SY_FN_ADDRESSES = 4
comptime SY_FN_INTS = 34
comptime SY_FN_FLOATS = 6

#: (the slot x_prep/stats_ktests_entry.mojo `_reference` reads a law's parameters at)
comptime _A_LIST = 2
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_DIST = 23
comptime _Q_LIST_COUNT = 24
comptime _Q_N = 26
comptime _Q_FLAG = 27
comptime _Q_LMBDA_GIVEN = 28
comptime _Q_ALPHA_GIVEN = 29
comptime _Q_YMAX_GIVEN = 30
comptime _Q_STANDARDIZE = 31
comptime _Q_ORDER_FORM = 33
comptime _F_LMBDA = 0
comptime _F_ALPHA = 1
comptime _F_FROM = 2
comptime _F_TO = 3
comptime _F_YMAX = 4
comptime _F_LEVEL = 5

#: rounds of a search: sixteenfold each, and the moves of a grid whose best point is at its end
comptime _ROUNDS = 16
#: rounds of a crossing: its stretches outwards double (0.5 to 8,000), then thirty-twofold each
comptime _ROOT_ROUNDS = 16
#: a clipping's or an expectile's rounds in the first program; a longer one is run again with four times as many
comptime _PASSES = 24
comptime _MOST_PASSES = 100000
#: the largest order of an L-moment (its coefficients alternate and grow as 6^order)
comptime _MOST_ORDER = 64
#: SciPy's default ymax: a ten thousandth of the largest float64
comptime _YMAX = 1.7976931348623157e304


# ---------------------------------------------------------------- program pieces


@fieldwise_init
struct _Range(Copyable, Movable):
    """The ranges of a sample's lines (SY_REC words each) and the host words that count the lines with a NaN and with a value the
    kind refuses."""
    var at: Int
    var nans: Int
    var refused: Int


def _ranges(mut prog: EncProgram, x: Int, n: Int, d: Int, kind: Int) -> _Range:
    var nb = _blocks_of(n)
    var rec = prog.work(2 * SY_REC * d * nb)
    prep_program_stage(prog.program, SY_RANGE_SUM + kind, d * nb, x, n, nb, rec)
    var at = prog.alloc(2 * SY_REC * d)
    var nans = prog.work(d)
    var refused = prog.work(d)
    prep_program_stage(prog.program, SY_RANGE, d, rec, nb, at, nans, refused)
    return _Range(at, _fsum_tree(prog, nans, d), _fsum_tree(prog, refused, d))


@fieldwise_init
struct _Power(Copyable, Movable):
    """What the stages of a transform's likelihood read: the logarithms, the places, the range, the weights (-1: the likelihood
    itself, else a probability plot's correlation), the kind."""
    var logs: Int
    var n: Int
    var range_: Int
    var weights: Int
    var kind: Int
    var omit: Int


def _power_values(mut prog: EncProgram, w: _Power, cand: Int, points: Int, val: Int, d: Int = 1):
    """The likelihood or the correlation at `points` candidates on each of d lines."""
    var nb = _blocks_of(w.n)
    var rec = prog.work(2 * SY_POWER_REC * d * points * nb)
    prep_program_stage(prog.program, SY_POWER_SUM, d * points * nb, w.logs, w.n, nb, cand, points, w.range_, w.weights, w.kind, rec)
    # (-1 is the one word that is none: a scratch word is below 0 until the program runs, so the sign says nothing here)
    prep_program_stage(prog.program, SY_POWER_FIN, d * points, rec, nb, cand, points, w.range_, w.kind, 1 if w.weights != -1 else 0,
                       w.omit, val)


def _state_from(mut prog: EncProgram, lo: Float64, hi: Float64) -> Int:
    """A search's first state: the grid from lo to hi."""
    var state = prog.alloc(2 * SY_STATE)
    prep_program_stage(prog.program, SP_ZERO, 2 * SY_STATE, state, 0)
    var ends: List[D64] = [dw(lo), dw(hi)]
    prep_program_stage(prog.program, SY_CANDS, 2, _words(prog, ends), 2, state)
    return state


def _search(mut prog: EncProgram, w: _Power, state: Int, bounded: Bool):
    """The rounds of the search for the largest value; the state's third word is where it is."""
    var cand = prog.work(2 * SY_POINTS)
    var val = prog.work(2 * SY_POINTS)
    for _ in range(_ROUNDS):  # driver-loop: over the search's rounds
        prep_program_stage(prog.program, SY_CANDS, SY_POINTS, state, SY_POINTS, cand)
        _power_values(prog, w, cand, SY_POINTS, val)
        prep_program_stage(prog.program, SY_STEP, 1, val, cand, SY_POINTS, state, 1 if bounded else 0)


def _brack(a: FnIntPtr, q: FnIntPtr, lo: Float64, hi: Float64) raises -> List[Float64]:
    """The search's first grid: the bracket's ends, or the defaults."""
    var given = fn_numbers(a[unsafe_offset=_A_LIST], q[unsafe_offset=_Q_LIST_COUNT]) if a[unsafe_offset=_A_LIST] != 0 else List[Float64]()
    if len(given) == 0:
        return [lo, hi]
    if len(given) != 2 and len(given) != 3:
        raise Error("ValueError: Bracketing interval must be length 2 or 3 sequence.")
    var low = given[0]
    var high = given[0]
    for v in given:  # small-loop(at most three numbers)
        low = min(low, v)
        high = max(high, v)
    if not (low < high) or low - low != 0.0 or high - high != 0.0:
        raise Error("ValueError: brack must hold two different finite numbers")
    return [low, high]


def _flat(a: FnIntPtr, q: FnIntPtr, mut prog: EncProgram, mut owners: List[Int], mut count: Int) raises -> Int:
    """The sample as one line of `count` values."""
    var xa = _first_array(a, q)
    count = xa.count()
    owners.append(xa.address)
    return enc_input(prog, 2 * count, 0)


def _run(mut prog: EncProgram, owners: List[Int]) raises -> FnProgRun:
    return fn_prog_run(fn_select_plan().route, prog, owners)


def _no_raise(arena: Int, policy: Int, nans: Int) raises:
    if policy == _NP_RAISE and _w32(arena, nans) != 0.0:
        raise Error("ValueError: The input contains nan values")


# ---------------------------------------------------------------- the transforms


def _transformed(kind: Int, address: Int, count: Int, lam: Float64, dst: Int) raises:
    """The transform of `count` values at a known lambda."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [address]
    var x = enc_input(prog, 2 * count, 0)
    var o = prog.alloc(2 * count)
    var words: List[D64] = [dw(lam)]
    prep_program_stage(prog.program, SY_POWER, count, x, kind, _words(prog, words), o)
    var ran = _run(prog, owners)
    _copy_words(dst, ran.address(), o, 2 * count)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run


def _held_below(lam: Float64, least: D64, most: D64, ymax: Float64) -> Float64:
    """SciPy's `ymax`: lambda itself where the transform of the extreme value stays within ymax, else the lambda at which it is ymax
    in size: the transform of one value rises with lambda, so a bisection finds it."""
    var x = most
    if not dgt(most, D64_ONE):
        x = least
    elif dlt(least, D64_ONE):
        var up = sx_boxcox(most, dw(lam), D64_ZERO)
        var down = dabs(sx_boxcox(least, dw(lam), D64_ZERO))
        if not dgt(up, down):
            x = least
    var size = sx_boxcox(x, dw(lam), D64_ZERO)
    if not (dv(dabs(size)) > ymax):
        return lam
    var goal = ymax if dgt(x, D64_ONE) else -ymax
    var far = lam
    var near = 0.0
    var step = 1.0
    while dv(dabs(sx_boxcox(x, dw(near), D64_ZERO))) > ymax and step < 1.0e300:  # small-loop(one scalar's bracket)
        near = -step if goal > 0.0 else step
        step *= 2.0
    for _ in range(200):  # small-loop(one scalar's bisection)
        var mid = 0.5 * (far + near)
        if dv(dabs(sx_boxcox(x, dw(mid), D64_ZERO))) > ymax:
            far = mid
        else:
            near = mid
    return near


def _constrained(lam: Float64, least: D64, most: D64, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises -> Float64:
    var ymax = _YMAX
    var text = String("overflow in float64.")
    if q[unsafe_offset=_Q_YMAX_GIVEN] != 0:
        ymax = f[unsafe_offset=_F_YMAX]
        text = String("exceed specified `ymax`.")
        if not (ymax > 0.0):
            raise Error("ValueError: `ymax` must be strictly positive")
    if lam != lam or ymax - ymax != 0.0:
        return lam
    var held = _held_below(lam, least, most, ymax)
    if held != lam:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "The optimal lambda is " + String(lam)
                      + ", but the returned lambda is the constrained optimum to ensure that the maximum or the minimum of the "
                      + "transformed data does not " + text)
    return held


def _check_boxcox(arena: Int, r: _Range, text: String) raises:
    if _w32(arena, r.refused) != 0.0:
        raise Error(text)


def _transform(kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox and yeojohnson: the transform at lmbda, or at the lambda of the largest likelihood with that lambda, and
    boxcox's interval of `alpha`."""
    var xa = _first_array(a, q)
    var count = xa.count()
    var given = q[unsafe_offset=_Q_LMBDA_GIVEN] != 0
    var box = kind == SYK_BOXCOX
    var names: List[String] = [String("transformed"), String("lmbda"), String("interval")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    var pair: List[Int] = [2]
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    if not given and box and len(xa.dims) != 1:
        raise Error("ValueError: Data must be 1-dimensional.")
    var dst = fields.alloc(0, xa.dims)
    var want = not given and box and q[unsafe_offset=_Q_ALPHA_GIVEN] != 0
    if count == 0:
        if not given:
            _fill(fields.alloc(1, scalar), 1, _nan64())
        if want:
            _fill(fields.alloc(2, pair), 2, _nan64())
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var n = 0
    var x = _flat(a, q, prog, owners, n)
    var r = _ranges(prog, x, n, 1, kind)
    var o = prog.alloc(2 * n)
    var state = -1
    var roots = -1
    if given:
        var words: List[D64] = [dw(f[unsafe_offset=_F_LMBDA])]
        prep_program_stage(prog.program, SY_POWER, n, x, kind, _words(prog, words), o)
    else:
        var logs = prog.work(2 * n)
        prep_program_stage(prog.program, SY_LOGS, n, x, kind, logs)
        var w = _Power(logs, n, r.at, -1, kind, 1)
        if box:
            state = _state_from(prog, -2.0, 2.0)
        else:
            state = prog.alloc(2 * SY_STATE)
            prep_program_stage(prog.program, SY_BOUNDS, 1, r.at, state)
        _search(prog, w, state, not box)
        prep_program_stage(prog.program, SY_POWER, n, x, kind, state + 4, o)
        if want:
            var alpha = f[unsafe_offset=_F_ALPHA]
            if not (alpha >= 0.0 and alpha <= 1.0):
                raise Error("ValueError: alpha must be in the interval [0, 1]")
            var top = prog.work(2)
            _power_values(prog, w, state + 4, 1, top)
            var drop: List[D64] = [dmul(D64_HALF, d_chdtri(D64_ONE, dw(alpha)))]
            roots = prog.alloc(4 * SY_STATE)
            prep_program_stage(prog.program, SY_ROOT_START, 2, state, top, _words(prog, drop), roots)
            var cand = prog.work(2 * SY_POINTS)
            var val = prog.work(2 * SY_POINTS)
            for side in range(2):  # driver-loop: over the interval's ends
                var root = roots + 2 * SY_STATE * side
                for _ in range(_ROOT_ROUNDS):  # driver-loop: over the crossing's rounds
                    prep_program_stage(prog.program, SY_CANDS, SY_POINTS, root, SY_POINTS, cand)
                    _power_values(prog, w, cand, SY_POINTS, val)
                    prep_program_stage(prog.program, SY_ROOT_STEP, 1, val, cand, SY_POINTS, root)
    var ran = _run(prog, owners)
    var arena = ran.address()
    _no_raise(arena, policy, r.nans)
    if given:
        _copy_words(dst, arena, o, 2 * n)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    var least = _read_d(arena, r.at)
    var most = _read_d(arena, r.at + 2)
    var nans = _w32(arena, r.nans) != 0.0
    var lam = dv(_read_d(arena, state + 4))
    if box:
        if deq(least, most) and not nans:
            raise Error("ValueError: Data must not be constant.")
        _check_boxcox(arena, r, "ValueError: Data must be positive.")
    else:
        _check_boxcox(arena, r, "ValueError: Yeo-Johnson input must be finite.")
        if deq(least, D64_ZERO) and deq(most, D64_ZERO):
            lam = 1.0  # (SciPy's answer for zeros alone: they stay zeros)
    if nans and policy != _NP_OMIT:
        lam = _nan64()
        _fill(dst, n, lam)
    else:
        var held = _constrained(lam, least, most, q, f, fields) if box else lam
        if held != lam:
            lam = held
            _transformed(kind, xa.address, n, lam, dst)
        else:
            _copy_words(dst, arena, o, 2 * n)
    _fill(fields.alloc(1, scalar), 1, lam)
    if want:
        var at = fields.alloc(2, pair)
        for side in range(2):  # small-loop(the interval's two ends)
            var root = roots + 2 * SY_STATE * side
            if lam == lam and _int_word(arena, root + 4) == 0:
                raise Error("RuntimeError: Could not find endpoint.")
            var end = 0.5 * (dv(_read_d(arena, root)) + dv(_read_d(arena, root + 2)))
            _fill(at + 8 * (1 - side), 1, end if lam == lam else lam)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _likelihood(kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox_llf and yeojohnson_llf along an axis."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var fields = _one_field(FN_F64)
    var dst = fields.alloc(0, _answer_shape(q, pl))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address]
    var x = _lines64(prog, enc_input(prog, 2 * xa.count(), 0), xa.dims, pl)
    var r = _ranges(prog, x, pl.n, pl.d, kind)
    var logs = prog.work(2 * pl.n * pl.d)
    prep_program_stage(prog.program, SY_LOGS, pl.n * pl.d, x, kind, logs)
    var words: List[D64] = [dw(f[unsafe_offset=_F_LMBDA])]
    var o = prog.alloc(2 * pl.d)
    _power_values(prog, _Power(logs, pl.n, r.at, -1, kind, 1 if policy == _NP_OMIT else 0), _words(prog, words), 1, o, pl.d)
    var ran = _run(prog, owners)
    _no_raise(ran.address(), policy, r.nans)
    _copy_words(dst, ran.address(), o, 2 * pl.d)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _plot_weights(mut prog: EncProgram, x: Int, n: Int, range_: Int, kind: Int, omit: Int) -> _Power:
    """A normal probability plot's stages: the logarithms of the sorted sample and the normal quantiles of Filliben's medians."""
    var logs = prog.work(2 * n)
    prep_program_stage(prog.program, SY_LOGS, n, sorted_lines64(prog, x, n, 1), kind, logs)
    var m = prog.work(2 * n)
    prep_program_stage(prog.program, SY_MEDIANS, n, range_, m, 1)
    return _Power(logs, n, range_, m, kind, omit)


def _named_field(var name: String) -> FnResult:
    """An answer of one float64 field under the name its schema row gives it (`_one_field`'s is "result")."""
    var names: List[String] = [name^]
    var dtypes: List[Int] = [FN_F64]
    return FnResult(names^, dtypes^)


def _normmax(kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox_normmax (0 'pearsonr', 1 'mle', 2 'all': both) and yeojohnson_normmax ('mle')."""
    var box = kind == SYK_BOXCOX
    var method = q[unsafe_offset=_Q_METHOD] if box else 1
    var fields = _named_field(String("maxlog"))
    var shape = List[Int]()
    if method == 2:
        shape.append(2)
    var answers = fields.alloc(0, shape)
    var parts = 2 if method == 2 else 1
    var ends = _brack(a, q, -2.0, 2.0)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var n = 0
    var x = _flat(a, q, prog, owners, n)
    if n == 0:
        _fill(answers, parts, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var r = _ranges(prog, x, n, 1, kind)
    var states = List[Int]()
    for part in range(parts):  # small-loop(the two methods of 'all')
        var by_plot = method == 0 or (method == 2 and part == 0)
        var bounded = not box and a[unsafe_offset=_A_LIST] == 0
        var state: Int
        if bounded:
            state = prog.alloc(2 * SY_STATE)
            prep_program_stage(prog.program, SY_BOUNDS, 1, r.at, state)
        else:
            state = _state_from(prog, ends[0], ends[1])
        states.append(state)
        if by_plot:
            _search(prog, _plot_weights(prog, x, n, r.at, kind, 1), state, bounded)
        else:
            var logs = prog.work(2 * n)
            prep_program_stage(prog.program, SY_LOGS, n, x, kind, logs)
            _search(prog, _Power(logs, n, r.at, -1, kind, 1), state, bounded)
    var ran = _run(prog, owners)
    var arena = ran.address()
    _no_raise(arena, policy, r.nans)
    if _w32(arena, r.nans) != 0.0 and policy != _NP_OMIT:
        _fill(answers, parts, _nan64())
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    var least = _read_d(arena, r.at)
    var most = _read_d(arena, r.at + 2)
    if box:
        _check_boxcox(arena, r, "ValueError: The `x` argument of `boxcox_normmax` must contain only positive, finite, real numbers.")
    else:
        _check_boxcox(arena, r, "ValueError: Yeo-Johnson input must be finite.")
    for part in range(parts):  # small-loop(the two methods of 'all')
        var lam = dv(_read_d(arena, states[part] + 4))
        if box:
            lam = _constrained(lam, least, most, q, f, fields)
        elif deq(least, D64_ZERO) and deq(most, D64_ZERO):
            lam = 1.0
        _fill(answers + 8 * part, 1, lam)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _plot_fields(var first: String, count: Int) raises -> FnResult:
    var names: List[String] = [first^, String("ppcc")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    return FnResult(names^, dtypes^)


def _points_of(q: FnIntPtr, f: FnF64Ptr, text: String) raises -> Int:
    if not (f[unsafe_offset=_F_TO] > f[unsafe_offset=_F_FROM]):
        raise Error(text)
    if q[unsafe_offset=_Q_N] < 1:
        raise Error("ValueError: Number of samples, " + String(q[unsafe_offset=_Q_N]) + ", must be non-negative.")
    return q[unsafe_offset=_Q_N]


def _normplot(kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox_normplot and yeojohnson_normplot: N lambdas and the correlation of each one's normal probability plot."""
    var points = _points_of(q, f, "ValueError: `lb` has to be larger than `la`.")
    var fields = _plot_fields(String("lmbdas"), points)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var n = 0
    var x = _flat(a, q, prog, owners, n)
    if n == 0:
        var none: List[Int] = [0]
        _ = fields.alloc(0, none)
        _ = fields.alloc(1, none)
        _mint(result, fields)
        return
    var r = _ranges(prog, x, n, 1, kind)
    var ends: List[D64] = [dw(f[unsafe_offset=_F_FROM]), dw(f[unsafe_offset=_F_TO])]
    var o_l = prog.alloc(2 * points)
    prep_program_stage(prog.program, SY_CANDS, points, _words(prog, ends), points, o_l)
    var o_r = prog.alloc(2 * points)
    _power_values(prog, _plot_weights(prog, x, n, r.at, kind, 0), o_l, points, o_r)
    var ran = _run(prog, owners)
    var arena = ran.address()
    if kind == SYK_BOXCOX:
        _check_boxcox(arena, r, "ValueError: Data must be positive.")
    var shape: List[Int] = [points]
    _copy_words(fields.alloc(0, shape), arena, o_l, 2 * points)
    _copy_words(fields.alloc(1, shape), arena, o_r, 2 * points)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the probability plots of any continuous law


def _line_sample(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var xa = _first_array(a, q)
    if len(xa.dims) != 1:
        raise Error("ValueError: x must be 1-dimensional")
    return xa.count()


@fieldwise_init
struct _Plot(Copyable, Movable):
    """What a plot's correlations read: the sorted sample, its length, the medians, its range, the law's five parameter words
    (-1: the law at a candidate as its first shape)."""
    var y: Int
    var n: Int
    var medians: Int
    var range_: Int
    var par: Int


def _correlations(mut prog: EncProgram, dist: Int, w: _Plot, cand: Int, points: Int, val: Int, fit: Int):
    """The correlation of the sample with the law's quantiles at `points` candidates; `fit` (or -1): the first one's line."""
    var nb = _blocks_of(w.n)
    var mean = prog.work(2)
    prep_program_stage(prog.program, SY_MEAN, 1, w.range_, mean)
    var rec = prog.work(12 * points * nb)
    prep_program_stage(prog.program, SK_DIST + dist, points * nb, w.y, w.n, nb, cand, w.medians, mean, SK_DIST_PPCC, rec, w.par)
    prep_program_stage(prog.program, SY_CORRELATION, points, rec, nb, points, w.n, val, fit, mean)


def _probplot(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.probplot: the quantiles of Filliben's medians beside the sorted sample, and their least-squares line."""
    var n = _line_sample(a, q)
    var fit = q[unsafe_offset=_Q_FLAG] != 0
    var names: List[String] = [String("quantiles"), String("line")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var shape: List[Int] = [2, n]
    var three: List[Int] = [3]
    var dst = fields.alloc(0, shape)
    if n == 0:
        if fit:
            var line = fields.alloc(1, three)
            _fill(line, 2, _nan64())
            _fill(line + 16, 1, 0.0)
        _mint(result, fields)
        return
    var dist = q[unsafe_offset=_Q_DIST]
    var par = _reference(a, q, dist, "probplot")
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var count = 0
    var x = _flat(a, q, prog, owners, count)
    var r = _ranges(prog, x, n, 1, SYK_PLAIN)
    var o = prog.alloc(4 * n)
    var y = sorted_lines64(prog, x, n, 1, o + 2 * n)
    var v = prog.work(2 * n)
    prep_program_stage(prog.program, SY_MEDIANS, n, r.at, v, 0, n)
    var parw = _words(prog, par)
    prep_program_stage(prog.program, SK_DIST + dist, n, v, parw, o, 0, 0, 0, SK_DIST_PPF)
    var o_fit = prog.alloc(6)
    if fit:
        _correlations(prog, dist, _Plot(y, n, v, r.at, parw), 0, 1, prog.work(2), o_fit)
    var ran = _run(prog, owners)
    _copy_words(dst, ran.address(), o, 4 * n)
    if fit:
        _copy_words(fields.alloc(1, three), ran.address(), o_fit, 6)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _ppcc(plot: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.ppcc_max (the shape of the largest correlation) and ppcc_plot (the correlations at N shapes)."""
    var n = _line_sample(a, q)
    var dist = q[unsafe_offset=_Q_DIST]
    if cont_shape_count(dist) > 1:
        raise Error("TypeError: " + String("ppcc_plot" if plot else "ppcc_max")
                    + ": dist must have one shape parameter (a location takes its place in a distribution without one)")
    if n == 0:
        raise Error("ValueError: x must hold at least one value")
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var count = 0
    var x = _flat(a, q, prog, owners, count)
    var r = _ranges(prog, x, n, 1, SYK_PLAIN)
    var y = sorted_lines64(prog, x, n, 1)
    var v = prog.work(2 * n)
    prep_program_stage(prog.program, SY_MEDIANS, n, r.at, v, 0, n)
    var w = _Plot(y, n, v, r.at, -1)
    if plot:
        var points = _points_of(q, f, "ValueError: `b` has to be larger than `a`.")
        var fields = _plot_fields(String("svals"), points)
        var ends: List[D64] = [dw(f[unsafe_offset=_F_FROM]), dw(f[unsafe_offset=_F_TO])]
        var o_s = prog.alloc(2 * points)
        prep_program_stage(prog.program, SY_CANDS, points, _words(prog, ends), points, o_s)
        var o_r = prog.alloc(2 * points)
        _correlations(prog, dist, w, o_s, points, o_r, -1)
        var ran = _run(prog, owners)
        var shape: List[Int] = [points]
        _copy_words(fields.alloc(0, shape), ran.address(), o_s, 2 * points)
        _copy_words(fields.alloc(1, shape), ran.address(), o_r, 2 * points)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    var ends = _brack(a, q, 0.0, 1.0)
    var state = _state_from(prog, ends[0], ends[1])
    var cand = prog.work(2 * SY_POINTS)
    var val = prog.work(2 * SY_POINTS)
    for _ in range(_ROUNDS):  # driver-loop: over the search's rounds
        prep_program_stage(prog.program, SY_CANDS, SY_POINTS, state, SY_POINTS, cand)
        _correlations(prog, dist, w, cand, SY_POINTS, val, -1)
        prep_program_stage(prog.program, SY_STEP, 1, val, cand, SY_POINTS, state, 0)
    var ran = _run(prog, owners)
    var fields = _named_field(String("shape"))
    var scalar = List[Int]()
    _copy_words(fields.alloc(0, scalar), ran.address(), state + 4, 2)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- lmoment, expectile


def _lmoment(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.lmoment: the orders asked for (None: 1 to 4) along the axis, a list of orders as the answer's first axis."""
    var text = String("ValueError: `order` must be a scalar or a non-empty array of positive integers.")
    var orders = List[Int]()
    if q[unsafe_offset=_Q_ORDER_FORM] == 0:
        orders = [1, 2, 3, 4]
    elif q[unsafe_offset=_Q_ORDER_FORM] == 1:
        orders.append(q[unsafe_offset=_Q_N])
    else:
        for v in fn_numbers(a[unsafe_offset=_A_LIST], q[unsafe_offset=_Q_LIST_COUNT]):  # small-loop(the orders asked for)
            var k = Int(v)
            if Float64(k) != v:
                raise Error(text)
            orders.append(k)
    if len(orders) == 0:
        raise Error(text)
    var most = 0
    for k in orders:  # small-loop(the orders asked for)
        if k <= 0:
            raise Error(text)
        most = max(most, k)
    if most > _MOST_ORDER:
        raise Error("ValueError: lmoment: orders above " + String(_MOST_ORDER) + " are not served: got " + String(most)
                    + " (the coefficients alternate and grow as 6**order, so no digit of a float64 answer is left there)")
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var shape = List[Int]()
    if q[unsafe_offset=_Q_ORDER_FORM] != 1:
        shape.append(len(orders))
    for e in _answer_shape(q, pl):  # small-loop(the answer's axes)
        shape.append(e)
    var fields = _one_field(FN_F64)
    var dst = fields.alloc(0, shape)
    var total = len(orders) * pl.d
    if pl.n == 0 or pl.d == 0:
        _fill(dst, total, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address]
    var x = _lines64(prog, enc_input(prog, 2 * xa.count(), 0), xa.dims, pl)
    var r = _ranges(prog, x, pl.n, pl.d, SYK_PLAIN)
    var y = x if q[unsafe_offset=_Q_FLAG] != 0 else sorted_lines64(prog, x, pl.n, pl.d)
    var nb = _blocks_of(pl.n)
    var rec = prog.work(2 * most * pl.d * nb)
    prep_program_stage(prog.program, SY_LMOMENT_SUM, pl.d * nb, y, pl.n, nb, most, r.at, rec)
    var o = prog.alloc(2 * total)
    prep_program_stage(prog.program, SY_LMOMENT, total, rec, nb, most, r.at, prog.put_ints(orders), len(orders), q[unsafe_offset=_Q_STANDARDIZE],
                       1 if policy == _NP_OMIT else 0, o, pl.d)
    var ran = _run(prog, owners)
    _no_raise(ran.address(), policy, r.nans)
    _copy_words(dst, ran.address(), o, 2 * total)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _expectile(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.expectile along an axis."""
    if not (f[unsafe_offset=_F_ALPHA] >= 0.0 and f[unsafe_offset=_F_ALPHA] <= 1.0):
        raise Error("ValueError: The expectile level alpha must be in the range [0, 1].")
    var xa = _first_array(a, q)
    var wa = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, wa.dims) if wa.given() else _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var fields = _one_field(FN_F64)
    var dst = fields.alloc(0, _answer_shape(q, pl))
    # at alpha 0 and 1 the root of SciPy's equation is the least and the largest value: the range's words, no iteration (whose
    # weights are all 0 at the largest value; lane w817)
    var ending = f[unsafe_offset=_F_ALPHA] == 0.0 or f[unsafe_offset=_F_ALPHA] == 1.0
    var passes = 0 if ending else _PASSES
    while True:  # driver-loop: over the runs, each with four times the last one's rounds
        var prog = EncProgram(xprep_r3("work"))
        var owners: List[Int] = [xa.address]
        var x = _lines64(prog, enc_input(prog, 2 * xa.count(), 0), xa.dims, pl)
        var weights = -1
        if wa.given():
            owners.append(wa.address)
            weights = _lines64(prog, enc_input(prog, 2 * wa.count(), 1), wa.dims, pl)
        var r = _ranges(prog, x, pl.n, pl.d, SYK_PLAIN)
        var state = prog.alloc(4 * pl.d)
        prep_program_stage(prog.program, SY_START, pl.d, r.at, state, 0)
        var nb = _blocks_of(pl.n)
        var rec = prog.work(8 * pl.d * nb)
        var open = prog.work(pl.d)
        var level: List[D64] = [dw(f[unsafe_offset=_F_ALPHA])]
        var alpha = _words(prog, level)
        for _ in range(passes):  # driver-loop: over the iteration's rounds
            prep_program_stage(prog.program, SY_EXPECTILE_SUM, pl.d * nb, x, weights, pl.n, state, rec, nb,
                               1 if policy == _NP_OMIT else 0)
            prep_program_stage(prog.program, SY_EXPECTILE_STEP, pl.d, rec, nb, alpha, state, open)
        var left = _fsum_tree(prog, open, pl.d)
        var ran = _run(prog, owners)
        var arena = ran.address()
        _no_raise(arena, policy, r.nans)
        if ending:
            var end = 0 if f[unsafe_offset=_F_ALPHA] == 0.0 else 2
            for c in range(pl.d):  # driver-loop: over the answers (a word pair each)
                var line = r.at + 2 * SY_REC * c
                var nans = _int_word(arena, line + 8)
                if _int_word(arena, line + 6) == 0 or (nans != 0 and policy != _NP_OMIT):
                    _fill(dst + 8 * c, 1, _nan64())
                else:
                    _copy_words(dst + 8 * c, arena, line + end, 2)
            _ = ran^  # read above
            _ = len(owners)  # the caller's words, alive past the run
            break
        if _w32(arena, left) == 0.0 or passes >= _MOST_PASSES:
            for c in range(pl.d):  # driver-loop: over the answers (a word pair each)
                _copy_words(dst + 8 * c, arena, state + 4 * c, 2)
            _ = ran^  # read above
            _ = len(owners)  # the caller's words, alive past the run
            break
        passes *= 4
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- obrientransform, sigmaclip


def obrien_stages(mut prog: EncProgram, x: Int, n: Int, dst: Int) -> Int:
    """O'Brien's transform of one sample of n values, its NaNs left out, into the words at `dst`; the host word that counts whether it
    holds a NaN. (Lane w1241: `_obrien`'s stages of one sample, named: x_prep/stats_masked_entry.mojo stages them too.)"""
    var r = _ranges(prog, x, n, 1, SYK_PLAIN)
    var mean = prog.work(2)
    prep_program_stage(prog.program, SY_MEAN, 1, r.at, mean)
    var nb = _blocks_of(n)
    var rec = prog.work(2 * nb)
    prep_program_stage(prog.program, SY_SPREAD_SUM, nb, x, n, mean, rec)
    var spread = prog.work(2)
    prep_program_stage(prog.program, SY_SPREAD, 1, rec, nb, spread)
    prep_program_stage(prog.program, SY_OBRIEN, n, x, r.at, mean, spread, dst)
    return r.nans


def _obrien(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.obrientransform: each sample's values transformed, in its own shape."""
    var k = _sample_count(a)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var names = List[String]()
    var dtypes = List[Int]()
    var fields = FnResult(names^, dtypes^)
    if k == 0:
        _mint(result, fields)
        return
    var samples = _samples_of(a, q, k, False, FN_F64)
    var prog = EncProgram(xprep_r3("work"))
    var owners = samples.addrs.copy()
    var outs = List[Int]()
    var nans = List[Int]()
    for j in range(k):  # driver-loop: over the samples (the call's arrays)
        var n = _count(samples.dims[j])
        var o = prog.alloc(2 * n)
        outs.append(o)
        if n == 0:
            nans.append(-1)
            continue
        nans.append(obrien_stages(prog, enc_input(prog, 2 * n, j), n, o))
    var ran = _run(prog, owners)
    for j in range(k):  # driver-loop: over the samples
        var n = _count(samples.dims[j])
        var dst = fields.alloc(fields.named("transformed_" + String(j), FN_F64), samples.dims[j])
        if n == 0:
            continue
        _no_raise(ran.address(), policy, nans[j])
        if policy != _NP_OMIT and _w32(ran.address(), nans[j]) != 0.0:
            _fill(dst, n, _nan64())  # (a NaN mean)
        else:
            _copy_words(dst, ran.address(), outs[j], 2 * n)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _sigmaclip(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.sigmaclip: the values the last limits keep, in their order, and those limits."""
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var names: List[String] = [String("clipped"), String("lower"), String("upper")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    var passes = _PASSES
    while True:  # driver-loop: over the runs, each with four times the last one's rounds
        var prog = EncProgram(xprep_r3("work"))
        var owners = List[Int]()
        var n = 0
        var x = _flat(a, q, prog, owners, n)
        var empty = n == 0
        var arena = 0
        var state = 0
        var o = 0
        var total = 0
        var nans = 0
        if not empty:
            var r = _ranges(prog, x, n, 1, SYK_PLAIN)
            nans = r.nans
            state = prog.alloc(2 * SY_CLIP)
            prep_program_stage(prog.program, SY_START, 1, r.at, state, 1)
            var nb = _blocks_of(n)
            var rec = prog.work(6 * nb)
            var limits: List[D64] = [dw(f[unsafe_offset=_F_FROM]), dw(f[unsafe_offset=_F_TO])]
            var par = _words(prog, limits)
            for _ in range(passes):  # driver-loop: over the clipping's rounds
                prep_program_stage(prog.program, SY_CLIP_SUM, nb, x, n, state, rec)
                prep_program_stage(prog.program, SY_CLIP_STEP, 1, rec, nb, par, state)
            var flags = prog.work(n)
            prep_program_stage(prog.program, SY_CLIP_FLAG, n, x, state, flags)
            var scan = _int_scan(prog, flags, n)
            total = Int(scan[1])
            o = prog.alloc(2 * n)
            prep_program_stage(prog.program, SY_CLIP_TAKE, n, x, flags, Int(scan[0]), o)
        if empty:
            var none: List[Int] = [0]
            _ = fields.alloc(0, none)
            _fill(fields.alloc(1, scalar), 1, _nan64())
            _fill(fields.alloc(2, scalar), 1, _nan64())
            break
        var ran = _run(prog, owners)
        arena = ran.address()
        _no_raise(arena, policy, nans)
        if policy != _NP_OMIT and _w32(arena, nans) != 0.0:
            var none: List[Int] = [0]
            _ = fields.alloc(0, none)
            _fill(fields.alloc(1, scalar), 1, _nan64())
            _fill(fields.alloc(2, scalar), 1, _nan64())
            break
        if _int_word(arena, state + 12) != 0 or passes >= _MOST_PASSES:
            var kept: List[Int] = [_int_word(arena, total)]
            _copy_words(fields.alloc(0, kept), arena, o, 2 * kept[0])
            _copy_words(fields.alloc(1, scalar), arena, state + 4, 2)
            _copy_words(fields.alloc(2, scalar), arena, state + 6, 2)
            _ = ran^  # read above
            _ = len(owners)  # the caller's words, alive past the run
            break
        passes *= 4
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- bayes_mvs (lane w808)


@fieldwise_init
struct _Moments(Copyable, Movable):
    """A sample's size, mean and sum of the squares about it (NaN for one that holds a NaN)."""
    var n: Int
    var centre: D64
    var square: D64


def _moments_of(a: FnIntPtr, q: FnIntPtr) raises -> _Moments:
    """The two sums of a sample that bayes_mvs and mvsdist read."""
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var n = 0
    var x = _flat(a, q, prog, owners, n)
    if n < 2:
        raise Error("ValueError: Need at least 2 data-points.")
    var r = _ranges(prog, x, n, 1, SYK_PLAIN)
    var mean = prog.alloc(2)
    prep_program_stage(prog.program, SY_MEAN, 1, r.at, mean)
    var nb = _blocks_of(n)
    var rec = prog.work(2 * nb)
    prep_program_stage(prog.program, SY_SPREAD_SUM, nb, x, n, mean, rec)
    var spread = prog.alloc(2)
    prep_program_stage(prog.program, SY_SPREAD, 1, rec, nb, spread)
    var ran = _run(prog, owners)
    var arena = ran.address()
    var centre = _read_d(arena, mean)
    var square = _read_d(arena, spread)
    if _w32(arena, r.nans) != 0.0:
        centre = D64_NAN
        square = D64_NAN
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return _Moments(n, centre, square)


def _bayes_mvs(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.bayes_mvs: under Jeffrey's prior the mean is Student's t law with n - 1 degrees of freedom about the sample's mean,
    the variance n C / 2 over a gamma variable of (n - 1) / 2 (C the mean square about the mean) and the standard deviation its root; each one's
    mean and the interval that holds `alpha` of it, equal tails outside. SciPy puts normal laws in their place above 1,000
    values; these are the laws themselves at every n. Each answer is SciPy's (statistic, minmax), a pair whose second item is a
    pair (core/result_array.mojo THE NESTING OF A DOTTED RESULT)."""
    var alpha = f[unsafe_offset=_F_ALPHA]
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: 0 < alpha < 1 is required, but alpha=" + String(alpha) + " was given.")
    var sample = _moments_of(a, q)
    var n = sample.n
    var centre = sample.centre
    var square = sample.square
    # four quantiles of three scalars' laws, once a call
    var df = dfrom_int(n - 1)
    var shape = dmul(D64_HALF, df)
    var half = dmul(D64_HALF, square)  # n C / 2
    var tail = dmul(D64_HALF, dsub(D64_ONE, dw(alpha)))
    var wide = dmul(dneg(d_stdtrit(df, tail)), dsqrt(ddiv(square, dmul(dfrom_int(n), df))))
    var low = ddiv(half, d_gammainccinv(shape, tail))
    var high = ddiv(half, d_gammaincinv(shape, tail))
    var spread_mean = ddiv(half, dsub(shape, D64_ONE)) if n > 3 else D64_INF
    var root_mean = D64_INF
    if n > 2:
        # Gamma(shape - 1/2) / Gamma(shape) without the two large logarithms of a long sample
        root_mean = dmul(dexp(dneg(d_log_gamma_ratio(dsub(shape, D64_HALF), D64_HALF))), dsqrt(half))
    if disnan(square):
        spread_mean = D64_NAN
        root_mean = D64_NAN
    var words: List[D64] = [centre if n > 2 or disnan(centre) else D64_INF, dsub(centre, wide), dadd(centre, wide), spread_mean, low,
                            high, root_mean, dsqrt(low), dsqrt(high)]
    var names: List[String] = [String("mean"), String("variance"), String("std_dev")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var nesting = ResultNesting()
    var scalar = List[Int]()
    var pair: List[Int] = [2]
    for k in range(3):  # small-loop(the three answers)
        var name = fields.names[k].copy()
        _fill(fields.alloc(fields.named(name + ".0", FN_F64), scalar), 1, dv(words[3 * k]))
        var ends = fields.alloc(fields.named(name + ".1", FN_F64), pair)
        _fill(ends, 1, dv(words[3 * k + 1]))
        _fill(ends + 8, 1, dv(words[3 * k + 2]))
        nesting.as_tuple(name + ".1", 2)
        nesting.as_tuple(name, 2)
    var forms = nesting.fields()
    for k in range(len(forms)):  # small-loop(the three nesting fields)
        fields.fields.append(forms[k].copy())
    _mint(result, fields)


def _mvsdist(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.mvsdist: the parameters of the three laws `_bayes_mvs` reads: stats.t's (df, loc, scale) of the mean, stats.invgamma's
    (a, loc, scale) of the variance, stats.gengamma's (a, c, loc, scale) of the standard deviation."""
    var sample = _moments_of(a, q)
    var df = dfrom_int(sample.n - 1)
    var shape = dmul(D64_HALF, df)
    var half = dmul(D64_HALF, sample.square)
    var laws: List[List[D64]] = [
        [df, sample.centre, dsqrt(ddiv(sample.square, dmul(dfrom_int(sample.n), df)))], [shape, D64_ZERO, half],
        [shape, dneg(D64_TWO), D64_ZERO, dsqrt(half)],
    ]
    var names: List[String] = [String("mean"), String("variance"), String("std_dev")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    for k in range(3):  # small-loop(the three laws)
        var size: List[Int] = [len(laws[k])]
        var dst = fields.alloc(k, size)
        for j in range(len(laws[k])):  # small-loop(a law's parameters)
            _fill(dst + 8 * j, 1, dv(laws[k][j]))
    _mint(result, fields)


# ---------------------------------------------------------------- relative_risk, odds_ratio


def _interval_fields() -> FnResult:
    var names: List[String] = [String("low"), String("high")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    return FnResult(names^, dtypes^)


def _interval(low: Float64, high: Float64, result: Int) raises:
    var fields = _interval_fields()
    var scalar = List[Int]()
    _fill(fields.alloc(0, scalar), 1, low)
    _fill(fields.alloc(1, scalar), 1, high)
    _mint(result, fields)


def _risk(cases: Int, total: Int, others: Int, whole: Int) -> Float64:
    """The ratio of the two shares; NaN for 0 / 0, inf for a control share of 0."""
    if others == 0:
        return _nan64() if cases == 0 else dv(D64_INF)
    return (Float64(cases) / Float64(total)) / (Float64(others) / Float64(whole))


def _relative_risk(q: FnIntPtr, result: Int) raises:
    """scipy.stats.contingency.relative_risk."""
    var counts: List[Int] = [q[unsafe_offset=9], q[unsafe_offset=10], q[unsafe_offset=11], q[unsafe_offset=12]]
    var names: List[String] = [String("exposed_cases"), String("exposed_total"), String("control_cases"), String("control_total")]
    for k in range(4):  # small-loop(the four counts)
        var least = k % 2
        if counts[k] < least:
            raise Error("ValueError: " + names[k] + " must not be less than " + String(least) + ", but got " + String(counts[k]))
    if counts[0] > counts[1]:
        raise Error("ValueError: exposed_cases must not exceed exposed_total.")
    if counts[2] > counts[3]:
        raise Error("ValueError: control_cases must not exceed control_total.")
    var one: List[String] = [String("relative_risk")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(one^, dtypes^)
    var scalar = List[Int]()
    _fill(fields.alloc(0, scalar), 1, _risk(counts[0], counts[1], counts[2], counts[3]))
    for k in range(4):  # small-loop(the four counts)
        fields.fields.append(field_i64(names[k].copy(), counts[k]))
    _mint(result, fields)


def _level(f: FnF64Ptr) raises -> Float64:
    if not (f[unsafe_offset=_F_LEVEL] >= 0.0 and f[unsafe_offset=_F_LEVEL] <= 1.0):
        raise Error("ValueError: confidence_level must be in the interval [0, 1].")
    return f[unsafe_offset=_F_LEVEL]


def _relative_risk_interval(slots: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """RelativeRiskResult.confidence_interval: Katz' interval of the logarithm (the four counts, one array each)."""
    var level = _level(f)
    var counts = List[Int]()
    for k in range(4):  # small-loop(the four counts)
        var one = fn_numbers(slots[unsafe_offset=k], 1)
        counts.append(Int(one[0]) if len(one) > 0 else 0)
    var a = counts[0]
    var b = counts[2]
    if a == 0 or b == 0:
        _interval(0.0 if b != 0 else _nan64(), dv(D64_INF) if a != 0 else _nan64(), result)
        return
    var ratio = dw(_risk(a, counts[1], b, counts[3]))
    var square = 1.0 / Float64(a) - 1.0 / Float64(counts[1]) + 1.0 / Float64(b) - 1.0 / Float64(counts[3])
    var delta = dmul(sd_ndtri(dw(1.0 - (1.0 - level) / 2.0)), dsqrt(dw(square)))
    _interval(dv(dmul(ratio, dexp(dneg(delta)))), dv(dmul(ratio, dexp(delta))), result)


@fieldwise_init
struct _Table(Copyable, Movable):
    """A 2 x 2 table of counts: its cells, its total, its first row's and its first column's sum."""
    var a: Int
    var b: Int
    var c: Int
    var d: Int

    def total(self) -> Int:
        return self.a + self.b + self.c + self.d

    def row(self) -> Int:
        return self.a + self.b

    def column(self) -> Int:
        return self.a + self.c

    def empty_line(self) -> Bool:
        return self.row() == 0 or self.column() == 0 or self.c + self.d == 0 or self.b + self.d == 0

    def ratio(self) -> Float64:
        """The sample odds ratio."""
        if self.b > 0 and self.c > 0:
            return Float64(self.a) * Float64(self.d) / (Float64(self.b) * Float64(self.c))
        return _nan64() if self.a == 0 or self.d == 0 else dv(D64_INF)


def _table_of(a: FnIntPtr, q: FnIntPtr) raises -> _Table:
    var ta = _first_array(a, q)
    if len(ta.dims) != 2 or ta.dims[0] != 2 or ta.dims[1] != 2:
        raise Error("ValueError: Invalid shape " + fn_shape_text(ta.dims) + ". The input `table` must be of shape (2, 2).")
    var v = fn_numbers(ta.address, 4)
    var cells = List[Int]()
    for x in v:  # small-loop(the four cells)
        if not (x - x == 0.0) or Float64(Int(x)) != x:
            raise Error("ValueError: `table` must be an array of integers")
        if x < 0.0:
            raise Error("ValueError: All values in `table` must be nonnegative.")
        cells.append(Int(x))
    return _Table(cells[0], cells[1], cells[2], cells[3])


def _solved(goals: List[List[D64]]) raises -> List[Float64]:
    """The odds of Fisher's noncentral law for each row of six words (x_prep/stats_transforms.mojo SY_ODDS)."""
    var words = List[D64]()
    for row in goals:  # small-loop(at most two solutions)
        for v in row:  # small-loop(the row's words)
            words.append(v)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var o = prog.alloc(2 * len(goals))
    prep_program_stage(prog.program, SY_ODDS, len(goals), _words(prog, words), o)
    var ran = _run(prog, owners)
    var found = List[Float64]()
    for k in range(len(goals)):  # small-loop(at most two solutions)
        found.append(dv(_read_d(ran.address(), o + 2 * k)))
    _ = ran^  # read above
    return found^


def _goal(which: Int, value: D64, k: Int, t: _Table) -> List[D64]:
    return [dw(Float64(which)), value, dw(Float64(k)), dw(Float64(t.total())), dw(Float64(t.row())), dw(Float64(t.column()))]


def _odds_ratio(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.contingency.odds_ratio (method 0 'conditional', 1 'sample')."""
    var t = _table_of(a, q)
    var statistic = _nan64()
    if not t.empty_line():
        if q[unsafe_offset=_Q_METHOD] == 1:
            statistic = t.ratio()
        else:
            var low = max(0, t.column() - (t.c + t.d))
            var high = min(t.row(), t.column())
            if t.a == low:
                statistic = 0.0
            elif t.a == high:
                statistic = dv(D64_INF)
            else:
                var goals: List[List[D64]] = [_goal(0, dw(Float64(t.a)), 0, t)]
                statistic = _solved(goals)[0]
    var names: List[String] = [String("statistic"), String("table")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    _fill(fields.alloc(0, scalar), 1, statistic)
    var square: List[Int] = [2, 2]
    var kept = fields.alloc(1, square)
    var cells: List[Int] = [t.a, t.b, t.c, t.d]
    for k in range(4):  # small-loop(the four cells)
        _fill(kept + 8 * k, 1, Float64(cells[k]))
    _mint(result, fields)


def _odds_interval(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """OddsRatioResult.confidence_interval: the exact conditional interval, or the normal one of the sample's logarithm."""
    var level = _level(f)
    var t = _table_of(a, q)
    var alt = q[unsafe_offset=_Q_ALT]
    if t.empty_line():
        _interval(0.0, dv(D64_INF), result)
        return
    var share = 0.5 * (1.0 - level) if alt == 0 else 1.0 - level
    if q[unsafe_offset=_Q_METHOD] == 1:
        var log_ratio = dlog(dw(t.ratio()))
        var square = 1.0 / Float64(t.a) + 1.0 / Float64(t.b) + 1.0 / Float64(t.c) + 1.0 / Float64(t.d)
        var reach = dmul(sd_ndtri(dw(1.0 - share)), dsqrt(dw(square)))
        _interval(0.0 if alt == 1 else dv(dexp(dsub(log_ratio, reach))),
                  dv(D64_INF) if alt == 2 else dv(dexp(dadd(log_ratio, reach))), result)
        return
    var low = 0.0
    var high = dv(D64_INF)
    var goals = List[List[D64]]()
    var lower = alt != 1 and t.a > 0 and t.d > 0
    var upper = alt != 2 and not (t.ratio() == high)
    if lower:
        goals.append(_goal(1, dw(share), t.a - 1, t))
    if upper:
        goals.append(_goal(2, dw(share), t.a, t))
    if len(goals) > 0:
        var found = _solved(goals)
        if lower:
            low = found[0]
        if upper:
            high = found[len(found) - 1]
    _interval(low, high, result)


# ---------------------------------------------------------------- poisson_means_test, logrank


def _poisson_means(q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.poisson_means_test (the E-test): the masses of the pairs of counts at least as extreme as the sample's."""
    var k1 = q[unsafe_offset=9]
    var k2 = q[unsafe_offset=10]
    var n1 = f[unsafe_offset=0]
    var n2 = f[unsafe_offset=1]
    var diff = f[unsafe_offset=2]
    if k1 < 0 or k2 < 0:
        raise Error("ValueError: `k1` and `k2` must be greater than or equal to 0.")
    if not (n1 > 0.0 and n2 > 0.0):
        raise Error("ValueError: `n1` and `n2` must be greater than 0.")
    if not (diff >= 0.0):
        raise Error("ValueError: diff must be greater than or equal to 0.")
    var fields = _two_fields()
    var scalar = List[Int]()
    var rate = Float64(k1 + k2) / (n1 + n2) - diff * n1 / (n1 + n2)
    if rate <= 0.0:
        _fill(fields.alloc(0, scalar), 1, 0.0)
        _fill(fields.alloc(1, scalar), 1, 1.0)
        _mint(result, fields)
        return
    var one = Float64(k1)
    var two = Float64(k2)
    var statistic = ddiv(dw(one / n1 - two / n2 - diff), dsqrt(dw(one / (n1 * n1) + two / (n2 * n2))))
    var means: List[D64] = [dw(n1 * (rate + diff)), dw(n2 * rate)]
    var lows = List[D64]()
    var counts = List[Int]()
    for mean in means:  # small-loop(the two counts)
        var low = disc_quantile[DISC_POISSON](dw(1.0e-10), mean, D64_ZERO, D64_ZERO)
        var high = disc_quantile[DISC_POISSON](dw(1.0 - 1.0e-16), mean, D64_ZERO, D64_ZERO)
        lows.append(low)
        counts.append(Int(dv(high) - dv(low)) + 1)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var meanw = _words(prog, means)
    var loww = _words(prog, lows)
    var par: List[D64] = [dw(n1), dw(n2), dw(diff), statistic, lows[0], lows[1]]
    var parw = _words(prog, par)
    var first = prog.work(2 * counts[0])
    prep_program_stage(prog.program, SY_POISSON, counts[0], meanw, loww, first)
    var second = prog.work(2 * counts[1])
    prep_program_stage(prog.program, SY_POISSON, counts[1], meanw + 2, loww + 2, second)
    var rows = prog.work(2 * counts[1])
    prep_program_stage(prog.program, SY_ETEST, counts[1], parw, first, second, counts[0], q[unsafe_offset=_Q_ALT], rows)
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SY_SPREAD, 1, rows, counts[1], o)
    var ran = _run(prog, owners)
    _fill(fields.alloc(0, scalar), 1, dv(statistic))
    _copy_words(fields.alloc(1, scalar), ran.address(), o, 2)
    _ = ran^  # read above
    _mint(result, fields)


@fieldwise_init
struct _Survival(ImplicitlyCopyable, Movable):
    """A sample of a censored log-rank test: its times and its deaths sorted (x_prep/stats_logrank.mojo A SAMPLE), how many, and the
    summed flags of its NaNs and of its rows that are neither known nor right-censored (-1 for a plain sample, whose range is at
    `range`)."""
    var times: Int
    var deaths: Int
    var n: Int
    var nans: Int
    var others: Int
    var range: Int


def _all_finite(arena: Int, range: Int, name: String) raises:
    """SciPy's refusal of an infinite time, read off a sample's range (`_ranges`)."""
    if deq(_read_d(arena, range), D64_NEG_INF) or deq(_read_d(arena, range + 2), D64_INF):
        raise Error("ValueError: `" + name + "` must contain only finite values.")


def _survival(mut prog: EncProgram, dims: List[Int], owner: Int) raises -> _Survival:
    """A sample given as CensoredData's rows (n, 2), or as n known times."""
    var n = dims[0]
    if len(dims) == 1:
        var x = enc_input(prog, 2 * n, owner)
        var line = sorted_lines64(prog, x, n, 1)
        var r = _ranges(prog, x, n, 1, SYK_PLAIN)
        return _Survival(line, line, n, r.nans, -1, r.at)
    var rows = enc_input(prog, 4 * n, owner)
    var times = prog.work(2 * n)
    var deaths = prog.work(2 * n)
    var nans = prog.work(n)
    var others = prog.work(n)
    prep_program_stage(prog.program, SN_LOGRANK + LR_ROWS, n, rows, times, deaths, nans, others)
    return _Survival(sorted_lines64(prog, times, n, 1), sorted_lines64(prog, deaths, n, 1), n, _fsum_tree(prog, nans, n),
                     _fsum_tree(prog, others, n), -1)


def _logrank_censored(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.logrank where x or y is a CensoredData (lane w816): right-censored times leave the subjects at risk without a death of
    their own."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    for which in range(2):  # small-loop(the two samples)
        var dims = xa.dims.copy() if which == 0 else ya.dims.copy()
        if len(dims) != 1 and not (len(dims) == 2 and dims[1] == 2):
            raise Error("ValueError: `" + String("x" if which == 0 else "y") + "` must be a one-dimensional sequence, or the rows "
                        + "(low, high) of a CensoredData.")
    var fields = _two_fields()
    var scalar = List[Int]()
    if xa.count() == 0 or ya.count() == 0:
        _fill(fields.alloc(0, scalar), 1, _nan64())
        _fill(fields.alloc(1, scalar), 1, _nan64())
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address, ya.address]
    var x = _survival(prog, xa.dims, 0)
    var y = _survival(prog, ya.dims, 1)
    var nb = _blocks_of(x.n + y.n)
    var rec = prog.work(4 * nb)
    prep_program_stage(prog.program, SN_LOGRANK + LR_SUM, nb, x.times, x.n, y.times, y.n, x.deaths, y.deaths, rec)
    var o = prog.alloc(4)
    # (the sums hold the deaths seen in x already: none is added here)
    prep_program_stage(prog.program, SY_LOGRANK, 1, rec, nb, 0, q[unsafe_offset=_Q_ALT], o, o + 2)
    var ran = _run(prog, owners)
    var arena = ran.address()
    if _w32(arena, x.nans) != 0.0 or _w32(arena, y.nans) != 0.0:
        raise Error("ValueError: `" + String("x" if _w32(arena, x.nans) != 0.0 else "y") + "` must not contain nan.")
    if (x.others >= 0 and _w32(arena, x.others) != 0.0) or (y.others >= 0 and _w32(arena, y.others) != 0.0):
        raise Error("NotImplementedError: Currently, only uncensored and right-censored data is supported.")
    if x.range >= 0:
        _all_finite(arena, x.range, "x")
    if y.range >= 0:
        _all_finite(arena, y.range, "y")
    _copy_words(fields.alloc(0, scalar), arena, o, 2)
    _copy_words(fields.alloc(1, scalar), arena, o + 2, 2)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _logrank(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.logrank of two samples without censored values (with them: `_logrank_censored`)."""
    if q[unsafe_offset=_Q_FLAG] != 0:
        _logrank_censored(a, q, result)
        return
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    if len(xa.dims) != 1 or len(ya.dims) != 1:
        raise Error("ValueError: `" + String("x" if len(xa.dims) != 1 else "y") + "` must be a one-dimensional sequence.")
    var nx = xa.count()
    var ny = ya.count()
    var fields = _two_fields()
    var scalar = List[Int]()
    if nx == 0 or ny == 0:
        _fill(fields.alloc(0, scalar), 1, _nan64())
        _fill(fields.alloc(1, scalar), 1, _nan64())
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address, ya.address]
    var x = enc_input(prog, 2 * nx, 0)
    var y = enc_input(prog, 2 * ny, 1)
    var rx = _ranges(prog, x, nx, 1, SYK_PLAIN)
    var ry = _ranges(prog, y, ny, 1, SYK_PLAIN)
    var nb = _blocks_of(nx + ny)
    var rec = prog.work(4 * nb)
    prep_program_stage(prog.program, SY_LOGRANK_SUM, nb, sorted_lines64(prog, x, nx, 1), nx, sorted_lines64(prog, y, ny, 1), ny, rec)
    var o = prog.alloc(4)
    prep_program_stage(prog.program, SY_LOGRANK, 1, rec, nb, nx, q[unsafe_offset=_Q_ALT], o, o + 2)
    var ran = _run(prog, owners)
    var arena = ran.address()
    if _w32(arena, rx.nans) != 0.0 or _w32(arena, ry.nans) != 0.0:
        raise Error("ValueError: `" + String("x" if _w32(arena, rx.nans) != 0.0 else "y") + "` must not contain nan.")
    _all_finite(arena, rx.at, "x")
    _all_finite(arena, ry.at, "y")
    _copy_words(fields.alloc(0, scalar), arena, o, 2)
    _copy_words(fields.alloc(1, scalar), arena, o + 2, 2)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_transforms_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.transforms.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SY_FN_ADDRESSES or np != SY_FN_INTS or nf != SY_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats transforms entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var a = r.a
        var q = r.q
        var f = r.f
        if operation == 0:
            _transform(SYK_BOXCOX, a, q, f, result)
        elif operation == 1:
            _likelihood(SYK_BOXCOX, a, q, f, result)
        elif operation == 2:
            _normmax(SYK_BOXCOX, a, q, f, result)
        elif operation == 3:
            _normplot(SYK_BOXCOX, a, q, f, result)
        elif operation == 4:
            _transform(SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 5:
            _likelihood(SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 6:
            _normmax(SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 7:
            _normplot(SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 8:
            _probplot(a, q, result)
        elif operation == 9 or operation == 10:
            _ppcc(operation == 10, a, q, f, result)
        elif operation == 11:
            _lmoment(a, q, result)
        elif operation == 12:
            _expectile(a, q, f, result)
        elif operation == 13:
            _obrien(a, q, result)
        elif operation == 14:
            _sigmaclip(a, q, f, result)
        elif operation == 15:
            _relative_risk(q, result)
        elif operation == 16:
            _relative_risk_interval(a, f, result)
        elif operation == 17:
            _odds_ratio(a, q, result)
        elif operation == 18:
            _odds_interval(a, q, f, result)
        elif operation == 19:
            _poisson_means(q, f, result)
        elif operation == 20:
            _logrank(a, q, result)
        elif operation == 21:
            _bayes_mvs(a, q, f, result)
        elif operation == 22:
            _mvsdist(a, q, result)
        else:
            raise Error("RuntimeError: unknown stats transforms function " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

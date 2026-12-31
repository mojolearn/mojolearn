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
    33 order's form, 34 .. 37 the dtype words of the arrays at addresses 0 .. 3 (x_prep/stats_lent.mojo: an array on the device is
    read there and the answers stay there)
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
    D64, D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, dlt, dmul, dsqrt, dv, dw,
)
from core.discrete_d64 import DISC_POISSON, disc_quantile
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64, field_i64, fn_numbers, fn_shape_text
from core.special_d64 import sd_ndtri
from core.special_dist_d64 import sx_boxcox
from core.special_tails_entry import cont_shape_count
from core.prep_stage_words import FI_BASE
from core.tails_d64 import d_chdtri
from x_prep.axis_plan import _count
from x_prep.stats_finish import FI_BAYES, FI_COUNTS, FI_GATE, FI_MIDDLE, FI_MVS, FI_NAN, FI_ODDS, FI_ODDS_GOAL, FI_RISK, FI_TAKE
from x_prep.stats_lent import StatsLent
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
comptime SY_FN_INTS = 38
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
#: the dtype words of the arrays at addresses 0 .. 3
comptime _Q_DTYPES = 34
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


def _transform_fields() -> FnResult:
    var names: List[String] = [String("transformed"), String("lmbda"), String("interval")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    return FnResult(names^, dtypes^)


def _transformed(mut lent: StatsLent, mut fields: FnResult, kind: Int, address: Int, dims: List[Int], lam: Float64,
                 ends: List[D64]) raises:
    """boxcox's or yeojohnson's answers at a lambda the entry chose in place of the search's: the transform, that lambda, and the
    interval's two `ends` where there are any."""
    var count = _count(dims)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [address]
    var x = enc_input(prog, 2 * count, 0)
    var o = prog.alloc(2 * count)
    var words: List[D64] = [dw(lam)]
    var lamw = _words(prog, words)
    prep_program_stage(prog.program, SY_POWER, count, x, kind, lamw, o)
    var scalar = List[Int]()
    lent.put(fields, 0, dims, o)
    lent.put(fields, 1, scalar, lamw)
    if len(ends) > 0:
        var pair: List[Int] = [2]
        lent.put(fields, 2, pair, _words(prog, ends))
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run


def _copied(mut prog: EncProgram, src: Int, count: Int, stride: Int, dst: Int):
    """`count` binary64 words, `stride` arena words apart, into the words at `dst`: an answer beside words the entry reads itself (those
    that stay on the device do not come home)."""
    prep_program_stage(prog.program, FI_BASE + FI_TAKE, count, src, stride, dst, -1, 1)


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


def _transform(mut lent: StatsLent, kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox and yeojohnson: the transform at lmbda, or at the lambda of the largest likelihood with that lambda, and
    boxcox's interval of `alpha`."""
    var xa = _first_array(a, q)
    var count = xa.count()
    var given = q[unsafe_offset=_Q_LMBDA_GIVEN] != 0
    var box = kind == SYK_BOXCOX
    var fields = _transform_fields()
    var scalar = List[Int]()
    var pair: List[Int] = [2]
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    if not given and box and len(xa.dims) != 1:
        raise Error("ValueError: Data must be 1-dimensional.")
    var want = not given and box and q[unsafe_offset=_Q_ALPHA_GIVEN] != 0
    if count == 0:
        _ = fields.alloc(0, xa.dims)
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
    lent.put(fields, 0, xa.dims, o)
    if not given:
        var o_lam = prog.alloc(2)
        _copied(prog, state + 4, 1, 2, o_lam)
        lent.put(fields, 1, scalar, o_lam)
        var o_ends = -1
        if want:
            o_ends = prog.alloc(4)
            prep_program_stage(prog.program, FI_BASE + FI_MIDDLE, 2, roots, 2 * SY_STATE, o_ends)
            lent.put(fields, 2, pair, o_ends)
        if policy != _NP_OMIT:
            # (a sample that holds a NaN has no lambda: every answer is NaN)
            prep_program_stage(prog.program, FI_BASE + FI_GATE, n, o, r.nans)
            prep_program_stage(prog.program, FI_BASE + FI_GATE, 1, o_lam, r.nans)
            if want:
                prep_program_stage(prog.program, FI_BASE + FI_GATE, 2, o_ends, r.nans)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    _no_raise(arena, policy, r.nans)
    if given:
        lent.land(ran)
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
    var known = not (nans and policy != _NP_OMIT)
    var found = dv(_read_d(arena, state + 4))
    var held = found
    if known:
        held = _constrained(lam, least, most, q, f, fields) if box else lam
    var ends = List[D64]()
    if want:
        for side in range(2):  # small-loop(the interval's two ends)
            var root = roots + 2 * SY_STATE * (1 - side)
            if known and held == held and _int_word(arena, root + 4) == 0:
                raise Error("RuntimeError: Could not find endpoint.")
            ends.append(dmul(D64_HALF, dadd(_read_d(arena, root), _read_d(arena, root + 2))))
    if known and held != found and held == held:
        # (the constraint, or a sample of zeros, chose another lambda: the answers are made at it)
        var chosen = _transform_fields()
        swap(chosen.notice_texts, fields.notice_texts)
        swap(chosen.notice_categories, fields.notice_categories)
        lent.again()
        _transformed(lent, chosen, kind, xa.address, xa.dims, held, ends)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, chosen)
        return
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _likelihood(mut lent: StatsLent, kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox_llf and yeojohnson_llf along an axis."""
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var fields = _one_field(FN_F64)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address]
    var x = _lines64(prog, enc_input(prog, 2 * xa.count(), 0), xa.dims, pl)
    var r = _ranges(prog, x, pl.n, pl.d, kind)
    var logs = prog.work(2 * pl.n * pl.d)
    prep_program_stage(prog.program, SY_LOGS, pl.n * pl.d, x, kind, logs)
    var words: List[D64] = [dw(f[unsafe_offset=_F_LMBDA])]
    var o = prog.alloc(2 * pl.d)
    _power_values(prog, _Power(logs, pl.n, r.at, -1, kind, 1 if policy == _NP_OMIT else 0), _words(prog, words), 1, o, pl.d)
    lent.put(fields, 0, _answer_shape(q, pl), o)
    var ran = lent.run(prog, owners, fields)
    _no_raise(ran.address(), policy, r.nans)
    lent.land(ran)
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


def _normmax(mut lent: StatsLent, kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.boxcox_normmax (0 'pearsonr', 1 'mle', 2 'all': both) and yeojohnson_normmax ('mle')."""
    var box = kind == SYK_BOXCOX
    var method = q[unsafe_offset=_Q_METHOD] if box else 1
    var fields = _named_field(String("maxlog"))
    var shape = List[Int]()
    if method == 2:
        shape.append(2)
    var parts = 2 if method == 2 else 1
    var ends = _brack(a, q, -2.0, 2.0)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var n = 0
    var x = _flat(a, q, prog, owners, n)
    if n == 0:
        _fill(fields.alloc(0, shape), parts, _nan64())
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
    var o = prog.alloc(2 * parts)
    for part in range(parts):  # small-loop(the two methods of 'all')
        _copied(prog, states[part] + 4, 1, 2, o + 2 * part)
    if policy != _NP_OMIT:
        prep_program_stage(prog.program, FI_BASE + FI_GATE, parts, o, r.nans)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    _no_raise(arena, policy, r.nans)
    if _w32(arena, r.nans) != 0.0 and policy != _NP_OMIT:
        lent.land(ran)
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
    var other = False
    var chosen = List[D64]()
    for part in range(parts):  # small-loop(the two methods of 'all')
        var found = dv(_read_d(arena, states[part] + 4))
        var lam = found
        if box:
            lam = _constrained(lam, least, most, q, f, fields)
        elif deq(least, D64_ZERO) and deq(most, D64_ZERO):
            lam = 1.0
        chosen.append(dw(lam))
        other = other or (lam != found and lam == lam)
    if other:
        # (the constraint, or a sample of zeros, chose another lambda than the search)
        var held = _named_field(String("maxlog"))
        swap(held.notice_texts, fields.notice_texts)
        swap(held.notice_categories, fields.notice_categories)
        lent.again()
        var words = EncProgram(xprep_r3("work"))
        lent.put(held, 0, shape, _words(words, chosen))
        var none = List[Int]()
        var run = lent.run(words, none, held)
        lent.land(run)
        _ = run^  # read above
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, held)
        return
    lent.land(ran)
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


def _normplot(mut lent: StatsLent, kind: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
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
    var shape: List[Int] = [points]
    lent.put(fields, 0, shape, o_l)
    lent.put(fields, 1, shape, o_r)
    var ran = lent.run(prog, owners, fields)
    if kind == SYK_BOXCOX:
        _check_boxcox(ran.address(), r, "ValueError: Data must be positive.")
    lent.land(ran)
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


def _probplot(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.probplot: the quantiles of Filliben's medians beside the sorted sample, and their least-squares line."""
    var n = _line_sample(a, q)
    var fit = q[unsafe_offset=_Q_FLAG] != 0
    var names: List[String] = [String("quantiles"), String("line")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var shape: List[Int] = [2, n]
    var three: List[Int] = [3]
    if n == 0:
        _ = fields.alloc(0, shape)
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
    lent.put(fields, 0, shape, o)
    if fit:
        lent.put(fields, 1, three, o_fit)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _ppcc(mut lent: StatsLent, plot: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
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
        var shape: List[Int] = [points]
        lent.put(fields, 0, shape, o_s)
        lent.put(fields, 1, shape, o_r)
        var ran = lent.run(prog, owners, fields)
        lent.land(ran)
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
    var fields = _named_field(String("shape"))
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, state + 4)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- lmoment, expectile


def _lmoment(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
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
    var total = len(orders) * pl.d
    if pl.n == 0 or pl.d == 0:
        _fill(fields.alloc(0, shape), total, _nan64())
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
    var ordersw = prog.put_ints(orders)
    prep_program_stage(prog.program, SY_LMOMENT, total, rec, nb, most, r.at, ordersw, len(orders), q[unsafe_offset=_Q_STANDARDIZE],
                       1 if policy == _NP_OMIT else 0, o, pl.d)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    _no_raise(ran.address(), policy, r.nans)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _expectile(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.expectile along an axis."""
    if not (f[unsafe_offset=_F_ALPHA] >= 0.0 and f[unsafe_offset=_F_ALPHA] <= 1.0):
        raise Error("ValueError: The expectile level alpha must be in the range [0, 1].")
    var xa = _first_array(a, q)
    var wa = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, wa.dims) if wa.given() else _single_plan(a, q, xa.dims)
    if _no_answer(q, pl, result):
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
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
        var o = prog.alloc(2 * pl.d)
        var left = -1
        if ending:
            var end = 0 if f[unsafe_offset=_F_ALPHA] == 0.0 else 2
            prep_program_stage(prog.program, FI_BASE + FI_TAKE, pl.d, r.at + end, 2 * SY_REC, o, r.at + 6, 1 if policy == _NP_OMIT else 0)
        else:
            left = _fsum_tree(prog, open, pl.d)
            _copied(prog, state, pl.d, 4, o)
        var fields = _one_field(FN_F64)
        lent.again()
        lent.put(fields, 0, _answer_shape(q, pl), o)
        var ran = lent.run(prog, owners, fields)
        var arena = ran.address()
        _no_raise(arena, policy, r.nans)
        var done = ending or _w32(arena, left) == 0.0 or passes >= _MOST_PASSES
        if done:
            lent.land(ran)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        if done:
            _mint(result, fields)
            return
        passes *= 4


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


def _obrien(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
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
    var nans = List[Int]()
    for j in range(k):  # driver-loop: over the samples (the call's arrays)
        var n = _count(samples.dims[j])
        var o = prog.alloc(2 * n)
        lent.put(fields, fields.named("transformed_" + String(j), FN_F64), samples.dims[j], o)
        if n == 0:
            continue
        var x = enc_input(prog, 2 * n, j)
        nans.append(obrien_stages(prog, x, n, o))
        if policy != _NP_OMIT:
            prep_program_stage(prog.program, FI_BASE + FI_GATE, n, o, nans[len(nans) - 1])  # (a NaN mean)
    var ran = lent.run(prog, owners, fields)
    for word in nans:  # driver-loop: over the samples
        _no_raise(ran.address(), policy, word)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _clipped_there(mut lent: StatsLent, mut fields: FnResult, handed: List[Int], state_words: Int, kept: Int) raises:
    """sigmaclip's answers in a call that was lent the data: the `kept` first words of the values the last program took, and its last
    limits, from the words it left on the device (x_prep/stats_lent.mojo `run_between`); `kept` -1: a sample that holds a NaN."""
    var prog = EncProgram(xprep_r3("work"))
    var scalar = List[Int]()
    var size: List[Int] = [max(kept, 0)]
    if kept < 0:
        var o = prog.alloc(4)
        prep_program_stage(prog.program, FI_BASE + FI_NAN, 2, o)
        lent.put(fields, 0, size, o)
        lent.put(fields, 1, scalar, o)
        lent.put(fields, 2, scalar, o + 2)
    else:
        var limits = enc_input(prog, state_words, 1)
        lent.put(fields, 0, size, enc_input(prog, 2 * kept, 0) if kept > 0 else limits)
        lent.put(fields, 1, scalar, limits + 4)
        lent.put(fields, 2, scalar, limits + 6)
    var ran = lent.run(prog, handed, fields)
    _ = ran^


def _sigmaclip(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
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
        var handed = List[Int]()
        var regions = List[Int]()
        var sizes = List[Int]()
        var ended = state + 12  # whether the clipping is done
        if lent.lends():
            ended = prog.alloc(2)  # (beside the state, which such a call leaves on the device)
            _copied(prog, state + 12, 1, 2, ended)
            regions = [o, state]
            sizes = [2 * n, 2 * SY_CLIP]
        var ran = lent.run_between(prog, owners, regions, sizes, handed)
        arena = ran.address()
        _no_raise(arena, policy, nans)
        if lent.lends():
            var bad = policy != _NP_OMIT and _w32(arena, nans) != 0.0
            if bad or _int_word(arena, ended) != 0 or passes >= _MOST_PASSES:
                _clipped_there(lent, fields, handed, 2 * SY_CLIP, -1 if bad else _int_word(arena, total))
                _ = ran^  # read above
                break
            passes *= 4
            _ = ran^  # read above
            continue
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
    """A sample's size, and the arena words of its mean and of its sum of the squares about it (NaN for one that holds a NaN)."""
    var n: Int
    var centre: Int
    var square: Int


def _moments_of(mut prog: EncProgram, mut owners: List[Int], a: FnIntPtr, q: FnIntPtr) raises -> _Moments:
    """The stages of the two sums of a sample that bayes_mvs and mvsdist read."""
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
    prep_program_stage(prog.program, FI_BASE + FI_GATE, 1, mean, r.nans)
    prep_program_stage(prog.program, FI_BASE + FI_GATE, 1, spread, r.nans)
    return _Moments(n, mean, spread)


def _bayes_mvs(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.bayes_mvs: under Jeffrey's prior the mean is Student's t law with n - 1 degrees of freedom about the sample's mean,
    the variance n C / 2 over a gamma variable of (n - 1) / 2 (C the mean square about the mean) and the standard deviation its root; each one's
    mean and the interval that holds `alpha` of it, equal tails outside. SciPy puts normal laws in their place above 1,000
    values; these are the laws themselves at every n. Each answer is SciPy's (statistic, minmax), a pair whose second item is a
    pair (core/result_array.mojo THE NESTING OF A DOTTED RESULT)."""
    var alpha = f[unsafe_offset=_F_ALPHA]
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: 0 < alpha < 1 is required, but alpha=" + String(alpha) + " was given.")
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var sample = _moments_of(prog, owners, a, q)
    var level: List[D64] = [dw(alpha)]
    var levelw = _words(prog, level)
    var o = prog.alloc(18)
    # (four quantiles of three laws: one unit, x_prep/stats_finish.mojo `fi_bayes_unit`)
    prep_program_stage(prog.program, FI_BASE + FI_BAYES, 1, sample.centre, sample.square, sample.n, levelw, o)
    var names: List[String] = [String("mean"), String("variance"), String("std_dev")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var nesting = ResultNesting()
    var scalar = List[Int]()
    var pair: List[Int] = [2]
    for k in range(3):  # small-loop(the three answers)
        var name = fields.names[k].copy()
        lent.put(fields, fields.named(name + ".0", FN_F64), scalar, o + 6 * k)
        lent.put(fields, fields.named(name + ".1", FN_F64), pair, o + 6 * k + 2)
        nesting.as_tuple(name + ".1", 2)
        nesting.as_tuple(name, 2)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    var forms = nesting.fields()
    for k in range(len(forms)):  # small-loop(the three nesting fields)
        fields.fields.append(forms[k].copy())
    _mint(result, fields)


def _mvsdist(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.mvsdist: the parameters of the three laws `_bayes_mvs` reads: stats.t's (df, loc, scale) of the mean, stats.invgamma's
    (a, loc, scale) of the variance, stats.gengamma's (a, c, loc, scale) of the standard deviation."""
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var sample = _moments_of(prog, owners, a, q)
    var o = prog.alloc(20)
    prep_program_stage(prog.program, FI_BASE + FI_MVS, 1, sample.centre, sample.square, sample.n, o)
    var names: List[String] = [String("mean"), String("variance"), String("std_dev")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    for k in range(3):  # small-loop(the three laws)
        var size: List[Int] = [4 if k == 2 else 3]
        lent.put(fields, k, size, o + 6 * k)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- relative_risk, odds_ratio


def _interval_fields() -> FnResult:
    var names: List[String] = [String("low"), String("high")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    return FnResult(names^, dtypes^)


def _interval(mut lent: StatsLent, mut fields: FnResult, o: Int) raises:
    """The two ends, binary64 words at `o`, placed before the run."""
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o + 2)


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


def _relative_risk_interval(mut lent: StatsLent, slots: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """RelativeRiskResult.confidence_interval: Katz' interval of the logarithm (the four counts, one array each)."""
    var level = _level(f)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var counts = prog.work(8)
    for k in range(4):  # small-loop(the four counts)
        owners.append(slots[unsafe_offset=k])
        var one = enc_input(prog, 2, k)
        _copied(prog, one, 1, 2, counts + 2 * k)
    var z: List[D64] = [sd_ndtri(dw(1.0 - (1.0 - level) / 2.0))]
    var zw = _words(prog, z)
    var o = prog.alloc(4)
    prep_program_stage(prog.program, FI_BASE + FI_RISK, 1, counts, zw, o)
    var fields = _interval_fields()
    _interval(lent, fields, o)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _odds_answer(mut lent: StatsLent, mut fields: FnResult, a: FnIntPtr, q: FnIntPtr, kind: Int, share: Float64) raises:
    """The odds ratio of a 2 x 2 table of counts (`kind` 0) or its interval's two ends (1), into `fields`: the counts read and checked, the
    odds of Fisher's noncentral law solved for (x_prep/stats_transforms.mojo SY_ODDS), and what stands where there is no
    solution, all stages of one program."""
    var ta = _first_array(a, q)
    if len(ta.dims) != 2 or ta.dims[0] != 2 or ta.dims[1] != 2:
        raise Error("ValueError: Invalid shape " + fn_shape_text(ta.dims) + ". The input `table` must be of shape (2, 2).")
    var alt = q[unsafe_offset=_Q_ALT] if kind == 1 else 0
    var sample = 1 if q[unsafe_offset=_Q_METHOD] == 1 else 0
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [ta.address]
    var x = enc_input(prog, 8, 0)
    var cells = prog.alloc(8)
    var flags = prog.work(8)
    prep_program_stage(prog.program, FI_BASE + FI_COUNTS, 4, x, cells, flags, 4, 1)
    var other = _fsum_tree(prog, flags, 4)
    var negative = _fsum_tree(prog, flags + 4, 4)
    var par: List[D64] = [dw(share), sd_ndtri(dw(1.0 - share))]
    var parw = _words(prog, par)
    var answers = 1 + kind
    var solved = prog.work(2 * answers)
    if sample == 0:
        var goals = prog.work(12 * answers)
        prep_program_stage(prog.program, FI_BASE + FI_ODDS_GOAL, answers, cells, kind, parw, goals, alt)
        prep_program_stage(prog.program, SY_ODDS, answers, goals, solved)
    var o = prog.alloc(2 * answers)
    prep_program_stage(prog.program, FI_BASE + FI_ODDS, answers, cells, kind, parw, solved, o, alt, sample)
    if kind == 1:
        _interval(lent, fields, o)
    else:
        var scalar = List[Int]()
        var square: List[Int] = [2, 2]
        lent.put(fields, 0, scalar, o)
        lent.put(fields, 1, square, cells)
    var ran = lent.run(prog, owners, fields)
    if _w32(ran.address(), other) != 0.0:
        raise Error("ValueError: `table` must be an array of integers")
    if _w32(ran.address(), negative) != 0.0:
        raise Error("ValueError: All values in `table` must be nonnegative.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run


def _odds_ratio(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.contingency.odds_ratio (method 0 'conditional', 1 'sample')."""
    var names: List[String] = [String("statistic"), String("table")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    _odds_answer(lent, fields, a, q, 0, 0.5)
    _mint(result, fields)


def _odds_interval(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """OddsRatioResult.confidence_interval: the exact conditional interval, or the normal one of the sample's logarithm."""
    var level = _level(f)
    var fields = _interval_fields()
    _odds_answer(lent, fields, a, q, 1, 0.5 * (1.0 - level) if q[unsafe_offset=_Q_ALT] == 0 else 1.0 - level)
    _mint(result, fields)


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


def _logrank_censored(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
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
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o + 2)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, x.nans) != 0.0 or _w32(arena, y.nans) != 0.0:
        raise Error("ValueError: `" + String("x" if _w32(arena, x.nans) != 0.0 else "y") + "` must not contain nan.")
    if (x.others >= 0 and _w32(arena, x.others) != 0.0) or (y.others >= 0 and _w32(arena, y.others) != 0.0):
        raise Error("NotImplementedError: Currently, only uncensored and right-censored data is supported.")
    if x.range >= 0:
        _all_finite(arena, x.range, "x")
    if y.range >= 0:
        _all_finite(arena, y.range, "y")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _logrank(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.logrank of two samples without censored values (with them: `_logrank_censored`)."""
    if q[unsafe_offset=_Q_FLAG] != 0:
        _logrank_censored(lent, a, q, result)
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
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o + 2)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, rx.nans) != 0.0 or _w32(arena, ry.nans) != 0.0:
        raise Error("ValueError: `" + String("x" if _w32(arena, rx.nans) != 0.0 else "y") + "` must not contain nan.")
    _all_finite(arena, rx.at, "x")
    _all_finite(arena, ry.at, "y")
    lent.land(ran)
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
        var q = r.q
        var f = r.f
        var lent = StatsLent()
        if operation == 13:
            lent.samples(r.a, SY_FN_ADDRESSES, 0, True)
        elif operation == 16:
            for k in range(4):  # small-loop(the four counts, a number each)
                lent.given(r.a, SY_FN_ADDRESSES, k, 1, q[unsafe_offset=_Q_DTYPES + k], True)
        else:
            lent.array(r.a, q, SY_FN_ADDRESSES, 0, 0, _Q_DTYPES, True)
            lent.array(r.a, q, SY_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1, True)
        var a = lent.words(r.a)
        if operation == 0:
            _transform(lent, SYK_BOXCOX, a, q, f, result)
        elif operation == 1:
            _likelihood(lent, SYK_BOXCOX, a, q, f, result)
        elif operation == 2:
            _normmax(lent, SYK_BOXCOX, a, q, f, result)
        elif operation == 3:
            _normplot(lent, SYK_BOXCOX, a, q, f, result)
        elif operation == 4:
            _transform(lent, SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 5:
            _likelihood(lent, SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 6:
            _normmax(lent, SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 7:
            _normplot(lent, SYK_YEOJOHNSON, a, q, f, result)
        elif operation == 8:
            _probplot(lent, a, q, result)
        elif operation == 9 or operation == 10:
            _ppcc(lent, operation == 10, a, q, f, result)
        elif operation == 11:
            _lmoment(lent, a, q, result)
        elif operation == 12:
            _expectile(lent, a, q, f, result)
        elif operation == 13:
            _obrien(lent, a, q, result)
        elif operation == 14:
            _sigmaclip(lent, a, q, f, result)
        elif operation == 15:
            _relative_risk(q, result)
        elif operation == 16:
            _relative_risk_interval(lent, a, f, result)
        elif operation == 17:
            _odds_ratio(lent, a, q, result)
        elif operation == 18:
            _odds_interval(lent, a, q, f, result)
        elif operation == 19:
            _poisson_means(q, f, result)
        elif operation == 20:
            _logrank(lent, a, q, result)
        elif operation == 21:
            _bayes_mvs(lent, a, q, f, result)
        elif operation == 22:
            _mvsdist(lent, a, q, result)
        else:
            raise Error("RuntimeError: unknown stats transforms function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MAXIMUM-LIKELIHOOD FITS (lane w745, 2026-12-23): scipy.stats.<d>.fit(data, f0=, floc=, fscale=) of norm, expon,
uniform, lognorm, gamma, weibull_min, rayleigh, laplace, logistic and gumbel_r: operations SK_FN_FIT + SF_FIT_* of the
table "mojolearn.stats.ktests.v1", whose entry (x_prep/stats_ktests_entry.mojo) calls `stats_fit_run`.

THE REQUEST, that entry's: address 0 the data (float32, any rank, read flat); floats 0 f0 (the shape parameter held), 1 floc,
2 fscale; ints 26, 27, 28: 1 where that one is given (0: None).
THE RESULT: the shape parameter where there is one, loc, scale.

THE ESTIMATES. Closed from the sample's sums: norm, expon, uniform, laplace (the median), lognorm at a given loc (the mean and
deviation of the logs), rayleigh at a given loc. One scalar root of two sums: gamma at a given loc (log a - psi(a), or psi(a)
where the scale is held). Roots over the data, by the units of x_prep/stats_fit.mojo and anderson's (x_prep/stats_ktests.mojo):
gumbel_r, weibull_min at a given loc (the Gumbel law of -log(x - loc)), logistic, rayleigh with loc free.

WHAT IS REFUSED. lognorm, gamma and weibull_min with loc free: their likelihood has no maximum (it grows without bound as loc
nears the smallest value, for lognorm always, for the other two at a shape below 1; SciPy answers where its optimizer stops).
Every parameter held, data that are not finite or outside a held support, data all equal where the scale would be 0, in
SciPy's words where it has them.

THE GPU PATH: one x_prep program for the sums, a second for a root over the data (both on this library's transport,
fn_select_plan); the host forms a few scalars from the summed answers over binary64 words (the same words on every column).
Once per call. No state: a second binary compiling this file holds nothing.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dw, dv, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dabs, dneg, dmax,
    deq, dge, dgt, dle, dlt, dfrom_int,
)
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64
from core.special_d64 import sd_digamma, sd_polygamma
from core.tails_d64 import _q as _quotient
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_fit import (
    SF_ANSWER, SF_FOLD, SF_GUMBEL_LOC_STEP, SF_GUMBEL_LOG, SF_INVERSE, SF_LINEAR, SF_LOG, SF_LOGISTIC_LOC_STEP,
    SF_LOGISTIC_SCALE_STEP, SF_PUT, SF_RAYLEIGH_STEP, SF_STATE,
)
from x_prep.stats_ktests import (
    SK_AD_GUMBEL, SK_AD_GUMBEL_STEP, SK_AD_LOGISTIC, SK_AD_LOGISTIC_STEP, SK_AD_REC, SK_BLOCK,
)
from x_prep.stats_measures import SM_FLAG_INT_BELOW
from x_prep.stats_measures_entry import (
    _first_array, _flag_word, _mint, _read_d, _refuse_if, _sorted_lines, _words,
)

#: the fits, in the order of the table's operations SK_FN_FIT ..
comptime SF_FIT_NORM = 0
comptime SF_FIT_EXPON = 1
comptime SF_FIT_UNIFORM = 2
comptime SF_FIT_LOGNORM = 3
comptime SF_FIT_GAMMA = 4
comptime SF_FIT_WEIBULL_MIN = 5
comptime SF_FIT_RAYLEIGH = 6
comptime SF_FIT_LAPLACE = 7
comptime SF_FIT_LOGISTIC = 8
comptime SF_FIT_GUMBEL_R = 9
comptime SF_FIT_COUNT = 10
comptime _NAMES = "norm expon uniform lognorm gamma weibull_min rayleigh laplace logistic gumbel_r"

comptime _Q_HAS_SHAPE = 26
comptime _Q_HAS_LOC = 27
comptime _Q_HAS_SCALE = 28
comptime _F_SHAPE = 0
comptime _F_LOC = 1
comptime _F_SCALE = 2

#: rounds of the roots over the data: Newton doubles the digits a round and a bisection halves the bracket where it leaves
#: it; the last rounds move nothing (anderson's own counts for the two fits it shares)
comptime _GUMBEL_ROUNDS = 40
comptime _LOGISTIC_ROUNDS = 30
comptime _HELD_ROUNDS = 60
#: Newton steps of the gamma's scalar root
comptime _SCALAR_STEPS = 40
comptime _MAX_VALUES = 268435456

comptime _PI = UInt64(0x400921FB54442D18)
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _outside(name: String, lower: String, upper: String) -> String:
    """SciPy's FitDataError, a ValueError."""
    return ("ValueError: Invalid values in `data`.  Maximum likelihood estimation with '" + name + "' requires that " + lower
            + " < (x - loc)/scale  < " + upper + " for each x in `data`.")


def _all_equal(where: String) -> String:
    return "ValueError: " + where + ": the data are all equal, and the likelihood has no maximum"


def _sums(a: FnIntPtr, n: Int, log: Bool, held: Bool, loc: D64) raises -> List[D64]:
    """SF_FOLD's answer over y = x - loc (`held`) or x - median: sum y, sum y^2, sum |y|, two unused, the smallest, the
    largest and the median value; for `log` the same again over log(x - loc) less the median's (sum l, sum l^2)."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0]]
    var xo = enc_input(prog, n, 0)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, xo, n, 1, start)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var given: List[D64] = [loc, D64_ONE, D64_ZERO, D64_ZERO, loc, D64_ZERO, loc, D64_ZERO]
    var state = _words(prog, given)
    var rec = prog.work(2 * SK_AD_REC * nb)
    prep_program_stage(prog.program, SF_LINEAR, nb, seg, n, nb, rec, state, 0 if held else 1)
    var o_line = prog.alloc(2 * SF_ANSWER)
    prep_program_stage(prog.program, SF_FOLD, 1, seg, n, nb, rec, o_line)
    var o_log = 0
    if log:
        var logs = prog.work(2 * SK_AD_REC * nb)
        prep_program_stage(prog.program, SF_LOG, nb, seg, n, nb, logs, state)
        o_log = prog.alloc(2 * SF_ANSWER)
        prep_program_stage(prog.program, SF_FOLD, 1, seg, n, nb, logs, o_log)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    _refuse_if(ran.address(), nanw, "ValueError: The data contains non-finite values.")
    var answer = List[D64](capacity=2 * SF_ANSWER)
    for k in range(SF_ANSWER):  # small-loop(the folded words)
        answer.append(_read_d(ran.address(), o_line + 2 * k))
    if log:
        for k in range(SF_ANSWER):  # small-loop(the folded words)
            answer.append(_read_d(ran.address(), o_log + 2 * k))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    for k in range(5, 7):  # small-loop(the two ends)
        if not deq(dsub(answer[k], answer[k]), D64_ZERO):
            raise Error("ValueError: The data contains non-finite values.")
    return answer^


def _root(a: FnIntPtr, n: Int, given: List[D64], sums: Int, step: Int, rounds: Int, flag: Int,
          locate: Bool) raises -> List[D64]:
    """The state after `rounds` of a sums stage and a step stage from `given` (x_prep/stats_fit.mojo THE STATE), then the
    sums once more, folded behind it; `locate`: the Gumbel's location from those last sums (SK_AD_GUMBEL_STEP's LAST)."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0]]
    var xo = enc_input(prog, n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var first = _words(prog, given)
    var state = prog.work(2 * SF_STATE)
    var rec = prog.work(2 * SK_AD_REC * nb)
    prep_program_stage(prog.program, SF_PUT, SF_STATE, first, state)
    for _ in range(rounds):  # driver-loop: over the fit's fixed rounds
        prep_program_stage(prog.program, sums, nb, xo, n, nb, rec, state)
        prep_program_stage(prog.program, step, 1, n, nb, rec, state, flag)
    prep_program_stage(prog.program, sums, nb, xo, n, nb, rec, state)
    if locate:
        prep_program_stage(prog.program, SK_AD_GUMBEL_STEP, 1, n, nb, rec, state, 1)
    var o_state = prog.alloc(2 * SF_STATE)
    prep_program_stage(prog.program, SF_PUT, SF_STATE, state, o_state)
    var o_sums = prog.alloc(2 * SF_ANSWER)
    prep_program_stage(prog.program, SF_FOLD, 1, xo, n, nb, rec, o_sums)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var answer = List[D64](capacity=SF_STATE + 2)
    for k in range(SF_STATE):  # small-loop(the state's words)
        answer.append(_read_d(ran.address(), o_state + 2 * k))
    answer.append(_read_d(ran.address(), o_sums))
    answer.append(_read_d(ran.address(), o_sums + 2))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return answer^


def _gamma_shape(s: D64) -> D64:
    """a with log a - psi(a) = s, s > 0: SciPy's start, then Newton steps on 1 / a (in which the equation is nearly a
    line)."""
    var t = dsub(s, dfrom_int(3))
    var root = dsqrt(dadd(dmul(t, t), dmul(dfrom_int(24), s)))
    var b = ddiv(dmul(dfrom_int(12), s), dsub(root, t))  # 1 / a
    for _ in range(_SCALAR_STEPS):  # small-loop(Newton steps of one scalar)
        var at = ddiv(D64_ONE, b)
        var g = dsub(dsub(dlog(at), sd_digamma(at)), s)
        var slope = dmul(dmul(at, at), dsub(b, sd_polygamma(D64_ONE, at)))
        var d = ddiv(g, slope)
        var next_ = dadd(b, d)
        if not dgt(next_, D64_ZERO):
            next_ = dmul(D64_HALF, b)
        b = next_
        if dle(dabs(d), dmul(_quotient(1, 1000000000000000), b)):
            break
    return ddiv(D64_ONE, b)


def _digamma_inverse(y: D64) -> D64:
    """a > 0 with psi(a) = y: Minka's start, then Newton steps (psi is concave and rises: they never overshoot from the
    left)."""
    var a: D64
    if dge(y, _quotient(-222, 100)):
        a = dadd(dexp(y), D64_HALF)
    else:
        a = ddiv(D64_ONE, dsub(sd_digamma(D64_ONE), y))
    for _ in range(_SCALAR_STEPS):  # small-loop(Newton steps of one scalar)
        var d = ddiv(dsub(sd_digamma(a), y), sd_polygamma(D64_ONE, a))
        var next_ = dsub(a, d)
        if not dgt(next_, D64_ZERO):
            next_ = dmul(D64_HALF, a)
        a = next_
        if dle(dabs(d), dmul(_quotient(1, 1000000000000000), a)):
            break
    return a


@always_inline
def _moment_scale(sd: D64, bound: D64) -> D64:
    """The Gumbel's scale to start from: the moment estimate sd sqrt(6) / pi, half of `bound` where it is not below it."""
    var s = ddiv(dmul(sd, dsqrt(dfrom_int(6))), _PI)
    return s if dlt(s, bound) and dgt(s, D64_ZERO) else dmul(D64_HALF, bound)


def _gumbel(a: FnIntPtr, n: Int, sums: Int, low: D64, high: D64, mean: D64, sd: D64, has_loc: Bool, loc: D64,
            has_scale: Bool, scale: D64, shift: D64, where: String) raises -> List[D64]:
    """The Gumbel's loc and scale over values v from `low` to `high` with this mean and deviation (`sums`: SK_AD_GUMBEL for
    the data, SF_GUMBEL_LOG for -log(x - shift)), one of them held or neither."""
    if has_loc:
        var most = dmax(dabs(dsub(high, loc)), dabs(dsub(low, loc)))
        if not dgt(most, D64_ZERO):
            raise Error(_all_equal(where))
        var hi = dadd(most, most)
        var given: List[D64] = [loc, _moment_scale(sd, most), D64_ZERO, hi, loc, dsub(mean, loc), shift, D64_ZERO]
        var got = _root(a, n, given, sums, SF_GUMBEL_LOC_STEP, _HELD_ROUNDS, 0, False)
        var held: List[D64] = [loc, got[1]]
        return held^
    var over = dsub(mean, low)
    if has_scale:
        var given: List[D64] = [D64_ZERO, scale, D64_ZERO, D64_ZERO, low, over, shift, D64_ZERO]
        var got = _root(a, n, given, sums, SK_AD_GUMBEL_STEP, 0, 0, True)
        var held: List[D64] = [got[0], scale]
        return held^
    if not dgt(over, D64_ZERO):
        raise Error(_all_equal(where))
    var given: List[D64] = [D64_ZERO, _moment_scale(sd, over), D64_ZERO, over, low, over, shift, D64_ZERO]
    var got = _root(a, n, given, sums, SK_AD_GUMBEL_STEP, _GUMBEL_ROUNDS, 0, True)
    var both: List[D64] = [got[0], got[1]]
    return both^


def _logistic(a: FnIntPtr, n: Int, s: List[D64], mean: D64, sd: D64, has_loc: Bool, loc: D64, has_scale: Bool,
              scale: D64, where: String) raises -> List[D64]:
    """The logistic's loc and scale; `s` the sums of `_sums` (about the held loc where it is given)."""
    if has_loc:
        var unit = ddiv(s[2], dfrom_int(n))  # the mean distance: sum |y| / unit = n, so the root lies below theta = 2
        if not dgt(unit, D64_ZERO):
            raise Error(_all_equal(where))
        var given: List[D64] = [loc, unit, D64_ONE, D64_ZERO, loc, unit, D64_ZERO, D64_TWO]
        var got = _root(a, n, given, SK_AD_LOGISTIC, SF_LOGISTIC_SCALE_STEP, _HELD_ROUNDS, 0, False)
        var held: List[D64] = [loc, got[1]]
        return held^
    if has_scale:
        var lo = ddiv(dsub(s[5], mean), scale)
        var hi = ddiv(dsub(s[6], mean), scale)
        var given: List[D64] = [mean, scale, D64_ONE, D64_ZERO, mean, scale, lo, hi]
        var got = _root(a, n, given, SK_AD_LOGISTIC, SF_LOGISTIC_LOC_STEP, _HELD_ROUNDS, 0, False)
        var held: List[D64] = [got[0], scale]
        return held^
    if not dgt(sd, D64_ZERO):
        raise Error(_all_equal(where))
    var theta = ddiv(_PI, dsqrt(dfrom_int(3)))
    var given: List[D64] = [mean, sd, theta, D64_ZERO, mean, sd, D64_ZERO, D64_ZERO]
    var got = _root(a, n, given, SK_AD_LOGISTIC, SK_AD_LOGISTIC_STEP, _LOGISTIC_ROUNDS, 0, False)
    var both: List[D64] = [got[0], got[1]]
    return both^


def _rayleigh(a: FnIntPtr, n: Int, low: D64, mean: D64, square: D64, has_scale: Bool, scale: D64,
              where: String) raises -> List[D64]:
    """The Rayleigh's loc (below the smallest value) and scale, loc free; `square` the variance."""
    var over = dsub(mean, low)
    var rms = dsqrt(dadd(dmul(over, over), square))
    if not dgt(rms, D64_ZERO) and not has_scale:
        raise Error(_all_equal(where))
    # above 0 at d >= rms (scale free: the equation is at least n (d^2 - rms^2) / (2 d)), at d >= scale (held)
    var hi = scale if has_scale else dadd(rms, rms)
    var d = dmul(D64_HALF, hi)
    var given: List[D64] = [dsub(low, d), scale, D64_ZERO, D64_ZERO, low, D64_ZERO, D64_ZERO, hi]
    var got = _root(a, n, given, SF_INVERSE, SF_RAYLEIGH_STEP, _HELD_ROUNDS, 1 if has_scale else 0, False)
    var fitted = scale if has_scale else dsqrt(ddiv(got[SF_STATE + 1], dfrom_int(2 * n)))
    var both: List[D64] = [got[0], fitted]
    return both^


def stats_fit_run(code: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """Fit `code` (SF_FIT_*) of the request (module note)."""
    if code < 0 or code >= SF_FIT_COUNT:
        raise Error("RuntimeError: stats fits: unknown distribution " + String(code))
    var names = String(_NAMES)
    var name = String("")
    var at = 0
    for part in names.split(" "):  # small-loop(the ten names, once per call)
        if at == code:
            name = String(part)
        at += 1
    var where = "mojolearn.stats." + name + ".fit"
    var shaped = code == SF_FIT_LOGNORM or code == SF_FIT_GAMMA or code == SF_FIT_WEIBULL_MIN
    var has_shape = shaped and q[_Q_HAS_SHAPE] != 0
    var has_loc = q[_Q_HAS_LOC] != 0
    var has_scale = q[_Q_HAS_SCALE] != 0
    if has_loc and has_scale and (has_shape or not shaped):
        raise Error("ValueError: All parameters fixed. There is nothing to optimize.")
    var shape = dw(f[_F_SHAPE]) if has_shape else D64_ONE
    var loc = dw(f[_F_LOC]) if has_loc else D64_ZERO
    var scale = dw(f[_F_SCALE]) if has_scale else D64_ONE
    if has_shape and not (f[_F_SHAPE] > 0.0 and f[_F_SHAPE] - f[_F_SHAPE] == 0.0):
        raise Error("ValueError: " + where + ": f0 must be positive and finite")
    if has_scale and not (f[_F_SCALE] > 0.0 and f[_F_SCALE] - f[_F_SCALE] == 0.0):
        raise Error("ValueError: " + where + ": fscale must be positive and finite")
    if has_loc and f[_F_LOC] - f[_F_LOC] != 0.0:
        raise Error("ValueError: " + where + ": floc must be finite")
    if shaped and not has_loc:
        raise Error("ValueError: " + where + ": floc must be given: with loc free the likelihood has no maximum (it grows "
                    + "without bound as loc nears the smallest value); floc=0 fits data measured from 0")
    var xa = _first_array(a, q)
    var n = xa.count()
    if n == 0:
        raise Error("ValueError: " + where + ": data must not be empty")
    if n > _MAX_VALUES:
        raise Error("ValueError: " + where + ": at most " + String(_MAX_VALUES) + " values, got " + String(n))
    var nn = dfrom_int(n)
    var s = _sums(a, n, shaped, has_loc, loc)
    var low = s[5]
    var high = s[6]
    var m1 = ddiv(s[0], nn)
    var mean = dadd(loc if has_loc else s[7], m1)
    var square = dmax(D64_ZERO, dsub(ddiv(s[1], nn), dmul(m1, m1)))
    var sd = dsqrt(square)
    if has_loc and (shaped or code == SF_FIT_RAYLEIGH) and not dgt(low, loc):
        raise Error(_outside(name, "0", "inf"))
    if code == SF_FIT_NORM:
        if not has_loc:
            loc = mean
        if not has_scale:
            scale = dsqrt(ddiv(s[1], nn)) if has_loc else sd
    elif code == SF_FIT_EXPON:
        if has_loc and dlt(low, loc):
            raise Error(_outside(name, String(dv(loc)), "inf"))
        if not has_loc:
            loc = low
        if not has_scale:
            scale = dsub(mean, loc)
    elif code == SF_FIT_UNIFORM:
        var ptp = dsub(high, low)
        if has_scale:
            if dgt(ptp, scale):
                raise Error("ValueError: Invalid values in `data`.  Maximum likelihood estimation with the uniform "
                            + "distribution and fixed scale requires that np.ptp(data) <= fscale, but np.ptp(data) = "
                            + String(dv(ptp)) + " and fscale = " + String(dv(scale)) + ".")
            loc = dsub(low, dmul(D64_HALF, dsub(scale, ptp)))
        else:
            if has_loc and dlt(low, loc):
                raise Error(_outside(name, String(dv(loc)), String(dv(high))))
            if not has_loc:
                loc = low
            scale = dsub(high, loc)
    elif code == SF_FIT_LAPLACE:
        if not has_loc:
            loc = s[7]
        if not has_scale:
            scale = ddiv(s[2], nn)
    elif code == SF_FIT_RAYLEIGH:
        if has_loc:
            scale = dsqrt(dmul(D64_HALF, ddiv(s[1], nn)))
        else:
            var got = _rayleigh(a, n, low, mean, square, has_scale, scale, where)
            loc = got[0]
            scale = got[1]
    elif code == SF_FIT_LOGISTIC:
        var got = _logistic(a, n, s, mean, sd, has_loc, loc, has_scale, scale, where)
        loc = got[0]
        scale = got[1]
    elif code == SF_FIT_GUMBEL_R:
        var got = _gumbel(a, n, SK_AD_GUMBEL, low, high, mean, sd, has_loc, loc, has_scale, scale, D64_ZERO, where)
        loc = got[0]
        scale = got[1]
    else:
        # the logs of x - loc: their mean and variance, from the sums less the median's log
        var middle = dlog(dsub(s[7], loc))
        var l1 = ddiv(s[SF_ANSWER], nn)
        var mean_log = dadd(middle, l1)
        var var_log = dmax(D64_ZERO, dsub(ddiv(s[SF_ANSWER + 1], nn), dmul(l1, l1)))
        if code == SF_FIT_LOGNORM:
            var centre = dlog(scale) if has_scale else mean_log
            if not has_scale:
                scale = dexp(mean_log)
            if not has_shape:
                var off = dsub(mean_log, centre)
                shape = dsqrt(dadd(var_log, dmul(off, off)))
        elif code == SF_FIT_GAMMA:
            if not has_scale:
                if not has_shape:
                    var gap = dsub(dlog(m1), mean_log)
                    if not dgt(gap, D64_ZERO) or not dgt(high, low):
                        raise Error(_all_equal(where))
                    shape = _gamma_shape(gap)
                scale = ddiv(m1, shape)  # m1: the mean of x - loc
            else:
                shape = _digamma_inverse(dsub(mean_log, dlog(scale)))
        else:
            # -log(x - loc) follows the Gumbel law of location -log(scale) and scale 1 / c
            var top = dneg(dlog(dsub(low, loc)))
            var bottom = dneg(dlog(dsub(high, loc)))
            var got = _gumbel(a, n, SF_GUMBEL_LOG, bottom, top, dneg(mean_log), dsqrt(var_log), has_scale,
                              dneg(dlog(scale)), has_shape, ddiv(D64_ONE, shape), loc, where)
            if not has_scale:
                scale = dexp(dneg(got[0]))
            if not has_shape:
                shape = ddiv(D64_ONE, got[1])
    var fields_of = List[String]()
    if shaped:
        fields_of.append(String("s") if code == SF_FIT_LOGNORM else (String("a") if code == SF_FIT_GAMMA else String("c")))
    fields_of.append(String("loc"))
    fields_of.append(String("scale"))
    var dtypes = List[Int](length=len(fields_of), fill=FN_F64)
    var fields = FnResult(fields_of^, dtypes^)
    var scalar = List[Int]()
    var which = 0
    if shaped:
        _F64P(unsafe_from_address=fields.alloc(which, scalar))[0] = dv(shape)
        which += 1
    _F64P(unsafe_from_address=fields.alloc(which, scalar))[0] = dv(loc)
    _F64P(unsafe_from_address=fields.alloc(which + 1, scalar))[0] = dv(scale)
    _mint(result, fields)

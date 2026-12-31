# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FILTERS AS NUMBERS, THEIR RESPONSES, STATE SPACES AND WAVES (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d) T4): the functions of scipy.signal that make one description of a filter from another, each as its own formula
(autograd/function_rule_state.mojo).

  zpk2tf, sos2tf, zpk2ss       a polynomial from its real roots, or a product of sections, factor by factor: (c * (1, -r))
  normalize, system_tf         both polynomials over the denominator's first coefficient
  bilinear, lp2lp, lp2hp,      s = P(t) / Q(t) put into b(s) / a(s): b'(t) = sum b_i P^i Q^(M - i), M the higher degree, so the
  lp2bp, lp2bs                 new coefficients are the old ones times a table of numbers (`_substituted`), then normalized.
                               P / Q: t / wo;  wo / t;  (t^2 + wo^2) / (bw t);  bw t / (t^2 + wo^2);  2 fs (t - 1) / (t + 1)
  tf2ss, system_states         the controller form: A = (-a_1 .. -a_n; I), C = b_1.. - b_0 a_1.., D = b_0, of normalized b and a
  the arithmetic of systems    series, parallel, difference, a gain: blocks of the matrices side by side
  system_ss_to_discrete        'zoh': exp of ((A, B), (0, 0)) dt; the generalized bilinear rules: solves with I - alpha dt A
  lfilter_zi, sosfilt_zi       the steady state (I - companion(a)') z = b_1.. - a_1.. b_0; a section's scaled by the gains before it
  freqz, freqz_sos, sosfreqz,  the response at each frequency, from its real and imaginary parts: b(z^-1) / a(z^-1) by sums of
  freqz_zpk, freqs, freqs_zpk  cosines and sines, the others by complex products. The answer is complex: pairs, whose gradient is
                               (dL / d re, dL / d im)
  chirp, sweep_poly, sawtooth, waves as expressions of the time. The phase is counted in turns and its whole turns are taken
  gausspulse, gauss_spline     away before the cosine; in float32 a late sample's phase keeps 1e-7 of the turns gone by
  vectorstrength               the length and the angle of the mean unit vector
  wiener                       local means and variances over the window, a mix of the sample and its local mean
  deconvolve                   the quotient is signal.lfilter of an impulse, the remainder the signal less the product
  whittaker_henderson          x solves (W + lamb D'D) x = W y, D the differences: the implicit function theorem at the answer x,
                               so the backward is ONE solve with the same symmetric matrix (`_smoothed`), in the signal, the
                               weights and the penalty lamb

A SETTING THAT IS A TENSOR ({"@value": i}; autograd/rule_door.mojo RULE_T_VALUES): whittaker_henderson's lamb; freqs' and
freqs_zpk's frequencies worN (a line of them: RULE_T_LINES) and freqs_zpk's gain k. Each is an array of the statement under its
name. The other functions here have no rule for a call that gives a setting as a tensor.

NO FLOAT ARGUMENT TO DIFFERENTIATE: the designs by numbers (butter, cheby1, cheby2, ellip, bessel, iirfilter, iirdesign, firwin,
firwin2, firls, remez, iirnotch, .., the orders and prototypes, savgol_coeffs) take numbers of the call and no array.
REFUSED in words: complex roots and coefficients (a complex tensor is a pair, which these take as two rows), a lead coefficient of 0,
frequencies that the filter's own roots choose (freqs with a count), several numerators, cspline evaluation in the places.

CARE: once per node, output and set of shapes; the loops are over coefficients, roots and sections. State: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark, rule_number_text
from autograd.function_rule_state import RuleStatement, stated_beside as _beside
from autograd.function_rule_steps import _counting, _spread
from autograd.rule_door import RULE_T_LINES, RULE_T_VALUES
from autograd.rule_text import rule_row

#: the rules' numbers: settings read as numbers alone; the smoother, whose penalty may be a tensor; the analog responses, whose
#: frequencies may be
comptime SYSTEMS_FIRST = 20400
comptime _SMOOTHER = 20401
comptime _ANALOG = 20402

comptime SYSTEM_NAMES: StaticString = """
signal.zpk2tf,signal.sos2tf,signal.zpk2ss,signal.normalize,signal.system_tf
signal.bilinear,signal.lp2lp,signal.lp2hp,signal.lp2bp,signal.lp2bs,signal.tf2ss,signal.system_states,signal.abcd_normalize
signal.system_series,signal.system_parallel,signal.system_difference,signal.system_scaled,signal.system_scaled_output
signal.system_divided,signal.system_offset,signal.system_offset_less,signal.system_offset_from,signal.system_negated
signal.system_ss_to_discrete,signal.lfilter_zi,signal.sosfilt_zi
signal.freqz,signal.freqz_sos,signal.sosfreqz,signal.freqz_zpk,signal.freqs,signal.freqs_zpk
signal.chirp,signal.sweep_poly,signal.sawtooth,signal.gausspulse,signal.gauss_spline,signal.vectorstrength
signal.wiener,signal.deconvolve,signal.whittaker_henderson
"""

#: the highest degree of a polynomial a rule here writes out
comptime _MOST_DEGREE = 64


def fn_systems_find(name: String) raises -> Int:
    """The rule of the signal function `name`, -1 for a function without one here."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(SYSTEM_NAMES, name, row) < 0:
        return -1
    if name == "signal.whittaker_henderson":
        return _SMOOTHER
    return _ANALOG if name == "signal.freqs" or name == "signal.freqs_zpk" else SYSTEMS_FIRST


def fn_systems_holds(rule: Int) -> Bool:
    """Whether `rule` is one of this module's."""
    return rule >= SYSTEMS_FIRST and rule <= _ANALOG


def fn_systems_traits(rule: Int) -> Int:
    """RULE_T_* of a rule of this module, 0 for any other."""
    if rule == _ANALOG:
        return RULE_T_VALUES | RULE_T_LINES
    return RULE_T_VALUES if rule == _SMOOTHER else 0


def fn_systems_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_systems_find(name) < 0:
        return String("")
    if name.startswith("signal.freqs"):
        return String(". Its rule serves real coefficients or roots, freqs_zpk's gain k, and worN where it lists the frequencies "
                      "(a count of them is placed by the filter's own roots)")
    if name == "signal.whittaker_henderson":
        return String(". Its rule serves the signal, the weights and a penalty lamb that the call gives; "
                      "the one 'reml' chooses moves with the signal and has no rule")
    if name == "signal.wiener":
        return String(". Its rule serves a window of odd lengths")
    return String(". Its rule serves real numbers: coefficients, roots, matrices and times")


def fn_systems_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The frequencies beside a response: its first output, one a pair of the second. (Given as a tensor they are the tensor.)"""
    if call.array("worN") >= 0:
        return
    if call.name.startswith("signal.freq") or call.name == "signal.sosfreqz":
        if call.output == 1:
            outputs.append(0)
            var lead = call.out_shape.dims()
            if call.complex:
                _ = lead.pop()
            dims.append(lead^)


# ================================================================================================ steps
def _table(mut s: RuleStatement, rows: List[List[Float64]]) raises -> Int:
    """A table of numbers as a value: the location of a normal law of that mean, whose rule nothing asks for."""
    var text = String("")
    var count = 0
    for i in range(len(rows)):  # small-loop(the table's rows: at most _MOST_DEGREE)
        for j in range(len(rows[i])):  # small-loop(a row's numbers)
            text += (String(", ") if count > 0 else String("")) + String(rows[i][j])
            count += 1
    var one = s.constant(1.0)
    var line = s.p.call(String("stats.norm.mean"), [one],
                        String("\"scale\": {\"@input\": 0}, \"loc\": {\"@array\": [") + text + "]}", [count])
    return s.p.reshape(line, [len(rows), count // max(len(rows), 1)])


def _times(a: List[Float64], b: List[Float64]) -> List[Float64]:
    """The product of two polynomials given by their coefficients."""
    var made = List[Float64](length=len(a) + len(b) - 1, fill=0.0)
    for i in range(len(a)):  # small-loop(a polynomial's coefficients: at most three)
        for j in range(len(b)):  # small-loop(as above)
            made[i + j] += a[i] * b[j]
    return made^


def _shifted_sum(mut s: RuleStatement, line: Int, factor: Int, by: Int) raises -> Int:
    """The product of the polynomial `line` (highest power first) with factor times t^(by) counted from the end: line padded."""
    var turned = s.p.mul(line, factor)
    return s.p.pad(turned, 0, by, 0)


def _from_roots(mut s: RuleStatement, roots: Int) raises -> Int:
    """The coefficients of the product of (t - r) over the real roots, highest power first."""
    var made = s.constant(1.0)
    for k in range(s.p.shapes[roots].count()):  # small-loop(the roots: at most _MOST_DEGREE)
        var root = s.p.narrow(roots, 0, k, 1)
        var first = s.p.pad(made, 0, 0, 1)
        var second = _shifted_sum(s, made, root, 1)
        made = s.p.sub(first, second)
    return made


def _last(mut s: RuleStatement, line: Int, count: Int) raises -> Int:
    """The last `count` coefficients (the leading ones, 0, are the ones a function strips); -1 where there are fewer."""
    var n = s.p.dim(line, 0)
    if count > n:
        return -1
    return s.p.narrow(line, 0, n - count, count)


def _over_first(mut s: RuleStatement, line: Int, by: Int) raises -> Int:
    var lead = s.p.narrow(by, 0, 0, 1)
    return s.p.div(line, lead)


def _padded(mut s: RuleStatement, line: Int, count: Int) raises -> Int:
    """A polynomial with leading zeros up to `count` coefficients."""
    return s.p.pad(line, 0, count - s.p.dim(line, 0), 0)


def _of(call: RuleCall, parts: List[Int]) -> Int:
    """The value of the output that is asked for, -1 past the list."""
    return parts[call.output] if call.output < len(parts) else -1


# ================================================================================================ the statements
def fn_systems_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    if name.startswith("freq") or name == "sosfreqz":
        return _response(call, s, name)
    if call.complex:
        return -1
    if (name == "chirp" or name == "sweep_poly" or name == "sawtooth" or name == "gausspulse" or name == "gauss_spline"
            or name == "vectorstrength"):
        return _wave(call, s, name)
    if name == "wiener":
        return _wiener(call, s)
    if name == "deconvolve":
        return _deconvolved(call, s)
    if name == "whittaker_henderson":
        return _smoothed(call, s)
    if name == "lfilter_zi":
        var b = s.arg(String("b"))
        var a = s.arg(String("a"))
        if b < 0 or a < 0 or s.p.rank(b) != 1 or s.p.rank(a) != 1:
            return -1
        return _steady(s, b, a)
    if name == "sosfilt_zi":
        return _steady_sections(s)
    if name.startswith("system_") and name != "system_tf" and name != "system_states":
        return _blocks(call, s, name)
    if name == "system_states" and s.arg(String("fourth")) >= 0:
        var parts: List[Int] = [s.arg(String("first")), s.arg(String("second")), s.arg(String("third")), s.arg(String("fourth"))]
        var made = _of(call, parts)
        return -1 if made < 0 else _beside(s, made)
    if name == "abcd_normalize":
        var words: List[String] = [String("A"), String("B"), String("C"), String("D")]
        if call.output > 3:
            return -1
        var made = s.arg(words[call.output])
        return -1 if made < 0 else _beside(s, made)
    return _polynomials(call, s, name)


def _polynomials(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var b = -1
    var a = -1
    if name == "sos2tf":
        var sos = s.arg(String("sos"))
        if sos < 0 or s.p.rank(sos) != 2 or s.p.dim(sos, 0) > _MOST_DEGREE or call.output > 1:
            return -1
        var made = s.constant(1.0)
        for k in range(s.p.dim(sos, 0)):  # small-loop(the sections)
            var row = s.p.reshape(s.p.narrow(s.p.narrow(sos, 0, k, 1), 1, 3 * call.output, 3), [3])
            var total = -1
            for j in range(3):  # small-loop(a section's coefficients)
                var part = s.p.pad(_shifted_sum(s, made, s.p.narrow(row, 0, j, 1), j), 0, 0, 2 - j)
                total = part if total < 0 else s.p.add(total, part)
            made = total
        return _last(s, made, call.out_shape.count())
    if name == "zpk2tf" or name == "zpk2ss" or (name == "system_states" and s.arg(String("third")) >= 0):
        var states = name == "system_states"
        var z = s.arg(String("first") if states else String("z"))
        var p = s.arg(String("second") if states else String("p"))
        if z < 0 or p < 0 or s.p.rank(z) != 1 or s.p.rank(p) != 1:
            return -1
        if s.p.dim(z, 0) > _MOST_DEGREE or s.p.dim(p, 0) > _MOST_DEGREE:
            return -1
        var gain: Int
        if states:
            gain = s.p.line(s.arg(String("third")))
        else:
            if call.at("k") < 0 or len(call.values[call.at("k")].numbers) > 1:
                return -1
            gain = s.constant(call.real("k", 1.0))
        b = s.p.mul(_from_roots(s, z), gain)
        a = _from_roots(s, p)
        if name == "zpk2tf":
            # (an output does not move with the other's roots: the gradient there is 0, and said to be)
            var made = b if call.output == 0 else a
            var none = s.p.scale(s.p.add(s.total(b), s.total(a)), Float32(0))
            return s.p.add(made, none) if call.output < 2 else -1
    else:
        var by_num = name == "tf2ss" or name == "system_tf"
        b = s.arg(String("num") if by_num else (String("first") if name == "system_states" else String("b")))
        a = s.arg(String("den") if by_num else (String("second") if name == "system_states" else String("a")))
        if b < 0 or a < 0 or s.p.rank(b) != 1 or s.p.rank(a) != 1:
            return -1
    var n = s.p.dim(b, 0)
    var d = s.p.dim(a, 0)
    if n > _MOST_DEGREE or d > _MOST_DEGREE:
        return -1
    if name == "tf2ss" or name == "zpk2ss" or name == "system_states":
        return _controller(call, s, b, a)
    if call.output > 1:
        return -1
    if name != "normalize" and name != "system_tf":
        _substituted(call, s, name, b, a)
    var made = _over_first(s, b if call.output == 0 else a, a)
    if call.output == 1:
        made = s.p.add(made, s.p.scale(s.total(b), Float32(0)))
    return _last(s, made, call.out_shape.count())


def _substituted(call: RuleCall, mut s: RuleStatement, name: String, mut b: Int, mut a: Int) raises:
    """b and a of the filter in t, s = P(t) / Q(t) (module note), before they are normalized."""
    var n = s.p.dim(b, 0) - 1
    var d = s.p.dim(a, 0) - 1
    var m = max(n, d)
    var top: List[Float64] = [1.0, 0.0]
    var under: List[Float64] = [1.0]
    var wo = call.real("wo", 1.0)
    if name == "lp2lp":
        under = [wo]
    elif name == "lp2hp":
        top = [wo]
        under = [1.0, 0.0]
    elif name == "lp2bp":
        top = [1.0, 0.0, wo * wo]
        under = [call.real("bw", 1.0), 0.0]
    elif name == "lp2bs":
        top = [call.real("bw", 1.0), 0.0]
        under = [1.0, 0.0, wo * wo]
    else:
        var twice = 2.0 * call.real("fs", 1.0)
        top = [twice, -twice]
        under = [1.0, 1.0]
    var width = m * (max(len(top), len(under)) - 1) + 1
    # row i: P^i Q^(M - i), the powers of t from the highest down, for the coefficient of s^i
    var rows = List[List[Float64]]()
    for i in range(m, -1, -1):  # small-loop(the filter's powers, the highest first)
        var made: List[Float64] = [1.0]
        for _ in range(i):  # small-loop(as above)
            made = _times(made, top)
        for _ in range(m - i):  # small-loop(as above)
            made = _times(made, under)
        var row = List[Float64](length=width, fill=0.0)
        for j in range(len(made)):  # small-loop(a row's numbers)
            row[width - len(made) + j] = made[j]
        rows.append(row^)
    var table = _table(s, rows)
    var new_b = s.p.matmul(s.p.reshape(_padded(s, b, m + 1), [1, m + 1]), table)
    var new_a = s.p.matmul(s.p.reshape(_padded(s, a, m + 1), [1, m + 1]), table)
    b = s.p.line(new_b)
    # (the powers of t the denominator has: without them its first coefficient would be a 0 that no value makes)
    var length = width
    if name == "lp2lp":
        length = d + 1
    elif name == "lp2bp":
        length = m + d + 1
    a = _last(s, s.p.line(new_a), length)


def _controller(call: RuleCall, mut s: RuleStatement, b: Int, a: Int) raises -> Int:
    """The controller form of b / a, one input and one output."""
    var k = s.p.dim(a, 0)
    if s.p.dim(b, 0) > k or k < 2 or call.output > 3:
        return -1
    var den = _over_first(s, a, a)
    var num = _padded(s, _over_first(s, b, a), k)
    var tail = s.p.narrow(den, 0, 1, k - 1)
    var none = s.p.scale(s.p.add(s.total(b), s.total(a)), Float32(0))
    if call.output == 3:
        return s.p.add(s.p.narrow(num, 0, 0, 1), none)
    if call.output == 2:
        var lead = s.p.narrow(num, 0, 0, 1)
        return s.p.sub(s.p.narrow(num, 0, 1, k - 1), s.p.mul(lead, tail))
    var unit = s.p.pattern(k - 1, RULE_EQ)
    if call.output == 1:
        return s.p.add(s.p.narrow(unit, 1, 0, 1), none)
    var row = s.p.reshape(s.p.scale(tail, Float32(-1)), [1, k - 1])
    var made = row
    if k > 2:
        made = s.p.join([row, s.p.narrow(unit, 0, 0, k - 2)], 0)
    return s.p.add(made, none)


# ------------------------------------------------------------------------------------------------ state spaces
def _side_by_side(mut s: RuleStatement, a: Int, b: Int, c: Int, d: Int) raises -> Int:
    """The matrix ((a, b), (c, d)) of blocks."""
    var above = s.p.join([a, b], 1)
    var below = s.p.join([c, d], 1)
    return s.p.join([above, below], 0)


def _by_gain(mut s: RuleStatement, m: Int, gain: Int, right: Bool) raises -> Int:
    """m times a gain, a number or a matrix, on the right or on the left."""
    if s.p.shapes[gain].count() == 1:
        return s.p.mul(m, s.p.reshape(gain, [1, 1]))
    return s.p.matmul(m, gain) if right else s.p.matmul(gain, m)


def _blocks(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    var c = s.arg(String("C"))
    var d = s.arg(String("D"))
    if a < 0 or b < 0 or c < 0 or d < 0 or call.output > 3:
        return -1
    if s.p.rank(a) != 2 or s.p.rank(b) != 2 or s.p.rank(c) != 2 or s.p.rank(d) != 2:
        return -1
    var gain = s.arg(String("K"))
    var parts: List[Int] = [a, b, c, d]
    if name == "system_series" or name == "system_parallel" or name == "system_difference":
        var a2 = s.arg(String("other_A"))
        var b2 = s.arg(String("other_B"))
        var c2 = s.arg(String("other_C"))
        var d2 = s.arg(String("other_D"))
        if a2 < 0 or b2 < 0 or c2 < 0 or d2 < 0:
            return -1
        var n = s.p.dim(a, 0)
        var m = s.p.dim(a2, 0)
        var low = s.p.full([m, n], Float32(0))
        if name == "system_series":
            parts[0] = _side_by_side(s, a, s.p.matmul(b, c2), low, a2)
            parts[1] = s.p.join([s.p.matmul(b, d2), b2], 0)
            parts[2] = s.p.join([c, s.p.matmul(d, c2)], 1)
            parts[3] = s.p.matmul(d, d2)
        else:
            if name == "system_difference":
                c2 = s.p.scale(c2, Float32(-1))
                d2 = s.p.scale(d2, Float32(-1))
            parts[0] = _side_by_side(s, a, s.p.full([n, m], Float32(0)), low, a2)
            parts[1] = s.p.join([b, b2], 0)
            parts[2] = s.p.join([c, c2], 1)
            parts[3] = s.p.add(d, d2)
    elif name == "system_negated" or name == "system_offset_from":
        parts[2] = s.p.scale(c, Float32(-1))
        parts[3] = s.p.scale(d, Float32(-1))
        if name == "system_offset_from":
            if gain < 0:
                return -1
            parts[3] = s.p.add(parts[3], gain if s.p.rank(gain) == 2 else s.p.reshape(gain, [1, 1]))
    elif name == "system_ss_to_discrete":
        return _to_discrete(call, s, parts)
    else:
        if gain < 0 or (s.p.rank(gain) != 2 and s.p.shapes[gain].count() != 1):
            return -1
        if name == "system_divided":
            gain = s.p.reciprocal(gain)
        if name == "system_offset" or name == "system_offset_less":
            var by = gain if s.p.rank(gain) == 2 else s.p.reshape(gain, [1, 1])
            parts[3] = s.p.add(d, by) if name == "system_offset" else s.p.sub(d, by)
        elif name == "system_scaled_output":
            parts[2] = _by_gain(s, c, gain, False)
            parts[3] = _by_gain(s, d, gain, False)
        else:
            parts[1] = _by_gain(s, b, gain, True)
            parts[3] = _by_gain(s, d, gain, True)
    # (a matrix that does not move with an argument has the gradient 0 there, and it is said to be)
    return _beside(s, parts[call.output])


def _to_discrete(call: RuleCall, mut s: RuleStatement, parts: List[Int]) raises -> Int:
    var step = call.real("new_dt", 1.0)
    var how = call.text("method", String("zoh"))
    var n = s.p.dim(parts[0], 0)
    var m = s.p.dim(parts[1], 1)
    var a = s.p.scale(parts[0], Float32(step))
    var b = s.p.scale(parts[1], Float32(step))
    var keys: List[String] = [String("a"), String("b")]
    var made = -1
    if how == "zoh":
        if call.output < 2:
            var above = s.p.join([a, b], 1)
            var whole = s.p.join([above, s.p.full([m, n + m], Float32(0))], 0)
            var grown = s.call(String("linalg.expm"), [String("A")], [whole], [n + m, n + m])
            var rows = s.p.narrow(grown, 0, 0, n)
            made = s.p.narrow(rows, 1, 0, n) if call.output == 0 else s.p.narrow(rows, 1, n, m)
        else:
            made = parts[call.output]
    else:
        var alpha = 0.5
        if how == "euler" or how == "forward_diff":
            alpha = 0.0
        elif how == "backward_diff":
            alpha = 1.0
        elif how == "gbt":
            alpha = call.real("alpha", 0.5)
        elif how != "bilinear" and how != "tustin":
            return -1
        var unit = s.p.pattern(n, RULE_EQ)
        var left = s.p.sub(unit, s.p.scale(a, Float32(alpha)))
        if call.output == 0:
            var right = s.p.add(unit, s.p.scale(a, Float32(1.0 - alpha)))
            made = s.call(String("linalg.solve"), keys, [left, right], [n, n])
        elif call.output == 1:
            made = s.call(String("linalg.solve"), keys, [left, b], [n, m])
        else:
            var q = s.p.dim(parts[2], 0)
            var turned = s.p.transpose(left)
            var solved = s.call(String("linalg.solve"), keys, [turned, s.p.transpose(parts[2])], [n, q])
            var c = s.p.transpose(solved)
            if call.output == 2:
                made = c
            else:
                # D + alpha C (I - alpha dt A)^-1 dt B
                made = s.p.add(parts[3], s.p.scale(s.p.matmul(c, b), Float32(alpha)))
    return _beside(s, made)


def _steady(mut s: RuleStatement, b_in: Int, a_in: Int) raises -> Int:
    var k = max(s.p.dim(b_in, 0), s.p.dim(a_in, 0))
    if k < 2 or k > _MOST_DEGREE:
        return -1
    var a = s.p.pad(_over_first(s, a_in, a_in), 0, 0, k - s.p.dim(a_in, 0))
    var b = s.p.pad(_over_first(s, b_in, a_in), 0, 0, k - s.p.dim(b_in, 0))
    # I less the transposed companion matrix: its first column holds -a_1 .., the ones stand above the diagonal
    var n = k - 1
    var unit = s.p.pattern(n, RULE_EQ)
    var tail = s.p.narrow(a, 0, 1, n)
    var column = s.p.reshape(tail, [n, 1])
    var system = unit
    if n > 1:
        var above = s.p.pad(s.p.narrow(unit, 1, 0, n - 1), 1, 1, 0)
        system = s.p.sub(unit, above)
    system = s.p.add(system, s.p.pad(column, 1, 0, n - 1))
    var lead = s.p.narrow(b, 0, 0, 1)
    var right = s.p.sub(s.p.narrow(b, 0, 1, n), s.p.mul(tail, lead))
    var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.reshape(right, [n, 1])], [n, 1])
    return s.p.line(solved)


def _steady_sections(mut s: RuleStatement) raises -> Int:
    var sos = s.arg(String("sos"))
    if sos < 0 or s.p.rank(sos) != 2 or s.p.dim(sos, 0) > _MOST_DEGREE:
        return -1
    var rows = List[Int]()
    var gain = s.constant(1.0)
    for k in range(s.p.dim(sos, 0)):  # small-loop(the sections)
        var row = s.p.reshape(s.p.narrow(sos, 0, k, 1), [6])
        var b = s.p.narrow(row, 0, 0, 3)
        var a = s.p.narrow(row, 0, 3, 3)
        var own = s.p.mul(_steady(s, b, a), gain)
        rows.append(s.p.reshape(own, [1, 2]))
        gain = s.p.mul(gain, s.p.div(s.total(b), s.total(a)))
    return s.p.join(rows, 0)


# ------------------------------------------------------------------------------------------------ responses
def _times_pair(mut s: RuleStatement, mut re: Int, mut im: Int, x: Int, y: Int) raises:
    """(re + i im) (x + i y)."""
    var first = s.p.sub(s.p.mul(re, x), s.p.mul(im, y))
    var second = s.p.add(s.p.mul(re, y), s.p.mul(im, x))
    re = first
    im = second


def _over_pair(mut s: RuleStatement, mut re: Int, mut im: Int, x: Int, y: Int) raises:
    """(re + i im) / (x + i y)."""
    var size = s.p.add(s.p.mul(x, x), s.p.mul(y, y))
    var first = s.p.add(s.p.mul(re, x), s.p.mul(im, y))
    var second = s.p.sub(s.p.mul(im, x), s.p.mul(re, y))
    re = s.p.div(first, size)
    im = s.p.div(second, size)


def _in_powers(mut s: RuleStatement, line: Int, angles: Int, mut re: Int, mut im: Int) raises:
    """sum c_k e^(-i k w) at each angle w."""
    var count = s.p.dim(line, 0)
    var places = _counting(s.p, count)
    var turns = s.p.mul(s.p.reshape(angles, [s.p.dim(angles, 0), 1]), s.p.reshape(places, [1, count]))
    var column = s.p.reshape(line, [count, 1])
    re = s.p.line(s.p.matmul(s.cos(turns), column))
    im = s.p.scale(s.p.line(s.p.matmul(s.sin(turns), column)), Float32(-1))


def _response(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var analog = name == "freqs" or name == "freqs_zpk"
    var at = s.arg(String("worN"))  # (the frequencies as a tensor: an analog response's alone)
    if at >= 0 and s.p.rank(at) != 1:
        return -1
    if call.output == 0:
        if analog and not _listed(call):
            return -1
        var y = s.p.line(s.answer) if at < 0 else at  # (the frequencies answered are the ones given)
        for k in range(len(s.given)):  # small-loop(the filter's arrays: the frequencies do not move with them)
            y = s.p.add(y, s.total(s.p.scale(s.given[k], Float32(0))))
        return y
    if not call.complex or call.output != 1 or (analog and not _listed(call)):
        return -1
    for k in range(len(s.given)):  # small-loop(the filter's arrays)
        if s.array_keys[k] != "k" and s.p.rank(s.given[k]) != (2 if name == "freqz_sos" or name == "sosfreqz" else 1):
            return -1
    var angles = at if at >= 0 else s.p.line(s.others[0])
    var m = s.p.dim(angles, 0)
    if not analog:
        angles = s.p.scale(angles, Float32(6.283185307179586 / call.real("fs", 6.283185307179586)))
    var re = -1
    var im = -1
    var x = -1
    var y = -1
    if name == "freqz":
        _in_powers(s, s.arg(String("b")), angles, re, im)
        if s.arg(String("a")) >= 0 or call.at("a") >= 0:  # (a denominator of one number is a number)
            _in_powers(s, s.number_or(call, String("a"), 1.0), angles, x, y)
            _over_pair(s, re, im, x, y)
    elif name == "freqz_sos" or name == "sosfreqz":
        var sos = s.arg(String("sos"))
        re = s.p.full([m], Float32(1))
        im = s.p.full([m], Float32(0))
        for k in range(s.p.dim(sos, 0)):  # small-loop(the sections)
            var row = s.p.reshape(s.p.narrow(sos, 0, k, 1), [6])
            _in_powers(s, s.p.narrow(row, 0, 0, 3), angles, x, y)
            _times_pair(s, re, im, x, y)
            _in_powers(s, s.p.narrow(row, 0, 3, 3), angles, x, y)
            _over_pair(s, re, im, x, y)
    elif name == "freqs":
        _horner(s, s.arg(String("b")), angles, re, im)
        _horner(s, s.arg(String("a")), angles, x, y)
        _over_pair(s, re, im, x, y)
    else:
        # the point each root is taken from: e^(i w), or i w
        var at_re = s.p.full([m], Float32(0)) if analog else s.cos(angles)
        var at_im = angles if analog else s.sin(angles)
        var gain = s.arg(String("k"))
        re = s.p.full([m], Float32(call.real("k", 1.0))) if gain < 0 else _spread(s.p, s.p.line(gain), [m])
        im = s.p.full([m], Float32(0))
        var words: List[String] = [String("z"), String("p")]
        for side in range(2):  # small-loop(the zeros, then the poles)
            var roots = s.arg(words[side])
            if roots < 0 or s.p.dim(roots, 0) > _MOST_DEGREE:
                return -1
            for k in range(s.p.dim(roots, 0)):  # small-loop(the roots)
                var apart = s.p.sub(at_re, s.p.narrow(roots, 0, k, 1))
                if side == 0:
                    _times_pair(s, re, im, apart, at_im)
                else:
                    _over_pair(s, re, im, apart, at_im)
    if at >= 0:  # (a response that is one number at every frequency has the gradient 0 in them, and it is said to be)
        re = s.p.add(re, s.p.scale(angles, Float32(0)))
    return s.p.join([s.p.reshape(re, [m, 1]), s.p.reshape(im, [m, 1])], 1)


def _listed(call: RuleCall) -> Bool:
    """The frequencies are given, as numbers of the call or a tensor, not a count of them the filter's roots place."""
    if call.array("worN") >= 0:
        return True
    var at = call.at("worN")
    return at >= 0 and len(call.values[at].numbers) > 0


def _horner(mut s: RuleStatement, line: Int, angles: Int, mut re: Int, mut im: Int) raises:
    """The polynomial `line`, highest power first, at i w: (re + i im) i w = -im w + i re w, then the next coefficient."""
    var m = s.p.dim(angles, 0)
    re = _spread(s.p, s.p.narrow(line, 0, 0, 1), [m])
    im = s.p.full([m], Float32(0))
    for k in range(1, s.p.dim(line, 0)):  # small-loop(the coefficients)
        var turned = s.p.scale(s.p.mul(im, angles), Float32(-1))
        im = s.p.mul(re, angles)
        re = s.p.add(turned, s.p.narrow(line, 0, k, 1))


# ------------------------------------------------------------------------------------------------ waves
def _in_turns(mut s: RuleStatement, turns: String, names: List[String], values: List[Int]) raises -> Int:
    """The cosine of a phase given in turns, its whole turns taken away."""
    return s.formula(String("W=") + turns + ";cos(6.283185307179586*(W-floor(W)))", names, values)


def _wave(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if name == "vectorstrength":
        var events = s.arg(String("events"))
        var period = s.arg(String("period"))
        if events < 0 or period < 0 or s.p.rank(events) != 1 or call.output > 1:
            return -1
        var count = s.p.shapes[period].count()
        var turns = s.p.div(s.p.reshape(events, [1, s.p.dim(events, 0)]), s.p.reshape(period, [count, 1]))
        var angles = s.formula(String("6.283185307179586*(t-floor(t))"), [String("t")], [turns])
        var c = s.mean(s.cos(angles), [1])
        var t = s.mean(s.sin(angles), [1])
        var size = s.p.add(s.p.mul(c, c), s.p.mul(t, t))
        if call.output == 0:
            return s.p.sqrt(size)
        # the angle of (c, t): (c dt - t dc) / size
        var y = s.p.reshape(s.answer, [count, 1])
        y = s.along(y, t, s.p.div(c, size))
        return s.along(y, c, s.p.scale(s.p.div(t, size), Float32(-1)))
    var t = s.arg(String("x") if name == "gauss_spline" else String("t"))
    if t < 0:
        return -1
    if name == "gauss_spline":
        var v = s.constant((Float64(call.whole("n", 0)) + 1.0) / 12.0)
        return s.formula(String("0.3989422804014327/sqrt(v)*exp(-0.5*x*x/v)"), [String("x"), String("v")], [t, v])
    if name == "sawtooth":
        var width = s.number_or(call, String("width"), 1.0)
        return s.formula(String("P=t*0.15915494309189535;P=P-floor(P);where(lt(P,w),2*P/w-1,(w+1-2*P)/(1-w))"),
                         [String("t"), String("w")], [t, width])
    if name == "gausspulse":
        # the envelope exp(-a t^2), a = -(pi fc bw)^2 / (4 log(10^(bwr / 20)))
        var fc = call.real("fc", 1000.0)
        var bw = call.real("bw", 0.5)
        var spread = -(3.141592653589793 * fc * bw) * (3.141592653589793 * fc * bw) / (
            4.0 * 2.302585092994046 * call.real("bwr", -6.0) / 20.0)
        var names: List[String] = [String("t"), String("a"), String("f")]
        var values: List[Int] = [t, s.constant(spread), s.constant(fc)]
        var quadrature = call.truth("retquad", False)
        if call.output == 0:
            return s.formula(String("W=f*t;exp(-a*t*t)*cos(6.283185307179586*(W-floor(W)))"), names, values)
        if call.output == 1 and quadrature:
            return s.formula(String("W=f*t;exp(-a*t*t)*sin(6.283185307179586*(W-floor(W)))"), names, values)
        return s.formula(String("exp(-a*t*t)"), names, values)
    var phi = s.constant(call.real("phi", 0.0) / 360.0)
    if name == "sweep_poly":
        var at = call.at("poly")
        if at < 0:
            return -1
        var given = call.values[at].numbers.copy()
        if len(given) == 0:
            given.append(call.values[at].number)
        # the integral of the frequency, by Horner's rule
        var degree = len(given)
        var turns = s.p.full(s.p.dims(t), Float32(given[0] / Float64(degree))) if s.p.rank(t) > 0 else s.constant(given[0] / Float64(degree))
        for k in range(1, degree):  # small-loop(the polynomial's coefficients)
            var grown = s.p.mul(turns, t)
            turns = s.p.add(grown, s.p.number(grown, Float32(given[k] / Float64(degree - k))))
        turns = s.p.mul(turns, t)
        return _in_turns(s, String("p+q"), [String("p"), String("q")], [turns, phi])
    var how = call.text("method", String("linear"))
    var names: List[String] = [String("t"), String("a"), String("b"), String("c"), String("q")]
    var values: List[Int] = [t, s.constant(call.real("f0", 0.0)), s.constant(call.real("f1", 0.0)),
                             s.constant(call.real("t1", 1.0)), phi]
    if how == "linear" or how == "lin" or how == "li":
        return _in_turns(s, String("(a+0.5*(b-a)*t/c)*t+q"), names, values)
    if how == "quadratic" or how == "quad" or how == "q":
        if call.truth("vertex_zero", True):
            return _in_turns(s, String("(a+(b-a)*(t/c)*(t/c)/3)*t+q"), names, values)
        return _in_turns(s, String("b*t+(b-a)/(c*c)*((c-t)*(c-t)*(c-t)-c*c*c)/3+q"), names, values)
    if how == "logarithmic" or how == "log" or how == "lo":
        if call.real("f0", 0.0) == call.real("f1", 0.0):
            return _in_turns(s, String("a*t+q"), names, values)
        return _in_turns(s, String("c*a/log(b/a)*expm1(t/c*log(b/a))+q"), names, values)
    if how != "hyperbolic" and how != "hyp":
        return -1
    if call.real("f0", 0.0) == call.real("f1", 0.0):
        return _in_turns(s, String("a*t+q"), names, values)
    return _in_turns(s, String("a*b*c/(a-b)*log(abs(1-t*(b-a)/(b*c)))+q"), names, values)


# ------------------------------------------------------------------------------------------------ signals
def _wiener(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("im"))
    if x < 0 or s.p.rank(x) < 1:
        return -1
    var sizes = call.whole_list("mysize")
    if len(sizes) == 0:
        sizes.append(3)
    for k in range(len(sizes)):  # small-loop(the window's lengths)
        if sizes[k] < 1 or sizes[k] % 2 == 0 or sizes[k] > _MOST_DEGREE:
            return -1
    if len(sizes) != 1 and len(sizes) != s.p.rank(x):
        return -1
    for k in range(s.p.rank(x)):  # small-loop(the array's axes)
        if (sizes[k] if len(sizes) > 1 else sizes[0]) // 2 >= s.p.dim(x, k):
            return -1  # (a window that reaches past both ends: a shift would crop more than there is)
    var middle = _window_mean(s, x, sizes)
    var squares = _window_mean(s, s.p.mul(x, x), sizes)
    var spread = s.p.sub(squares, s.p.mul(middle, middle))
    var noise: Int
    if call.at("noise") >= 0:
        noise = s.constant(call.real("noise", 0.0))
    else:
        noise = s.p.scale(s.total(spread), Float32(1.0 / Float64(s.p.shapes[x].count())))
    return s.formula(String("where(lt(v,n),m,m+(x-m)*(1-n/v))"), [String("x"), String("m"), String("v"), String("n")],
                     [x, middle, spread, noise])


def _window_mean(mut s: RuleStatement, x: Int, sizes: List[Int]) raises -> Int:
    """The mean of x over a window of odd lengths about each place, zeros past the edges."""
    var made = x
    for axis in range(s.p.rank(x)):  # small-loop(the array's axes)
        var size = sizes[axis] if len(sizes) > 1 else sizes[0]
        var total = made
        for k in range(1, size // 2 + 1):  # small-loop(half the window's length)
            var later = s.p.pad(made, axis, -k, k)
            var earlier = s.p.pad(made, axis, k, -k)
            total = s.p.add(s.p.add(total, later), earlier)
        made = s.p.scale(total, Float32(1.0 / Float64(size)))
    return made


def _deconvolved(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("signal"))
    var by = s.arg(String("divisor"))
    if x < 0 or by < 0 or s.p.rank(x) != 1 or s.p.rank(by) != 1 or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(by, 0)
    if d > n:
        return -1
    var count = n - d + 1
    var impulse = s.p.pad(s.constant(1.0), 0, 0, count - 1)
    var keys: List[String] = [String("b"), String("a"), String("x")]
    var quotient = s.call(String("signal.lfilter"), keys, [x, by, impulse], [count])
    if call.output == 0:
        return quotient
    var product = s.call(String("signal.convolve"), [String("in1"), String("in2")], [by, quotient], [n])
    return s.p.sub(x, product)


def _smoothed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """whittaker_henderson by the equation its answer x solves, A x = W y with A = W + lamb D'D (D the differences of `order`), at x
    itself: what moves is what is left of the equation there, W (y - x) - lamb D'(D x), through the inverse of A. So the
    backward is one solve with A, which is symmetric, v = A^-1 g, and the gradients are W v in y, v (y - x) in the weights and
    -(D v)'(D x) in lamb. Both forms of the solve are bands in float64 along the signal, of any length:
      no weights   this same function of g at the same penalty
      weights      this function answers A^-1 (W z), which no z makes A^-1 g where a weight is 0, so `_weighted_solve`"""
    var y = s.arg(String("signal"))
    var lamb = s.arg(String("lamb"))  # (the penalty as a tensor; else a number of the call)
    if y < 0 or s.p.rank(y) != 1 or s.arg(String("order")) >= 0 or call.is_text("lamb"):
        return -1
    if (lamb < 0 and call.at("lamb") < 0) or (lamb >= 0 and s.p.shapes[lamb].count() != 1):
        return -1  # ('reml', given or by default; more than one penalty)
    if call.output == 1:  # (the penalty used is the one given: it moves with a tensor lamb alone)
        return _beside(s, s.p.line(lamb if lamb >= 0 else s.answer))
    var n = s.p.dim(y, 0)
    var order = call.whole("order", 2)
    var w = s.arg(String("weights"))
    if call.output != 0 or order < 1 or order >= n:
        return -1
    var x = s.hold(s.p.line(s.answer))
    var factor = s.p.line(lamb) if lamb >= 0 else s.constant(call.real("lamb", 0.0))
    var bend = x
    for k in range(order):  # small-loop(the order of the differences)
        bend = s.p.sub(s.p.narrow(bend, 0, 1, n - 1 - k), s.p.narrow(bend, 0, 0, n - 1 - k))
    var pull = s.p.mul(bend, factor)
    for _ in range(order):  # small-loop(as above, each difference turned over)
        pull = s.p.sub(s.p.pad(pull, 0, 1, 0), s.p.pad(pull, 0, 0, 1))
    var apart = s.p.sub(y, x)
    if w < 0:
        var left = s.p.sub(apart, pull)
        var members = String("\"order\": ") + String(order) + ", "
        var args = List[Int]()
        if lamb >= 0:
            # (of no axis: a tensor with one reaches a call inside a rule as a list, which lamb does not take)
            args.append(s.hold(s.p.reshape(factor, List[Int]())))
            members += String("\"lamb\": {\"@value\": 0}, ")
        else:
            members += String("\"lamb\": ") + rule_number_text(call.values[call.at("lamb")]) + ", "
        args.append(left)
        members += rule_mark(String("signal"), len(args) - 1)
        return s.linear(String("signal.whittaker_henderson"), args, members, members, [n])
    if s.side == 1:
        var flat = s.formula(String("eq(L,0)*eq(w,0)"), [String("L"), String("w")], [factor, w])
        s.refuse(flat, String("lamb is 0 beside a weight of 0, where the smoothed signal jumps"))
    var left = s.p.sub(s.p.mul(w, apart), pull)
    return _weighted_solve(s, w, factor, left, n, order)


def _weighted_solve(mut s: RuleStatement, w: Int, factor: Int, right: Int, n: Int, order: Int) raises -> Int:
    """v = (W + lamb D'D)^-1 right, linear in `right`: with u = lamb D v it is the banded system
        W v + D' u = right,   D v - u / lamb = 0,
    in the order v_0, u_0, v_1, u_1, .. (u past its n - order places: u = 0), by linalg.solve_banded. Its numbers are the weights,
    whole numbers and one quotient, each a float32, where the band of W + lamb D'D itself would be rounded: at a penalty of 1e7
    times the weights that rounding is as large as they are. The matrix is symmetric in all that is read, so the adjoint is the
    same solve. A penalty below 1e-30 is taken as 1e-30."""
    var half = 2 * order - 1  # (the diagonals on each side of the main one)
    var most = n - order
    var over = s.p.scale(s.p.reciprocal(s.most_of(factor, s.constant(1e-30))), Float32(-1))
    var own = s.p.join([_spread(s.p, s.p.reshape(over, [1, 1]), [1, most]), s.p.full([1, order], Float32(1))], 1)
    var steps: List[Float64] = [1.0]  # the difference of `order`, the last place's coefficient first
    var one: List[Float64] = [1.0, -1.0]
    for _ in range(order):  # small-loop(the order of the differences)
        steps = _times(steps, one)
    var none = s.p.full([1, n], Float32(0))
    var evens = List[Int]()  # by diagonal, the columns of v
    var odds = List[Int]()  # and those of u
    for r in range(2 * half + 1):  # small-loop(the band's diagonals, 4 order - 1)
        var even = none
        var odd = none
        if r == half:
            even = s.p.reshape(w, [1, n])
            odd = own
        elif r % 2 == 0:
            var m = (half + 1 - r) // 2  # (row u_i, column v_(i + m))
            var q = (r - half + 1) // 2  # (row v_(i + q), column u_i)
            if r <= half + 1:
                even = s.p.pad(s.p.full([1, most], Float32(steps[order - m])), 1, m, order - m)
            if r >= half - 1:
                odd = s.p.pad(s.p.full([1, most], Float32(steps[order - q])), 1, 0, order)
        evens.append(even)
        odds.append(odd)
    var rows = 2 * half + 1
    var both = s.p.join([s.p.reshape(s.p.join(evens, 0), [rows, n, 1]), s.p.reshape(s.p.join(odds, 0), [rows, n, 1])], 2)
    var band = s.hold(s.p.reshape(both, [rows, 2 * n]))
    var side = s.p.reshape(s.p.pad(s.p.reshape(right, [n, 1]), 1, 0, 1), [2 * n])
    var members = String("\"l\": ") + String(half) + ", \"u\": " + String(half) + ", " + rule_mark(String("ab"), 0)
    members += ", " + rule_mark(String("b"), 1)
    var solved = s.linear(String("linalg.solve_banded"), [band, side], members, members, [2 * n])
    return s.p.line(s.p.narrow(s.p.reshape(solved, [n, 2]), 1, 0, 1))

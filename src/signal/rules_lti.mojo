# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LINEAR SYSTEM'S RESPONSES AND ITS SAMPLED FORM AS FORMULAS OF ITS NUMBERS (lane w1246, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), of scipy.signal. A system is the items s0 .. s3 (a discrete one's dt after them):
b and a; zeros, poles and gain; or A, B, C and D.

  freqresp, bode,      H at s = i w, or at z = e^(i w): b / a; k prod (s - z) / prod (s - p); C (s I - A)^-1 B + D. The last is moved from the
  dfreqresp, dbode     answer: with x = (s I - A)^-1 B and y = C (s I - A)^-1 held, dH = dC x + y (dB - (ds I - dA) x) + dD, the complex system
                       written as a real one of twice the order. mag = 10 log10 |H|^2, and the phase moves by Im (dH / H)
  group_delay          Re (sum k b_k z^-k / sum b_k z^-k) less the same of a
  impulse, step        C exp(A t) (x0 + B); C (exp(A t) x0 + integral of exp(A s) B) + D, that integral a block of the exponential of
                       ((A, B), (0, 0)) t: one stack of matrices, a time each
  dimpulse, dstep      the powers of A by doubling: sums of C A^j B u_(k - 1 - j), u the pulse or the ones at the steps, or read between the
                       times the call lists
  cont2discrete        'zoh', 'foh' (the triangle hold) and 'impulse' by exponentials; the bilinear rules by solves with I - alpha dt A.
                       A system given by b and a: the sampled matrices' transfer function; by zeros, poles and gain: each pole is
                       e^(p dt) or its bilinear image, the zeros roots of the sampled numerator

A GRID THE SYSTEM PLACES. freqresp and bode without w: the ends are the poles rounded to decades, so the frequencies stand (they are the
function's own other answer). impulse and step without T: seven times over the least |Re pole|, which moves with the pole.
The frequencies freqresp and bode place are a step function of the poles, and the number of steps dimpulse and dstep take to a given last
time is one of dt: a gradient there is refused, never answered as 0. A response at a pole of the system, and a repeated pole
where it places the times, are refused in words.
CARE: signal/rules_roots.mojo's; the loops are over coefficients, roots and states; times and frequencies are axes of the values.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _index
from autograd.rule_text import rule_cut, rule_row
from signal.rules_forms import roots_answered
from signal.rules_roots import (
    Pair, ROOTS_MOST, first_present, given_setting, matrix_arg, moved_characteristic, moved_roots, moved_transfer, pair_add, pair_answer, pair_div, pair_given, pair_join,
    pair_mul, pair_nearest, pair_number, pair_of_rows, pair_part, pair_product, pair_repeated, pair_scale, pair_sub, pair_times,
    polynomial_at, served_beside, setting,
)
from signal.rules_signal2 import _constant as rule_numbers  # (a list of the call's numbers as one value)

#: the rules' numbers in the family's table (signal/rule_rows_signal.mojo): the responses, whose times and frequencies are lines, and
#: the sampled form, whose settings are numbers
comptime FN_RULE_RESPONSES = 20412
comptime FN_RULE_SAMPLED = 20413

#: the functions, and what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime LTI_SERVES: StaticString = """
signal.freqresp|s0, s1, s2, s3 and w
signal.bode|s0, s1, s2, s3 and w
signal.dfreqresp|s0, s1, s2, s3 and w
signal.dbode|s0, s1, s2, s3, s4 and w
signal.group_delay|b, a, w and fs
signal.impulse|s0, s1, s2, s3, X0 and T
signal.step|s0, s1, s2, s3, X0 and T
signal.dimpulse|s0, s1, s2, s3, s4 and x0 (the sampling time where no times are given; times as a list that begins at 0)
signal.dstep|s0, s1, s2, s3, s4 and x0 (the sampling time where no times are given; times as a list that begins at 0)
signal.cont2discrete|s0, s1, s2, s3, dt and alpha
"""

# the session's operation the kit has no method for (autograd/function_rule_state.mojo _CUMSUM)
comptime _CUMSUM = 75
#: the most numbers of one stack of matrices a rule writes (256 MB)
comptime _MOST_NUMBERS = 67108864
comptime _POLE_WORDS = "a frequency is at a pole of the system, or as good as there in float32"


def fn_lti_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(LTI_SERVES, name, row) < 0:
        return -1
    return FN_RULE_SAMPLED if name == "signal.cont2discrete" else FN_RULE_RESPONSES


def fn_lti_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(LTI_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_lti_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The denominator beside the sampled numerator; the frequencies a continuous system placed, beside its response."""
    if (call.name == "signal.freqresp" or call.name == "signal.bode") and call.output > 0:
        if call.array("w") < 0 and call.at("w") < 0:
            outputs.append(0)
            dims.append([call.out_shape.d[0]])
    if call.name == "signal.cont2discrete" and call.output == 0:
        var last = call.out_shape.dims()
        outputs.append(1)
        dims.append([last[len(last) - 1]])


def fn_lti_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    var made = -1
    if name == "group_delay":
        made = _delay(call, s)
    elif name == "cont2discrete":
        made = _sampled(call, s)
    else:
        var discrete = name.startswith("d")
        var one = _system(call, s, discrete)
        if one.form == 0:
            return -1
        if name == "impulse" or name == "step":
            made = _through_time(call, s, one, name == "impulse")
        elif name == "dimpulse" or name == "dstep":
            made = _through_steps(call, s, one, name == "dimpulse")
        else:
            made = _response(call, s, one, discrete, name == "bode" or name == "dbode")
    return -1 if made < 0 else served_beside(s, made, LTI_SERVES, call.name)


# ================================================================================================ the system
struct _System(Copyable, Movable):
    """The items as values: form 2 (b, a), 3 (z, p, k) or 4 (A, B, C, D); 0: none this module reads. `items`: how many there are
    before dt."""
    var form: Int
    var b: Int
    var a: Int
    var z: Pair
    var p: Pair
    var k: Int
    #: A (n, n), B (n, inputs), C (outputs, n), D (outputs, inputs): of form 4 as given; of the others by `_as_states`
    var parts: List[Int]
    var step: Int

    def __init__(out self):
        self.form = 0
        self.b = -1
        self.a = -1
        self.z = Pair(0, -1, -1)
        self.p = Pair(0, -1, -1)
        self.k = -1
        self.parts = List[Int]()
        self.step = -1


def _item(k: Int) -> String:
    return String("s") + String(k)


def _system(call: RuleCall, mut s: RuleStatement, discrete: Bool) raises -> _System:
    var made = _System()
    var given = 0
    while given < 5 and given_setting(s, call, _item(given)):  # small-loop(at most five items)
        given += 1
    var form = given - 1 if discrete else given
    if form < 2 or form > 4:
        return made^
    if discrete:
        made.step = setting(s, call, _item(form), 1.0)
        if s.p.dim(made.step, 0) != 1:
            return made^
    if form == 4:
        for k in range(4):  # small-loop(the four matrices)
            var one = matrix_arg(s, call, _item(k))
            if one < 0:
                return made^
            made.parts.append(one)
        if s.p.dim(made.parts[0], 0) > ROOTS_MOST and call.name != "signal.cont2discrete":
            return made^
    elif form == 3:
        made.z = pair_given(s, call, _item(0))
        made.p = pair_given(s, call, _item(1))
        made.k = setting(s, call, _item(2), 1.0)
        if made.z.n < 0 or made.p.n < 0 or max(made.z.n, made.p.n) > ROOTS_MOST or s.p.dim(made.k, 0) != 1:
            return made^
    else:
        made.b = matrix_arg(s, call, _item(0))
        var under = matrix_arg(s, call, _item(1))
        if made.b < 0 or under < 0 or max(s.p.dim(made.b, 1), s.p.shapes[under].count()) > 512:
            return made^
        made.a = s.p.line(under)
    made.form = form
    return made^


def _as_states(mut s: RuleStatement, system: _System) raises -> List[Int]:
    """The matrices of the system: given, or the controller form SciPy's tf2ss makes of b / a (A = (-a_1 .. -a_n; I), C = b_1.. - b_0 a_1..,
    D = b_0, both over a_0); empty where b is longer than a, or a of more states than a rule writes out."""
    if system.form == 4:
        return system.parts.copy()
    var b = system.b
    var a = system.a
    if system.form == 3:
        var top = pair_product(s, system.z)
        b = s.p.reshape(s.p.mul(top.re, system.k), [1, system.z.n + 1])
        a = pair_product(s, system.p).re
    var k = s.p.dim(a, 0)
    var rows = s.p.dim(b, 0)
    if s.p.dim(b, 1) > k or k > ROOTS_MOST + 1:
        return List[Int]()
    var lead = s.p.narrow(a, 0, 0, 1)
    b = s.p.div(b, lead)
    if k == 1:  # (no state: SciPy's one state that stays 0)
        return [s.p.full([1, 1], Float32(0)), s.p.full([1, 1], Float32(0)), s.p.full([rows, 1], Float32(0)), b]
    b = s.p.pad(b, 1, k - s.p.dim(b, 1), 0)
    var n = k - 1
    var tail = s.p.reshape(s.p.div(s.p.narrow(a, 0, 1, n), lead), [1, n])
    var unit = s.p.pattern(n, RULE_EQ)
    var first = s.p.scale(tail, Float32(-1))
    if n > 1:
        first = s.p.join([first, s.p.narrow(unit, 0, 0, n - 1)], 0)
    var direct = s.p.narrow(b, 1, 0, 1)
    var shown = s.p.sub(s.p.narrow(b, 1, 1, n), s.p.matmul(direct, tail))
    return [first, s.p.narrow(unit, 1, 0, 1), shown, direct]


# ================================================================================================ the frequency responses
def _response(call: RuleCall, mut s: RuleStatement, system: _System, discrete: Bool, levels: Bool) raises -> Int:
    var count = call.out_shape.count() // (2 if call.complex else 1)
    if count < 1 or call.output > (2 if levels else 1):
        return -1
    var listed = given_setting(s, call, String("w"))
    var w: Int
    if listed:
        w = setting(s, call, String("w"), 0.0)
        if s.p.dim(w, 0) != count:
            return -1
    elif discrete:
        var end = 6.283185307179586 if call.truth("whole", False) else 3.141592653589793
        w = s.p.scale(_counting(s.p, count), Float32(end / Float64(count)))
    else:  # (between two decades of the poles they stand)
        if call.output == 0:
            for k in range(4):  # small-loop(the system's items)
                if s.wants(_item(k)):
                    return -1
        w = s.p.scale(s.hold(s.p.line(s.answer if call.output == 0 else s.others[0])), Float32(1))
    if call.output == 0:
        # (the frequencies as they are listed: dbode's over dt)
        return s.p.div(w, system.step) if discrete and levels else w
    var h = _at_points(s, system, w, count, discrete)
    if h.n < 1:
        return -1
    if not levels:
        return pair_answer(s, call, h)
    var size = s.p.add(s.p.mul(h.re, h.re), s.p.mul(h.im, h.im))
    if call.output == 1:
        return s.p.scale(s.log(size), Float32(4.3429448190325175))
    # (atan2 has no name in a formula, and the turns between two frequencies are whole ones: the answer, and what it moves with)
    var known = s.hold(s.p.line(s.answer))
    var by = s.p.div(s.constant(57.29577951308232), size)
    var moved = s.along(known, h.im, s.p.mul(h.re, by))
    return s.along(moved, h.re, s.p.scale(s.p.mul(h.im, by), Float32(-1)))


def _at_points(mut s: RuleStatement, system: _System, w: Int, count: Int, discrete: Bool) raises -> Pair:
    """H at i w, or at e^(i w)."""
    var none = s.p.full([count], Float32(0))
    var point = Pair(count, s.cos(w), s.sin(w)) if discrete else Pair(count, none, w)
    if system.form == 2:
        if s.p.dim(system.b, 0) != 1:
            return Pair(0, -1, -1)
        var nb = s.p.dim(system.b, 1)
        var na = s.p.dim(system.a, 0)
        var top = polynomial_at(s, Pair(nb, s.p.line(system.b), s.p.full([nb], Float32(0))), point)
        var under = polynomial_at(s, Pair(na, system.a, s.p.full([na], Float32(0))), point)
        return pair_div(s, top, under)
    if system.form == 3:
        var made = pair_repeated(s, Pair(1, system.k, s.constant(0.0)), count)
        for i in range(max(system.z.n, system.p.n)):  # small-loop(the roots: a pole, then a zero, so that no product grows)
            if i < system.p.n:
                made = pair_div(s, made, pair_sub(s, point, pair_part(s, system.p, i, 1)))
            if i < system.z.n:
                made = pair_mul(s, made, pair_sub(s, point, pair_part(s, system.z, i, 1)))
        return made^
    var a = system.parts[0]
    var b = system.parts[1]
    var c = system.parts[2]
    var d = system.parts[3]
    var n = s.p.dim(a, 0)
    if s.p.dim(b, 1) != 1 or s.p.dim(c, 0) != 1 or count > _MOST_NUMBERS // (4 * n * n):
        return Pair(0, -1, -1)
    # (s I - A) x = B as ((r I - A, -m I), (m I, r I - A)) (Re x, Im x) = (B, 0), s = r + i m
    var unit = s.p.pattern(n, RULE_EQ)
    var zero = s.p.full([n, n], Float32(0))
    var along = _corners(s, unit, zero, zero, unit)
    var across = _corners(s, zero, s.p.scale(unit, Float32(-1)), unit, zero)
    var re = s.p.reshape(point.re, [count, 1, 1])
    var im = s.p.reshape(point.im, [count, 1, 1])
    var both = _corners(s, a, zero, zero, a)
    var system_at = s.p.sub(s.p.add(s.p.mul(along, re), s.p.mul(across, im)), both)
    var still = s.hold(system_at)
    var inverse = s.p.call(String("linalg.pinv"), [still], String("\"a\": {\"@input\": 0}"), [count, 2 * n, 2 * n])
    if s.side == 1:
        var off = s.formula(String("1-le(abs(a-b),0.001)"), [String("a"), String("b")], [s.p.matmul(still, inverse), along])
        s.refuse(off, String(_POLE_WORDS))
    var right = s.p.pad(b, 0, 0, n)
    var states = s.hold(s.p.matmul(inverse, right))
    # what is left of the equation at x, through the inverse: 0, and what it moves with
    var apart = s.p.sub(right, s.p.matmul(system_at, states))
    var x = s.p.add(states, s.p.matmul(inverse, apart))
    var none_c = s.p.full([1, n], Float32(0))
    var first = s.p.line(s.p.matmul(s.p.join([c, none_c], 1), x))
    var second = s.p.line(s.p.matmul(s.p.join([none_c, c], 1), x))
    return Pair(count, s.p.add(first, s.p.line(d)), second)


def _corners(mut s: RuleStatement, a: Int, b: Int, c: Int, d: Int) raises -> Int:
    """The matrix ((a, b), (c, d)) of blocks."""
    var above = s.p.join([a, b], 1)
    var below = s.p.join([c, d], 1)
    return s.p.join([above, below], 0)


def _slowness(mut s: RuleStatement, line: Pair, turn: Pair) raises -> Int:
    """Re (sum k c_k z^-k / sum c_k z^-k) at each z^-1 of `turn`."""
    var value = pair_repeated(s, pair_part(s, line, line.n - 1, 1), turn.n)
    var slope = pair_scale(s, value, Float64(line.n - 1))
    for back in range(1, line.n):  # small-loop(the coefficients, the last first)
        var k = line.n - 1 - back
        var one = pair_part(s, line, k, 1)
        value = pair_add(s, pair_mul(s, value, turn), one)
        slope = pair_add(s, pair_mul(s, slope, turn), pair_scale(s, one, Float64(k)))
    return pair_div(s, slope, value).re


def _delay(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var b = pair_given(s, call, String("b"))
    var a = pair_given(s, call, String("a"))
    var count = call.out_shape.count()
    if b.n < 1 or a.n < 1 or max(a.n, b.n) > 1024 or count < 1 or call.output > 1:
        return -1
    var tau = 6.283185307179586
    var rate = setting(s, call, String("fs"), tau)
    var w = s.arg(String("w"))
    var at = call.at("w")
    if w >= 0 or (at >= 0 and len(call.values[at].numbers) > 0):
        w = setting(s, call, String("w"), 0.0)
        if s.p.dim(w, 0) != count or (s.arg(String("w")) >= 0 and s.p.rank(s.arg(String("w"))) != 1):
            return -1
        if call.output == 0:
            return w
        w = s.p.scale(s.p.div(w, rate), Float32(tau))
    else:  # (a count of them, equally spaced)
        w = s.p.scale(_counting(s.p, count), Float32((tau if call.truth("whole", False) else 0.5 * tau) / Float64(count)))
        if call.output == 0:
            return s.p.scale(s.p.mul(w, rate), Float32(1.0 / tau))
    var turn = Pair(count, s.cos(w), s.p.scale(s.sin(w), Float32(-1)))
    return s.p.sub(_slowness(s, b, turn), _slowness(s, a, turn))


# ================================================================================================ the responses in time
def _start(call: RuleCall, mut s: RuleStatement, name: String, n: Int) raises -> Int:
    """The first state as a column (n, 1), -1 where the call gives none, -2 for one of another length."""
    if not given_setting(s, call, name):
        return -1
    var line = setting(s, call, name, 0.0)
    return s.p.reshape(line, [n, 1]) if s.p.dim(line, 0) == n else -2


def _placed_times(mut s: RuleStatement, parts: List[Int], count: Int) raises -> Int:
    """The times impulse and step take themselves: `count` from 0 to 7 / r, r the least |Re pole| (1 where that is 0)."""
    var n = s.p.dim(parts[0], 0)
    var words: List[String] = [String("A"), String("B"), String("C"), String("D")]
    var args: List[Int] = [s.hold(parts[0]), s.hold(parts[1]), s.hold(s.p.narrow(parts[2], 0, 0, 1)),
                           s.hold(s.p.narrow(parts[3], 0, 0, 1))]
    var members = String("")
    for k in range(4):  # small-loop(the four matrices)
        members += (String(", ") if k > 0 else String("")) + rule_mark(words[k], k)
    var known = s.p.output(s.p.call(String("signal.ss2tf"), args, members, [1, n + 1]), 1, [n + 1])
    var roots = pair_of_rows(s, s.p.output(s.p.call(String("signal.ss2zpk"), args, members, [n, 2]), 1, [n, 2]), n)
    var line = moved_characteristic(s, parts[0], known, n)
    var poles = moved_roots(s, Pair(n + 1, line, s.p.full([n + 1], Float32(0))), roots)
    var least = s.p.scale(s.p.largest(s.p.scale(s.p.abs(poles.re), Float32(-1)), [0]), Float32(-1))
    return s.formula(String("7*i/n/where(eq(r,0),1,r)"), [String("i"), String("n"), String("r")],
                     [_counting(s.p, count), s.constant(Float64(max(count - 1, 1))), least])


def _through_time(call: RuleCall, mut s: RuleStatement, system: _System, kick: Bool) raises -> Int:
    if call.output > 1:
        return -1
    var parts = _as_states(s, system)
    if len(parts) < 4 or s.p.dim(parts[1], 1) != 1:
        return -1
    var t: Int
    if given_setting(s, call, String("T")):
        t = setting(s, call, String("T"), 0.0)
    else:
        t = _placed_times(s, parts, call.out_shape.count() if call.output == 0 else call.out_shape.count() // s.p.dim(parts[2], 0))
    if call.output == 0:
        return t
    var n = s.p.dim(parts[0], 0)
    var m = s.p.dim(t, 0)
    var outputs = s.p.dim(parts[2], 0)
    var start = _start(call, s, String("X0"), n)
    if start == -2 or call.out_shape.count() != m * outputs or m > _MOST_NUMBERS // (4 * (n + 1) * (n + 1)):
        return -1
    var made = -1
    var keys: List[String] = [String("A")]
    var times = s.p.reshape(t, [m, 1, 1])
    if kick or start >= 0:
        var first = s.p.add(parts[1], start) if kick and start >= 0 else (parts[1] if kick else start)
        var grown = s.call(String("linalg.expm"), keys, [s.p.mul(parts[0], times)], [m, n, n])
        made = s.p.matmul(parts[2], s.p.matmul(grown, first))
    if not kick:
        # (the input begins at the first time)
        var since = s.p.sub(times, s.p.reshape(s.p.narrow(t, 0, 0, 1), [1, 1, 1]))
        var whole = s.p.pad(s.p.join([parts[0], parts[1]], 1), 0, 0, 1)
        var grown = s.call(String("linalg.expm"), keys, [s.p.mul(whole, since)], [m, n + 1, n + 1])
        var driven = s.p.narrow(s.p.narrow(grown, 1, 0, n), 2, n, 1)
        var forced = s.p.add(s.p.matmul(parts[2], driven), parts[3])
        made = forced if made < 0 else s.p.add(made, forced)
    return s.p.reshape(made, [m, outputs])


def _input_read(call: RuleCall, s: RuleStatement, m: Int, kick: Bool, mut u: List[Float64]) raises -> Bool:
    """The input at the system's m steps where the call gives the times t: 1 at t's first time and 0 at the others (`kick`), or 1 at
    every one, read on the line between two of them at m equal steps from 0 to the last time (signal/lti_fn.mojo `_sampled`; one time
    alone is the last step's). False where t is a tensor, whose numbers a rule does not see, or begins after 0."""
    var at = call.at("t")
    if s.arg(String("t")) >= 0 or at < 0:
        return False
    var t = call.values[at].numbers.copy()
    if len(t) == 0:
        t.append(call.values[at].number)
    var stop = t[len(t) - 1]
    for _ in range(m):  # small-loop(the steps, once per binding)
        u.append(0.0 if kick or len(t) == 1 else 1.0)
    if len(t) == 1:
        if m > 1 or stop == 0.0:
            u[m - 1] = 1.0
        return True
    if t[0] != 0.0:
        return False
    if kick:
        for k in range(m):  # small-loop(as above)
            u[k] = max(1.0 - stop * Float64(k) / Float64(max(m - 1, 1)) / t[1], 0.0)
    return True


def _through_steps(call: RuleCall, mut s: RuleStatement, system: _System, kick: Bool) raises -> Int:
    var timed = given_setting(s, call, String("t"))
    if timed and s.wants(_item(system.form)):
        return -1  # (dt then only says how many steps the times hold)
    if call.output == 0:
        if timed:
            return s.p.scale(s.hold(s.p.line(s.answer)), Float32(1))
        return s.p.mul(_counting(s.p, call.out_shape.count()), system.step)
    var parts = _as_states(s, system)
    if len(parts) < 4 or call.output != 1 or call.out_shape.ndim != 3:
        return -1
    var n = s.p.dim(parts[0], 0)
    var inputs = s.p.dim(parts[1], 1)
    var outputs = s.p.dim(parts[2], 0)
    var m = call.out_shape.d[1]
    var start = _start(call, s, String("x0"), n)
    if start == -2 or m < 1 or m > _MOST_NUMBERS // (2 * n * n):
        return -1
    var u = List[Float64]()
    if timed and (not _input_read(call, s, m, kick, u) or m > 4096):
        return -1
    # A^0 .. A^(m - 1)
    var powers = s.p.reshape(s.p.pattern(n, RULE_EQ), [1, n, n])
    var next = parts[0]
    var have = 1
    while have < m:  # small-loop(the doublings)
        var more = s.p.matmul(powers, next)
        powers = s.p.join([powers, more], 0)
        have *= 2
        if have < m:
            next = s.p.matmul(next, next)
    powers = s.p.narrow(powers, 0, 0, m)
    # the state at step k: A^(k - 1) B, or the sum of A^j B over j < k; of an input u read at the call's times, of u_(k - 1 - j) A^j B
    var each = s.p.matmul(powers, parts[1])
    if timed:
        var held = rule_numbers(s.p, u)
        var row = s.p.reshape(_counting(s.p, m), [m, 1])
        var column = s.p.reshape(_counting(s.p, m), [1, m])
        var back = s.formula(String("K=k-1-j;where(ge(K,0),K,m)"), [String("k"), String("j"), String("m")], [row, column, s.constant(Float64(m))])
        var table = _index(s.p, s.p.pad(held, 0, 0, 1), [back], [m, m])
        each = s.p.reshape(s.p.matmul(table, s.p.reshape(each, [m, n * inputs])), [m, n, inputs])
    elif kick:
        each = s.p.pad(each, 0, 1, -1)
    else:
        var shape = s.p.shapes[each]
        each = s.p.node(_CUMSUM, [each], [0, 1, 0], List[Float32](), shape)
    if start >= 0:
        each = s.p.add(each, s.p.matmul(powers, start))
    var shown = s.p.matmul(parts[2], each)
    var direct = s.p.reshape(parts[3], [1, outputs, inputs])
    if timed:
        direct = s.p.mul(direct, s.p.reshape(rule_numbers(s.p, u), [m, 1, 1]))
    elif kick:
        direct = s.p.pad(direct, 0, 0, m - 1)
    return s.p.permute(s.p.add(shown, direct), [2, 0, 1])


# ================================================================================================ the sampled system
def _exponential(mut s: RuleStatement, a: Int, n: Int) raises -> Int:
    return s.call(String("linalg.expm"), [String("A")], [a], [n, n])


def _bilinear_weight(call: RuleCall, mut s: RuleStatement, how: String) raises -> Int:
    """alpha of the generalized bilinear rule, -1 for a method that is none."""
    if how == "bilinear" or how == "tustin":
        return s.constant(0.5)
    if how == "euler" or how == "forward_diff":
        return s.constant(0.0)
    if how == "backward_diff":
        return s.constant(1.0)
    return setting(s, call, String("alpha"), 0.0) if how == "gbt" else -1


def _held_states(mut s: RuleStatement, given: List[Int], dt: Int, how: String, alpha: Int) raises -> List[Int]:
    """The matrices of the sampled system (module note)."""
    var n = s.p.dim(given[0], 0)
    var m = s.p.dim(given[1], 1)
    var step = s.p.reshape(dt, [1, 1])
    var a = s.p.mul(given[0], step)
    var b = s.p.mul(given[1], step)
    var c = given[2]
    if alpha >= 0:
        var weight = s.p.reshape(alpha, [1, 1])
        var unit = s.p.pattern(n, RULE_EQ)
        var late = s.p.mul(a, weight)
        var left = s.p.sub(unit, late)
        var keys: List[String] = [String("a"), String("b")]
        var new_a = s.call(String("linalg.solve"), keys, [left, s.p.add(unit, s.p.sub(a, late))], [n, n])
        var new_b = s.call(String("linalg.solve"), keys, [left, b], [n, m])
        var turned = s.call(String("linalg.solve"), keys, [s.p.transpose(left), s.p.transpose(c)], [n, s.p.dim(c, 0)])
        var new_d = s.p.add(given[3], s.p.mul(s.p.matmul(c, new_b), weight))
        return [new_a, new_b, s.p.transpose(turned), new_d]
    if how == "impulse":
        var grown = _exponential(s, a, n)
        return [grown, s.p.matmul(grown, b), c, s.p.matmul(c, b)]
    if how == "zoh":
        var whole = _exponential(s, s.p.pad(s.p.join([a, b], 1), 0, 0, m), n + m)
        var rows = s.p.narrow(whole, 0, 0, n)
        return [s.p.narrow(rows, 1, 0, n), s.p.narrow(rows, 1, n, m), c, given[3]]
    # the triangle hold: exp ((A dt, B dt, 0), (0, 0, I), (0, 0, 0)) = (Ad, G0, G1; ..); B = G0 - G1 + Ad G1, D + C G1
    var first = s.p.pad(s.p.join([a, b], 1), 1, 0, m)
    var second = s.p.pad(s.p.pattern(m, RULE_EQ), 1, n + m, 0)
    var size = n + 2 * m
    var whole = _exponential(s, s.p.pad(s.p.join([first, second], 0), 0, 0, m), size)
    var rows = s.p.narrow(whole, 0, 0, n)
    var new_a = s.p.narrow(rows, 1, 0, n)
    var late = s.p.narrow(rows, 1, n + m, m)
    var new_b = s.p.add(s.p.sub(s.p.narrow(rows, 1, n, m), late), s.p.matmul(new_a, late))
    return [new_a, new_b, c, s.p.add(given[3], s.p.matmul(c, late))]


def _sampled(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var system = _system(call, s, False)
    var dt = setting(s, call, String("dt"), 1.0)
    if system.form == 0 or s.p.dim(dt, 0) != 1:
        return -1
    if call.output == 9:
        return dt
    var how = call.text("method", String("zoh"))
    var alpha = _bilinear_weight(call, s, how)
    if system.form == 4:
        if call.output < 5:
            return -1
        return _held_states(s, system.parts, dt, how, alpha)[call.output - 5]
    if system.form == 3 and (call.output == 3 or (alpha >= 0 and (call.output == 2 or call.output == 4))):
        return _roots_sampled(call, s, system, dt, alpha)
    if (system.form == 2 and call.output > 1) or (system.form == 3 and (call.output < 2 or call.output > 4)):
        return -1
    # the transfer function of the sampled matrices
    var given = _as_states(s, system)
    if len(given) < 4:
        return -1
    var n = s.p.dim(given[0], 0)
    if n != (s.p.dim(system.a, 0) - 1 if system.form == 2 else system.p.n):
        return -1  # (a gain alone)
    var known_num: Int
    var known_den: Int
    var outputs = s.p.dim(given[2], 0)
    if system.form == 3 or call.output == 1:
        # (this function's own polynomials at the held numbers)
        var top = system.b
        var under = system.a
        if system.form == 3:
            top = s.p.mul(pair_product(s, system.z).re, system.k)
            under = pair_product(s, system.p).re
        var args: List[Int] = [s.hold(top), s.hold(under), s.hold(s.p.reshape(dt, List[Int]()))]
        var members = rule_mark(String("s0"), 0) + ", " + rule_mark(String("s1"), 1) + ", \"dt\": {\"@value\": 2}, \"method\": \"" + how + "\""
        if how == "gbt":
            args.append(s.hold(s.p.reshape(alpha, List[Int]())))
            members += ", \"alpha\": {\"@value\": 3}"
        known_num = s.p.call(String("signal.cont2discrete"), args, members, [outputs, n + 1])
        known_den = s.p.output(known_num, 1, [n + 1])
    else:
        known_num = s.p.reshape(s.answer, [outputs, n + 1])
        known_den = s.others[0]
    var made = _held_states(s, given, dt, how, alpha)
    var den = -1
    var num = moved_transfer(s, made[0], made[1], made[2], made[3], known_num, known_den, den)
    if system.form == 2:
        return num if call.output == 0 else den
    var line = s.p.line(num)
    if call.output == 2:
        return roots_answered(call, s, line, n)
    return first_present(s, line, String("0"), False)


def _roots_sampled(call: RuleCall, mut s: RuleStatement, system: _System, dt: Int, alpha: Int) raises -> Int:
    """The sampled system's poles from the given ones and, of a bilinear rule, its zeros and its gain."""
    var one = pair_number(s, 1.0, 0.0)
    if alpha < 0:
        var size = s.exp(s.p.mul(system.p.re, dt))
        var angle = s.p.mul(system.p.im, dt)
        var moved = Pair(system.p.n, s.p.mul(size, s.cos(angle)), s.p.mul(size, s.sin(angle)))
        return _in_order(call, s, moved)
    var late = s.p.mul(alpha, dt)
    var soon = s.p.sub(dt, late)
    var degree = system.p.n - system.z.n
    if call.output == 4:
        var made = Pair(1, system.k, s.constant(0.0))
        for i in range(max(system.z.n, system.p.n)):  # small-loop(the roots)
            if i < system.p.n:
                made = pair_div(s, made, pair_sub(s, one, pair_times(s, pair_part(s, system.p, i, 1), late)))
            if i < system.z.n:
                made = pair_mul(s, made, pair_sub(s, one, pair_times(s, pair_part(s, system.z, i, 1), late)))
        if degree <= 0:
            return made.re
        # (each zero at infinity is a factor dt alpha, or dt where alpha is 0, from which the gain jumps)
        if s.side == 1 and s.wants(String("alpha")):
            s.refuse(s.formula(String("eq(a,0)"), [String("a")], [alpha]), String("alpha is 0, from which the number of zeros jumps"))
        var factor = s.formula(String("where(gt(a,0),a*d,d)"), [String("a"), String("d")], [alpha, dt])
        return s.p.mul(made.re, s.p.whole_power(factor, degree))
    var roots = system.p.copy() if call.output == 3 else system.z.copy()
    var moved = roots.copy()
    if roots.n > 0:
        var above = pair_add(s, one, pair_times(s, roots, soon))
        var below = pair_sub(s, one, pair_times(s, roots, late))
        moved = pair_div(s, above, below)
    var count = call.out_shape.count() // 2
    if call.output == 2 and count > roots.n:
        var last = s.formula(String("(a-1)/a"), [String("a")], [alpha])
        moved = pair_join(s, moved, pair_repeated(s, Pair(1, last, s.constant(0.0)), count - roots.n))
    return _in_order(call, s, moved)


def _in_order(call: RuleCall, mut s: RuleStatement, moved: Pair) raises -> Int:
    var count = call.out_shape.count() // 2
    if not call.complex or count != moved.n or count < 1:
        return -1
    return pair_answer(s, call, pair_nearest(s, pair_of_rows(s, s.answer, count), moved))

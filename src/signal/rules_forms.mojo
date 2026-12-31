# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FILTER'S FORMS AND ITS PARTIAL FRACTIONS AS FORMULAS OF THEIR NUMBERS (lane w1246, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4): the functions of scipy.signal that find roots, sections, fractions or a gain, whose answers move with the coefficients by
the implicit function theorem (signal/rules_roots.mojo MOVED FROM THE ANSWER).

  tf2zpk, sos2zpk      a root z of c: dz = -dc(z) / c'(z); the gain is the quotient of the leading coefficients
  tf2sos               the sections n_i (each with its leading coefficient fixed) are the solution of prod n_i = b / b_0: with Q_i the
                       product of the others, sum_i (dn_i) Q_i = d(b / b_0), a linear system in the sections' free coefficients
                       (`_moved_factors`). It holds for a double root inside a section, where the root itself has no derivative
  ss2tf                den = det(t I - A), num_i = det(t I - A + B C_i) + (D_i - 1) den, both by `moved_characteristic`
  ss2zpk               the roots of those two; the gain is D, or C B where D is 0
  residue, residuez    simple poles: r_i = b(p_i) / a'(p_i), or -p_i b(x_i) / a'(x_i) at x_i = 1 / p_i of the polynomials in z^-1; k by long
                       division
  invres, invresz      sum_i r_i prod (t - p_j) over the poles j that fraction i lacks, plus k prod (t - p_j); of poles taken as one
                       each stands for their mean, and fraction i of m lacks the first i of them
  unique_roots         each answer the mean, the least or the greatest of the roots its group took, the groups read from the numbers
  lfiltic              zi_i = (sum_j b_(i + 1 + j) x_j - sum_j a_(i + 1 + j) y_j) / a_0
  place_poles          one input: det(t I - A + B K) = prod (t - pole) gives d K by a linear system (Ackermann's formula at the answer);
                       as many inputs as states: B K = A - P, P the poles' own block diagonal
  czt_points           a w^-k: dy = y (da / a - k dw / w)

REFUSED IN WORDS: a repeated root or pole in the roots and residues; two sections with a common root (tf2sos); a leading coefficient of
0 where the answer is read off it. No rule: place_poles' gain with a number of inputs between, the point where a search over
the poles' vectors stopped (rtol, maxiter), and its vectors X.
CARE: signal/rules_roots.mojo's. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GE, RULE_LE, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.rule_text import rule_cut, rule_row
from signal.rules_roots import (
    Pair, ROOTS_MOST, adjugate_parts, first_present, held_inverse, matrix_arg, moved_characteristic, moved_roots, moved_roots_each,
    moved_transfer, pair_add, pair_answer, pair_div, pair_given, pair_held, pair_mul, pair_nearest, pair_number, pair_numbers,
    pair_of_rows, pair_part, pair_product, pair_scale, pair_sub, polynomial_at, polynomial_slope, section_lead, sections_with_gain,
    served_beside, setting,
)

#: the rule's number in the family's table (signal/rule_rows_signal.mojo)
comptime FN_RULE_FORMS = 20411

#: the functions, and what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime FORMS_SERVES: StaticString = """
signal.tf2zpk|b and a, where no root is repeated
signal.tf2sos|b and a, where no two sections have a common root
signal.sos2zpk|sos, where no section has a double root
signal.ss2tf|A, B, C and D
signal.ss2zpk|A, B, C and D, where no root is repeated
signal.residue|b and a, where no pole is repeated
signal.residuez|b and a, where no pole is repeated
signal.invres|r, p and k
signal.invresz|r, p and k
signal.unique_roots|p
signal.lfiltic|b, a, y and x
signal.place_poles|A, B and poles, of one input or of as many as there are states, for the gain and the poles
signal.czt_points|w and a
"""

comptime _LEAD_WORDS = "a leading coefficient is 0, from which the answer's degree jumps"
comptime _EQUAL_WORDS = "a pole is repeated, whose residues have no derivative in the coefficients"


def fn_forms_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(FORMS_SERVES, name, row) < 0:
        return -1
    return FN_RULE_FORMS


def fn_forms_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(FORMS_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_forms_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The poles beside the residues and the gain; the denominator beside the numerators."""
    if call.output != 0:
        return
    if call.name == "signal.residue" or call.name == "signal.residuez":
        outputs.append(1)
        dims.append(call.out_shape.dims())
    elif call.name == "signal.ss2tf":
        var last = call.out_shape.dims()
        outputs.append(1)
        dims.append([last[len(last) - 1]])
    elif call.name == "signal.place_poles":  # (the poles in the order the gain places them: `requested_poles`)
        var last = call.out_shape.dims()
        outputs.append(2)
        dims.append([last[len(last) - 1], 2])


def fn_forms_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    var made = -1
    if name == "tf2zpk":
        made = _zeros_poles_gain(call, s)
    elif name == "tf2sos":
        made = _second_order(call, s)
    elif name == "sos2zpk":
        made = _section_roots(call, s)
    elif name == "ss2tf" or name == "ss2zpk":
        made = _of_states(call, s, name == "ss2zpk")
    elif name == "residue" or name == "residuez":
        made = _residues(call, s, name == "residuez")
    elif name == "invres" or name == "invresz":
        made = _whole(call, s, name == "invresz")
    elif name == "unique_roots":
        made = _groups(call, s)
    elif name == "lfiltic":
        made = _state_left(call, s)
    elif name == "place_poles":
        made = _placed(call, s)
    else:
        made = spiral(call, s)
    return -1 if made < 0 else served_beside(s, made, FORMS_SERVES, call.name)


# ================================================================================================ roots
def _refuse_zero(mut s: RuleStatement, a: Pair) raises:
    """No derivative where the leading number of a line is 0."""
    if s.side == 1:
        var names: List[String] = [String("x"), String("y")]
        var args: List[Int] = [s.p.narrow(a.re, 0, 0, 1), s.p.narrow(a.im, 0, 0, 1)]
        s.refuse(s.formula(String("eq(x,0)*eq(y,0)"), names, args), String(_LEAD_WORDS))


def _zeros_poles_gain(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var b = pair_numbers(s, call, String("b"))
    var a = pair_numbers(s, call, String("a"))
    if b.n < 1 or a.n < 1 or max(b.n, a.n) > ROOTS_MOST + 1:
        return -1
    if call.output == 2:
        _refuse_zero(s, b)
        return pair_answer(s, call, pair_div(s, pair_part(s, b, 0, 1), pair_part(s, a, 0, 1)))
    if call.output > 2 or not call.complex:
        return -1
    var c = b.copy() if call.output == 0 else a.copy()
    var count = call.out_shape.count() // 2
    if count < 1 or count > c.n - 1:
        return -1
    return pair_answer(s, call, moved_roots(s, c, pair_of_rows(s, s.answer, count)))


def _section_roots(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var sos = s.arg(String("sos"))
    if sos < 0 or s.p.rank(sos) != 2 or call.output > 2:
        return -1
    var n = s.p.dim(sos, 0)
    if n > ROOTS_MOST:
        return -1
    if call.output == 2:
        if s.side == 1:
            s.refuse(s.formula(String("eq(x,0)"), [String("x")], [s.p.narrow(sos, 1, 0, 1)]), String(_LEAD_WORDS))
        var made = s.constant(1.0)
        for k in range(n):  # small-loop(the sections)
            var row = s.p.reshape(s.p.narrow(sos, 0, k, 1), [6])
            made = s.p.mul(made, s.p.div(s.p.narrow(row, 0, 0, 1), s.p.narrow(row, 0, 3, 1)))
        return made
    if not call.complex or call.out_shape.count() != 4 * n:
        return -1
    var none = s.p.full([2 * n], Float32(0))
    var each = List[Pair]()
    for k in range(3):  # small-loop(a section's coefficients)
        var column = s.p.reshape(s.p.narrow(sos, 1, 3 * call.output + k, 1), [n, 1])
        each.append(Pair(2 * n, s.p.line(_spread(s.p, column, [n, 2])), none))
    if s.side == 1:
        s.refuse(s.formula(String("eq(x,0)"), [String("x")], [each[0].re]), String(_LEAD_WORDS))
    return pair_answer(s, call, moved_roots_each(s, each, pair_of_rows(s, s.answer, 2 * n)))


# ================================================================================================ sections
def _second_order(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var b = pair_numbers(s, call, String("b"))
    var a = pair_numbers(s, call, String("a"))
    if b.n < 1 or a.n < 1 or s.p.rank(s.answer) != 2 or call.complex:
        return -1
    for k in range(len(call.array_keys)):  # small-loop(the call's arrays)
        if call.in_complex[call.array_inputs[k]]:
            return -1
    var sections = s.p.dim(s.answer, 0)
    if sections > ROOTS_MOST // 4:
        return -1
    var pairing = call.text("pairing", String("minimal") if call.truth("analog", False) else String("nearest"))
    var room = 0
    if pairing == "nearest":
        room = 2 * sections
    elif pairing == "keep_odd":
        room = max(b.n, a.n) - 1
    var b_lead = s.p.narrow(b.re, 0, 0, 1)
    var a_lead = s.p.narrow(a.re, 0, 0, 1)
    var tops = s.p.narrow(s.answer, 1, 0, 3)
    var above = _moved_factors(s, tops, sections, s.p.div(b.re, b_lead), b.n - 1, max(room, b.n - 1))
    var below = _moved_factors(s, s.p.narrow(s.answer, 1, 3, 3), sections, s.p.div(a.re, a_lead), a.n - 1, max(room, a.n - 1))
    if above < 0 or below < 0:
        return -1
    above = sections_with_gain(s, above, tops, sections, s.p.div(b_lead, a_lead))
    return s.p.join([above, below], 1)


def _moved_factors(mut s: RuleStatement, known: Int, sections: Int, monic: Int, degree: Int, whole: Int) raises -> Int:
    """The quadratics `known` (sections, 3), whose product, each over its first coefficient that is not 0, is the polynomial `monic` of
    `degree` times t^(whole - degree), as they move with it (module note). The free coefficients are those after the lead, but for
    the roots at 0 that the function added."""
    var width = 2 * sections + 1
    if whole > 2 * sections:
        return -1
    var rows = s.hold(known)
    var lead = section_lead(s, rows, sections)
    var c = List[Int]()
    for k in range(3):  # small-loop(a section's coefficients)
        c.append(s.hold(s.p.div(s.p.reshape(s.p.narrow(rows, 1, k, 1), [sections, 1]), lead)))
    # row i: the product of the sections but the i-th, in the powers t^(width - 1) .. 1
    var others = s.p.pad(s.p.full([sections, 1], Float32(1)), 1, width - 1, 0)
    var unit = s.p.pattern(sections, RULE_EQ)
    for k in range(sections):  # small-loop(the sections)
        var own = s.p.narrow(unit, 1, k, 1)
        var grown = s.p.mul(others, s.p.reshape(s.p.narrow(c[2], 0, k, 1), [1, 1]))
        grown = s.p.add(grown, s.p.mul(s.p.pad(others, 1, -1, 1), s.p.reshape(s.p.narrow(c[1], 0, k, 1), [1, 1])))
        grown = s.p.add(grown, s.p.mul(s.p.pad(others, 1, -2, 2), s.p.reshape(s.p.narrow(c[0], 0, k, 1), [1, 1])))
        others = s.p.pick(own, others, grown)
    var names: List[String] = [String("a"), String("b"), String("c")]
    var first = String("1-eq(a,0)")
    var second = String("1-eq(a,0)*eq(b,0)")
    if whole > degree:
        # (a section's roots at 0 stand still: its last coefficient, or its last two, are 0 for them)
        first = String("(1-eq(a,0))*(1-eq(b,0)*eq(c,0))")
        second = String("(1-eq(a,0)*eq(b,0))*(1-eq(c,0))")
    var free_1 = s.formula(first, names, c)
    var free_2 = s.formula(second, names, c)
    var step_1 = s.p.mul(s.p.pad(others, 1, -1, 1), free_1)
    var system = s.hold(s.p.transpose(s.p.join([step_1, s.p.mul(others, free_2)], 0)))
    var inverse = s.p.call(String("linalg.pinv"), [system], String("\"a\": {\"@input\": 0}"), [2 * sections, width])
    var start = 2 * sections - whole + 1  # (the place of the polynomial's second coefficient)
    if s.side == 1:
        # the system reaches every polynomial of this degree, and moves nothing else
        var place = _counting(s.p, width)
        var by: List[String] = [String("i"), String("l"), String("h")]
        var moves = s.formula(String("ge(i,l)*lt(i,h)"), by, [place, s.constant(Float64(start)), s.constant(Float64(start + degree))])
        var wanted = s.p.mul(s.p.pattern(width, RULE_EQ), s.p.reshape(moves, [1, width]))
        var off = s.formula(String("1-le(abs(a-b),0.001)"), [String("a"), String("b")], [s.p.matmul(system, inverse), wanted])
        s.refuse(off, String("two sections have a common root in float32, and how it moves is shared between them in no one way"))
    if degree == 0:
        return rows
    var apart = s.p.narrow(s.p.sub(monic, s.hold(monic)), 0, 1, degree)
    var right = s.p.reshape(s.p.pad(apart, 0, start, width - start - degree), [width, 1])
    var steps = s.p.matmul(inverse, right)
    var step = s.p.join([s.p.full([sections, 1], Float32(0)), s.p.narrow(steps, 0, 0, sections),
                         s.p.narrow(steps, 0, sections, sections)], 1)
    return s.p.add(rows, s.p.mul(step, lead))


# ================================================================================================ state spaces
def _of_states(call: RuleCall, mut s: RuleStatement, roots: Bool) raises -> Int:
    var a = matrix_arg(s, call, String("A"))
    var b = matrix_arg(s, call, String("B"))
    var c = matrix_arg(s, call, String("C"))
    var d = matrix_arg(s, call, String("D"))
    if a < 0 or b < 0 or c < 0 or d < 0 or call.output > (2 if roots else 1) or s.arg(String("input")) >= 0:
        return -1
    var n = s.p.dim(a, 0)
    var rows = s.p.dim(c, 0)
    var which = call.whole("input", 0)
    if which < 0:
        which += s.p.dim(b, 1)
    if n > ROOTS_MOST or rows > ROOTS_MOST or which < 0 or which >= s.p.dim(b, 1) or (roots and rows != 1):
        return -1
    b = s.p.narrow(b, 1, which, 1)
    d = s.p.narrow(d, 1, which, 1)
    var known_num: Int
    var known_den: Int
    if roots:
        var words: List[String] = [String("A"), String("B"), String("C"), String("D")]
        var parts: List[Int] = [s.hold(a), s.hold(b), s.hold(c), s.hold(d)]
        var members = String("")
        for k in range(4):  # small-loop(the four matrices)
            members += (String(", ") if k > 0 else String("")) + rule_mark(words[k], k)
        known_num = s.p.call(String("signal.ss2tf"), parts, members, [1, n + 1])
        known_den = s.p.output(known_num, 1, [n + 1])
    elif call.output == 1:
        return moved_characteristic(s, a, s.answer, n)
    else:
        known_num = s.p.reshape(s.answer, [rows, n + 1])
        known_den = s.others[0]
    if roots and call.output == 1:
        return roots_answered(call, s, moved_characteristic(s, a, known_den, n), n)
    var den = -1
    var num = moved_transfer(s, a, b, c, d, known_num, known_den, den)
    if not roots:
        return num
    num = s.p.line(num)
    if call.output == 0:
        return roots_answered(call, s, num, n)
    return first_present(s, num, String("1e-14"), s.wants(String("D")))  # (D, or C B)


def roots_answered(call: RuleCall, mut s: RuleStatement, line: Int, most: Int) raises -> Int:
    """The roots answered, of the real polynomial `line`."""
    var count = call.out_shape.count() // 2
    if not call.complex or count < 1 or count > most:
        return -1
    var c = Pair(most + 1, line, s.p.full([most + 1], Float32(0)))
    return pair_answer(s, call, moved_roots(s, c, pair_of_rows(s, s.answer, count)))


# ================================================================================================ partial fractions
def _reversed(mut s: RuleStatement, a: Pair) raises -> Pair:
    var re = s.p.flip(a.re, [0])
    var im = s.p.flip(a.im, [0])
    return Pair(a.n, re, im)


def _poles_known(call: RuleCall, mut s: RuleStatement, rows: Int, count: Int) raises -> Pair:
    """An answer's numbers, real or pairs."""
    if call.complex:
        return pair_of_rows(s, rows, count)
    return Pair(count, s.p.line(rows), s.p.full([count], Float32(0)))


def _residues(call: RuleCall, mut s: RuleStatement, z_form: Bool) raises -> Int:
    var b = pair_numbers(s, call, String("b"))
    var a = pair_numbers(s, call, String("a"))
    if b.n < 1 or a.n < 1 or max(a.n, b.n) > ROOTS_MOST or call.output > 2:
        return -1
    var count = call.out_shape.count() // (2 if call.complex else 1)
    if call.output == 2:
        # the quotient, by long division; of the polynomials read backwards for the one in z^-1
        if count != b.n - a.n + 1 or count * a.n > 1024:
            return -1
        var top = _reversed(s, b) if z_form else b.copy()
        var under = _reversed(s, a) if z_form else a.copy()
        _refuse_zero(s, top)
        _refuse_zero(s, under)
        var rest = List[Pair]()
        for k in range(b.n):  # small-loop(the numerator's coefficients)
            rest.append(pair_part(s, top, k, 1))
        var lead = pair_part(s, under, 0, 1)
        var re = List[Int]()
        var im = List[Int]()
        for k in range(count):  # small-loop(the quotient's coefficients)
            var one = pair_div(s, rest[k], lead)
            for i in range(1, a.n):  # small-loop(the denominator's coefficients)
                rest[k + i] = pair_sub(s, rest[k + i], pair_mul(s, one, pair_part(s, under, i, 1)))
            re.append(one.re)
            im.append(one.im)
        var first = s.p.join(re, 0)
        var second = s.p.join(im, 0)
        var quotient = Pair(count, first, second)
        return pair_answer(s, call, _reversed(s, quotient) if z_form else quotient.copy())
    if count != a.n - 1 or count < 1:
        return -1  # (a pole at 0 of the form in z^-1, or a leading coefficient of 0)
    var known = _poles_known(call, s, s.answer if call.output == 1 else s.others[0], count)
    if s.side == 1:
        var names: List[String] = [String("x"), String("y"), String("u"), String("v"), String("e")]
        var args: List[Int] = [s.p.reshape(known.re, [1, count]), s.p.reshape(known.im, [1, count]), s.p.reshape(known.re, [count, 1]),
                               s.p.reshape(known.im, [count, 1]), s.p.pattern(count, RULE_EQ)]
        s.refuse(s.formula(String("eq(x,u)*eq(y,v)*(1-e)"), names, args), String(_EQUAL_WORDS))
    var p = moved_roots(s, a, known)
    if call.output == 1:
        return pair_answer(s, call, p)
    if z_form:
        var at = pair_div(s, pair_number(s, 1.0, 0.0), p)
        var top = polynomial_at(s, _reversed(s, b), at)
        var under = polynomial_at(s, polynomial_slope(s, _reversed(s, a)), at)
        return pair_answer(s, call, pair_div(s, pair_mul(s, pair_scale(s, p, -1.0), top), under))
    return pair_answer(s, call, pair_div(s, polynomial_at(s, b, p), polynomial_at(s, polynomial_slope(s, a), p)))


def _whole(call: RuleCall, mut s: RuleStatement, z_form: Bool) raises -> Int:
    var r = pair_numbers(s, call, String("r"))
    var p = pair_numbers(s, call, String("p"))
    var k = pair_numbers(s, call, String("k"))
    var n = p.n
    if r.n < 0 or n < 1 or n > ROOTS_MOST or k.n > ROOTS_MOST or call.output > 1:
        return -1
    if k.n < 0:
        k = Pair(0, -1, -1)
    # which poles are taken as one: neighbours within tol (held), each then standing for the group's mean
    var still = pair_held(s, p)
    var names: List[String] = [String("x"), String("y"), String("u"), String("v"), String("t")]
    var args: List[Int] = [s.p.reshape(still.re, [1, n]), s.p.reshape(still.im, [1, n]), s.p.reshape(still.re, [n, 1]),
                           s.p.reshape(still.im, [n, 1]), s.hold(setting(s, call, String("tol"), 1e-3))]
    var same = s.hold(s.formula(String("le(sqrt((x-u)*(x-u)+(y-v)*(y-v)),t)"), names, args))
    var size = s.p.sum(same, [1])
    if s.side == 1 and n > 1:
        var how = call.text("rtype", String("avg"))
        if how != "avg" and how != "mean":
            s.refuse(s.p.compare(RULE_GE, size, s.constant(1.5)),
                     String("the least or the greatest of poles that are equal has no derivative in each"))
        if n > 2:
            # (above the diagonal, a pole in the group whose left neighbour is not)
            var upper = s.p.narrow(s.p.pattern(n, RULE_LE), 1, 0, n - 1)
            var left = s.p.narrow(same, 1, 0, n - 1)
            var apart = s.p.mul(upper, s.p.sub(s.p.narrow(same, 1, 1, n - 1), left))
            s.refuse(s.p.compare(RULE_GE, apart, s.p.full([1, 1], Float32(0.5))),
                     String("poles that are equal do not stand side by side, and are not taken as one"))
    var weight = s.p.div(same, size)
    var mean = Pair(n, s.p.line(s.p.matmul(weight, s.p.reshape(p.re, [n, 1]))), s.p.line(s.p.matmul(weight, s.p.reshape(p.im, [n, 1]))))
    # row i: the poles fraction i has beside its own power: not the first ones of its group up to itself. The last row: all
    var lacks = s.p.mul(same, s.p.pattern(n, RULE_GE))
    var takes = s.p.sub(s.p.full([n + 1, n], Float32(1)), s.p.pad(lacks, 0, 0, 1))
    var one = s.p.full([n + 1, 1], Float32(1))
    var start = s.p.pad(one, 1, 0, n) if z_form else s.p.pad(one, 1, n, 0)
    var rows = Pair(n + 1, start, s.p.full([n + 1, n + 1], Float32(0)))
    for l in range(n):  # small-loop(the poles)
        var pole = Pair(1, s.p.reshape(s.p.narrow(mean.re, 0, l, 1), [1, 1]), s.p.reshape(s.p.narrow(mean.im, 0, l, 1), [1, 1]))
        var next: Pair
        if z_form:  # (1 - p x), the lowest power first
            var later = Pair(n + 1, s.p.pad(rows.re, 1, 1, -1), s.p.pad(rows.im, 1, 1, -1))
            next = pair_sub(s, rows, pair_mul(s, later, pole))
        else:  # (t - p), the highest power first
            var later = Pair(n + 1, s.p.pad(rows.re, 1, -1, 1), s.p.pad(rows.im, 1, -1, 1))
            next = pair_sub(s, later, pair_mul(s, rows, pole))
        var on = s.p.narrow(takes, 1, l, 1)
        rows = Pair(n + 1, s.p.pick(on, next.re, rows.re), s.p.pick(on, next.im, rows.im))
    var whole = Pair(n + 1, s.p.line(s.p.narrow(rows.re, 0, n, 1)), s.p.line(s.p.narrow(rows.im, 0, n, 1)))
    if call.output == 1:
        return pair_answer(s, call, whole)
    var used = min(r.n, n)
    var length = max(n + 1, k.n + n)
    var made = Pair(length, s.p.full([length], Float32(0)), s.p.full([length], Float32(0)))
    if used > 0:
        var part = pair_part(s, r, 0, used)
        var by = Pair(1, s.p.reshape(part.re, [1, used]), s.p.reshape(part.im, [1, used]))
        var re = s.p.narrow(rows.re, 0, 0, used)
        var im = s.p.narrow(rows.im, 0, 0, used)
        var first = s.p.line(s.p.sub(s.p.matmul(by.re, re), s.p.matmul(by.im, im)))
        var second = s.p.line(s.p.add(s.p.matmul(by.re, im), s.p.matmul(by.im, re)))
        var before = 0 if z_form else length - n - 1
        made = Pair(length, s.p.pad(first, 0, before, length - n - 1 - before), s.p.pad(second, 0, before, length - n - 1 - before))
    for i in range(k.n):  # small-loop(the polynomial part's coefficients)
        var term = pair_mul(s, whole, pair_part(s, k, i, 1))
        var after = k.n - 1 - i
        var placed = Pair(length, s.p.pad(term.re, 0, i, after), s.p.pad(term.im, 0, i, after))
        made = pair_add(s, made, placed)
    var count = call.out_shape.count() // (2 if call.complex else 1)
    if count < 1 or count > length:
        return -1
    return pair_answer(s, call, pair_part(s, made, 0 if z_form else length - count, count))


def _groups(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var p = pair_given(s, call, String("p"))
    var n = p.n
    if n < 1 or n > ROOTS_MOST or call.output != 0:
        return -1
    var count = call.out_shape.count() // (2 if call.complex else 1)
    var still = pair_held(s, p)
    var x = s.p.reshape(still.re, [1, n])
    var y = s.p.reshape(still.im, [1, n])
    var names: List[String] = [String("x"), String("y"), String("u"), String("v"), String("t")]
    var args: List[Int] = [x, y, s.p.reshape(still.re, [n, 1]), s.p.reshape(still.im, [n, 1]),
                           s.hold(setting(s, call, String("tol"), 1e-3))]
    # row i, column j: root j is not before root i and is near it
    var near = s.p.mul(s.formula(String("le(sqrt((x-u)*(x-u)+(y-v)*(y-v)),t)"), names, args), s.p.pattern(n, RULE_LE))
    var used = s.p.full([1, n], Float32(0))
    var rows = List[Int]()
    var leads = List[Int]()
    var ones = s.p.full([1, n], Float32(1))
    for i in range(n):  # small-loop(the roots, each taking the free ones near it if it is free)
        var free = s.p.sub(ones, used)
        var lead = s.p.narrow(free, 1, i, 1)
        var takes = s.p.mul(s.p.mul(s.p.narrow(near, 0, i, 1), free), lead)
        used = s.p.add(used, takes)
        rows.append(takes)
        leads.append(lead)
    var members = s.p.join(rows, 0)
    var lead = s.p.join(leads, 0)
    var how = call.text("rtype", String("min"))
    if how != "avg" and how != "mean":
        # the greatest (or the least) by the real part, then by the imaginary one; equal ones share
        var sign = Float32(1) if how == "max" or how == "maximum" else Float32(-1)
        var parts: List[Int] = [s.p.scale(x, sign), s.p.scale(y, sign)]
        for k in range(2):  # small-loop(the two parts)
            var by: List[String] = [String("m"), String("x"), String("t")]
            var shown = s.formula(String("where(gt(m,0),x,-3e38)"), [String("m"), String("x")], [members, parts[k]])
            var top = s.p.largest(shown, [1])
            members = s.formula(String("m*eq(x,t)"), by, [members, parts[k], top])
    var total = s.p.sum(members, [1])
    var share = s.formula(String("m/where(gt(t,0),t,1)"), [String("m"), String("t")], [members, total])
    # the rows of the roots that began a group, in their order
    var place = s.p.matmul(s.p.pattern(n, RULE_GE), lead)
    var wanted = s.p.add(s.p.reshape(_counting(s.p, count), [count, 1]), s.p.full([1, 1], Float32(1)))
    var chosen = s.p.mul(s.p.compare(RULE_EQ, wanted, s.p.reshape(place, [1, n])), s.p.reshape(lead, [1, n]))
    var weight = s.hold(s.p.matmul(chosen, share))
    var re = s.p.line(s.p.matmul(weight, s.p.reshape(p.re, [n, 1])))
    var im = s.p.line(s.p.matmul(weight, s.p.reshape(p.im, [n, 1])))
    return pair_answer(s, call, Pair(count, re, im))


# ================================================================================================ a filter's state, a gain, a spiral
def _lagged(mut s: RuleStatement, line: Int, past: Int, count: Int) raises -> Int:
    """sum_j line_(i + 1 + j) past_j for i < count, zeros past the ends of either."""
    var n = s.p.dim(line, 0)
    var m = s.p.dim(past, 0)
    var padded = s.p.pad(line, 0, 0, count + m + 1 - n) if count + m + 1 > n else line
    var rows = s.p.reshape(_counting(s.p, count), [count, 1])
    var columns = s.p.reshape(_counting(s.p, m), [1, m])
    var at = s.p.add(s.p.add(rows, columns), s.p.full([1, 1], Float32(1)))
    var table = _index(s.p, padded, [at], [count, m])
    return s.p.line(s.p.matmul(table, s.p.reshape(past, [m, 1])))


def _state_left(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var b = pair_numbers(s, call, String("b"))
    var a = pair_numbers(s, call, String("a"))
    var y = pair_numbers(s, call, String("y"))
    var x = pair_numbers(s, call, String("x"))
    var count = call.out_shape.count()
    if b.n < 1 or a.n < 1 or y.n < 0 or count < 1 or call.output != 0:
        return -1
    var made = s.p.full([count], Float32(0))
    if x.n > 0:
        made = s.p.add(made, _lagged(s, b.re, x.re, count))
    if y.n > 0:
        made = s.p.sub(made, _lagged(s, a.re, y.re, count))
    return s.p.div(made, s.p.narrow(a.re, 0, 0, 1))


def _placed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = matrix_arg(s, call, String("A"))
    var b = matrix_arg(s, call, String("B"))
    var poles = pair_numbers(s, call, String("poles"))
    if a < 0 or b < 0 or poles.n < 1 or call.output > 2:
        return -1
    var n = s.p.dim(a, 0)
    var inputs = s.p.dim(b, 1)
    if poles.n != n or n > ROOTS_MOST:
        return -1
    if call.output > 0:  # (the poles the loop has are the ones asked for)
        return pair_answer(s, call, pair_nearest(s, pair_of_rows(s, s.answer, n), poles))
    if inputs != 1 and inputs != n:
        return -1
    var gain = s.hold(s.p.reshape(s.answer, [inputs, n]))
    var still_b = s.hold(b)
    var closed = s.hold(s.p.sub(a, s.p.matmul(b, gain)))
    # what A - B K moves by with the gain standing
    var apart = s.p.sub(s.p.sub(a, s.hold(a)), s.p.matmul(s.p.sub(b, still_b), gain))
    if inputs == 1:
        # c_k(A - B K) = q_k: d K M_k B = d q_k + trace(M_k (dA - dB K)), k = 1 .. n
        var q = pair_product(s, poles)
        var still = s.hold(q.re)
        var parts = adjugate_parts(s, closed, still, n)
        var rows = List[Int]()
        var right = List[Int]()
        for k in range(n):  # small-loop(the states)
            rows.append(s.p.transpose(s.p.matmul(parts[k], still_b)))
            var moved = s.total(s.p.mul(s.p.transpose(parts[k]), apart))
            var asked = s.p.sub(s.p.narrow(q.re, 0, k + 1, 1), s.p.narrow(still, 0, k + 1, 1))
            right.append(s.p.reshape(s.p.add(moved, asked), [1, 1]))
        var inverse = held_inverse(s, s.p.join(rows, 0), n, String("the poles can hardly be placed: the system is as good as uncontrollable"))
        return s.p.add(gain, s.p.transpose(s.p.matmul(inverse, s.p.join(right, 0))))
    # B K = A - P: P holds each real pole on its diagonal, and (re, s im; -s im, re) for a pair, whose signs the answer shows
    var ordered = pair_nearest(s, pair_of_rows(s, s.others[0], n), poles)
    var im = s.p.reshape(ordered.im, [n, 1])
    var place = s.p.reshape(_counting(s.p, n), [n, 1])
    var column = s.p.reshape(_counting(s.p, n), [1, n])
    var names: List[String] = [String("p"), String("y"), String("i"), String("j")]
    var side = s.hold(s.formula(String("where(lt(y,0),eq(j,i+1),where(gt(y,0),eq(j,i-1),0))*sign(p*y)"), names,
                                [closed, s.hold(im), place, column]))
    var block = s.p.add(s.p.mul(s.p.pattern(n, RULE_EQ), s.p.reshape(ordered.re, [n, 1])), s.p.mul(side, im))
    var moved = s.p.sub(apart, s.p.sub(block, s.hold(block)))
    var inverse = held_inverse(s, still_b, n, String("B is as good as singular"))
    return s.p.add(gain, s.p.matmul(inverse, moved))


def spiral(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The points a w^-k, k = 0 .. m - 1, moved from the answer."""
    var m = call.out_shape.count() // 2
    if not call.complex or m < 1 or s.arg(String("m")) >= 0:
        return -1
    var share = Pair(m, s.p.full([m], Float32(1)), s.p.full([m], Float32(0)))
    var given = False
    if s.arg(String("a")) >= 0:
        var a = pair_given(s, call, String("a"))
        if a.n != 1:
            return -1
        var still = pair_held(s, a)
        share = pair_add(s, share, pair_div(s, pair_sub(s, a, still), still))
        given = True
    if s.arg(String("w")) >= 0:
        var w = pair_given(s, call, String("w"))
        if w.n != 1:
            return -1
        var still = pair_held(s, w)
        var turn = pair_div(s, pair_sub(s, w, still), still)
        var place = _counting(s.p, m)
        share = pair_sub(s, share, Pair(m, s.p.mul(turn.re, place), s.p.mul(turn.im, place)))
        given = True
    if not given:
        return -1
    var known = pair_held(s, pair_of_rows(s, s.answer, m))
    return pair_answer(s, call, pair_mul(s, known, share))

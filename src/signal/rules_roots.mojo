# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COMPLEX NUMBERS, ROOTS AND POLYNOMIALS IN A RULE'S FORMULA (lane w1246, 2026-12-31): what the rules of the filter designs
(signal/rules_designs.mojo), of a filter's forms (signal/rules_forms.mojo) and of the systems' responses (signal/rules_lti.mojo)
are written with, once.

A `Pair` is n complex numbers as two values of the statement (autograd/function_rule_state.mojo), the real and the imaginary
parts, each a line of n (or of 1, which meets any n).

MOVED FROM THE ANSWER. Where the function has already found a number by a search or a factorization (a root, a square root's
branch, a polynomial's coefficients, a section), the formula is that number held plus the first order of what moves it, whose
derivative there is the exact one:
  a square root      r = r^ + (w - w^) / (2 r^), r^ the root of the held w on the branch the function took
  a root of c(t)     z = z^ - c(z^) / c'(z^), c' held (the implicit function theorem; c(z^) is 0 but for its rounding)
  c from its roots   c = c^ - sum_j (p_j - p^_j) c^(t) / (t - p^_j), the quotient by synthetic division: no product of n factors,
                     and right for roots that are equal
  sections           each section's quadratic likewise, from the roots it holds; which hold which is read from the numbers
CARE: as signal/rules_systems.mojo: once per node, output and set of shapes; the loops are over roots, coefficients and sections.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _spread
from autograd.rule_text import rule_cut, rule_row
from signal.rules_signal2 import _constant as rule_numbers  # (a list of the call's numbers as one value)

#: the most roots a formula writes out one by one
comptime ROOTS_MOST = 64

#: why a root of a polynomial has no derivative in its coefficients
comptime REPEATED_WORDS = "a root is repeated, or as good as repeated in float32, where it has no derivative in the coefficients"


struct Pair(Copyable, Movable):
    """n complex numbers (module note). n 0: none, and re and im are no values."""
    var n: Int
    var re: Int
    var im: Int

    def __init__(out self, n: Int, re: Int, im: Int):
        self.n = n
        self.re = re
        self.im = im


# ================================================================================================ the arguments
def setting(mut s: RuleStatement, call: RuleCall, name: String, default: Float64) raises -> Int:
    """Setting `name` as a line of numbers: the tensor it was given as, or the call's own number or numbers, or `default`."""
    var given = s.arg(name)
    if given >= 0:
        return s.p.line(given)
    var at = call.at(name)
    if at < 0:
        return s.constant(default)
    if len(call.values[at].numbers) == 0:
        return s.constant(call.values[at].number)
    if len(call.values[at].numbers) == 1:
        return s.constant(call.values[at].numbers[0])
    return rule_numbers(s.p, call.values[at].numbers)


def given_setting(s: RuleStatement, call: RuleCall, name: String) -> Bool:
    """The call gives setting `name` a value that is not None."""
    return s.arg(name) >= 0 or call.at(name) >= 0


def _letter(byte: UInt8) -> Bool:
    """A byte that a name is made of."""
    var c = Int(byte)
    return (c >= ord("a") and c <= ord("z")) or (c >= ord("A") and c <= ord("Z")) or (c >= ord("0") and c <= ord("9")) or c == ord("_")


def _says(line: String, name: String) -> Bool:
    """Whether `name` stands in `line` as a word of its own."""
    var text = line.as_bytes()
    var want = name.as_bytes()
    for i in range(len(text) - len(want) + 1):  # small-loop(one table line's bytes)
        if (i > 0 and _letter(text[i - 1])) or (i + len(want) < len(text) and _letter(text[i + len(want)])):
            continue
        var same = True
        for j in range(len(want)):  # small-loop(one name's bytes)
            if text[i + j] != want[j]:
                same = False
                break
        if same:
            return True
    return False


def served_beside(mut s: RuleStatement, y: Int, table: StaticString, name: String) raises -> Int:
    """y, and 0 times every argument that the line of function `name` in `table` says its rule serves: one of those the answer does not
    move with (another output's, a gain that another band reads) has the gradient 0. An argument the line does not name gets none and
    is refused by its name: what chooses the samples, the order or the grid (a threshold, a tolerance, a mask, an object's settings)
    is a step function's, whose 0 beside the jumps would say that it does nothing. (Audit w1246a: `stated_beside`, which gives every
    argument its 0, stood here.) -1, no rule for these arguments, where a gradient is asked in none the line names: the refusal then
    says which it serves. Once per binding."""
    var row = String("")
    if rule_row(table, name, row) < 0:
        return y
    var line = rule_cut(row, ord("|"))[1]
    var made = y
    var asked = False
    var served = False
    for k in range(len(s.given)):  # small-loop(the node's array arguments)
        asked = asked or s.needs[k]
        if not _says(line, s.array_keys[k]):
            continue
        served = served or s.needs[k]
        var none = s.total(s.p.scale(s.given[k], Float32(0)))
        made = s.p.add(made, s.p.reshape(none, List[Int](length=s.p.rank(made), fill=1)))
    return -1 if asked and not served else made


def one_of(word: String, names: String) -> Bool:
    """Whether `word` is one of the words of `names`, a list with a blank before and after each."""
    return names.find(String(" ") + word + " ") >= 0


def pair_arg(s: RuleStatement, call: RuleCall, name: String) -> Pair:
    """Array argument `name` of real numbers or of pairs, as given: a Pair of n -1 for one that is neither a line of them nor there.
    (Its parts are taken by `pair_given`.)"""
    var at = s.arg(name)
    if at < 0:
        return Pair(-1, -1, -1)
    var complex = call.in_complex[call.array(name)]
    var rank = s.p.rank(at) - (1 if complex else 0)
    if rank > 1:
        return Pair(-1, -1, -1)
    return Pair(s.p.shapes[at].count() // (2 if complex else 1), at, 1 if complex else 0)


def pair_given(mut s: RuleStatement, call: RuleCall, name: String) raises -> Pair:
    """The complex numbers of array argument `name`; n -1: no line of numbers there."""
    var found = pair_arg(s, call, name)
    if found.n < 0:
        return found^
    if found.n == 0:
        return Pair(0, -1, -1)
    if found.im == 0:
        return Pair(found.n, s.p.line(found.re), s.p.full([found.n], Float32(0)))
    return pair_of_rows(s, found.re, found.n)


def pair_numbers(mut s: RuleStatement, call: RuleCall, name: String) raises -> Pair:
    """`pair_given`, or the one number the call gives the argument as; n -1 where it is not given."""
    if s.arg(name) >= 0:
        return pair_given(s, call, name)
    if call.at(name) < 0 or len(call.values[call.at(name)].numbers) > 1:
        return Pair(-1, -1, -1)
    var one = setting(s, call, name, 0.0)
    return Pair(1, one, s.constant(0.0))


def matrix_arg(mut s: RuleStatement, call: RuleCall, name: String) raises -> Int:
    """Argument `name` as numpy.atleast_2d has it, a number too; -1 where it is not given or is complex."""
    var at = s.arg(name)
    if at < 0:
        if call.at(name) < 0 or len(call.values[call.at(name)].numbers) > 1:
            return -1
        return s.p.reshape(setting(s, call, name, 0.0), [1, 1])
    if call.in_complex[call.array(name)] or s.p.rank(at) > 2:
        return -1
    if s.p.rank(at) == 2:
        return at
    return s.p.reshape(at, [1, s.p.shapes[at].count()])


def adjugate_parts(mut s: RuleStatement, a: Int, c: Int, n: Int) raises -> List[Int]:
    """The matrices M_1 .. M_n of adj(t I - A) = M_1 t^(n - 1) + .. + M_n, of the held A (n, n) whose characteristic polynomial has the
    held coefficients c (n + 1), highest power first: M_1 = I, M_(k + 1) = A M_k + c_k I."""
    var unit = s.p.pattern(n, RULE_EQ)
    var parts: List[Int] = [unit]
    for k in range(1, n):  # small-loop(the states)
        var grown = s.p.matmul(a, parts[k - 1])
        var lead = s.p.reshape(s.p.narrow(c, 0, k, 1), [1, 1])
        parts.append(s.p.add(grown, s.p.mul(unit, lead)))
    return parts^


def moved_characteristic(mut s: RuleStatement, a: Int, known: Int, n: Int) raises -> Int:
    """The coefficients `known` (n + 1) of det(t I - A), highest power first, as they move with A: d c_k = -trace(M_k dA), M_k as
    `adjugate_parts` has them."""
    var c = s.hold(s.p.line(known))
    var still = s.hold(a)
    var apart = s.p.sub(a, still)
    var parts = adjugate_parts(s, still, c, n)
    var steps: List[Int] = [s.constant(0.0)]
    for k in range(n):  # small-loop(the states)
        steps.append(s.total(s.p.mul(s.p.transpose(parts[k]), apart)))
    return s.p.sub(c, s.p.join(steps, 0))


def moved_transfer(mut s: RuleStatement, a: Int, b: Int, c: Int, d: Int, known_num: Int, known_den: Int, mut den: Int) raises -> Int:
    """The numerators (outputs, n + 1) of the system A (n, n), B (n, 1), C (outputs, n), D (outputs, 1), and its denominator into `den`,
    highest power first, as `known_num` and `known_den` move with the four: num_i = det(t I - A + B C_i) + (D_i - 1) den."""
    var n = s.p.dim(a, 0)
    den = moved_characteristic(s, a, known_den, n)
    var still = s.hold(s.p.line(known_den))
    var made = List[Int]()
    for i in range(s.p.dim(c, 0)):  # small-loop(the outputs)
        var row = s.p.narrow(c, 0, i, 1)
        var less = s.p.sub(s.p.reshape(s.p.narrow(d, 0, i, 1), [1]), s.constant(1.0))
        var own = s.p.sub(s.p.line(s.p.narrow(known_num, 0, i, 1)), s.p.mul(still, s.hold(less)))
        var turned = moved_characteristic(s, s.p.sub(a, s.p.matmul(b, row)), own, n)
        made.append(s.p.reshape(s.p.add(turned, s.p.mul(den, less)), [1, n + 1]))
    return s.p.join(made, 0)


def first_present(mut s: RuleStatement, num: Int, least: String, by_first: Bool) raises -> Int:
    """The first coefficient of the numerator `num` (a line of two or more) that is larger than `least`, a number, the first or the
    second; `by_first`: a gradient is asked in what the first one is made of."""
    var still = s.hold(num)
    var lead = s.p.narrow(num, 0, 0, 1)
    var next = s.p.narrow(num, 0, 1, 1)
    var none = s.formula(String("le(abs(a),") + least + ")", [String("a")], [s.p.narrow(still, 0, 0, 1)])
    if s.side == 1:
        if by_first:
            s.refuse(none, String("D is 0, from which the gain jumps"))
        var also = s.formula(String("n*le(abs(b),") + least + ")", [String("n"), String("b")], [none, s.p.narrow(still, 0, 1, 1)])
        s.refuse(also, String("the numerator's first two coefficients are 0, from which the gain jumps"))
    return s.p.pick(none, next, lead)


def pair_product(mut s: RuleStatement, roots: Pair) raises -> Pair:
    """The coefficients of the product of (t - root), highest power first."""
    var made = pair_number(s, 1.0, 0.0)
    for k in range(roots.n):  # small-loop(the roots)
        var turned = pair_mul(s, made, pair_part(s, roots, k, 1))
        var grown = Pair(k + 2, s.p.pad(made.re, 0, 0, 1), s.p.pad(made.im, 0, 0, 1))
        var later = Pair(k + 2, s.p.pad(turned.re, 0, 1, 0), s.p.pad(turned.im, 0, 1, 0))
        made = pair_sub(s, grown, later)
    return made^


def pair_nearest(mut s: RuleStatement, rows: Pair, roots: Pair) raises -> Pair:
    """`roots`, as many, in the order of an answer's own `rows`: each the one nearest to it; ones that are equal share."""
    var n = roots.n
    var known = pair_held(s, rows)
    var names: List[String] = [String("x"), String("y"), String("u"), String("v")]
    var args: List[Int] = [s.hold(s.p.reshape(roots.re, [1, n])), s.hold(s.p.reshape(roots.im, [1, n])), s.p.reshape(known.re, [n, 1]),
                           s.p.reshape(known.im, [n, 1])]
    var far = s.formula(String("-((x-u)*(x-u)+(y-v)*(y-v))"), names, args)
    var on = s.p.compare(RULE_EQ, far, s.p.largest(far, [1]))
    var weight = s.hold(s.p.div(on, s.p.sum(on, [1])))
    var re = s.p.line(s.p.matmul(weight, s.p.reshape(roots.re, [n, 1])))
    var im = s.p.line(s.p.matmul(weight, s.p.reshape(roots.im, [n, 1])))
    return Pair(n, re, im)


def held_inverse(mut s: RuleStatement, m: Int, n: Int, words: String) raises -> Int:
    """The inverse of a matrix (n, n) no gradient passes, by linalg.pinv, which raises at no matrix (the node is only recorded); the
    guard refuses with `words` where it is no inverse."""
    var made = s.p.call(String("linalg.pinv"), [m], String("\"a\": {\"@input\": 0}"), [n, n])
    if s.side == 1:
        var names: List[String] = [String("a"), String("b")]
        var off = s.formula(String("1-le(abs(a-b),0.001)"), names, [s.p.matmul(m, made), s.p.pattern(n, RULE_EQ)])
        s.refuse(off, words)
    return made


def pair_of_rows(mut s: RuleStatement, rows: Int, n: Int) raises -> Pair:
    """The pairs `rows` (n, 2) as their two parts."""
    var shaped = s.p.reshape(rows, [n, 2])
    var re = s.p.reshape(s.p.narrow(shaped, 1, 0, 1), [n])
    var im = s.p.reshape(s.p.narrow(shaped, 1, 1, 1), [n])
    return Pair(n, re, im)


def pair_answer(mut s: RuleStatement, call: RuleCall, a: Pair) raises -> Int:
    """a in the form of the call's answer: pairs, or the real parts where the function answered real numbers."""
    if a.n < 1:
        return -1
    if call.out_shape.count() != (2 * a.n if call.complex else a.n):
        return -1
    if not call.complex:
        return _spread(s.p, a.re, [a.n])
    return s.p.pair_of(_spread(s.p, a.re, [a.n]), _spread(s.p, a.im, [a.n]))


# ================================================================================================ arithmetic
def pair_held(mut s: RuleStatement, a: Pair) -> Pair:
    return Pair(a.n, s.hold(a.re), s.hold(a.im))


def pair_number(mut s: RuleStatement, re: Float64, im: Float64) raises -> Pair:
    var x = s.constant(re)
    var y = s.constant(im)
    return Pair(1, x, y)


def pair_add(mut s: RuleStatement, a: Pair, b: Pair) raises -> Pair:
    var re = s.p.add(a.re, b.re)
    var im = s.p.add(a.im, b.im)
    return Pair(max(a.n, b.n), re, im)


def pair_sub(mut s: RuleStatement, a: Pair, b: Pair) raises -> Pair:
    var re = s.p.sub(a.re, b.re)
    var im = s.p.sub(a.im, b.im)
    return Pair(max(a.n, b.n), re, im)


def pair_mul(mut s: RuleStatement, a: Pair, b: Pair) raises -> Pair:
    var re = s.p.sub(s.p.mul(a.re, b.re), s.p.mul(a.im, b.im))
    var im = s.p.add(s.p.mul(a.re, b.im), s.p.mul(a.im, b.re))
    return Pair(max(a.n, b.n), re, im)


def pair_div(mut s: RuleStatement, a: Pair, b: Pair) raises -> Pair:
    var size = s.p.add(s.p.mul(b.re, b.re), s.p.mul(b.im, b.im))
    var re = s.p.add(s.p.mul(a.re, b.re), s.p.mul(a.im, b.im))
    var im = s.p.sub(s.p.mul(a.im, b.re), s.p.mul(a.re, b.im))
    var first = s.p.div(re, size)
    var second = s.p.div(im, size)
    return Pair(max(a.n, b.n), first, second)


def pair_times(mut s: RuleStatement, a: Pair, by: Int) raises -> Pair:
    """a times the real value `by`."""
    var re = s.p.mul(a.re, by)
    var im = s.p.mul(a.im, by)
    return Pair(a.n, re, im)


def pair_scale(mut s: RuleStatement, a: Pair, by: Float64) -> Pair:
    var re = s.p.scale(a.re, Float32(by))
    var im = s.p.scale(a.im, Float32(by))
    return Pair(a.n, re, im)


def pair_part(mut s: RuleStatement, a: Pair, start: Int, count: Int) raises -> Pair:
    if count == 0:
        return Pair(0, -1, -1)
    var re = s.p.narrow(a.re, 0, start, count)
    var im = s.p.narrow(a.im, 0, start, count)
    return Pair(count, re, im)


def pair_join(mut s: RuleStatement, a: Pair, b: Pair) raises -> Pair:
    """a's numbers, then b's; each a line of its own n."""
    if a.n == 0:
        return b.copy()
    if b.n == 0:
        return a.copy()
    var re = s.p.join([a.re, b.re], 0)
    var im = s.p.join([a.im, b.im], 0)
    return Pair(a.n + b.n, re, im)


def pair_size2(mut s: RuleStatement, a: Pair) raises -> Int:
    """|a|^2."""
    return s.p.add(s.p.mul(a.re, a.re), s.p.mul(a.im, a.im))


def pair_repeated(mut s: RuleStatement, a: Pair, n: Int) raises -> Pair:
    """One number n times."""
    if n == 0:
        return Pair(0, -1, -1)
    var re = _spread(s.p, a.re, [n])
    var im = _spread(s.p, a.im, [n])
    return Pair(n, re, im)


def pair_choice(mut s: RuleStatement, condition: Int, a: Pair, b: Pair) raises -> Pair:
    """a where `condition` is not 0, else b."""
    var re = s.p.pick(condition, a.re, b.re)
    var im = s.p.pick(condition, a.im, b.im)
    return Pair(max(a.n, b.n), re, im)


# ================================================================================================ roots
def pair_sqrt(mut s: RuleStatement, w: Pair) raises -> Pair:
    """The square root of each w with its real part not below 0 (module note)."""
    var still = pair_held(s, w)
    var names: List[String] = [String("a"), String("b")]
    var args: List[Int] = [still.re, still.im]
    var longer = String("M=sqrt(0.5*(sqrt(a*a+b*b)+abs(a)));N=where(eq(M,0),1,M);")
    var re = s.hold(s.formula(longer + "where(ge(a,0),M,0.5*abs(b)/N)", names, args))
    var im = s.hold(s.formula(longer + "where(ge(a,0),0.5*b/N,where(ge(b,0),M,-M))", names, args))
    var root = Pair(w.n, re, im)
    var apart = pair_sub(s, w, still)
    var step = pair_div(s, apart, pair_scale(s, root, 2.0))
    return pair_add(s, root, step)


def moved_roots(mut s: RuleStatement, c: Pair, roots: Pair) raises -> Pair:
    """`roots`, held, as they move with the coefficients c (highest power first) of the polynomial they are roots of. A leading
    coefficient of 0 is one of them: the roots there are move with it too."""
    var each = List[Pair]()
    for k in range(c.n):  # small-loop(the coefficients)
        each.append(pair_part(s, c, k, 1))
    return moved_roots_each(s, each, roots)


def moved_roots_each(mut s: RuleStatement, c: List[Pair], roots: Pair) raises -> Pair:
    """`moved_roots` where each root is of a polynomial of its own: c[k] holds coefficient k of every root's, or of all (n 1)."""
    var at = pair_held(s, roots)
    var value = pair_repeated(s, c[0], at.n)
    var known = pair_held(s, value)
    var slope = pair_repeated(s, pair_number(s, 0.0, 0.0), at.n)
    # (the same two sums of sizes: what the slope's rounding goes by)
    var far = s.p.sqrt(pair_size2(s, at))
    var size = s.p.sqrt(pair_size2(s, known))
    var steep = s.p.full([at.n], Float32(0))
    for k in range(1, len(c)):  # small-loop(the coefficients)
        var still = pair_held(s, c[k])
        slope = pair_add(s, pair_mul(s, slope, at), known)
        known = pair_add(s, pair_mul(s, known, at), still)
        value = pair_add(s, pair_mul(s, value, at), c[k])
        steep = s.p.add(s.p.mul(steep, far), size)
        size = s.p.add(s.p.mul(size, far), s.p.sqrt(pair_size2(s, still)))
    if s.side == 1:
        var names: List[String] = [String("x"), String("y"), String("m")]
        s.refuse(s.formula(String("1-gt(sqrt(x*x+y*y),1e-5*m)"), names, [slope.re, slope.im, steep]), String(REPEATED_WORDS))
    var step = pair_div(s, value, pair_held(s, slope))
    return pair_sub(s, at, step)


def polynomial_at(mut s: RuleStatement, c: Pair, at: Pair) raises -> Pair:
    """The polynomial of coefficients c, highest power first, at each of `at`."""
    var value = pair_repeated(s, pair_part(s, c, 0, 1), at.n)
    for k in range(1, c.n):  # small-loop(the coefficients)
        value = pair_add(s, pair_mul(s, value, at), pair_part(s, c, k, 1))
    return value^


def polynomial_slope(mut s: RuleStatement, c: Pair) raises -> Pair:
    """The coefficients of the derivative of the polynomial c, of two coefficients or more."""
    var re = List[Int]()
    var im = List[Int]()
    for k in range(c.n - 1):  # small-loop(the coefficients)
        var by = Float32(c.n - 1 - k)
        re.append(s.p.scale(s.p.narrow(c.re, 0, k, 1), by))
        im.append(s.p.scale(s.p.narrow(c.im, 0, k, 1), by))
    var first = s.p.join(re, 0)
    var second = s.p.join(im, 0)
    return Pair(c.n - 1, first, second)


def moved_polynomial(mut s: RuleStatement, known: Int, roots: Pair, gain: Int) raises -> Int:
    """The real coefficients `known`, highest power first, of gain times the product of (t - root), as they move with the roots and
    the gain (-1: it does not move). (module note)"""
    var c = s.hold(s.p.line(known))
    var y = c
    var n = roots.n
    if n > 0:
        var at = pair_held(s, roots)
        var apart = pair_sub(s, roots, at)
        var quotient = Pair(n, _spread(s.p, s.p.narrow(c, 0, 0, 1), [n]), s.p.full([n], Float32(0)))
        var re = List[Int]()
        var im = List[Int]()
        for k in range(n):  # small-loop(the coefficients)
            if k > 0:
                var turned = pair_mul(s, quotient, at)
                quotient = Pair(n, s.p.add(turned.re, s.p.narrow(c, 0, k, 1)), turned.im)
            re.append(s.p.reshape(quotient.re, [1, n]))
            im.append(s.p.reshape(quotient.im, [1, n]))
        var first = s.p.matmul(s.p.join(re, 0), s.p.reshape(apart.re, [n, 1]))
        var second = s.p.matmul(s.p.join(im, 0), s.p.reshape(apart.im, [n, 1]))
        y = s.p.add(y, s.p.pad(s.p.line(s.p.sub(second, first)), 0, 1, 0))
    return _with_gain(s, y, c, gain)


def _with_gain(mut s: RuleStatement, y: Int, known: Int, gain: Int) raises -> Int:
    """y and what `known`, the value it stands at, gains where `gain` moves."""
    if gain < 0:
        return y
    var still = s.hold(gain)
    var share = s.p.div(s.p.sub(gain, still), still)
    return s.p.add(y, s.p.mul(known, share))


# ================================================================================================ sections
def _row(mut s: RuleStatement, rows: Int, sections: Int, k: Int) raises -> Int:
    """Column k of `rows`, (sections, 1)."""
    return s.p.reshape(s.p.narrow(rows, 1, k, 1), [sections, 1])


def section_lead(mut s: RuleStatement, rows: Int, sections: Int) raises -> Int:
    """The first coefficient that is not 0 of each quadratic (sections, 3), (sections, 1)."""
    var names: List[String] = [String("a"), String("b"), String("c")]
    var args: List[Int] = [_row(s, rows, sections, 0), _row(s, rows, sections, 1), _row(s, rows, sections, 2)]
    return s.hold(s.formula(String("where(eq(a,0),where(eq(b,0),c,b),a)"), names, args))


def moved_sections(mut s: RuleStatement, known: Int, sections: Int, roots: Pair, zeros_added: Int, words: String) raises -> Int:
    """The quadratics `known` (sections, 3), each its lead times the product of (t - r) over the roots it holds, as they move with
    `roots`; `zeros_added` more roots at 0 that do not move. Which section holds which root: |q(r)| within float32's rounding of the
    least over the sections. Roots that are equal share their places evenly. Where the numbers do not tell the roots apart the
    guard refuses with `words`."""
    var rows = s.hold(known)
    var lead = section_lead(s, rows, sections)
    var all = roots.copy()
    if zeros_added > 0:
        all = pair_join(s, roots, pair_repeated(s, pair_number(s, 0.0, 0.0), zeros_added))
    if all.n == 0:
        return rows
    var n = all.n
    var c0 = s.p.div(_row(s, rows, sections, 0), lead)
    var c1 = s.p.div(_row(s, rows, sections, 1), lead)
    var c2 = s.p.div(_row(s, rows, sections, 2), lead)
    var still = pair_held(s, all)
    var x = s.p.reshape(still.re, [1, n])
    var y = s.p.reshape(still.im, [1, n])
    # q(r) of each section at each root, the size its rounding goes by, and q'(r)
    var names: List[String] = [String("a"), String("b"), String("c"), String("x"), String("y")]
    var args: List[Int] = [c0, c1, c2, x, y]
    var off = s.formula(String("U=a*(x*x-y*y)+b*x+c;V=y*(2*a*x+b);sqrt(U*U+V*V)"), names, args)
    var size = s.formula(String("Q=x*x+y*y;abs(a)*Q+abs(b)*sqrt(Q)+abs(c)"), names, args)
    var slope = s.formula(String("U=2*a*x+b;V=2*a*y;sqrt(U*U+V*V)"), names, args)
    var least = s.p.scale(s.p.largest(s.p.scale(off, Float32(-1)), [0]), Float32(-1))
    var held_names: List[String] = [String("o"), String("m"), String("s"), String("d"), String("a"), String("b")]
    var held_args: List[Int] = [off, s.p.reshape(least, [1, n]), size, slope, c0, c1]
    # 1 for a root of the section, 2 for a double one, 0 for a section without a root
    var holds = s.formula(String("le(o,m+4e-6*s)*(1-eq(a,0)*eq(b,0))*(1+(1-eq(a,0))*le(d,1e-5*s))"), held_names, held_args)
    # how many of the roots are this one
    var pair_names: List[String] = [String("x"), String("y"), String("u"), String("v")]
    var pair_args: List[Int] = [x, y, s.p.reshape(still.re, [n, 1]), s.p.reshape(still.im, [n, 1])]
    var same = s.formula(String("le(sqrt((x-u)*(x-u)+(y-v)*(y-v)),1e-5*(sqrt(x*x+y*y)+sqrt(u*u+v*v)))"), pair_names, pair_args)
    var equal = s.p.reshape(s.p.sum(same, [0]), [1, n])
    var share = s.hold(s.p.div(holds, equal))
    if s.side == 1:
        var found = s.p.reshape(s.p.sum(share, [1]), [sections, 1])
        var lost_names: List[String] = [String("f"), String("a"), String("b")]
        var lost_args: List[Int] = [found, c0, c1]
        s.refuse(s.formula(String("gt(abs(f-where(eq(a,0),where(eq(b,0),0,1),2)),0.01)"), lost_names, lost_args), words)
    # q(t) / (t - r) = a t + (b + a r): what r's move takes from the last two coefficients
    var apart = pair_sub(s, all, still)
    var dx = s.p.reshape(apart.re, [1, n])
    var dy = s.p.reshape(apart.im, [1, n])
    var first = s.p.mul(s.p.mul(share, c0), dx)
    var along = s.p.add(s.p.mul(c0, x), c1)
    var across = s.p.mul(c0, y)
    var second = s.p.mul(share, s.p.sub(s.p.mul(along, dx), s.p.mul(across, dy)))
    var d1 = s.p.reshape(s.p.sum(first, [1]), [sections, 1])
    var d2 = s.p.reshape(s.p.sum(second, [1]), [sections, 1])
    var step = s.p.join([s.p.full([sections, 1], Float32(0)), d1, d2], 1)
    return s.p.sub(rows, s.p.mul(step, lead))


def sections_with_gain(mut s: RuleStatement, rows: Int, known: Int, sections: Int, gain: Int) raises -> Int:
    """The numerators `rows` (sections, 3), whose first holds the gain, as they move with it too."""
    var first = s.p.pad(s.p.full([1, 1], Float32(1)), 0, 0, sections - 1)
    var held = s.p.mul(s.hold(known), first)
    return _with_gain(s, rows, held, gain)


def unit_line(mut s: RuleStatement, n: Int) raises -> Int:
    """The (n, n) unit matrix."""
    return s.p.pattern(n, RULE_EQ)

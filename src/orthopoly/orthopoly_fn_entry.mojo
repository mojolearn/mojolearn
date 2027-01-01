# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE POLYNOMIALS AS VALUES: the table "mojolearn.special.orthopoly.v1", one `NativeDescriptorCall` a column
(`orthopoly_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU; orthopoly/function_rows_orthopoly.mojo names
the instance). core/schema/functions/special_orthopoly.json describes the public functions over the operations below, and the
object poly1d, scipy.special's orthopoly1d and numpy's poly1d in one, that holds what they answer.

THE OPERATIONS: 0 .. 14 the polynomials of a family (core/special_orth_rule.mojo ORTH_*, in that order), 15 poly1d_coefficients,
16 poly1d_value, 17 poly1d_value_backward, 18 poly1d_roots, 19 poly1d_add, 20 poly1d_subtract, 21 poly1d_subtract_from, 22
poly1d_multiply, 23 poly1d_divide, 24 poly1d_negative, 25 poly1d_power, 26 poly1d_deriv, 27 poly1d_integ, 28 poly1d_polydiv, 29
poly1d_order, 30 poly1d_weight_func, 31 poly1d_coefficient, 32 poly1d_equal, 33 poly1d_compose, 34 poly1d_compose_backward, 35
poly1d_roots_backward.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (OF_ADDRESSES): 0 the polynomial's coefficients (or coefficients or roots of poly1d_coefficients), 1 the points, the
    other polynomial, the constants of an integral, the held nodes or the roots, 2 a polynomial's `evaluation`, 3 the gradient of
    the values, of the coefficients or of the roots
  ints (OF_INTS): array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9; 40 the degree, the order
    of a derivative or an integral, the exponent, or the power whose coefficient is asked; 41 monic, that the numbers given are
    roots, or that the weight function's derivative is asked; 42 what a gradient is in (0 the points, 1 the coefficients)
  floats (OF_FLOATS): 0, 1 a family's parameters
THE RESULT: a RESULT this entry mints. A polynomial is seven fields: coef (n + 1), the highest power first; nodes (n) and weights
(n, 3), its zeros and the rows (zero, weight, weight / weight function there) of its Gauss rule; limits (2); normcoef; monic;
and evaluation (OE_WORDS), what `poly1d_value` computes its values by: the family's number, the degree, its two parameters and
what its values are multiplied by. A polynomial of no family has empty nodes, weights, limits and evaluation.

ON THE DEVICE. The points, the coefficients and the gradient are read where a session has them, and the answers of such a call
stay there. `evaluation` is a host array.

ROWS. poly1d_multiply and poly1d_polydiv take a polynomial a row as `coef` (B, n) and answer rows; `other` is one polynomial for
all of them or a row for each. The products of all rows are one launch, and a division, a chain of its quotient's coefficients,
is a unit of its launch, so a batch of them runs across the device. The gradients of polydiv are written with such products.

CARE: once per call; every loop over data is a step of core/cell_call.mojo's run. No state: a second binary compiling this file holds
nothing."""
from core.d64_math import dcospi, dsinpi
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, ddiv, dexp, dfrom_int, dlog, dmul, dv, dw
from core.cell_call import CellCall
from core.device_lent import LentAnswers, device_words_copy, lent_home, on_device_array
from core.lent_wide import LentWide
from core.fn_entry_kit import (
    FN_C128, FN_F64, FN_I64, FN_U8, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent, fn_numbers, fn_shape_text,
)
from core.fn_words import fn_word_int
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.same_ints import same_ints
from core.session_context import sequence_ctx
from core.special_orth_rule import ORTH_CHEBYT, ORTH_FAMILIES, ORTH_GEGENBAUER, orth_rule
from core.special_poly_d64 import px_grown
from orthopoly.cells import (
    OC_BLEND, OC_COEFFICIENT, OC_COMPOSE, OC_DERIVATIVE, OC_DIVIDED, OC_FOLD, OC_HORNER, OC_HORNER_SLOPE, OC_INTEGRAL, OC_JOIN,
    OC_LEAF, OC_MOMENT, OC_NODE, OC_PICK, OC_PRODUCT, OC_PULL_WORDS, OC_QUOTIENT, OC_REMAINDER, OC_RISING, OC_ROOT_MOMENT,
    OC_ROOT_PULL, OC_ROOT_SETTLE, OC_ROOT_STEP, OC_RUN, OC_UNCOMPOSE, OC_VALUE, OC_VALUE_SLOPE, OC_WEIGHT, OrthCells,
)
from orthopoly.families import ORTH_BODIES, OrthScaled, orth_equation, orth_form, orth_leading, orth_norm, orth_weight

comptime OF_ABI = "mojolearn.special.orthopoly.v1"
comptime OF_OPERATION_COUNT = 36
comptime OF_OPERATIONS = "0 legendre -;1 chebyt -;2 chebyu -;3 chebyc -;4 chebys -;5 jacobi -;6 laguerre -;7 genlaguerre -;8 hermite -;9 hermitenorm -;10 gegenbauer -;11 sh_legendre -;12 sh_chebyt -;13 sh_chebyu -;14 sh_jacobi -;15 poly1d_coefficients -;16 poly1d_value -;17 poly1d_value_backward -;18 poly1d_roots -;19 poly1d_add -;20 poly1d_subtract -;21 poly1d_subtract_from -;22 poly1d_multiply -;23 poly1d_divide -;24 poly1d_negative -;25 poly1d_power -;26 poly1d_deriv -;27 poly1d_integ -;28 poly1d_polydiv -;29 poly1d_order -;30 poly1d_weight_func -;31 poly1d_coefficient -;32 poly1d_equal -;33 poly1d_compose -;34 poly1d_compose_backward -;35 poly1d_roots_backward -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime OF_ADDRESSES = 4
comptime OF_INTS = 43
comptime OF_FLOATS = 2

comptime OF_COEFFICIENTS = 15
comptime OF_VALUE = 16
comptime OF_VALUE_BACKWARD = 17
comptime OF_ROOTS = 18
comptime OF_ADD = 19
comptime OF_SUBTRACT = 20
comptime OF_SUBTRACT_FROM = 21
comptime OF_MULTIPLY = 22
comptime OF_DIVIDE = 23
comptime OF_NEGATIVE = 24
comptime OF_POWER = 25
comptime OF_DERIV = 26
comptime OF_INTEG = 27
comptime OF_POLYDIV = 28
comptime OF_ORDER = 29
comptime OF_WEIGHT_FUNC = 30
comptime OF_COEFFICIENT = 31
comptime OF_EQUAL = 32
comptime OF_COMPOSE = 33
comptime OF_COMPOSE_BACKWARD = 34
comptime OF_ROOTS_BACKWARD = 35

comptime _I_WHOLE = 40
comptime _I_KEEP = 0  # of a family's polynomial, which has no array 0 (the schema's "device_answers")
comptime _I_FLAG = 41
comptime _I_WRT = 42
#: the words of `evaluation`
comptime OE_WORDS = 5
#: the most a degree or an answer's count of coefficients may be
comptime _DEGREE_MAX = 1000000
#: the rounds of the roots' steps, and the steps of one round
comptime _ROOT_ROUNDS = 64
comptime _ROOT_STEPS = 8
comptime _WHERE = "mojolearn.special.poly1d: "


def _refused(text: String) -> Error:
    return Error("ValueError: " + String(_WHERE) + text)


struct _Given(Movable):
    """An array of the request: a line of float64 words."""
    var x: FnArray
    var there: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int) raises:
        var x = fn_array(a, q, k, 10 * k, 10 * k + 9)
        var there = on_device_array(x)
        self.x = x^
        self.there = there

    def count(self) -> Int:
        return self.x.count() if self.x.given() else 0


def _is_line(given: _Given, name: String) raises:
    """The refusal of what is no polynomial's coefficients: one number or a line of at least one."""
    if given.x.rank() > 1:
        raise _refused("Polynomial must be 1d only: " + name + " has shape " + fn_shape_text(given.x.dims))
    if given.count() < 1:
        raise _refused(name + " has no coefficients")


def _line(a: FnIntPtr, q: FnIntPtr, k: Int, name: String) raises -> _Given:
    """Array k, a polynomial's coefficients."""
    var given = _Given(a, q, k)
    _is_line(given, name)
    return given^


def _whole_word(n: Int) -> D64:
    return dfrom_int(n)


def _write(mut fields: FnResult, which: Int, shape: List[Int], values: List[Float64]) raises:
    """A few numbers the host has as field `which`."""
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(which, shape))
    for k in range(len(values)):  # small-loop(two limits, a norm, a polynomial's `evaluation`)
        dst[unsafe_offset=k] = values[k]


# ---------------------------------------------------------------- the polynomials of a family


def _polynomial_fields() -> FnResult:
    var names: List[String] = [
        String("coef"), String("nodes"), String("weights"), String("limits"), String("normcoef"), String("monic"),
        String("evaluation"),
    ]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_F64, FN_F64, FN_I64, FN_F64]
    return FnResult(names^, dtypes^)


def _family[DEVICE: Bool](family: Int, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """legendre .. sh_jacobi: the coefficients and the Gauss rule on the column, the rest here (orthopoly/families.mojo)."""
    var n = q[unsafe_offset=_I_WHOLE]
    if n < 0:
        raise Error("ValueError: n must be nonnegative.")
    if n > _DEGREE_MAX:
        raise _refused("a degree above " + String(_DEGREE_MAX) + " is not served")
    var monic = q[unsafe_offset=_I_FLAG] != 0
    var a = dw(f[unsafe_offset=0])
    var b = dw(f[unsafe_offset=1])
    var rule = orth_rule(family, Float64(max(n, 1)), a, b)
    # Gegenbauer's polynomials vanish with alpha; divided by their leading coefficient they become Chebyshev's
    var kind = ORTH_CHEBYT if monic and n > 0 and family == ORTH_GEGENBAUER and dv(a) == 0.0 else family
    var lead = orth_leading(kind, n, a, b)
    var norm = orth_norm(kind, n, a, b, rule.mass)
    var factor = D64_ONE
    if monic:
        factor = px_grown(ddiv(D64_ONE, lead.word), -lead.taken)
        norm = OrthScaled(ddiv(norm.word, dabs(lead.word)), norm.taken - lead.taken)
        lead = OrthScaled(D64_ONE, 0)
    var fields = _polynomial_fields()
    # (the coefficients and the rule stay on the device for a session that keeps them; the other fields are the host's numbers)
    var there = LentAnswers(DEVICE and q[unsafe_offset=_I_KEEP] != 0)
    var call = CellCall[OrthCells, DEVICE]()
    var eq = orth_equation(kind, a, b)
    var p = call.says([_whole_word(n), eq.q0, eq.q1, eq.q2, eq.q3, eq.q4, lead.word, _whole_word(lead.taken)])
    var coef = call.asked(there.alloc(fields, 0, [n + 1]), n + 1, there.there)
    call.run[OC_COEFFICIENT](n + 1, 12 * n, p, 0, 0, 0, coef, 0)
    var nodes = there.alloc(fields, 1, [n])
    var weights = there.alloc(fields, 2, [n, 3])
    var law = orth_weight(family, a, b)
    if n > 0:
        var words = call.says([_whole_word(n), rule.one, rule.two, rule.three, law.u0, law.u1, law.e1, law.v0, law.v1, law.e2,
                               law.z1, law.z2])
        var x = call.asked(nodes, n, there.there)
        var w = call.asked(weights, 3 * n, there.there)
        comptime for NODE in range(6):
            if rule.node == NODE:
                call.run[OC_NODE, NODE](n, 64 * n, words, 0, 0, 0, x, w)
    call.finish()
    there.give(fields)
    _write(fields, 3, [2], [law.low, law.high])
    _write(fields, 4, List[Int](), [dv(norm.value())])
    fields.alloc_ints(5, List[Int](), [1 if monic else 0])
    _write(fields, 6, [OE_WORDS], [Float64(kind), Float64(n), dv(a), dv(b), dv(factor)])
    return fields^


def _of_no_family(mut fields: FnResult, nodes: List[Float64]) raises:
    """The fields of a polynomial given by its coefficients (no nodes) or by its roots."""
    _write(fields, 1, [len(nodes)], nodes)
    _ = fields.alloc(2, [0, 3])
    _ = fields.alloc(3, [0])
    _write(fields, 4, List[Int](), [dv(UInt64(0x7FF8000000000000))])
    fields.alloc_ints(5, List[Int](), [0])
    _ = fields.alloc(6, [0])


def _coefficients[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """poly1d_coefficients(c_or_r, r): the coefficients without their leading zeros, as numpy's; or those of the polynomial with
    the roots given, leading with 1: the factors x - r joined two by two, as many launches as the count has bits."""
    var given = _Given(a, q, 0)
    if given.x.rank() > 1:
        raise _refused("Polynomial must be 1d only: c_or_r has shape " + fn_shape_text(given.x.dims))
    var n = given.count()
    var numbers = fn_numbers(given.x.address, n)
    var fields = _polynomial_fields()
    if q[unsafe_offset=_I_FLAG] == 0:
        var first = 0
        while first < n and numbers[first] == 0.0:  # small-loop(the leading zeros)
            first += 1
        var kept = List[Float64](capacity=max(n - first, 1))
        for k in range(first, n):  # small-loop(one polynomial's coefficients)
            kept.append(numbers[k])
        if len(kept) == 0:
            kept.append(0.0)
        _write(fields, 0, [len(kept)], kept)
        _of_no_family(fields, List[Float64]())
        return fields^
    if n > _DEGREE_MAX:
        raise _refused("a degree above " + String(_DEGREE_MAX) + " is not served")
    var degree = 1
    var blocks = max(n, 1)
    var wide = 1
    while wide < blocks:  # small-loop(the bits of the count)
        wide *= 2
    blocks = wide
    var call = CellCall[OrthCells, DEVICE]()
    var held = call.room(2 * blocks)
    var roots = call.given(given.x.address, n, False)
    call.run[OC_LEAF](blocks, 2, call.says([_whole_word(n)]), roots, 0, 0, held, 0)
    while blocks > 1:  # driver-loop: over the levels of the tree of products
        blocks //= 2
        var units = blocks * (2 * degree + 1)
        var next = call.room(units)
        call.run[OC_JOIN](units, 2 * degree + 2, call.says([_whole_word(degree)]), held, 0, 0, next, 0)
        held = next
        degree *= 2
    # the factors past the last root were 1 as polynomials of degree 1: their zeros lead
    var words = call.home(held)
    var coef = List[Float64](capacity=n + 1)
    for k in range(degree - n, degree + 1):  # small-loop(one polynomial's coefficients)
        coef.append(words[k])
    call.finish()
    _write(fields, 0, [n + 1], coef)
    _of_no_family(fields, numbers)
    return fields^


# ---------------------------------------------------------------- values


def _evaluation_words(given: _Given) raises -> List[Float64]:
    """A polynomial's `evaluation`, its family and degree checked; no words where it has none."""
    var e = List[Float64]()
    if given.count() == 0:
        return e^
    e = fn_numbers(given.x.address, given.count())
    var fine = len(e) == OE_WORDS
    for k in range(min(len(e), 2)):  # small-loop(the family and the degree)
        fine = fine and e[k] >= 0.0 and e[k] <= Float64(_DEGREE_MAX) and e[k] == Float64(Int(e[k]))
    if not fine or e[0] >= Float64(ORTH_FAMILIES):
        raise _refused("evaluation is what legendre, jacobi and the other orthogonal polynomials answer under that name")
    return e^


struct _Evaluation(Movable):
    """A polynomial's `evaluation` as a step reads it: `body` -1 where it has none."""
    var body: Int
    var words: List[UInt64]

    def __init__(out self, given: _Given) raises:
        self.body = -1
        self.words = List[UInt64]()
        var e = _evaluation_words(given)
        if len(e) == 0:
            return
        var form = orth_form(Int(e[0]), Int(e[1]), dw(e[2]), dw(e[3]))
        self.body = form.body
        self.words = [dw(e[1]), form.a, form.b, form.form, dmul(form.factor, dw(e[4]))]


def _value[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """poly1d_value(coef, x, evaluation): the values at the points, by the family's own recurrence where the polynomial has one,
    else by Horner's rule."""
    var coef = _line(a, q, 0, String("coef"))
    var x = _Given(a, q, 1)
    var by = _Evaluation(_Given(a, q, 2))
    var n = x.count()
    var fields = FnResult([String("y")], [FN_F64])
    var there = LentAnswers(x.there and n > 0)
    var y = there.alloc(fields, 0, x.x.dims)
    if n == 0:
        return fields^
    var call = CellCall[OrthCells, DEVICE]()
    var points = call.given(x.x.address, n, x.there)
    var values = call.asked(y, n, there.there)
    if by.body < 0:
        var c = call.given(coef.x.address, coef.count(), coef.there)
        call.run[OC_HORNER](n, 4 * coef.count(), call.says([_whole_word(coef.count())]), points, c, 0, values, 0)
    else:
        var work = 16 * (Int(dv(by.words[0])) + 1)
        var body = by.body
        var p = call.says(by.words.copy())
        comptime for BODY in range(ORTH_BODIES):
            if body == BODY:
                call.run[OC_VALUE, BODY](n, work, p, points, 0, 0, values, 0)
    call.finish()
    there.give(fields)
    return fields^


def _summed[DEVICE: Bool](mut call: CellCall[OrthCells, DEVICE], first: Int, m: Int, many: Int, answer: Int) raises:
    """The m sums of `many` numbers each, a row a sum in array `first`, into `answer`: runs of OC_RUN, in order, until one is
    left. Nothing where `many` is 1: `first` is `answer`."""
    var sums = first
    var runs = many
    while runs > 1:  # driver-loop: over the levels of the sum
        var fewer = (runs + OC_RUN - 1) // OC_RUN
        var next = answer if fewer == 1 else call.room(m * fewer)
        call.run[OC_FOLD](m * fewer, OC_RUN, call.says([_whole_word(runs), _whole_word(fewer)]), sums, 0, 0, next, 0)
        sums = next
        runs = fewer


def _value_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """poly1d_value_backward(grad_y, coef, x, evaluation, wrt): the gradient of the sum of grad_y times the values, in the points
    or in the coefficients. The coefficients' is a sum over the points of grad_y x^k for each power k: runs of OC_RUN points, in
    order, then runs of OC_RUN of those sums, until one is left."""
    var coef = _line(a, q, 0, String("coef"))
    var x = _Given(a, q, 1)
    var by = _Evaluation(_Given(a, q, 2))
    var grad = _Given(a, q, 3)
    var n = x.count()
    if not same_ints(grad.x.dims, x.x.dims):
        raise _refused("grad_y has shape " + fn_shape_text(grad.x.dims) + " and the values " + fn_shape_text(x.x.dims))
    var m = coef.count()
    var in_coef = fn_word_int(q, _I_WRT) != 0
    if in_coef and by.body >= 0:
        raise _refused("the values of a polynomial with an evaluation are its family's and do not depend on coef: give coef "
            + "alone for the gradient in it")
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers(x.there and grad.there and n > 0)
    var shape = coef.x.dims.copy()
    if not in_coef:
        shape = x.x.dims.copy()
    var made = there.alloc(fields, 0, shape)
    if n == 0 and not in_coef:
        return fields^
    var call = CellCall[OrthCells, DEVICE]()
    var points = call.given(x.x.address, n, x.there)
    var given = call.given(grad.x.address, n, grad.there)
    var answer = call.asked(made, m if in_coef else n, there.there)
    if in_coef:
        var runs = max((n + OC_RUN - 1) // OC_RUN, 1)
        var sums = answer if runs == 1 else call.room(m * runs)
        call.run[OC_MOMENT](m * runs, 24 * OC_RUN, call.says([_whole_word(m), _whole_word(n), _whole_word(runs)]), points, 0, given,
                            sums, 0)
        _summed[DEVICE](call, sums, m, runs, answer)
    elif by.body < 0:
        var c = call.given(coef.x.address, m, coef.there)
        call.run[OC_HORNER_SLOPE](n, 8 * m, call.says([_whole_word(m)]), points, c, given, answer, 0)
    else:
        var work = 16 * (Int(dv(by.words[0])) + 1)
        var body = by.body
        var p = call.says(by.words.copy())
        comptime for BODY in range(ORTH_BODIES):
            if body == BODY:
                call.run[OC_VALUE_SLOPE, BODY](n, work, p, points, 0, given, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _weight_func[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """poly1d_weight_func(x, evaluation, derivative): the family's weight function at the points, or its derivative there."""
    var x = _Given(a, q, 1)
    var e = _evaluation_words(_Given(a, q, 2))
    if len(e) == 0:
        raise _refused("the polynomial has no weight function: legendre, jacobi and the other orthogonal polynomials have one, and "
            + "the result of an operation on them has none")
    var law = orth_weight(Int(e[0]), dw(e[2]), dw(e[3]))
    var n = x.count()
    var fields = FnResult([String("w")], [FN_F64])
    var there = LentAnswers(x.there and n > 0)
    var made = there.alloc(fields, 0, x.x.dims)
    if n == 0:
        return fields^
    var call = CellCall[OrthCells, DEVICE]()
    var points = call.given(x.x.address, n, x.there)
    var answer = call.asked(made, n, there.there)
    var p = call.says([law.u0, law.u1, law.e1, law.v0, law.v1, law.e2, law.z1, law.z2])
    if q[unsafe_offset=_I_FLAG] == 0:
        call.run[OC_WEIGHT](n, 128, p, points, 0, 0, answer, 0)
    else:
        call.run[OC_WEIGHT, 1](n, 256, p, points, 0, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


# ---------------------------------------------------------------- the arithmetic


def _rows_of(coef: _Given, other: _Given) raises -> Int:
    """How many polynomials `coef` holds, one a row (ROWS, module note); -1 where it is one polynomial, a line or a number, and
    `other` then one too."""
    if coef.x.rank() != 2:
        _is_line(coef, String("coef"))
        _is_line(other, String("other"))
        return -1
    if coef.x.dims[1] < 1:
        raise _refused("coef has no coefficients")
    if other.x.rank() != 2:
        _is_line(other, String("other"))
    elif other.x.dims[1] < 1 or other.x.dims[0] != coef.x.dims[0]:
        raise _refused("other is one polynomial, or one for each of the " + String(coef.x.dims[0]) + " rows of coef: it has shape "
            + fn_shape_text(other.x.dims))
    return coef.x.dims[0]


def _row_shape(rows: Int, n: Int) -> List[Int]:
    """The shape of an answer of n numbers a polynomial."""
    if rows < 0:
        return [n]
    return [rows, n]


def _blended[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """coef + other, coef - other, other - coef, or -coef: as many coefficients as the longer has."""
    var coef = _line(a, q, 0, String("coef"))
    var other = _Given(a, q, 1)
    if operation != OF_NEGATIVE:
        _is_line(other, String("other"))
    var one = D64_ONE
    var minus = dw(-1.0)
    var na = coef.count()
    var nb = 0 if operation == OF_NEGATIVE else other.count()
    var n = max(na, nb)
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there and (nb == 0 or other.there))
    var made = there.alloc(fields, 0, [n])
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, na, coef.there)
    var second = 0 if nb == 0 else call.given(other.x.address, nb, other.there)
    var answer = call.asked(made, n, there.there)
    var p = call.says([_whole_word(na), _whole_word(nb), minus if operation >= OF_SUBTRACT_FROM else one,
                       minus if operation == OF_SUBTRACT else one])
    call.run[OC_BLEND](n, 4, p, first, second, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _multiplied[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """coef other: each coefficient a sum of products, coef's index ascending; of rows, row by row."""
    var coef = _Given(a, q, 0)
    var other = _Given(a, q, 1)
    var rows = _rows_of(coef, other)
    var na = coef.count() if rows < 0 else coef.x.dims[1]
    var nb = other.x.dims[1] if other.x.rank() == 2 else other.count()
    var n = na + nb - 1
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there and other.there and rows != 0)
    var made = there.alloc(fields, 0, _row_shape(rows, n))
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, coef.count(), coef.there)
    var second = call.given(other.x.address, other.count(), other.there)
    var answer = call.asked(made, n * abs(rows), there.there)
    var work = 2 * min(na, nb)
    if rows < 0:
        call.run[OC_PRODUCT](n, work, call.says([_whole_word(na), _whole_word(nb)]), first, second, 0, answer, 0)
    else:
        var step = nb if other.x.rank() == 2 else 0
        call.run[OC_PRODUCT, 1](n * rows, work, call.says([_whole_word(na), _whole_word(nb), _whole_word(step)]), first, second, 0,
                                answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _divided_by[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """coef / other, other one number."""
    var coef = _line(a, q, 0, String("coef"))
    var other = _line(a, q, 1, String("other"))
    if other.count() != 1:
        raise _refused("a polynomial is divided by a number; polydiv divides it by a polynomial, with a remainder")
    var n = coef.count()
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there and other.there)
    var made = there.alloc(fields, 0, [n])
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, n, coef.there)
    var second = call.given(other.x.address, 1, other.there)
    var answer = call.asked(made, n, there.there)
    call.run[OC_DIVIDED](n, 2, 0, first, second, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _powered[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """coef ** k by its squares: as many products as k has bits, twice at most."""
    var coef = _line(a, q, 0, String("coef"))
    var k = q[unsafe_offset=_I_WHOLE]
    if k < 0:
        raise Error("ValueError: Power to non-negative integers only.")
    var na = coef.count()
    if na > 1 and k > _DEGREE_MAX // (na - 1):
        raise _refused("a degree above " + String(_DEGREE_MAX) + " is not served")
    var n = (na - 1) * k + 1
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there)
    var made = there.alloc(fields, 0, [n])
    var call = CellCall[OrthCells, DEVICE]()
    var square = call.given(coef.x.address, na, coef.there)
    var square_count = na
    var whole = -1  # the product so far
    var whole_count = 1
    var left = k
    while left > 0:  # driver-loop: over the bits of the exponent
        if (left & 1) != 0:
            if whole < 0:
                whole = square
                whole_count = square_count
            else:
                var count = whole_count + square_count - 1
                var next = call.room(count)
                call.run[OC_PRODUCT](count, 2 * min(whole_count, square_count), call.says([_whole_word(whole_count),
                                     _whole_word(square_count)]), whole, square, 0, next, 0)
                whole = next
                whole_count = count
        left >>= 1
        if left > 0:
            var count = 2 * square_count - 1
            var next = call.room(count)
            var p = call.says([_whole_word(square_count), _whole_word(square_count)])
            call.run[OC_PRODUCT](count, 2 * square_count, p, square, square, 0, next, 0)
            square = next
            square_count = count
    if whole < 0:  # the power 0 is 1
        whole = call.says([D64_ONE])
    var answer = call.asked(made, n, there.there)
    call.run[OC_BLEND](n, 4, call.says([_whole_word(n), D64_ZERO, D64_ONE, D64_ONE]), whole, 0, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _order_of(q: FnIntPtr, refusal: String) raises -> Int:
    """The order m, else numpy's words."""
    var m = q[unsafe_offset=_I_WHOLE]
    if m < 0:
        raise Error(refusal.copy())
    if m > _DEGREE_MAX:
        raise _refused("an order above " + String(_DEGREE_MAX) + " is not served")
    return m


def _derived[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The m-th derivative; 0, one coefficient, where m is above the degree."""
    var coef = _line(a, q, 0, String("coef"))
    var m = _order_of(q, String("ValueError: Order of derivative must be positive (see integ)"))
    var na = coef.count()
    var n = max(na - m, 1)
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there)
    var made = there.alloc(fields, 0, [n])
    var call = CellCall[OrthCells, DEVICE]()
    var answer = call.asked(made, n, there.there)
    if m >= na:
        call.run[OC_RISING](1, 1, call.says([D64_ZERO]), 0, 0, 0, answer, 0)
    else:
        var first = call.given(coef.x.address, na, coef.there)
        call.run[OC_DERIVATIVE](n, m + 1, call.says([_whole_word(na), _whole_word(m)]), first, 0, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _integrated[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The m-th antiderivative, with the constants k in the order they come in; one constant serves every one."""
    var coef = _line(a, q, 0, String("coef"))
    var m = _order_of(q, String("ValueError: Order of integral must be positive (see deriv)"))
    var k = _Given(a, q, 1)
    var nk = k.count()
    if k.x.rank() > 1 or (nk > 1 and nk < m):
        raise Error("ValueError: k must be a scalar or a rank-1 array of length 1 or >m.")
    var na = coef.count()
    if na + m > _DEGREE_MAX:
        raise _refused("a degree above " + String(_DEGREE_MAX) + " is not served")
    var n = na + m
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there and (nk == 0 or k.there))
    var made = there.alloc(fields, 0, [n])
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, na, coef.there)
    var constants = 0 if nk == 0 else call.given(k.x.address, nk, k.there)
    var answer = call.asked(made, n, there.there)
    call.run[OC_INTEGRAL](n, m + 1, call.says([_whole_word(na), _whole_word(m), _whole_word(nk)]), first, constants, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _polydiv[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """(quotient, remainder) of coef by other: coef = quotient other + remainder, the remainder of as many coefficients as other
    less one (one 0 for a number), or coef itself where other is of a higher degree. Of rows, row by row, each a unit."""
    var coef = _Given(a, q, 0)
    var other = _Given(a, q, 1)
    var rows = _rows_of(coef, other)
    var many = abs(rows)
    var na = coef.count() if rows < 0 else coef.x.dims[1]
    var nb = other.x.dims[1] if other.x.rank() == 2 else other.count()
    var step = nb if other.x.rank() == 2 else 0
    var fields = FnResult([String("q"), String("r")], [FN_F64, FN_F64])
    var shorter = na < nb
    var nq = 1 if shorter else na - nb + 1
    var nr = na if shorter else max(nb - 1, 1)
    var there = LentAnswers(coef.there and other.there and rows != 0)
    var made_q = there.alloc(fields, 0, _row_shape(rows, nq))
    var made_r = there.alloc(fields, 1, _row_shape(rows, nr))
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, coef.count(), coef.there)
    var second = call.given(other.x.address, other.count(), other.there)
    var quotient = call.asked(made_q, nq * many, there.there)
    var rest = call.asked(made_r, nr * many, there.there)
    if shorter:
        call.run[OC_RISING](many, 1, call.says([D64_ZERO]), 0, 0, 0, quotient, 0)
        call.run[OC_BLEND](na * many, 4, call.says([_whole_word(na * many), D64_ZERO, D64_ONE, D64_ONE]), first, 0, 0, rest, 0)
    elif nb == 1:  # (by a number: every coefficient by itself)
        call.run[OC_DIVIDED, 1](na * many, 2, call.says([_whole_word(na), _whole_word(step)]), first, second, 0, quotient, 0)
        call.run[OC_RISING](many, 1, call.says([D64_ZERO]), 0, 0, 0, rest, 0)
    else:
        var p = call.says([_whole_word(na), _whole_word(nb), _whole_word(nq), _whole_word(nr), _whole_word(step)])
        call.run[OC_QUOTIENT](many, 2 * nq * min(nq, nb), p, first, second, 0, quotient, 0)
        call.run[OC_REMAINDER](nr * many, 2 * min(nq, nb), p, first, second, quotient, rest, 0)
    call.finish()
    there.give(fields)
    return fields^


def _order(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The degree: leading zeros do not count; 0 of the polynomial 0."""
    var coef = _line(a, q, 0, String("coef"))
    var c = FnF64Ptr(unsafe_from_address=coef.x.address)
    var n = coef.count()
    var first = 0
    while first < n - 1 and c[unsafe_offset=first] == 0.0:  # small-loop(the leading zeros)
        first += 1
    var fields = FnResult([String("order")], [FN_I64])
    fields.alloc_ints(0, List[Int](), [n - 1 - first])
    return fields^


def _coefficient_at[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The coefficient of x^k; 0 above the degree and for k below 0, as numpy's p[k]."""
    var coef = _line(a, q, 0, String("coef"))
    var k = q[unsafe_offset=_I_WHOLE]
    var n = coef.count()
    var fields = FnResult([String("coefficient")], [FN_F64])
    var there = LentAnswers(coef.there)
    var made = there.alloc(fields, 0, List[Int]())
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, n, coef.there)
    var answer = call.asked(made, 1, there.there)
    call.run[OC_PICK](1, 1, call.says([_whole_word(n - 1 - k if k >= 0 and k < n else -1)]), first, 0, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _equal(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Whether the two are one polynomial: the same coefficients, their leading zeros not counted (numpy's poly1d holds none)."""
    var coef = _line(a, q, 0, String("coef"))
    var other = _line(a, q, 1, String("other"))
    var one = fn_lent[DType.float64](coef.x.address, coef.count())
    var two = fn_lent[DType.float64](other.x.address, other.count())
    var i = 0
    var j = 0
    while i < len(one) - 1 and one[i] == 0.0:  # small-loop(the leading zeros)
        i += 1
    while j < len(two) - 1 and two[j] == 0.0:  # small-loop(as above)
        j += 1
    var same = len(one) - i == len(two) - j
    while same and i < len(one):  # small-loop(one polynomial's coefficients)
        same = one[i] == two[j]
        i += 1
        j += 1
    var fields = FnResult([String("equal")], [FN_U8])
    var told = fn_lent[DType.uint8](fields.alloc(0, List[Int]()), 1)
    told[0] = UInt8(1) if same else UInt8(0)
    return fields^


# ---------------------------------------------------------------- a polynomial of a polynomial


def _levels(n: Int) -> Int:
    """The least number of doublings of 1 that reach n."""
    var levels = 0
    while (1 << levels) < n:  # small-loop(the bits of the count)
        levels += 1
    return levels


def _composed_count(na: Int, nb: Int) raises -> Int:
    """The coefficients of coef(other), refused past the degree served."""
    if nb > 1 and na - 1 > _DEGREE_MAX // (nb - 1):
        raise _refused("a degree above " + String(_DEGREE_MAX) + " is not served")
    return (na - 1) * (nb - 1) + 1


def _composed[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """coef(other) as a polynomial (orthopoly/cells.mojo A POLYNOMIAL OF A POLYNOMIAL): two launches a level."""
    var coef = _line(a, q, 0, String("coef"))
    var other = _line(a, q, 1, String("other"))
    var na = coef.count()
    var power_count = other.count()
    var n = _composed_count(na, power_count)
    var fields = FnResult([String("coef")], [FN_F64])
    var there = LentAnswers(coef.there and other.there)
    var made = there.alloc(fields, 0, [n])
    var call = CellCall[OrthCells, DEVICE]()
    var first = call.given(coef.x.address, na, coef.there)
    var power = call.given(other.x.address, power_count, other.there)
    var answer = call.asked(made, n, there.there)
    var blocks = 1 << _levels(na)
    if blocks == 1:
        call.run[OC_RISING](1, 1, call.says([D64_ONE]), first, 0, 0, answer, 0)
    var held = call.room(blocks)
    if blocks > 1:
        call.run[OC_RISING](blocks, 1, call.says([_whole_word(na)]), first, 0, 0, held, 0)
    var narrow = 1
    while blocks > 1:  # driver-loop: over the levels of the tree of sums
        blocks //= 2
        var whole = narrow + power_count - 1
        var written = n if blocks == 1 else whole
        var next = answer if blocks == 1 else call.room(blocks * written)
        var p = call.says([_whole_word(narrow), _whole_word(power_count), _whole_word(written), _whole_word(whole - written)])
        call.run[OC_COMPOSE](blocks * written, 2 * min(narrow, power_count), p, held, power, 0, next, 0)
        held = next
        narrow = whole
        if blocks > 1:
            var count = 2 * power_count - 1
            var square = call.room(count)
            var each = call.says([_whole_word(power_count), _whole_word(power_count)])
            call.run[OC_PRODUCT](count, 2 * power_count, each, power, power, 0, square, 0)
            power = square
            power_count = count
    call.finish()
    there.give(fields)
    return fields^


def _composed_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The gradient of coef(other) in coef from the gradient of its coefficients: that of the coefficient of x^k is the sum of
    grad_coef times the coefficients of other^k. The tree of `_composed` from its top down, over the powers kept."""
    var coef = _line(a, q, 0, String("coef"))
    var other = _line(a, q, 1, String("other"))
    var grad = _line(a, q, 3, String("grad_coef"))
    var na = coef.count()
    var n = _composed_count(na, other.count())
    if grad.count() != n:
        raise _refused("grad_coef has " + String(grad.count()) + " numbers and coef(other) " + String(n) + " coefficients")
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers(coef.there and other.there and grad.there)
    var made = there.alloc(fields, 0, coef.x.dims)
    var call = CellCall[OrthCells, DEVICE]()
    var held = call.given(grad.x.address, n, grad.there)
    var answer = call.asked(made, na, there.there)
    var levels = _levels(na)
    var powers: List[Int] = [call.given(other.x.address, other.count(), other.there)]
    var counts: List[Int] = [other.count()]
    for l in range(1, levels):  # driver-loop: over the levels of the tree
        var count = 2 * counts[l - 1] - 1
        var square = call.room(count)
        var p = call.says([_whole_word(counts[l - 1]), _whole_word(counts[l - 1])])
        call.run[OC_PRODUCT](count, 2 * counts[l - 1], p, powers[l - 1], powers[l - 1], 0, square, 0)
        powers.append(square)
        counts.append(count)
    var lacking = ((1 << levels) - 1) * (other.count() - 1) + 1 - n  # the leading places of the top block, all 0
    for step in range(levels):  # driver-loop: over the levels, from the top
        var l = levels - 1 - step
        var narrow = ((1 << l) - 1) * (other.count() - 1) + 1
        var units = (1 << (step + 1)) * narrow
        var next = call.room(units)
        var p = call.says([_whole_word(narrow), _whole_word(counts[l]), _whole_word(lacking)])
        call.run[OC_UNCOMPOSE](units, 2 * counts[l], p, held, powers[l], 0, next, 0)
        held = next
        lacking = 0
    call.run[OC_RISING](na, 1, call.says([_whole_word(na)]), held, 0, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


# ---------------------------------------------------------------- the roots


def _root_starts(c: List[Float64]) -> List[UInt64]:
    """Three words a root (its parts, 0): D. A. Bini's circles (1996). The upper hull of the points (j, log |c of x^j|) has an
    edge for each group of roots of like size: as many as it is long, on the circle of its slope."""
    var m = len(c) - 1
    var hull = List[Int](capacity=m + 1)
    var logs = List[Float64](length=m + 1, fill=0.0)
    for j in range(m + 1):  # small-loop(one polynomial's coefficients)
        var size = dabs(dw(c[m - j]))
        if dv(size) == 0.0:
            continue
        logs[j] = dv(dlog(size))
        while len(hull) > 1:  # small-loop(the points this one hides: each leaves once)
            var u = hull[len(hull) - 2]
            var v = hull[len(hull) - 1]
            if (logs[v] - logs[u]) * Float64(j - u) > (logs[j] - logs[u]) * Float64(v - u):
                break
            _ = hull.pop()
        hull.append(j)
    var starts = List[UInt64](capacity=3 * m)
    for e in range(1, len(hull)):  # small-loop(the hull's edges)
        var count = hull[e] - hull[e - 1]
        var radius = dexp(dw((logs[hull[e - 1]] - logs[hull[e]]) / Float64(count)))
        for t in range(count):  # small-loop(the roots of one edge)
            # turns of pi: spread around the circle, no two edges alike, none on the real axis
            var turn = dw(2.0 * Float64(t) / Float64(count) + 2.0 * Float64(e) / Float64(m) + 0.2227)
            starts.append(dmul(radius, dcospi(turn)))
            starts.append(dmul(radius, dsinpi(turn)))
            starts.append(D64_ZERO)
    return starts^


def _roots[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """poly1d_roots(coef, nodes): the zeros the polynomial was made with where it has them, else its roots, in the order of
    numpy's sort_complex; float64 where every one is real, as numpy answers. Zeros it was made with that lie on the device are
    copied there and stay; the coefficients that are searched for roots come home, counted."""
    var coef = _line(a, q, 0, String("coef"))
    var nodes = _Given(a, q, 1)
    if nodes.count() > 0:
        var fields = FnResult([String("roots")], [FN_F64])
        comptime if DEVICE:
            if nodes.there:
                var stays = LentAnswers(True)
                var made = stays.alloc(fields, 0, [nodes.count()])
                device_words_copy(sequence_ctx(), made, nodes.x.address, nodes.count(), FN_F64)
                stays.give(fields)
                return fields^
        _write(fields, 0, [nodes.count()], fn_numbers(nodes.x.address, nodes.count()))
        return fields^
    var numbers = lent_home[DType.float64](coef.x.address, coef.count()) if coef.there else fn_numbers(coef.x.address, coef.count())
    var first = 0
    var last = len(numbers)
    while first < last and numbers[first] == 0.0:  # small-loop(the leading zeros)
        first += 1
    while last > first and numbers[last - 1] == 0.0:  # small-loop(the roots at 0)
        last -= 1
    var at_zero = len(numbers) - last if last > first else 0
    var c = List[Float64](capacity=max(last - first, 1))
    for k in range(first, last):  # small-loop(one polynomial's coefficients)
        if numbers[k] - numbers[k] != 0.0:
            raise Error("LinAlgError: Array must not contain infs or NaNs")
        c.append(numbers[k])
    var m = max(len(c) - 1, 0)
    var found = List[Float64](capacity=2 * (m + at_zero))
    for _ in range(2 * at_zero):  # small-loop(the roots at 0)
        found.append(0.0)
    var fields_notice = False
    if m > 0:
        var call = CellCall[OrthCells, DEVICE]()
        var words = call.given(Int(c.unsafe_ptr()), m + 1, False)
        var p = call.says([_whole_word(m)])
        var here = call.says(_root_starts(c))
        var there = call.room(3 * m)
        var going = True
        var rounds = 0
        while going and rounds < _ROOT_ROUNDS:  # driver-loop: over the rounds of the steps, each read once
            for _ in range(_ROOT_STEPS):  # driver-loop: over a round's steps
                call.run[OC_ROOT_STEP](m, 48 * m, p, words, here, 0, there, 0)
                swap(here, there)
            var state = call.home(here)
            going = False
            for r in range(m):  # small-loop(the roots)
                going = going or state[3 * r + 2] == 0.0
            rounds += 1
        fields_notice = going
        var settled = call.room(2 * m)
        call.run[OC_ROOT_SETTLE](m, 16 * m, p, words, here, 0, settled, 0)
        var parts = call.home(settled)
        call.finish()
        _ = len(c)  # read through its address above
        for k in range(2 * m):  # small-loop(the roots)
            found.append(parts[k])
    var count = m + at_zero
    var real = True
    for i in range(1, count):  # small-loop(the roots, put in order)
        var x = found[2 * i]
        var y = found[2 * i + 1]
        var j = i - 1
        while j >= 0 and (x < found[2 * j] or (x == found[2 * j] and y < found[2 * j + 1])):  # small-loop(those before it)
            found[2 * j + 2] = found[2 * j]
            found[2 * j + 3] = found[2 * j + 1]
            j -= 1
        found[2 * j + 2] = x
        found[2 * j + 3] = y
    for i in range(count):  # small-loop(the roots)
        real = real and found[2 * i + 1] == 0.0
    var fields = FnResult([String("roots")], [FN_F64 if real else FN_C128])
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(0, [count]))
    for i in range(count):  # small-loop(the roots)
        if real:
            dst[unsafe_offset=i] = found[2 * i]
        else:
            dst[unsafe_offset=2 * i] = found[2 * i]
            dst[unsafe_offset=2 * i + 1] = found[2 * i + 1]
    if fields_notice:
        fields.notice(2, String("mojolearn.special.poly1d: some roots did not settle to the last place in ")
            + String(_ROOT_ROUNDS * _ROOT_STEPS) + " steps")
    return fields^


def _roots_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """poly1d_roots_backward(grad_roots, coef, roots): the gradient in the coefficients (orthopoly/cells.mojo THE GRADIENT OF THE
    ROOTS). Refused where roots meet; the one word a root that says so is read before anything is answered."""
    var coef = _line(a, q, 0, String("coef"))
    var at = _Given(a, q, 1)
    var grad = _Given(a, q, 3)
    var pairs = at.x.rank() == 2
    if at.x.rank() < 1 or at.x.rank() > 2 or (pairs and at.x.dims[1] != 2):
        raise _refused("roots is a line of real roots, or a row (real part, imaginary part) for each: it has shape "
            + fn_shape_text(at.x.dims))
    if not same_ints(grad.x.dims, at.x.dims):
        raise _refused("grad_roots has shape " + fn_shape_text(grad.x.dims) + " and the roots " + fn_shape_text(at.x.dims))
    var na = coef.count()
    var m = at.x.dims[0]
    if m > 0 and na < 2:
        raise _refused("a polynomial of one coefficient has no roots")
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers(coef.there and at.there and grad.there and m > 0)
    var made = there.alloc(fields, 0, coef.x.dims)
    var call = CellCall[OrthCells, DEVICE]()
    var answer = call.asked(made, na, there.there)
    if m == 0:
        call.run[OC_RISING](na, 1, call.says([D64_ZERO]), 0, 0, 0, answer, 0)
        call.finish()
        return fields^
    var numbers = call.given(coef.x.address, na, coef.there)
    var roots = call.given(at.x.address, at.count(), at.there)
    var given = call.given(grad.x.address, grad.count(), grad.there)
    var pulls = call.room(OC_PULL_WORDS * m)
    if pairs:
        call.run[OC_ROOT_PULL, 1](m, 24 * na, call.says([_whole_word(na)]), numbers, roots, given, pulls, 0)
    else:
        call.run[OC_ROOT_PULL](m, 24 * na, call.says([_whole_word(na)]), numbers, roots, given, pulls, 0)
    var seen = call.home(pulls)
    for r in range(m):  # small-loop(the roots of one polynomial)
        if seen[OC_PULL_WORDS * r + OC_PULL_WORDS - 1] == 2.0:
            raise Error("ValueError: mojolearn.special.poly1d_roots_backward: roots meet, to the digits they are known to, and a root "
                + "where others meet it has no derivative in the coefficients")
    var runs = (m + OC_RUN - 1) // OC_RUN
    var sums = answer if runs == 1 else call.room(na * runs)
    call.run[OC_ROOT_MOMENT](na * runs, 48 * min(m, OC_RUN), call.says([_whole_word(na), _whole_word(m), _whole_word(runs)]), pulls,
                             0, 0, sums, 0)
    _summed[DEVICE](call, sums, na, runs, answer)
    call.finish()
    there.give(fields)
    return fields^


def _answered[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation < ORTH_FAMILIES:
        return _family[DEVICE](operation, q, f)
    if operation == OF_COEFFICIENTS:
        return _coefficients[DEVICE](a, q)
    if operation == OF_VALUE:
        return _value[DEVICE](a, q)
    if operation == OF_VALUE_BACKWARD:
        return _value_backward[DEVICE](a, q)
    if operation == OF_ROOTS:
        return _roots[DEVICE](a, q)
    if operation == OF_MULTIPLY:
        return _multiplied[DEVICE](a, q)
    if operation == OF_DIVIDE:
        return _divided_by[DEVICE](a, q)
    if operation == OF_POWER:
        return _powered[DEVICE](a, q)
    if operation == OF_DERIV:
        return _derived[DEVICE](a, q)
    if operation == OF_INTEG:
        return _integrated[DEVICE](a, q)
    if operation == OF_POLYDIV:
        return _polydiv[DEVICE](a, q)
    if operation == OF_ORDER:
        return _order(a, q)
    if operation == OF_WEIGHT_FUNC:
        return _weight_func[DEVICE](a, q)
    if operation == OF_COEFFICIENT:
        return _coefficient_at[DEVICE](a, q)
    if operation == OF_EQUAL:
        return _equal(a, q)
    if operation == OF_COMPOSE:
        return _composed[DEVICE](a, q)
    if operation == OF_COMPOSE_BACKWARD:
        return _composed_backward[DEVICE](a, q)
    if operation == OF_ROOTS_BACKWARD:
        return _roots_backward[DEVICE](a, q)
    return _blended[DEVICE](operation, a, q)


def orthopoly_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.special.orthopoly.v1" on the column DEVICE names (module note)."""
    try:
        if na != OF_ADDRESSES or np != OF_INTS or nf != OF_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.special polynomial entry: the request layout differs")
        if operation < 0 or operation >= OF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.special polynomial entry: unknown operation " + String(operation))
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        wide.ranked(0, 9, 0)
        wide.ranked(1, 19, 10)
        wide.ranked(3, 39, 30)
        var fields = _answered[DEVICE](operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp),
                                       FnF64Ptr(unsafe_from_address=ff))
        wide.keep()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

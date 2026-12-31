# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE POLYNOMIALS' FUNCTIONS inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE): the
values in the points and in the coefficients, and the arithmetic in every array it takes. With g the gradient of the answer:

  poly1d_value       special.poly1d_value_backward(g, coef, x, evaluation, wrt=): g times the polynomial's slope at each point,
                     and for the coefficient of x^k the sum over the points of g x^k. A polynomial with an `evaluation` has
                     values that do not depend on its coefficients
  add, subtract, ..  g's last coefficients, as many as the operand has, with the operand's sign
  poly1d_multiply    of coef: g correlated with other, which is the product of g and other read backwards, from place n_other - 1
  poly1d_divide      g / s, and - sum(g coef) / s^2
  poly1d_power       p^k: k times g correlated with p^(k - 1)
  poly1d_deriv       coefficient i of the answer is w_i coef_i: g times w, zeros behind; w g is what the function itself makes
                     of g with m zeros behind it
  poly1d_integ       the same of the integral, whose first coefficients are coef_i / w_i; a constant k_t stands in one
                     coefficient of the answer, over (m - 1 - t)!, one constant for all in every one of them
  poly1d_polydiv     from d coef = dq other + q d other + dr: with L the gradient in coef, L correlated with other is q's
                     gradient G and L's last places are r's gradient R, so L's first places read backwards are the quotient of
                     (G less what R takes, read backwards, zeros behind) by other: the function itself. Of other: less L
                     correlated with q
  poly1d_roots       special.poly1d_roots_backward(g, coef, roots): - z^k / p'(z) for the coefficient of x^k, refused where
                     roots meet; of roots the polynomial was made with, g itself
  poly1d_compose     of coef: special.poly1d_compose_backward; of other: g correlated with coef'(other)
  poly1d_coefficient g in its place
  poly1d_weight_func g times the derivative, which the function itself answers
The products and the divisions serve rows of polynomials as their functions do: a product of rows is one call.

THE COEFFICIENTS OF A FAMILY IN ITS PARAMETERS (`_parameters`: jacobi, sh_jacobi, gegenbauer, genlaguerre with alpha, beta, p or q a tensor
of one number). Each coefficient is a product of factors that the parameter moves one to one, all above 0 where the family is defined, so
its derivative is itself times a sum of their inverses. i runs over 1 .. n:
  genlaguerre   x^k:  (-1)^k / (k! (n - k)!) times the a + i with i > k
  sh_jacobi     x^(n-j):  (-1)^j C(n, j) times the (q + n - i) / (p + 2 n - i) with i <= j (Abramowitz and Stegun 22.3.3)
  gegenbauer    x^(n-2k):  (-1)^k 2^(n-2k) / (k! (n - 2 k)!) times a and the a + i with i < n - k; the factor a, which may be 0, by itself
  jacobi        s^m, s = (1 + x) / 2:  (-1)^(n-m) / (m! (n - m)!) times the a + b + n + i with i <= m and the b + i with i > m; then
                special.poly1d_compose_backward takes x's coefficients to s's. The two cancel more digits with every degree, so this one
                has a rule to degree _JACOBI_MOST
Divided by its leading coefficient a polynomial's sums are less that coefficient's own. The values of a family at points have a gradient in
its parameters at any degree: special.eval_jacobi, eval_sh_jacobi, eval_gegenbauer and eval_genlaguerre
(autograd/function_rules_special.mojo).

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_NE, RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_door import RULE_T_VALUES, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

#: the rules' numbers: 22200 .. 22215, this family's alone
comptime ORTHOPOLY_FIRST = 22200
comptime _VALUE = 0
comptime _ADD = 1
comptime _SUBTRACT = 2
comptime _SUBTRACT_FROM = 3
comptime _MULTIPLY = 4
comptime _DIVIDE = 5
comptime _NEGATIVE = 6
comptime _POWER = 7
comptime _DERIV = 8
comptime _INTEG = 9
comptime _POLYDIV = 10
comptime _ROOTS = 11
comptime _COMPOSE = 12
comptime _COEFFICIENT = 13
comptime _WEIGHT_FUNC = 14
comptime _PARAMETERS = 15
comptime _RULES = 16
#: the degree to which jacobi's coefficients keep four digits of their gradient in float32 (module note)
comptime _JACOBI_MOST = 10
#: the integrals whose constants' gradients a rule writes out, a few operations each
comptime _CONSTANTS_MOST = 32
comptime _NOT_FINITE = "a value of the polynomial is not finite, and has no derivative"


def _rule_of(name: String) -> Int:
    if name == "special.poly1d_value":
        return _VALUE
    if name == "special.poly1d_add":
        return _ADD
    if name == "special.poly1d_subtract":
        return _SUBTRACT
    if name == "special.poly1d_subtract_from":
        return _SUBTRACT_FROM
    if name == "special.poly1d_multiply":
        return _MULTIPLY
    if name == "special.poly1d_divide":
        return _DIVIDE
    if name == "special.poly1d_negative":
        return _NEGATIVE
    if name == "special.poly1d_power":
        return _POWER
    if name == "special.poly1d_deriv":
        return _DERIV
    if name == "special.poly1d_integ":
        return _INTEG
    if name == "special.poly1d_polydiv":
        return _POLYDIV
    if name == "special.poly1d_roots":
        return _ROOTS
    if name == "special.poly1d_compose":
        return _COMPOSE
    if name == "special.poly1d_coefficient":
        return _COEFFICIENT
    if name == "special.poly1d_weight_func":
        return _WEIGHT_FUNC
    if (name == "special.jacobi" or name == "special.sh_jacobi" or name == "special.gegenbauer" or name == "special.genlaguerre"):
        return _PARAMETERS
    return -1


def _words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "special.poly1d_value":
        return String(". Its rule serves gradients with respect to x, and to coef where no evaluation is given; to differentiate in "
                      + "alpha, beta or another parameter of a family, call special.eval_jacobi, eval_sh_jacobi, eval_gegenbauer or "
                      + "eval_genlaguerre")
    if name == "special.poly1d_value_backward":
        return String(". It is itself the gradient of special.poly1d_value: for a second derivative record the value of "
                      + "special.poly1d_deriv's answer")
    if name == "special.poly1d_roots_backward" or name == "special.poly1d_compose_backward":
        return String(". It is itself a gradient, of special.poly1d_roots or special.poly1d_compose")
    if name == "special.poly1d_weight_func":
        return String(". Its rule serves the points x of the function itself, not of its derivative; the weight function's "
                      + "parameters stand in evaluation, numbers of the polynomial")
    if name == "special.poly1d_order" or name == "special.poly1d_equal":
        return String(". Its answer is a whole number, which does not move with the coefficients")
    if _rule_of(name) == _PARAMETERS:
        var values = String("; it serves the answer coef alone: the values at points have a gradient at any degree through special.eval_")
        if name == "special.jacobi":
            return String(". Its rule gives gradients with respect to alpha and beta") + values + "jacobi, and coef one to degree 10"
        if name == "special.sh_jacobi":
            return String(". Its rule gives gradients with respect to p and q") + values + "sh_jacobi"
        return String(". Its rule gives gradients with respect to alpha") + values + String(name[byte=8:])
    return String("")


def _line(mut p: RuleProgram, v: Int, ids: Bool) raises -> Int:
    """An operand as floating-point numbers: a line, or rows of polynomials as they are."""
    var numbers = p.values(v, ids)
    return numbers if p.rank(numbers) == 2 else p.line(numbers)


def _width(r: RuleBuild, i: Int) -> Int:
    """The coefficients of input i: of a row, where it holds rows."""
    return r.forward.dim(i, 1) if r.forward.rank(i) == 2 else r.forward.shapes[i].count()


def _correlated(mut p: RuleProgram, g: Int, other: Int, count: Int) raises -> Int:
    """The gradient of a polynomial of `count` coefficients from g, the gradient of its product with `other`; of rows, row by
    row."""
    var many = p.dim(other, -1)
    var turned = p.flip(other, [p.rank(other) - 1])
    var dims = p.lead(g, 1)
    dims.append(p.dim(g, -1) + many - 1)
    var made = p.call(String("special.poly1d_multiply"), [g, turned],
                      rule_mark(String("coef"), 0) + ", " + rule_mark(String("other"), 1), dims)
    var part = p.narrow(made, -1, many - 1, count)
    return part


def _give_line(mut r: RuleBuild, i: Int, v: Int) raises:
    """The line v, as many numbers as input i has, as its gradient; rows v as rows, or summed for one polynomial of them all."""
    if r.wants(i):
        if r.backward.rank(v) == 2:
            r.give(i, v)
            return
        var dims = r.forward.dims(i)
        r.give(i, r.backward.reshape(v, dims))


def _value(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var x = call.array("x")
    var e = call.array("evaluation")
    if c < 0 or x < 0 or (e >= 0 and (r.wants(c) or r.wants(e))):
        return False
    var kept: List[Int] = [r.keep_input(c), r.keep_input(x)]
    if e >= 0:
        kept.append(r.keep_input(e))
    var g = r.gradient()
    var args: List[Int] = [g, kept[0], kept[1]]
    var members = rule_mark(String("grad_y"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("x"), 2)
    if e >= 0:
        args.append(kept[2])
        members += ", " + rule_mark(String("evaluation"), 3)
    var called = String("special.poly1d_value_backward")
    if r.wants(x):
        var dims = r.forward.dims(x)
        var part = r.backward.call(called, args, members + ", \"wrt\": \"x\"", dims)
        r.give(x, part)
    if r.wants(c):
        var dims = r.forward.dims(c)
        var part = r.backward.call(called, args, members + ", \"wrt\": \"coef\"", dims)
        r.give(c, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _blend(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var o = call.array("other")
    if c < 0 or (o < 0 and rule != _NEGATIVE):
        return False
    var g = r.gradient()
    var n = r.backward.dim(g, 0)
    for side in range(2):  # small-loop(the two operands)
        var i = c if side == 0 else o
        if not r.wants(i):
            continue
        var count = r.forward.shapes[i].count()
        var minus = rule >= _SUBTRACT_FROM if side == 0 else rule == _SUBTRACT
        var part = r.backward.narrow(g, 0, n - count, count)
        if minus:
            part = r.backward.scale(part, Float32(-1))
        _give_line(r, i, part)
    return True


def _product(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var o = call.array("other")
    if c < 0 or o < 0:
        return False
    var kept_c = r.keep_input(c)
    var kept_o = r.keep_input(o)
    var g = r.gradient()
    if r.wants(c):
        var other = _line(r.backward, kept_o, call.in_ids[o])
        var count = _width(r, c)
        var part = _correlated(r.backward, g, other, count)
        _give_line(r, c, part)
    if r.wants(o):
        var coef = _line(r.backward, kept_c, call.in_ids[c])
        var count = _width(r, o)
        var part = _correlated(r.backward, g, coef, count)
        _give_line(r, o, part)
    return True


def _quotient(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var o = call.array("other")
    if c < 0 or o < 0:
        return False
    var kept_o = r.keep_input(o)
    var y = r.keep_answer()
    var g = r.gradient()
    var under = _line(r.backward, kept_o, call.in_ids[o])
    var part = r.backward.div(g, under)
    if r.wants(o):  # d (c / s) / d s = - (c / s) / s
        var each = r.backward.mul(part, y)
        var total = r.backward.sum(each, [0])
        var turned = r.backward.scale(total, Float32(-1))
        _give_line(r, o, turned)
    _give_line(r, c, part)
    r.refuse_answer(False, String("other is 0, and the quotient has no derivative"))
    return True


def _power(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    if c < 0:
        return False
    var k = call.whole("k", 0)
    if k == 0:
        r.give_zero(c)
        return True
    var kept = r.keep_input(c)
    var g = r.gradient()
    var n = r.forward.shapes[c].count()
    var less = r.backward.call(String("special.poly1d_power"), [kept], rule_mark(String("coef"), 0) + ", \"k\": " + String(k - 1),
                               [(n - 1) * (k - 1) + 1])
    var part = _correlated(r.backward, g, less, n)
    part = r.backward.scale(part, Float32(k))
    _give_line(r, c, part)
    return True


def _derivative(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    if c < 0:
        return False
    var n = r.forward.shapes[c].count()
    var m = call.whole("m", 1)
    if m >= n:
        r.give_zero(c)
        return True
    var g = r.gradient()
    var long = r.backward.pad(g, 0, 0, m)
    var times = r.backward.call(String("special.poly1d_deriv"), [long], rule_mark(String("coef"), 0) + ", \"m\": " + String(m),
                                [n - m])
    var part = r.backward.pad(times, 0, 0, m)
    _give_line(r, c, part)
    return True


def _integral(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var k = call.array("k")
    if c < 0:
        return False
    var n = r.forward.shapes[c].count()
    var m = call.whole("m", 1)
    if r.wants(k) and m > _CONSTANTS_MOST:
        return False
    var g = r.gradient()
    if r.wants(c):
        var first = r.backward.narrow(g, 0, 0, n)
        var over = r.backward.call(String("special.poly1d_integ"), [first], rule_mark(String("coef"), 0) + ", \"m\": " + String(m),
                                   [n + m])
        var part = r.backward.narrow(over, 0, 0, n)
        _give_line(r, c, part)
    if r.wants(k):
        var many = r.forward.shapes[k].count()
        if m == 0:
            r.give_zero(k)
            return True
        var parts = List[Int]()
        for t in range(m):  # small-loop(the integrals: at most _CONSTANTS_MOST)
            var under = Float64(1.0)
            for u in range(2, m - t):  # small-loop(a factorial)
                under *= Float64(u)
            var one = r.backward.narrow(g, 0, n + t, 1)
            parts.append(r.backward.scale(one, Float32(1.0 / under)))
        var each = r.backward.join(parts, 0)
        if many == 1:
            each = r.backward.sum(each, [0])
        else:
            each = r.backward.fit(each, 0, many)
        _give_line(r, k, each)
    return True


def _polydiv(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Output 0 the quotient, 1 the remainder (module note)."""
    var c = call.array("coef")
    var o = call.array("other")
    if c < 0 or o < 0:
        return False
    var na = _width(r, c)
    var nb = _width(r, o)
    var of_rest = call.output == 1
    if na < nb and of_rest:  # (the remainder is coef itself)
        var g = r.gradient()
        _give_line(r, c, g)
        r.give_zero(o)
        return True
    if na < nb or (nb == 1 and of_rest):  # (an answer that is 0 whatever the numbers)
        r.give_zero(c)
        r.give_zero(o)
        return True
    var nq = na - nb + 1
    var q_dims = r.forward.lead(c, 1)
    q_dims.append(nq)
    var kept_o = r.keep_input(o)
    var q = r.keep_output(0, q_dims) if of_rest else r.keep_answer()
    var g = r.gradient()
    var under = _line(r.backward, kept_o, call.in_ids[o])
    var held = g
    if of_rest:
        var behind = r.backward.pad(g, -1, nq, 0)
        var taken = _correlated(r.backward, behind, under, nq)
        held = r.backward.scale(taken, Float32(-1))
    var last: List[Int] = [r.backward.rank(held) - 1]
    var turned = r.backward.flip(held, last)
    var over = r.backward.pad(turned, -1, 0, nb - 1)
    var made = r.backward.call(String("special.poly1d_polydiv"), [over, under],
                               rule_mark(String("coef"), 0) + ", " + rule_mark(String("other"), 1), q_dims)
    var whole = r.backward.flip(made, last)
    if of_rest:
        whole = r.backward.join([whole, g], -1)
    else:
        whole = r.backward.pad(whole, -1, 0, nb - 1)
    if r.wants(o):
        var part = _correlated(r.backward, whole, q, nb)
        part = r.backward.scale(part, Float32(-1))
        _give_line(r, o, part)
    _give_line(r, c, whole)
    r.refuse_answer(False, String("other leads with 0, or the answer is not finite, and the division has no derivative"))
    return True


def _roots(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var nodes = call.array("nodes")
    if c < 0:
        return False
    if nodes >= 0 and r.forward.shapes[nodes].count() > 0:  # (the answer is the zeros given)
        var g = r.gradient()
        _give_line(r, nodes, g)
        r.give_zero(c)
        return True
    var kept = r.keep_input(c)
    var at = r.keep_answer()
    var g = r.gradient()
    var dims = r.forward.dims(c)
    if call.complex:  # (pairs as numbers of this program: the function's own field, which the answer names, is complex)
        var none = r.backward.number(at, Float32(0))
        at = r.backward.add(at, none)
    var part = r.backward.call(String("special.poly1d_roots_backward"), [g, kept, at], rule_mark(String("grad_roots"), 0) + ", "
                               + rule_mark(String("coef"), 1) + ", " + rule_mark(String("roots"), 2), dims)
    r.give(c, part)
    r.failed = String("roots of the polynomial meet, to the digits they are known to, and a root where others meet it has no "
                      + "derivative in the coefficients")
    return True


def _composed(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var o = call.array("other")
    if c < 0 or o < 0:
        return False
    var kept_c = r.keep_input(c)
    var kept_o = r.keep_input(o)
    var g = r.gradient()
    var na = r.forward.shapes[c].count()
    var nb = r.forward.shapes[o].count()
    if r.wants(c):
        var dims = r.forward.dims(c)
        var part = r.backward.call(String("special.poly1d_compose_backward"), [g, kept_c, kept_o],
                                   rule_mark(String("grad_coef"), 0) + ", " + rule_mark(String("coef"), 1) + ", "
                                   + rule_mark(String("other"), 2), dims)
        r.give(c, part)
    if na == 1:
        r.give_zero(o)
    elif r.wants(o):
        var slope = r.backward.call(String("special.poly1d_deriv"), [kept_c], rule_mark(String("coef"), 0), [na - 1])
        var there = r.backward.call(String("special.poly1d_compose"), [slope, kept_o], rule_mark(String("coef"), 0) + ", "
                                    + rule_mark(String("other"), 1), [(na - 2) * (nb - 1) + 1])
        var part = _correlated(r.backward, g, there, nb)
        _give_line(r, o, part)
    return True


def _coefficient(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    if c < 0:
        return False
    var n = r.forward.shapes[c].count()
    var k = call.whole("k", 0)
    if k < 0 or k >= n:
        r.give_zero(c)
        return True
    var g = r.gradient()
    var one = r.backward.line(g)
    var part = r.backward.pad(one, 0, n - 1 - k, k)
    _give_line(r, c, part)
    return True


def _weight_func(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var x = call.array("x")
    var e = call.array("evaluation")
    if x < 0 or e < 0 or r.wants(e) or call.truth("derivative", False):
        return False
    var called = String("special.poly1d_weight_func")
    var members = rule_mark(String("x"), 0) + ", " + rule_mark(String("evaluation"), 1) + ", \"derivative\": true"
    var dims = r.forward.dims(x)
    var kept_x = r.keep_input(x)
    var kept_e = r.keep_input(e)
    var g = r.gradient()
    var slope = r.backward.call(called, [kept_x, kept_e], members, dims)
    var part = r.backward.mul(g, slope)
    r.give(x, part)
    # an end of the interval, where the function or its derivative is infinite
    var bad = r.bad_answer(False)
    var there = r.guard.call(called, [x, e], members, dims)
    var line = r.guard.line(there)
    var itself = r.guard.sub(line, line)
    var none = r.guard.number(line, Float32(0))
    var steep = r.guard.compare(RULE_NE, itself, none)
    var flag = r.guard.add(bad, steep)
    r.refuse_if(flag, String("the weight function or its derivative is not finite at a point"))
    return True


def _parameters(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """A family's coefficients in its parameters (module note)."""
    var n = call.whole("n", -1)
    if call.output != 0 or n < 0:
        return False
    var family = String(call.name[byte=8:])  # (past "special.")
    var names: List[String] = [String("alpha"), String("beta")]
    if family == "sh_jacobi":
        names = [String("p"), String("q")]
    var at: List[Int] = [call.array(names[0]), call.array(names[1])]
    if n == 0:  # (the constant 1)
        r.give_zero(at[0])
        r.give_zero(at[1])
        return True
    if family == "jacobi" and n > _JACOBI_MOST:
        return False
    var kept = List[Int]()
    for k in range(2):  # small-loop(the parameters)
        kept.append(r.keep_input(at[k]) if at[k] >= 0 else -1)
    var by_answer = family == "sh_jacobi" or family == "genlaguerre" or (family == "gegenbauer" and call.truth("monic", False))
    var y = r.keep_answer() if by_answer else -1
    var g = r.gradient()
    ref p = r.backward
    var values = List[Int]()
    for k in range(2):  # small-loop(the parameters)
        values.append(p.reshape(kept[k], [1, 1]) if kept[k] >= 0 else p.full([1, 1], Float32(call.real(names[k], 0.0))))
    # i along the factors, e down the coefficients, the highest power first
    values.append(p.reshape(p.add(_counting(p, n), p.full([1], Float32(1))), [1, n]))
    values.append(p.reshape(_counting(p, n + 1), [n + 1, 1]))
    var letters: List[String] = [String("a"), String("b"), String("i"), String("e")]
    var none = List[String]()
    var size = String(n)
    var texts = List[String]()  # what the coefficient is multiplied by, a parameter each: the terms of its sum over i
    var line = p.line(g)
    var held: Int  # the coefficients
    if family == "genlaguerre":
        texts.append(String("where(gt(i,") + size + "-e),1/(a+i),0)")
        held = p.line(y)
    elif family == "sh_jacobi":
        texts.append(String("where(gt(i,e),0,-1/(a+2*") + size + "-i))")
        texts.append(String("where(gt(i,e),0,1/(b+") + size + "-i))")
        held = p.line(y)
    elif family == "gegenbauer":
        var below = size + "-floor(e/2)"  # n - k
        if by_answer:  # (over the leading coefficient the factor a is gone)
            texts.append(String("where(lt(i,") + below + "),0,where(lt(i," + size + "),-1/(a+i),0))")
            held = p.line(y)
        else:
            var logs = _formula(p, String("where(lt(i,") + below + "),log(a+i),0)-where(gt(i,floor(e/2)),0,log(i))-where(gt(i," + size
                                + "-2*floor(e/2)),0,log(i));where(lt(i," + below + "),1/(a+i),0)", letters, values, none)
            var rest = p.sum(logs[0], [1])  # the logarithm of the other factors, but for the power of 2
            var inverse = p.sum(logs[1], [1])
            var slope = _formula(p, String("K=floor(e/2);where(eq(e,2*K),where(eq(K,2*floor(K/2)),1,-1)*exp(r+0.6931471805599453*(") + size
                                 + "-2*K))*(1+a*s),0)", [String("a"), String("e"), String("r"), String("s")],
                                 [values[0], values[3], rest, inverse], none)[0]
            var total = p.sum(p.mul(line, p.line(slope)), [0])
            r.give(at[0], r.backward.reshape(total, call.in_shapes[at[0]].dims()))
            return True
    else:
        var power = size + "-e"  # m
        var lead = call.truth("monic", False)
        var logs = _formula(p, String("where(gt(i,") + power + "),log(b+i),log(a+b+" + size + "+i))-where(gt(i," + power
                            + "),0,log(i))-where(gt(i,e),0,log(i))" + (String("-log(a+b+") + size + "+i)+log(i)+0.6931471805599453" if lead else String("")),
                            letters, values, none)[0]
        var rest = p.sum(logs, [1])
        var signed = _formula(p, String("where(eq(e,2*floor(e/2)),1,-1)*exp(r)"), [String("e"), String("r")], [values[3], rest], none)[0]
        held = p.line(signed)
        var over = String("1/(a+b+") + size + "+i)"
        texts.append(String("where(gt(i,") + power + "),0," + over + ")" + (String("-") + over if lead else String("")))
        texts.append(String("where(gt(i,") + power + "),1/(b+i)," + over + ")" + (String("-") + over if lead else String("")))
        line = p.call(String("special.poly1d_compose_backward"), [line, held, p.full([2], Float32(0.5))],
                      rule_mark(String("grad_coef"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("other"), 2),
                      [n + 1])
    var weighed = p.mul(line, held)
    for k in range(len(texts)):  # small-loop(the parameters)
        if not r.wants(at[k]):
            continue
        var terms = _formula(r.backward, texts[k], letters, values, none)[0]
        var each = r.backward.line(r.backward.sum(terms, [1]))
        var total = r.backward.sum(r.backward.mul(weighed, each), [0])
        r.give(at[k], r.backward.reshape(total, call.in_shapes[at[k]].dims()))
    return True


struct OrthopolyRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = _rule_of(name)
        return ORTHOPOLY_FIRST + rule if rule >= 0 else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= ORTHOPOLY_FIRST and rule < ORTHOPOLY_FIRST + _RULES

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_VALUES if rule == ORTHOPOLY_FIRST + _PARAMETERS else 0

    @staticmethod
    def words(name: String) raises -> String:
        return _words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        var which = rule - ORTHOPOLY_FIRST
        if which == _VALUE:
            return _value(call, r)
        if which == _MULTIPLY:
            return _product(call, r)
        if which == _DIVIDE:
            return _quotient(call, r)
        if which == _POWER:
            return _power(call, r)
        if which == _DERIV:
            return _derivative(call, r)
        if which == _INTEG:
            return _integral(call, r)
        if which == _POLYDIV:
            return _polydiv(call, r)
        if which == _ROOTS:
            return _roots(call, r)
        if which == _COMPOSE:
            return _composed(call, r)
        if which == _COEFFICIENT:
            return _coefficient(call, r)
        if which == _WEIGHT_FUNC:
            return _weight_func(call, r)
        if which == _PARAMETERS:
            return _parameters(call, r)
        return _blend(which, call, r)


def rule_rows_orthopoly(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the polynomials' rules to one question of the rule door."""
    return rule_rows_of[OrthopolyRules](operation, ask, made)

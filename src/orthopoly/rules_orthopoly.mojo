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

The continuous parameters of the families (alpha, beta, p, q) are arguments of special.eval_jacobi, eval_sh_jacobi,
eval_gegenbauer and eval_genlaguerre, whose own rules differentiate in them (autograd/function_rules_special.mojo).

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

#: the rules' numbers: 22200 .. 22214, this family's alone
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
comptime _RULES = 10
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
    if name == "special.poly1d_roots":
        return String(". The roots have no derivative rule: where two meet there is none")
    if name == "special.poly1d_polydiv":
        return String(". The quotient and the remainder have no derivative rule; special.poly1d_multiply, poly1d_add and "
                      + "poly1d_divide have")
    return String("")


def _line(mut p: RuleProgram, v: Int, ids: Bool) raises -> Int:
    """An operand as a line of floating-point numbers."""
    return p.line(p.values(v, ids))


def _correlated(mut p: RuleProgram, g: Int, other: Int, count: Int) raises -> Int:
    """The gradient of a polynomial of `count` coefficients from g, the gradient of its product with the line `other`."""
    var many = p.dim(other, 0)
    var turned = p.flip(other, [0])
    var made = p.call(String("special.poly1d_multiply"), [g, turned],
                      rule_mark(String("coef"), 0) + ", " + rule_mark(String("other"), 1), [p.dim(g, 0) + many - 1])
    var part = p.narrow(made, 0, many - 1, count)
    return part


def _give_line(mut r: RuleBuild, i: Int, v: Int) raises:
    """The line v, as many numbers as input i has, as its gradient."""
    if r.wants(i):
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
        var count = r.forward.shapes[c].count()
        var part = _correlated(r.backward, g, other, count)
        _give_line(r, c, part)
    if r.wants(o):
        var coef = _line(r.backward, kept_c, call.in_ids[c])
        var count = r.forward.shapes[o].count()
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


struct OrthopolyRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = _rule_of(name)
        return ORTHOPOLY_FIRST + rule if rule >= 0 else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= ORTHOPOLY_FIRST and rule < ORTHOPOLY_FIRST + _RULES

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
        return _blend(which, call, r)


def rule_rows_orthopoly(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the polynomials' rules to one question of the rule door."""
    return rule_rows_of[OrthopolyRules](operation, ask, made)

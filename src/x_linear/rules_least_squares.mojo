# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MATCHING PURSUITS AND THE RIDGE AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions since lane w1110d, answered by x_linear/rule_rows_linear.mojo): one statement each (autograd/
function_rule_state.mojo).

  linear_model.orthogonal_mp, orthogonal_mp_gram   least squares on the columns chosen, whose choice is constant between the points
                                     where it changes, for one target (autograd/function_rule_support.mojo)
  linear_model.ridge_regression      (X'WX + alpha I) b = X'W y, both centred with return_intercept=True

REFUSED in words: positive=True of a ridge, the whole path of a pursuit, a pursuit of several targets.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_support import _on_support

comptime LEAST_SQUARES_FIRST = 21108

comptime _MOST_VALUES = 67108864


def least_squares_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = (name == "linear_model.orthogonal_mp" or name == "linear_model.orthogonal_mp_gram"
                 or name == "linear_model.ridge_regression")
    return LEAST_SQUARES_FIRST if found else -1


def least_squares_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if least_squares_find(name) < 0:
        return String("")
    return String(". Its rule serves the coefficients of dense X and y (a ridge: sample_weight and alpha too, positive=False)")


def least_squares_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex or call.output != 0:
        return -1
    return _ridge(call, s) if call.name == "linear_model.ridge_regression" else _pursued(call, s)


def _pursued(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var gram: Int
    var products: Int
    if call.name.endswith("_gram"):
        gram = s.arg(String("Gram"))
        products = s.arg(String("Xy"))
        if gram < 0 or products < 0 or s.p.rank(gram) != 2 or s.p.rank(products) != 1:
            return -1
        products = s.p.reshape(products, [1, s.p.dim(products, 0)])
    else:
        var x = s.arg(String("X"))
        var y = s.arg(String("y"))
        if x < 0 or y < 0 or s.p.rank(x) != 2 or s.p.rank(y) != 1:
            return -1
        gram = s.p.matmul(s.p.transpose(x), x)
        products = s.p.matmul(s.p.reshape(y, [1, s.p.dim(y, 0)]), x)
    var d = s.p.dim(products, 1)
    if call.out_shape.count() != d or d * d > _MOST_VALUES:
        return -1  # (the whole path, or more targets than one)
    return _on_support(s, gram, products, s.p.reshape(s.answer, [1, d]))


def _ridge(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != 2 or s.p.rank(y) > 2 or call.truth("positive", False):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var t = 1 if s.p.rank(y) == 1 else s.p.dim(y, 1)
    if s.p.dim(y, 0) != n:
        return -1
    var alpha = s.number_or(call, String("alpha"), 0.0)
    if s.p.shapes[alpha].count() != 1:
        return -1
    var targets = s.p.reshape(y, [n, t])
    var weights = s.arg(String("sample_weight"))
    if weights >= 0:
        weights = s.p.reshape(weights, [n, 1])
    if call.truth("return_intercept", False):
        var middle: Int
        var level: Int
        if weights < 0:
            middle = s.mean(x, [0])
            level = s.mean(targets, [0])
        else:
            var total = s.p.sum(weights, [0])
            middle = s.p.div(s.p.sum(s.p.mul(x, weights), [0]), total)
            level = s.p.div(s.p.sum(s.p.mul(targets, weights), [0]), total)
        x = s.p.sub(x, middle)
        targets = s.p.sub(targets, level)
    var left = s.p.transpose(x if weights < 0 else s.p.mul(x, weights))
    var penalty = s.p.mul(s.p.pattern(d, RULE_EQ), s.p.reshape(alpha, [1, 1]))
    var system = s.p.add(s.p.matmul(left, x), penalty)
    var made = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.matmul(left, targets)], [d, t])
    return s.p.transpose(made)  # (t, d): one row a target, as answered

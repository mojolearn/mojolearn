# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARTS OF A SEASONAL DECOMPOSITION, IN THE SERIES (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered by
tsa/rule_rows_forecasters.mojo: STL's seasonal, trend and resid through its fit. Without robustness weights every step of the
decomposition (a loess at fixed places with fixed weights, a moving average, a difference) is linear in the series, so a part is y L' of a
matrix L that the settings and the length alone say. The rows of the unit matrix, decomposed as n series by the same class with the same
settings, are the columns of L: row i of their part is L e_i. The gradient of a loss with G in the part is G times the transpose of that.

NOTHING OF THE FORWARD IS COMPUTED AGAIN. The fit applies the loess to y and keeps the three parts of y, one vector each; it never forms L,
whose n^2 numbers no part of y tells, and neither y nor the parts enter what the backward decomposes. A transposed loess (one pass and no
n series) would be the same map read the other way, a second body of the class's smoothing beside its own.

REFUSED: robust=True, whose weights move with the series; fit(inner_iter=..) and fit(outer_iter=..), which the state does not show; a
series of more than 512 values.

CARE: a backward decomposes n series once more, n the length, on the device the class runs on. State: none. Unsafe memory operations:
none."""
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ
from autograd.member_rule_kit import member_setting_refuse
from autograd.rankn import ShapeN
from autograd.rule_door import RULE_FIT_Y

comptime _MOST_LENGTH = 512


def parts_rule(call: RuleCall, mut r: RuleBuild, given: Int) raises -> Bool:
    """The programs of one part of the decomposition; False: no rule for this state. `given`: what it was fitted on ("@fit")."""
    if given != RULE_FIT_Y:
        return member_setting_refuse(call, r)
    var series = len(call.in_shapes) - 1
    var n = call.out_shape.d[call.out_shape.ndim - 1] if call.out_shape.ndim >= 1 else 0
    if call.output != 0 or call.truth("robust", False) or n < 2 or n > _MOST_LENGTH or call.at("period") < 0:
        return False
    if call.in_ids[series] or call.in_shapes[series].count() != call.out_shape.count():
        return False
    var text = String("{\"@new\": {\"endog\": {\"@value\": 0}")
    var named: List[String] = [
        String("period"), String("seasonal"), String("trend"), String("low_pass"), String("seasonal_deg"), String("trend_deg"),
        String("low_pass_deg"), String("seasonal_jump"), String("trend_jump"), String("low_pass_jump"),
    ]
    for k in range(len(named)):  # small-loop(the settings of a decomposition, whole numbers all)
        if call.at(named[k]) >= 0:
            text += String(", \"") + named[k] + "\": " + String(call.whole(named[k], 0))
    text += "}}"
    var g = r.gradient()
    var units = r.backward.pattern(n, RULE_EQ)
    var held = String("{\"@state\": {\"@input\": 0}}")
    var made = r.backward.node(OPS_FUNCTION, [units], fn_node_words(String("STL"), text), List[Float32](), ShapeN.of([1]))
    var fitted = r.backward.node(OPS_FUNCTION, [made], fn_node_words(String("STL.fit"), held), List[Float32](), ShapeN.of([1]))
    var part = r.backward.node(OPS_FUNCTION, [fitted], fn_node_words(call.name, held), List[Float32](), ShapeN.of([n, n]))
    var rows = call.out_shape.count() // n
    var pulled = r.backward.matmul(r.backward.reshape(g, [rows, n]), r.backward.transpose(part))
    r.give(series, r.backward.reshape(pulled, call.in_shapes[series].dims()))
    return True

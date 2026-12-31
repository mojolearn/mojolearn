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

A LONG SERIES (audit w1249a). L is banded: a value of the series reaches no further than the smoothers' windows (`_reach`), five
iterations of them. So the units need not each have a series: every c-th value, c = 2 B + 1, B the reach, is put in one series, and what
stands at place t of its part is the answer to the one unit within B of t. c series for n: of a weekly season (period 7) 901, whatever n.
Below that length the unit matrix itself, n series.

REFUSED: robust=True, whose weights move with the series; fit(inner_iter=..) and fit(outer_iter=..), which the state does not show; a
series whose backward would hold more than _MOST_NUMBERS numbers a part (2896 values where the band is as wide as the series; about 9300
of a weekly season).

CARE: a backward decomposes min(n, c) series of n values once more, on the device the class runs on. State: none. Unsafe memory
operations: none."""
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ
from autograd.function_rule_steps import _add_at, _counting, _formula
from autograd.member_rule_kit import member_setting_refuse
from autograd.rankn import ShapeN
from autograd.rule_door import RULE_FIT_Y

comptime _MOST_NUMBERS = 8388608
#: fit()'s own count of inner iterations without robustness weights (statsmodels')
comptime _INNER = 5


def _reach(call: RuleCall, n: Int) -> Int:
    """How far a value of the series can reach in the parts: an iteration's four smoothers one after another, each by its whole window (at
    an end of the series the window lies to one side) and the points it interpolates between; at least the true reach."""
    var period = call.whole("period", 2)
    var seasonal = call.whole("seasonal", 7)
    if seasonal < 2 or period < 2 or seasonal > n:
        return n
    var trend = call.whole("trend", 0)
    if trend < 1:
        trend = Int(1.5 * Float64(period) / (1.0 - 1.5 / Float64(seasonal))) + 2  # (the least odd number above it, at most)
    var low = call.whole("low_pass", 0)
    if low < 1:
        low = period + 2
    var once = ((seasonal + max(call.whole("seasonal_jump", 1), 1)) * period + period + 1 + low + max(call.whole("low_pass_jump", 1), 1)
                + trend + max(call.whole("trend_jump", 1), 1))
    return min(_INNER * once, n)


def _units(mut p: RuleProgram, count: Int, n: Int) raises -> Int:
    """(count, n): row r is 1 at the places r, r + count, ...; the unit matrix where count is n."""
    if count == n:
        return p.pattern(n, RULE_EQ)
    var places = p.reshape(_counting(p, n), [1, n])
    var rows = p.reshape(_counting(p, count), [count, 1])
    var names: List[String] = [String("t"), String("r"), String("c")]
    return _formula(p, String("q=t-r; eq(q-c*floor(q/c),0)"), names, [places, rows, p.full([1, 1], Float32(count))], List[String]())[0]


def _gathered(mut p: RuleProgram, g: Int, part: Int, count: Int, n: Int, reach: Int) raises -> Int:
    """(rows, n): g (rows, n) times the transposed map, of the parts (count, n) of `_units`: g_t part_rt goes to the one place i = r mod
    count within `reach` of t."""
    var rows = p.dim(g, 0)
    var places = p.reshape(_counting(p, n), [1, n])
    var units = p.reshape(_counting(p, count), [count, 1])
    var names: List[String] = [String("t"), String("r"), String("c"), String("b")]
    var values: List[Int] = [places, units, p.full([1, 1], Float32(count)), p.full([1, 1], Float32(reach))]
    # (counted from `reach` places before the first, so that no place is below 0)
    var at = _formula(p, String("q=t-r+b; t-(q-c*floor(q/c))+2*b"), names, values, List[String]())[0]
    var each = p.mul(p.reshape(part, [count, n, 1]), p.reshape(p.transpose(g), [1, n, rows]))
    var added = _add_at(p, [n + 2 * reach, rows], [at], [count, n], each)
    return p.transpose(p.narrow(added, 0, reach, n))


def parts_rule(call: RuleCall, mut r: RuleBuild, given: Int) raises -> Bool:
    """The programs of one part of the decomposition; False: no rule for this state. `given`: what it was fitted on ("@fit")."""
    if given != RULE_FIT_Y:
        return member_setting_refuse(call, r)
    var series = len(call.in_shapes) - 1
    var n = call.out_shape.d[call.out_shape.ndim - 1] if call.out_shape.ndim >= 1 else 0
    if call.output != 0 or call.truth("robust", False) or n < 2 or call.at("period") < 0:
        return False
    var reach = _reach(call, n)
    var count = min(n, 2 * reach + 1)
    if count * n > _MOST_NUMBERS or (count < n and count * call.out_shape.count() > _MOST_NUMBERS):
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
    var units = _units(r.backward, count, n)
    var held = String("{\"@state\": {\"@input\": 0}}")
    var made = r.backward.node(OPS_FUNCTION, [units], fn_node_words(String("STL"), text), List[Float32](), ShapeN.of([1]))
    var fitted = r.backward.node(OPS_FUNCTION, [made], fn_node_words(String("STL.fit"), held), List[Float32](), ShapeN.of([1]))
    var part = r.backward.node(OPS_FUNCTION, [fitted], fn_node_words(call.name, held), List[Float32](), ShapeN.of([count, n]))
    if count < n:
        var table = r.backward.reshape(g, [call.out_shape.count() // n, n])
        var line = _gathered(r.backward, table, part, count, n, reach)
        r.give(series, r.backward.reshape(line, call.in_shapes[series].dims()))
        return True
    var rows = call.out_shape.count() // n
    var pulled = r.backward.matmul(r.backward.reshape(g, [rows, n]), r.backward.transpose(part))
    r.give(series, r.backward.reshape(pulled, call.in_shapes[series].dims()))
    return True

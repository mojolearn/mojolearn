# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALIBRATION CURVE AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the function
since lane w1110d, answered by metricsfn/rule_rows_metrics.mojo), over autograd/function_rule_state.mojo:
calibration.calibration_curve's prob_pred in y_prob, the bin of each row held.

THE CHECK: where the formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_parts import RECORDS_FIRST
from autograd.function_rule_rows import _column, _row, _running
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _index

comptime CALIBRATION_RULE = RECORDS_FIRST + 3

comptime _MOST_VALUES = 67108864


def calibration_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "calibration.calibration_curve":
        return String("")
    return String(". Its rule serves prob_pred in y_prob; which bin a row is in is constant")


def calibration_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The mean probability of each bin, -1 where these arguments have no formula here."""
    var prob = s.arg(String("y_prob"))
    if call.complex or prob < 0 or call.output != 1:
        return -1
    var n = s.p.shapes[prob].count()
    var bins = call.whole("n_bins", 5)
    var shown = call.out_shape.count()
    if n * bins > _MOST_VALUES or bins < 1:
        return -1
    var line = _row(s, prob)
    var inner = s.p.full([1, 1], Float32(2))  # (one bin: no edge between)
    if bins > 1:
        var share = s.p.scale(s.p.add(_counting(s.p, bins - 1), s.p.full([1], Float32(1))), Float32(1.0 / Float64(bins)))
        inner = _row(s, share)
        if call.text("strategy", String("uniform")) == "quantile":
            var ordered = s.p.line(s.sorted(s.hold(line)))
            var place = s.p.scale(share, Float32(n - 1))
            var names: List[String] = [String("p"), String("n")]
            var given: List[Int] = [place, s.constant(Float64(n - 1))]
            var lower = _index(s.p, ordered, [s.formula(String("floor(p+0.000001)"), names, given)], [bins - 1])
            var upper = _index(s.p, ordered, [s.formula(String("F=floor(p+0.000001)+1; where(lt(F,n),F,n)"), names, given)], [bins - 1])
            var rest = s.formula(String("R=p-floor(p+0.000001); where(gt(R,0),R,0)"), names, given)
            inner = _row(s, s.p.add(lower, s.p.mul(s.p.sub(upper, lower), rest)))
    var bin = s.p.sum(s.p.compare(RULE_LT, inner, s.p.transpose(s.hold(line))), [1])  # (n, 1): the edges below each row's value
    var member = s.p.compare(RULE_EQ, _column(s, _counting(s.p, bins)), s.p.transpose(bin))  # (bins, n)
    var some = s.p.compare(RULE_GT, s.p.sum(member, [1]), s.p.full([1, 1], Float32(0)))
    var order = s.p.mul(some, _running(s, some, 0, False))
    var wanted = s.p.add(_column(s, _counting(s.p, shown)), s.p.full([1, 1], Float32(1)))
    var rows = s.hold(s.p.matmul(s.p.compare(RULE_EQ, wanted, s.p.transpose(order)), member))  # (shown, n)
    var made = s.p.div(s.p.matmul(rows, s.p.transpose(line)), s.p.sum(rows, [1]))
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)  # (the labels do not move the mean probability)

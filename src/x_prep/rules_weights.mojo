# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWO SUMS OF WEIGHTS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), answered by x_prep/rule_rows_utils.mojo:

  utils.extmath.weighted_mode   the score, the sum of the weights of the values equal to the mode the call answers: linear in w. The mode
                                itself is a decision
  utils.compute_class_weight    'balanced' with sample_weight: W / (K W_c), W the whole weight, W_c the class's, K the classes

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _spread

comptime WEIGHTS_RULE = 22344

comptime _MOST_VALUES = 67108864


def weights_find(name: String) -> Int:
    return WEIGHTS_RULE if name == "utils.extmath.weighted_mode" or name == "utils.compute_class_weight" else -1


def weights_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "utils.extmath.weighted_mode":
        return String(". Its rule serves w, the score: the mode is one of the values, a decision")
    if name == "utils.compute_class_weight":
        return String(". Its rule serves sample_weight, with class_weight='balanced' and labels given as numbers")
    return String("")


def weights_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The modes, beside whose score the rule is."""
    if call.name == "utils.extmath.weighted_mode" and call.output == 1:
        outputs.append(0)
        dims.append(call.out_shape.dims())


def weights_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var made: Int
    if call.name == "utils.compute_class_weight":
        var w = s.arg(String("sample_weight"))
        var y = s.arg(String("y"))
        var classes = s.arg(String("classes"))
        if w < 0 or y < 0 or classes < 0 or call.text("class_weight", String("")) != "balanced" or call.output != 0:
            return -1
        var n = s.p.shapes[y].count()
        var k = s.p.shapes[classes].count()
        if s.p.shapes[w].count() != n or n * k > _MOST_VALUES or s.wants(String("y")) or s.wants(String("classes")):
            return -1
        var is_in = s.hold(s.p.compare(RULE_EQ, _column(s, classes), _row(s, y)))
        var each = s.p.line(s.p.matmul(is_in, _column(s, w)))
        made = s.p.scale(s.p.div(s.total(w), each), Float32(1.0 / Float64(k)))
    else:
        var a = s.arg(String("a"))
        var w = s.arg(String("w"))
        if a < 0 or w < 0 or call.output != 1 or len(s.others) != 1 or s.wants(String("a")) or s.p.rank(a) < 1:
            return -1
        var axes = List[Int]()
        if call.named("axis") and call.at("axis") < 0:
            for k in range(s.p.rank(a)):  # small-loop(the tensor's axes: at most 8)
                axes.append(k)
        else:
            var axis = call.whole("axis", 0)
            axes.append(axis if axis >= 0 else axis + s.p.rank(a))
        if axes[0] < 0 or axes[0] >= s.p.rank(a):
            return -1
        var weights = _spread(s.p, w, s.p.dims(a))
        var kept = s.p.dims(a)
        for k in range(len(axes)):  # small-loop(as above)
            kept[axes[k]] = 1
        var is_mode = s.hold(s.p.compare(RULE_EQ, a, s.p.reshape(s.others[0], kept)))
        made = s.p.sum(s.p.mul(weights, is_mode), axes)
    stated_checked(s, made, s.answer)
    return made

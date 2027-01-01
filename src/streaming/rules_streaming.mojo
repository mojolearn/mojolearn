# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.streaming inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the gradient that reached
the answer:

  hoeffding_bound     b(n) = R sqrt(ln(1 / delta) / (2 n)) has b'(n) = -b / (2 n): -g b / (2 n) in n. The range and delta are settings
  predict_proba_many  streaming.predict_proba_many_vjp, in the rows X
  predict_values      streaming.predict_values_vjp, in the rows X
  adwin_update        streaming.adwin_update_vjp with the record it answered, in the values x: of estimation, total and variance

What has none, and what is owed one, stands in core/schema/gradient_reasons.tsv. In the model's or the detector's own array none is served: it is
refused in words.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime STREAMING_BOUND_RULE = 23280  # this family's: 23280 .. 23299
comptime STREAMING_SHARES_RULE = 23281
comptime STREAMING_VALUES_RULE = 23282
comptime STREAMING_WINDOW_RULE = 23283

comptime _NOT_FINITE = "an answer is not finite, and has no derivative there"


def _pulled_rows(call: RuleCall, mut r: RuleBuild, pull: String, seed: String) raises -> Bool:
    """The rows X, by one call of `pull`, which takes g as `seed`."""
    var at = call.array("X")
    var held = call.array("model")
    if at < 0 or held < 0 or call.output != 0 or call.in_ids[at] or r.wants(held):
        return False
    var kept: List[Int] = [r.keep_input(held), r.keep_input(at)]
    kept.append(r.gradient())
    var members = rule_mark(String("model"), 0) + ", " + rule_mark(String("X"), 1) + ", " + rule_mark(seed, 2)
    var part = r.backward.call(pull, kept, members, call.in_shapes[at].dims())
    r.give(at, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _pulled_window(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The values x, from the window's mean (output 3), total (5) or variance (6)."""
    var at = call.array("x")
    var held = call.array("state")
    if at < 0 or held < 0 or call.in_ids[at] or r.wants(held):
        return False
    var seed = String("")
    if call.output == 3:
        seed = "grad_estimation"
    elif call.output == 5:
        seed = "grad_total"
    elif call.output == 6:
        seed = "grad_variance"
    else:
        return False
    var kept: List[Int] = [r.keep_output(0, call.in_shapes[held].dims()), r.keep_input(at)]
    kept.append(r.gradient())
    var members = rule_mark(String("state"), 0) + ", " + rule_mark(String("x"), 1) + ", " + rule_mark(seed, 2)
    var part = r.backward.call(String("streaming.adwin_update_vjp"), kept, members, call.in_shapes[at].dims())
    r.give(at, part)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _pulled_bound(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var at = call.array("n")
    if at < 0 or call.output != 0 or call.in_ids[at]:
        return False
    var n = r.keep_input(at)
    var bound = r.keep_answer()
    var g = r.gradient()
    var slope = r.backward.div(bound, n)
    var half = r.backward.scale(slope, Float32(-0.5))
    var part = r.backward.mul(g, half)
    r.give(at, part)
    r.refuse_answer(False, String("the bound is not finite: n must be above 0"))
    return True


struct StreamingRules(RuleFamily):
    """What the family says of its rules."""

    @staticmethod
    def find(name: String) raises -> Int:
        if name == "streaming.hoeffding_bound":
            return STREAMING_BOUND_RULE
        if name == "streaming.predict_proba_many":
            return STREAMING_SHARES_RULE
        if name == "streaming.predict_values":
            return STREAMING_VALUES_RULE
        if name == "streaming.adwin_update":
            return STREAMING_WINDOW_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= STREAMING_BOUND_RULE and rule <= STREAMING_WINDOW_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "streaming.hoeffding_bound":
            return String(". Its rule serves gradients with respect to n; range_val and delta are settings")
        if name == "streaming.predict_proba_many" or name == "streaming.predict_values":
            return String(". Its rule serves gradients with respect to X; the model is held")
        if name == "streaming.adwin_update":
            return String(". Its rule serves gradients with respect to x, of estimation, total and variance; the window before the call is held")
        if name.startswith("streaming.") and name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == STREAMING_SHARES_RULE:
            return _pulled_rows(call, r, String("streaming.predict_proba_many_vjp"), String("grad_y_proba"))
        if rule == STREAMING_VALUES_RULE:
            return _pulled_rows(call, r, String("streaming.predict_values_vjp"), String("grad_y_pred"))
        if rule == STREAMING_WINDOW_RULE:
            return _pulled_window(call, r)
        return _pulled_bound(call, r)


def rule_rows_streaming(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[StreamingRules](operation, ask, made)

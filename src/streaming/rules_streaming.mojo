# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF mojolearn.streaming inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). Hoeffding's bound
b(n) = R sqrt(ln(1 / delta) / (2 n)) has b'(n) = -b / (2 n): with g the gradient that reached b, -g b / (2 n). The range and delta are settings.

Nothing else here has one. A detector answers a decision, and a tree's answers are constant between its thresholds or are counts of labels; what each
is stands in core/schema/gradient_reasons.tsv.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime STREAMING_BOUND_RULE = 23280  # this family's: 23280 .. 23299


struct StreamingRules(RuleFamily):
    """What the family says of its rule."""

    @staticmethod
    def find(name: String) raises -> Int:
        return STREAMING_BOUND_RULE if name == "streaming.hoeffding_bound" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == STREAMING_BOUND_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "streaming.hoeffding_bound":
            return String(". Its rule serves gradients with respect to n; range_val and delta are settings")
        if name.startswith("streaming."):
            return String(". What it learns or answers is made of decisions: it has no derivative")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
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


def rule_rows_streaming(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rule to one question of the rule door (module note)."""
    return rule_rows_of[StreamingRules](operation, ask, made)

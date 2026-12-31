# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF causal (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_causal(operation, ask, made)`, the answers of the derivative rules of overlap_diagnostics (causal/rules_overlap.mojo, 21796),
of compute_propensity_score (causal/rules_propensity.mojo, 22320) and of the uplift and Qini curves, their areas and the trimming band
(causal/rules_uplift.mojo, 22310), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `stats`, the one that holds the table mojolearn.causal.functions.v1 (causal/function_rows_f6c.mojo); the single
library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from causal.rules_overlap import OVERLAP_RULE, overlap_state, overlap_words
from causal.rules_propensity import PROPENSITY_RULE, propensity_outputs, propensity_state, propensity_words
from causal.rules_uplift import uplift_has, uplift_outputs, uplift_state, uplift_words

comptime UPLIFT_RULE = 22310


struct CausalRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "causal.overlap_diagnostics":
            return OVERLAP_RULE
        if name == "causal.compute_propensity_score":
            return PROPENSITY_RULE
        return UPLIFT_RULE if uplift_has(name) else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == OVERLAP_RULE or rule == UPLIFT_RULE or rule == PROPENSITY_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return overlap_words(name) + propensity_words(name) + uplift_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == UPLIFT_RULE:
            uplift_outputs(call, outputs, dims)
        elif rule == PROPENSITY_RULE:
            propensity_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == PROPENSITY_RULE:
            return propensity_state(call, s)
        return uplift_state(call, s) if rule == UPLIFT_RULE else overlap_state(call, s)


def rule_rows_causal(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of causal's rules to one question of the rule door (module note)."""
    return rule_rows_of[CausalRules](operation, ask, made)

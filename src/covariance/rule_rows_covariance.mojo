# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE COVARIANCES (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_covariance(operation, ask, made)`, the answers of the derivative rules of covariance (covariance/
rules_covariance.mojo, 21102; covariance/rules_empirical.mojo, 8965; covariance/rules_graphical_lasso.mojo, 21788), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `stats`, the one that holds the table mojolearn.covariance.v1 (covariance/function_rows_covariance.mojo);
graphical_lasso's and fast_mcd's table is mojolearn.estimator_forms.v1 (unit decomposition), and their rule is asked of this unit beside
covariance's others (capi/split/front/autograd/rule_rows.mojo `_beside`); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from covariance.rules_graphical_lasso import GRAPHICAL_LASSO, graph_outputs, graph_state, graph_words
from covariance.rules_empirical import EMPIRICAL_RULE, empirical_find, empirical_rule
from covariance.rules_covariance import (
    COVARIANCES_FIRST, covariances_find, covariances_outputs, covariances_state, covariances_words,
)


struct CovarianceRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "covariance.graphical_lasso":
            return GRAPHICAL_LASSO
        var rule = empirical_find(name)
        return rule if rule >= 0 else covariances_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == COVARIANCES_FIRST or rule == GRAPHICAL_LASSO or rule == EMPIRICAL_RULE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return empirical_rule(call, r)

    @staticmethod
    def words(name: String) raises -> String:
        return covariances_words(name) + graph_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule != EMPIRICAL_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a covariance has no rule then; the graphical lasso's refusal names the setting)
        return stated_reads_all(call, rule == COVARIANCES_FIRST)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == GRAPHICAL_LASSO:
            graph_outputs(call, outputs, dims)
        else:
            covariances_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return graph_state(call, s) if rule == GRAPHICAL_LASSO else covariances_state(call, s)


def rule_rows_covariance(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the covariances' rules to one question of the rule door (module note)."""
    return rule_rows_of[CovarianceRules](operation, ask, made)

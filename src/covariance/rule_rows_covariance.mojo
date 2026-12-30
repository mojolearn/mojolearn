# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE COVARIANCES (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_covariance(operation, ask, made)`, the answers of the derivative rules of covariance (covariance/
rules_covariance.mojo, 21102), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `stats`, the one that holds the table mojolearn.covariance.v1 (covariance/function_rows_covariance.mojo);
the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from covariance.rules_covariance import COVARIANCES_FIRST, covariances_find, covariances_state, covariances_words


struct CovarianceRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return covariances_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == COVARIANCES_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return covariances_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return covariances_state(call, s)


def rule_rows_covariance(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the covariances' rules to one question of the rule door (module note)."""
    return rule_rows_of[CovarianceRules](operation, ask, made)

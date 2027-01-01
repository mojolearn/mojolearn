# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE PORTFOLIOS (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_portfolio(operation, ask, made)`, the answers of the derivative rules of portfolio (portfolio/rules_portfolio.mojo,
21750; portfolio/rules_cvar.mojo, 21790), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `optimize`, the one that holds the tables mojolearn.portfolio.functions.v2
(optimize/function_rows_optimize.mojo) and mojolearn.portfolio.cvar.v1 (portfolio/function_rows_new_finance.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from portfolio.rules_cvar import CVAR_PORTFOLIOS, cvar_find, cvar_outputs, cvar_state, cvar_words
from portfolio.rules_portfolio import (
    PORTFOLIOS_FIRST, portfolios_find, portfolios_outputs, portfolios_state, portfolios_words,
)


struct PortfolioRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = portfolios_find(name)
        return rule if rule >= 0 else cvar_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == PORTFOLIOS_FIRST or rule == CVAR_PORTFOLIOS

    @staticmethod
    def words(name: String) raises -> String:
        return portfolios_words(name) + cvar_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == CVAR_PORTFOLIOS:
            cvar_outputs(call, outputs, dims)
        else:
            portfolios_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return cvar_state(call, s) if rule == CVAR_PORTFOLIOS else portfolios_state(call, s)


def rule_rows_portfolio(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the portfolios' rules to one question of the rule door (module note)."""
    return rule_rows_of[PortfolioRules](operation, ask, made)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE INTEGRALS OF SAMPLES (lane w1110c; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_integrals(operation, ask, made)`, the answers of the derivative rules of integrate.trapezoid and its kin
(signal/rules_integrals.mojo, 8970), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `signal` alone, the one that holds their table, mojolearn.signal.functions.v1
(signal/integ_body.mojo's functions); not `filters`, which answers signal/rule_rows_signal.mojo beside it. The single library
calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from signal.rules_integrals import FN_RULE_INTEGRALS, fn_integrals_find, fn_integrals_rule, fn_integrals_words


struct IntegralRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return fn_integrals_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_INTEGRALS

    @staticmethod
    def words(name: String) raises -> String:
        return fn_integrals_words(name)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_integrals_rule(call, r)


def rule_rows_integrals(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the integrals' rules to one question of the rule door (module note)."""
    return rule_rows_of[IntegralRules](operation, ask, made)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DRUG STUDIES (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_pharma(operation, ask, made)`, the answers of the derivative rules of pharmadev and pharmacometrics (pharmadev/
rules_studies.mojo, 21751; pharmadev/rules_doses.mojo, 21791), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `pharma`, the one that holds the tables mojolearn.pharmadev.functions.v1 and
mojolearn.pharmacometrics.functions.v1 (pkpd/function_rows_f5.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from pharmadev.rules_doses import DOSES_FIRST, doses_find, doses_outputs, doses_state, doses_words
from pharmadev.rules_studies import DRUG_STUDIES_FIRST, studies_find, studies_outputs, studies_state, studies_words


struct PharmaRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = studies_find(name)
        return rule if rule >= 0 else doses_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == DRUG_STUDIES_FIRST or rule == DOSES_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return studies_words(name) + doses_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == DOSES_FIRST:
            doses_outputs(call, outputs, dims)
        else:
            studies_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return doses_state(call, s) if rule == DOSES_FIRST else studies_state(call, s)


def rule_rows_pharma(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the drug studies' rules to one question of the rule door (module note)."""
    return rule_rows_of[PharmaRules](operation, ask, made)

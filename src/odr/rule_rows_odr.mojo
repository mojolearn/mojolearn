# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE ORTHOGONAL DISTANCE REGRESSION (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_odr(operation, ask, made)`, the
answers of the derivative rules of odr.odr, odr.model_values and the packed data (odr/rules_odr.mojo) as autograd/rule_family.mojo asks a family for them. The unit `odr` compiles
it, beside the table mojolearn.odr.functions.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade, RULE_COMPOSED_PROGRAM, RULE_OP_COMPOSED
from autograd.rule_family import RuleFamily, rule_rows_of
from odr.rules_odr import ODR_DATA_RULE, ODR_MODEL_RULE, ODR_RULE, odr_data_rule, odr_model_rule, odr_rule, odr_rule_find, odr_rule_words
from odr.rules_ready import ready_answered


struct OdrRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return odr_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == ODR_RULE or rule == ODR_MODEL_RULE or rule == ODR_DATA_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return odr_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == ODR_DATA_RULE:
            return odr_data_rule(call, r)
        return odr_model_rule(call, r, arguments) if rule == ODR_MODEL_RULE else odr_rule(call, r, arguments)


def rule_rows_odr(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the regression's rule to one question of the rule door (module note)."""
    if operation == RULE_OP_COMPOSED and ask.table == RULE_COMPOSED_PROGRAM:  # (a ready model as a program: odr/rules_ready.mojo)
        return ready_answered(ask, made)
    return rule_rows_of[OdrRules](operation, ask, made)

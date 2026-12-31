# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SAMPLERS (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_sampling(operation, ask, made)`, the answers of
the derivative rules of stats.sampling's quantiles (sampling/rules_sampling.mojo) as autograd/rule_family.mojo asks a family for
them. The unit `sampling` compiles it, beside the table mojolearn.stats.sampling.v1; the single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from sampling.rules_sampling import (
    SAMPLING_RULE_CDF, SAMPLING_RULE_ONE, SAMPLING_RULE_PPF, SAMPLING_RULE_PRODUCT, sampling_rule, sampling_rule_find, sampling_rule_words,
)


struct SamplingRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return sampling_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SAMPLING_RULE_ONE or rule == SAMPLING_RULE_PPF or rule == SAMPLING_RULE_CDF or rule == SAMPLING_RULE_PRODUCT

    @staticmethod
    def words(name: String) raises -> String:
        return sampling_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return sampling_rule(rule, call, r, arguments)


def rule_rows_sampling(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the samplers' rules to one question of the rule door (module note)."""
    return rule_rows_of[SamplingRules](operation, ask, made)

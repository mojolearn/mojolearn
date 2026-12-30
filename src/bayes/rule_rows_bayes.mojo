# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE CHAINS' DIAGNOSTICS AND OF THE EMPIRICAL VARIOGRAM (lane w1110d; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_bayes(operation, ask, made)`, as autograd/rule_family.mojo asks a family.

  bayes/rules_chains.mojo           rhat, ess, mcse, summary (21784)
  geostat/rules_field_pairs.mojo    vario_estimate, standard_bins (21785)

WHICH UNIT COMPILES IT: `stats`, the one that holds the tables mojolearn.bayes.functions.v1 and mojolearn.geostat.functions.v1
(both bayes/function_rows_f6b.mojo's); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from bayes.rules_chains import CHAINS_FIRST, chains_find, chains_state, chains_words
from geostat.rules_field_pairs import FIELD_PAIRS, field_pairs_find, field_pairs_state, field_pairs_words


struct BayesRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = field_pairs_find(name)
        return rule if rule >= 0 else chains_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == CHAINS_FIRST or rule == FIELD_PAIRS

    @staticmethod
    def words(name: String) raises -> String:
        return chains_words(name) + field_pairs_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return field_pairs_state(call, s) if rule == FIELD_PAIRS else chains_state(call, s)


def rule_rows_bayes(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the chains' and the variogram's rules to one question of the rule door (module note)."""
    return rule_rows_of[BayesRules](operation, ask, made)

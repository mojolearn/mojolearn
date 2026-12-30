# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE FUNCTIONS OF utils.extmath THAT THE DECOMPOSITIONS ANSWER (lane w1110c; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_logdet(operation, ask, made)`, and the one rule itself, fast_logdet's
(lane w919, 2026-12-25; moved here unchanged from autograd/function_rules_maps.mojo): d log det A = tr(A^-1 dA).

WHICH UNIT COMPILES IT: `decomposition` alone, the one that holds the table mojolearn.decomposition.functions.v1
(decomposition/function_rows_f3b.mojo); not `linalgfn`, which answers decomposition/rule_rows_linalg.mojo beside it. The single
library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; the rule is built once per binding. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime FN_RULE_LOGDET = 8991


def _fast_logdet(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The gradient of A is the inverse, transposed, times that of the answer."""
    if len(call.array_keys) != 1 or call.in_ids[0]:
        return False
    # d log det A = tr(A^-1 dA)
    r.refuse_answer(False, String("the determinant is not positive, where its logarithm has no derivative"))
    var a = r.keep_input(0)
    var g = r.gradient()
    var inverse = r.backward.call(String("linalg.inv"), [a], String("\"a\": {\"@input\": 0}"), call.in_shapes[0].dims())
    r.give(0, r.backward.mul(r.backward.transpose(inverse), g))
    return True


struct LogdetRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return FN_RULE_LOGDET if name == "utils.extmath.fast_logdet" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_LOGDET

    @staticmethod
    def words(name: String) raises -> String:
        return String(". Its rule serves a dense real matrix") if name == "utils.extmath.fast_logdet" else String("")

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return rule_reads_all(call) and _fast_logdet(call, r)


def rule_rows_logdet(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of fast_logdet's rule to one question of the rule door (module note)."""
    return rule_rows_of[LogdetRules](operation, ask, made)

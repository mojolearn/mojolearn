# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DECOMPOSITIONS' FUNCTIONS THAT ARE NOT linalg'S (lanes w1110c, w1110d; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_logdet(operation, ask, made)`: utils.extmath.fast_logdet's rule, here
(lane w919, 2026-12-25; moved unchanged from autograd/function_rules_maps.mojo): d log det A = tr(A^-1 dA); and
decomposition.sparse_encode's (decomposition/rules_codes.mojo, 21107); and the embeddings' and factorizations'
(decomposition/rules_embeddings.mojo, 21792: manifold's three functions, randomized_svd, fastica, non_negative_factorization).

WHICH UNIT COMPILES IT: `decomposition` alone, the one that holds the tables mojolearn.decomposition.functions.v1,
mojolearn.manifold.functions.v1 and mojolearn.estimator_forms.v1 (decomposition/function_rows_f3b.mojo, function_rows_f7.mojo). (The linalg functions of that table: decomposition/rule_rows_linalg.mojo.) The single
library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; the rule is built once per binding. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from decomposition.rules_codes import CODES_FIRST, codes_state, codes_words
from decomposition.rules_embeddings import embeddings_find, embeddings_outputs, embeddings_state, embeddings_words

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
        if name == "decomposition.sparse_encode":
            return CODES_FIRST
        return FN_RULE_LOGDET if name == "utils.extmath.fast_logdet" else embeddings_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_LOGDET or rule == CODES_FIRST or rule == EMBEDDINGS_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        if name == "utils.extmath.fast_logdet":
            return String(". Its rule serves a dense real matrix")
        return codes_words(name) + embeddings_words(name)  # (each name has words in one of the two only)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule == FN_RULE_LOGDET

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == CODES_FIRST or rule == EMBEDDINGS_FIRST

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: the codes have no rule then; an embedding's refusal names the setting)
        return stated_reads_all(call, rule == CODES_FIRST)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == EMBEDDINGS_FIRST:
            embeddings_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return codes_state(call, s) if rule == CODES_FIRST else embeddings_state(call, s)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return rule_reads_all(call) and _fast_logdet(call, r)


def rule_rows_logdet(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of fast_logdet's, sparse_encode's and the embeddings' rules to one question of the rule door (module note)."""
    return rule_rows_of[LogdetRules](operation, ask, made)

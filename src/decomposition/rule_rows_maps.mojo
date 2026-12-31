# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE EMBEDDINGS OF A FIT'S OWN ROWS (lane w1249; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_maps(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the
form | the fitted attribute | the parameters | the statement's word). The statements are decomposition/rules_maps_of_rows.mojo's.

WHICH UNIT COMPILES IT: `decomposition`, which holds the functions of the same bodies (manifold.spectral_embedding, manifold.smacof) and
their statements; SpectralEmbedding, SpectralClustering and DiffusionMap, members of the unit spectral, are asked here too
(capi/split/front/autograd/rule_rows.mojo `_beside`). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from decomposition.rules_maps_of_rows import maps_reads, maps_state

comptime MAP_LINES: StaticString = """
SpectralEmbedding.embedding_|fitted||affinity,gamma|spectral
DiffusionMap.embedding_|fitted|||diffusion
DiffusionMap.eigenvalues_,DiffusionMap.pseudotime|fitted||#eigenvalues_|diffusion
MDS.embedding_|fitted||metric_mds,metric,metric_params|scaled
MDS.stress_|fitted||metric_mds,metric,metric_params,n_components,normalized_stress|scaled
TSNE.embedding_|fitted||perplexity,method,metric|neighbours
TSNE.kl_divergence_|fitted||perplexity,method,metric,n_components|neighbours
SpectralClustering.embedding_|fitted||affinity,gamma,coef0,degree|spectral
"""


struct MapRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 22 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return MAP_LINES

    @staticmethod
    def through() -> String:
        return String("SpectralEmbedding.embedding_ and SpectralClustering.embedding_ (affinity 'precomputed' or a kernel; not their ") + (
            "eigenvalues_), DiffusionMap's embedding_, eigenvalues_ and pseudotime, MDS.embedding_ and MDS.stress_ (metric), TSNE.embedding_ "
            "and TSNE.kl_divergence_ (Euclid's distances, places at a minimum), fitted by fit(X) on at most 511 rows: "
            "the embedding is of those rows alone")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return maps_reads(call, word, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return maps_state(call, s, word)


def rule_rows_maps(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the embeddings' classes to one question of the rule door (module note)."""
    return member_rows_of[MapRules](operation, ask, made)

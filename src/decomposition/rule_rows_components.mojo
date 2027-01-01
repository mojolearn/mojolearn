# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DECOMPOSITIONS' CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_components(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link).

  decomposition/rules_components.mojo   PCA through its fit, the scores of a fit_transform, the codes, Cholesky.solve
  decomposition/rules_placed.mojo       new rows placed by a fitted factorization, topic model or embedding
  the others                            the forms every family has: lines alone

WHICH UNIT COMPILES IT: `decomposition`, which holds the member families DECOMPOSITION, XDECOMP, PLS, MANIFOLD, CHOLESKY and TSNE; the
single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_FIT_ROWS, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade, RULE_FIT_X
from decomposition.rules_components import coded_of, inverse_rule, projection_fit_rule, scores_of
from decomposition.rules_dictionary import learned_atoms
from decomposition.rules_topics import topics_reads, topics_state
from decomposition.rules_placed import placed_reads, placed_state

comptime COMPONENT_LINES: StaticString = """
PCA.transform|project|components_|whiten,svd_solver,#over 1.0e-10 singular_values_|
PCA.components_|fit||svd_solver|
IncrementalPCA.transform|project|components_|whiten,#over 0.0 explained_variance_|
PCA.inverse_transform|expand|components_|whiten,#over 1.0e-10 singular_values_|
IncrementalPCA.inverse_transform|expand|components_|whiten|
TruncatedSVD.transform,FastICA.transform,GaussianRandomProjection.transform,SparseRandomProjection.transform|project|components_||
TruncatedSVD.inverse_transform,NMF.inverse_transform,MiniBatchNMF.inverse_transform|expand|components_||
FastICA.inverse_transform|project|mixing_||
PLSRegression.predict,PLSCanonical.predict,CCA.predict|linear|coef_||identity
BernoulliRBM.transform|linear|components_||sigmoid
FactorAnalysis.transform|matrix|||identity
PLSRegression.transform,PLSCanonical.transform,CCA.transform,PLSSVD.transform,PLSRegression.inverse_transform,PLSCanonical.inverse_transform,CCA.inverse_transform|matrix|||identity
SparsePCA.transform,SparsePCA.inverse_transform,MiniBatchSparsePCA.transform,MiniBatchSparsePCA.inverse_transform|matrix|||identity
GaussianRandomProjection.inverse_transform,SparseRandomProjection.inverse_transform|matrix|||identity
DictionaryLearning.inverse_transform,MiniBatchDictionaryLearning.inverse_transform,SparseCoder.inverse_transform|matrix|||identity
Cholesky.solve|solve|||
MinCovDet.mahalanobis,EllipticEnvelope.mahalanobis|quadratic|location_||1
EllipticEnvelope.decision_function,EllipticEnvelope.score_samples|quadratic|location_||-1
PCA.score_samples,FactorAnalysis.score_samples|quadratic|mean_||-0.5
PLSRegression.score,PLSCanonical.score,CCA.score|score|predict||r2
PCA.score,FactorAnalysis.score|score|score_samples||mean
MinCovDet.score|score|mahalanobis||gaussian
MinCovDet.error_norm,EllipticEnvelope.error_norm|distance|||
PCA.fit_transform|stated||whiten,svd_solver|scores
ClassicalMDS.fit_transform|stated||metric|scores
DictionaryLearning.transform,MiniBatchDictionaryLearning.transform,SparseCoder.transform|stated||transform_algorithm,split_sign,#components_|coded
DictionaryLearning.components_,MiniBatchDictionaryLearning.components_|fitted||alpha,positive_dict,positive_code|atoms
NMF.transform|stated||solver,alpha_W,l1_ratio,#components_|factored
LatentDirichletAllocation.transform|stated|||topics
LatentDirichletAllocation.components_|fitted||learning_method|learned
Isomap.transform|stated||n_neighbors,radius,metric,p,#fit_X_|geodesic
LocallyLinearEmbedding.transform|stated||n_neighbors,reg,#fit_X_|barycentre
"""


struct ComponentRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 6 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return COMPONENT_LINES

    @staticmethod
    def through() -> String:
        return String("PCA.transform, not whitened, and PCA.components_, fitted by fit(X) and not by a randomized solver, and the atoms components_ of ") + (
            "DictionaryLearning and MiniBatchDictionaryLearning, fitted by fit(X), where the passes have converged, of at most 512 "
            "unknowns, without positive_dict and positive_code, and the topics components_ of LatentDirichletAllocation, fitted by "
            "fit(X) with learning_method='batch', where its passes have settled, of at most 64 unknowns: fit any other on detached "
            "tensors")

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        return columns[1] == "solve" and inverse_rule(call, r, x, state, n)

    @staticmethod
    def through_fit(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
        return ((call.name == "PCA.transform" or call.name == "PCA.components_") and call.whole("@fit", 0) == RULE_FIT_X
                and projection_fit_rule(call, r, x, state))

    @staticmethod
    def reads_fit(word: String) -> Bool:
        # (lane w1376: a fitted dictionary's atoms and a topic model's topics move with the rows of the fit alone)
        return word == "atoms" or word == "learned"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "scores" or word == "atoms":
            return True
        if word == "learned":
            return topics_reads(call, names, dims)
        if word != "coded":
            return placed_reads(call, word, names, dims)
        var x = call.array("X")
        var atoms = call.whole("#components_", 0)
        if x < 0 or atoms < 1 or call.in_shapes[x].ndim != 2:
            return False
        names.append(String("components_"))
        dims.append([atoms, call.in_shapes[x].d[1]])
        return True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "atoms" or word == "learned":
            var rows = s.arg(String(MEMBER_FIT_ROWS))
            if rows < 0:
                return -1
            return learned_atoms(call, s, rows) if word == "atoms" else topics_state(call, s, rows)
        if word != "scores" and word != "coded":
            return placed_state(call, s, word)
        var x = s.arg(String("X"))
        if x < 0 or s.p.rank(x) != 2:
            return -1
        if word == "coded":
            return coded_of(call, s, x)
        return scores_of(call, s, x) if call.out_shape.ndim == 2 else -1


def rule_rows_components(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the decompositions' classes to one question of the rule door (module note)."""
    return member_rows_of[ComponentRules](operation, ask, made)

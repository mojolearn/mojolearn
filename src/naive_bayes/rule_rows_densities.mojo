# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF NAIVE BAYES, THE DISCRIMINANTS AND THE GAUSSIAN MIXTURES (lane w1110e; AGENTS.md "Where a body lives"; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_densities(operation, ask, made)`, as autograd/member_family.mojo asks a family of
classes (A LINE: the methods | the form | the fitted attribute | the parameters | the link). The form `normal` is
naive_bayes/rules_densities.mojo's; the others are every family's.

WHICH UNIT COMPILES IT: `prob`, which holds the member families NAIVE_BAYES and DISCRIMINANT; it answers for the mixtures of the unit
cluster too, whose densities are the same body (capi/split/front/autograd/rule_rows.mojo `_beside`). The single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from naive_bayes.rules_densities import densities_rule

comptime DENSITY_LINES: StaticString = """
MultinomialNB.predict_joint_log_proba,ComplementNB.predict_joint_log_proba|matrix||alpha|identity
MultinomialNB.predict_proba,ComplementNB.predict_proba|matrix|predict_joint_log_proba|alpha|softmax
MultinomialNB.predict_log_proba,ComplementNB.predict_log_proba|matrix|predict_joint_log_proba|alpha|log_softmax
BernoulliNB.predict_joint_log_proba|matrix||binarize,alpha|identity
BernoulliNB.predict_proba|matrix|predict_joint_log_proba|binarize,alpha|softmax
BernoulliNB.predict_log_proba|matrix|predict_joint_log_proba|binarize,alpha|log_softmax
GaussianNB.predict_joint_log_proba|normal||#theta_|naive joint
GaussianNB.predict_proba|normal||#theta_|naive softmax
GaussianNB.predict_log_proba|normal||#theta_|naive log_softmax
LinearDiscriminantAnalysis.decision_function|linear|coef_||identity
LinearDiscriminantAnalysis.predict_proba|linear|coef_||logistic
LinearDiscriminantAnalysis.predict_log_proba|linear|coef_||log_logistic
LinearDiscriminantAnalysis.transform,LinearDiscriminantAnalysis.predict_joint_log_proba|matrix|||identity
QuadraticDiscriminantAnalysis.predict_joint_log_proba|normal||#means_|discriminant joint
QuadraticDiscriminantAnalysis.decision_function|normal||#means_|discriminant pair
QuadraticDiscriminantAnalysis.predict_proba|normal||#means_|discriminant softmax
QuadraticDiscriminantAnalysis.predict_log_proba|normal||#means_|discriminant log_softmax
GaussianMixture.predict_proba,BayesianGaussianMixture.predict_proba|normal||covariance_type,#means_|mixture softmax
GaussianMixture.score_samples,BayesianGaussianMixture.score_samples|normal||covariance_type,#means_|mixture sum
GaussianMixture.score,BayesianGaussianMixture.score|score|score_samples|covariance_type,#means_|mean
GaussianMixture.bic,GaussianMixture.aic|score|score_samples|covariance_type,#means_|criterion
"""


struct DensityRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 2 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return DENSITY_LINES

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        return columns[1] == "normal" and densities_rule(call, r, x, state, columns[4], n, d, c)


def rule_rows_densities(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of naive Bayes', the discriminants' and the mixtures' classes to one question of the rule door (module note)."""
    return member_rows_of[DensityRules](operation, ask, made)

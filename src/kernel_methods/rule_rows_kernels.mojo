# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE KERNEL METHODS' CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_kernels(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link).

  kernel_methods/rules_kernels.mojo       the kernels over pairs of rows, the kernel objects (form `object`), a process' mean, the
                                          kernel density (form `density`)
  kernel_methods/rules_expansions.mojo    kernel machines, ridge, KernelPCA, Nystroem, SVGP, the label propagations (form `kernel`),
                                          the samplers (forms `curve`, `sketch`)
  kernel_methods/rules_kernel_fits.mojo, rules_process.mojo   KernelRidge, SVC, SVR and the Gaussian process through their fits
  KernelCenterer.fit_transform            K less its columns' means, less its rows' means, plus the mean of all (statement `centred`)

and what the session asks of a kernel object's STATE (RULE_OP_STATE): its text (kernel_text.mojo), its held numbers
(kernel_held.mojo).

WHICH UNIT COMPILES IT: `kernel` alone. It holds the member families KERNEL_SVM, KERNEL_RIDGE and KERNEL_APPROX, and it answers for
the classes of two other units whose rules are bodies of the kernels': the processes and their kernel objects (unit prob), KernelPCA,
OneClassSVM, SVGP, the label propagations, KernelCenterer and three samplers (unit neighbors), KernelDensity (unit density):
capi/split/front/autograd/rule_rows.mojo `_beside`. The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; STATE once per kernel parameter per state. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_FIT_XY, RULE_OP_STATE, RULE_STATE_KERNEL, RULE_STATE_KERNEL_HELD, RULE_STATE_KERNEL_LIST,
    RULE_STATE_THETA,
)
from autograd.rule_text import rule_cut, rule_row
from kernel_methods.kernel_held import member_kernel_held
from kernel_methods.kernel_text import member_kernel_list_text, member_kernel_text, member_theta_text
from kernel_methods.rules_classifier import classifier_rule, classifier_words  # lane w1268
from kernel_methods.rules_expansions import expansion_rule, sampler_rule, sketch_rule
from kernel_methods.rules_kernel_fits import kernel_fit_rule
from kernel_methods.rules_kernels import member_density_rule, member_diagonal_rule, member_object_rule
from kernel_methods.rules_process import process_fit_rule, process_fit_serves
from kernel_methods.rules_process_numbers import process_numbers_rule  # lane w1120b: every other kernel, by its own hessian

comptime KERNEL_LINES: StaticString = """
SVC.decision_function,NuSVC.decision_function,SVR.predict,NuSVR.predict|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|machine
SVC.predict_proba,NuSVC.predict_proba|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|platt
SVC.predict_log_proba,NuSVC.predict_log_proba|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|log_platt
OneClassSVM.decision_function,OneClassSVM.score_samples|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|one_class
KernelRidge.predict|kernel|X_fit_|kernel,gamma,degree,coef0,#X_fit_|ridge
KernelRidge.dual_coef_|fit||kernel,gamma,degree,coef0|
SVC.dual_coef_,SVC.intercept_,SVC.support_vectors_,SVR.dual_coef_,SVR.intercept_,SVR.support_vectors_|fit||kernel,degree,coef0,#support_vectors_,#dual_coef_|
SVC._gamma,SVR._gamma|fit|||
KernelPCA.transform|kernel|X_fit_|kernel,gamma,degree,coef0,#X_fit_|components
Nystroem.transform|kernel|components_|kernel,gamma,degree,coef0,kernel_params,#components_|map
GaussianProcessRegressor.predict|kernel|X_train_|kernel,#X_train_|process
GaussianProcessClassifier.predict_proba|classified||kernel,#X_train_|
SVGP.predict|kernel|Z_|lengthscale,kernel_variance,#Z_|inducing
LabelPropagation.predict_proba,LabelSpreading.predict_proba|kernel|X_|kernel,gamma,#X_|labels
KernelDensity.score_samples|density||kernel,metric,#_fit_X,#_sample_weight|
KernelCenterer.transform|matrix|||identity
KernelCenterer.fit_transform|stated|||centred
RBFSampler.transform|curve|||fourier
SkewedChi2Sampler.transform|curve||skewedness|skewed
AdditiveChi2Sampler.transform,AdditiveChi2Sampler.fit_transform|curve||sample_interval|additive
PolynomialCountSketch.transform|sketch||degree,gamma,coef0,#indexHash_|
RBF.__call__,RBF.diag|object||length_scale|
Matern.__call__,Matern.diag|object||length_scale,nu|
RationalQuadratic.__call__,RationalQuadratic.diag|object||length_scale,alpha|
ExpSineSquared.__call__,ExpSineSquared.diag|object||length_scale,periodicity|
DotProduct.__call__,DotProduct.diag|object||sigma_0|
TanimotoKernel.__call__,MinMaxKernel.__call__,TanimotoKernel.diag,MinMaxKernel.diag|object||variance|
ConstantKernel.__call__,ConstantKernel.diag|object||constant_value|
WhiteKernel.__call__,WhiteKernel.diag|object||noise_level|
PairwiseKernel.__call__,PairwiseKernel.diag|object||gamma,metric,pairwise_kernels_kwargs|
Sum.__call__,Product.__call__,Sum.diag,Product.diag|object||k1,k2|
Exponentiation.__call__,Exponentiation.diag|object||kernel,exponent|
CompoundKernel.__call__,CompoundKernel.diag|object||kernels|
SVR.score,NuSVR.score|score|predict|kernel,degree,coef0,#support_vectors_|r2
KernelRidge.score|score|predict|kernel,gamma,degree,coef0,#X_fit_|r2
GaussianProcessRegressor.score|score|predict|kernel,#X_train_|r2
SVGP.score|score|predict|lengthscale,kernel_variance,#Z_|r2
KernelDensity.score|score|score_samples|kernel,metric,#_fit_X,#_sample_weight|sum
"""

#: the fits with a rule: the class | the construction parameters it reads
comptime KERNEL_FITS: StaticString = """
KernelRidge|alpha
SVC|C,gamma,tol,class_weight
SVR|C,gamma,tol,epsilon
GaussianProcessRegressor|alpha,normalize_y,optimizer,#held kernel_
"""

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON: a constant or a white kernel, alone, inside another or as a process'
comptime KERNEL_CONSTANTS: StaticString = """
ConstantKernel.__call__,WhiteKernel.__call__,Sum.__call__,Product.__call__,Exponentiation.__call__,CompoundKernel.__call__|X,Y
GaussianProcessRegressor.predict|X
"""

#: (audit w1268a; autograd/member_compose.mojo THE LINE) of more than two classes, a binary model a class; of two the rule above
comptime GP_OF_MEMBERS: StaticString = "\nGaussianProcessClassifier|estimators_|shares|predict_proba|\n"


struct KernelRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return KERNEL_LINES

    @staticmethod
    def composed() -> StaticString:
        return GP_OF_MEMBERS

    @staticmethod
    def constants() -> StaticString:
        return KERNEL_CONSTANTS

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("GaussianProcessRegressor."):  # audit w1100b
            return classifier_words(name)  # lane w1268
        # (lane w1106d: the mean through the fit, kernel_methods/rules_process.mojo)
        return String(". The rule of its predict serves X, and, for a process fitted by fit(X, y) on tensors that require "
                      + "a gradient, the training rows and targets too: through the dual coefficients and, by the implicit "
                      + "function theorem where the log marginal likelihood's gradient is 0, through the kernel's fitted "
                      + "numbers, for a kernel made of RBF, RationalQuadratic, DotProduct, ConstantKernel and WhiteKernel "
                      + "by sums and products. Another kernel (Matern, ExpSineSquared, a power, a pairwise or a "
                      + "fingerprint kernel) has the rule in the targets and in X, by the kernel's own gradient and "
                      + "hessian in its numbers; its training rows take no gradient through the fit (detach them). The "
                      + "deviation and the covariance predict answers beside the mean have no rule")

    @staticmethod
    def through() -> String:
        return String("KernelRidge.predict and dual_coef_ with a linear, rbf, poly or sigmoid kernel, fitted by fit(X, y), and ") + (
            "SVC.decision_function (two classes), SVR.predict and dual_coef_, intercept_ and support_vectors_ of both with those kernels, gamma a number or 'auto', fitted by fit(X, y): "
            "fit any other on detached tensors. Of settings given as tensors it serves a kernel's theta (clone_with_theta) and "
            "KernelRidge's alpha: detach any other")

    @staticmethod
    def fit_keys(name: String) raises -> List[String]:
        var dot = name.rfind(".")
        var row = String("")
        if rule_row(KERNEL_FITS, String(name[byte=:dot]) if dot > 0 else name.copy(), row) < 0:
            return List[String]()
        return rule_cut(rule_cut(row, ord("|"))[1], ord(","))

    @staticmethod
    def owns(form: String) -> Bool:
        return form == "object"  # (a kernel object: X, Y and theta; a compound's answer has three axes)

    @staticmethod
    def whole(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
        var x = call.array("X")
        var state = call.array("@state")
        if x < 0 or state < 0 or call.output != 0 or call.in_ids[x]:
            return False
        if call.name.endswith(".diag"):  # (each row with itself: audit w1097a)
            return member_diagonal_rule(call, r, x)
        return member_object_rule(call, r, x, state)

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        if columns[1] == "kernel":
            return expansion_rule(call, r, x, state, columns[2], columns[4], n, d, c)
        if columns[1] == "classified":  # lane w1268
            return classifier_rule(call, r, x, state, n, d, c)
        if columns[1] == "density":
            return member_density_rule(call, r, x, state, n, d)
        if columns[1] == "curve":
            return sampler_rule(call, r, x, state, columns[4], d, c)
        return columns[1] == "sketch" and sketch_rule(call, r, x, state, n, d, c)

    @staticmethod
    def through_fit(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
        if call.name == "GaussianProcessRegressor.predict":  # lane w1106d: the kernel's fitted numbers move with the data
            if call.whole("@fit", 0) != RULE_FIT_XY:
                return False
            # (a kernel stated as session operations: the training rows too; lane w1120b: any other kernel, by its own
            # gradient and hessian in its numbers)
            if process_fit_serves(call.text("kernel", String(""))):
                return process_fit_rule(call, r, x, state)
            return process_numbers_rule(call, r, x, state)
        return kernel_fit_rule(call, r, x, state)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        var k = s.arg(String("X"))
        if k < 0:
            k = s.arg(String("K"))
        if k < 0 or s.p.rank(k) != 2 or call.out_shape.ndim != 2:
            return -1
        var by_column = s.p.sub(k, s.mean(k, [0]))
        return s.p.sub(by_column, s.mean(by_column, [1]))


def rule_rows_kernels(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the kernel methods' classes to one question of the rule door (module note)."""
    if operation == RULE_OP_STATE:
        if ask.table == RULE_STATE_KERNEL:
            made.text = member_kernel_text(ask.state, ask.text)
        elif ask.table == RULE_STATE_KERNEL_LIST:
            var numbers = -1  # (every number is written: kernel_methods/kernel_text.mojo `_object_text`)
            made.text = member_kernel_list_text(ask.state, ask.text, numbers)
        elif ask.table == RULE_STATE_KERNEL_HELD:
            made.value = member_kernel_held(ask.state)
        elif ask.table == RULE_STATE_THETA:
            made.text = member_theta_text(ask.state)
        return True
    return member_rows_of[KernelRules](operation, ask, made)

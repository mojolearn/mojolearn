# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`qn_params` and `qn_loss_type`: the solver's public parameter block.

Reference: `cuml/cpp/include/cuml/linear_model/qn.h` (cuML `00094f7`). The
struct and the enum, with the reference defaults (`qn.h:80-96`).

The values a `mojolearn.LogisticRegression` hands in come from cuML's
Python layer, not from these defaults: `logistic_regression.py:275-340`
builds a `QN(loss='sigmoid', fit_intercept, l1_strength, l2_strength,
max_iter, linesearch_max_iter, tol)` and `solvers/qn.pyx:500-513` fills
`qn_params` from it with `grad_tol = tol`, `change_tol = delta if delta is
not None else tol * 0.01`, `lbfgs_memory = 5`, `penalty_normalized = True`.
`python/mojolearn/linear_model.py` reproduces that mapping and says so.
"""
from checks.numerics import ftz

comptime QN_LOSS_LOGISTIC = 0
comptime QN_LOSS_SQUARED = 1
comptime QN_LOSS_SOFTMAX = 2
comptime QN_LOSS_SVC_L1 = 3
comptime QN_LOSS_SVC_L2 = 4
comptime QN_LOSS_SVR_L1 = 5
comptime QN_LOSS_SVR_L2 = 6
comptime QN_LOSS_ABS = 7
#: Crammer and Singer's joint multi-class hinge, max_c (z_c + [c != y]) - z_y (lane w849; not cuML's: scikit-learn's
#: LinearSVC(multi_class='crammer_singer')). Its corner is rounded by the log-sum-exp of the softmax loss over the
#: widths of QN_SMOOTH_STAGES: width * log sum_c exp((z_c + [c != y]) / width) - z_y, above the loss by at most
#: width * log(classes)
comptime QN_LOSS_CRAMMER_SINGER = 8
comptime QN_LOSS_UNKNOWN = 99

#: QNParams.solver: L-BFGS (OWL-QN with an l1 part), or for the logistic and the softmax loss without an l1 part Newton's
#: method, its step by conjugate gradients or by the Hessian's Cholesky factor (glm/impl/qn/newton_words.mojo)
comptime QN_SOLVER_QUASI = 0
comptime QN_SOLVER_NEWTON_CG = 1
comptime QN_SOLVER_NEWTON_CHOLESKY = 2
#: ... or stochastic average gradient and, for an l1 part too, its unbiased form (glm/impl/qn/sag_steps.mojo). These two
#: draw their rows from a seed, which travels in the same word: method + QN_SOLVER_METHODS x (the seed's low 32 bits)
comptime QN_SOLVER_SAG = 3
comptime QN_SOLVER_SAGA = 4
comptime QN_SOLVER_METHODS = 8


def qn_solver_word(method: Int, seed: Int) -> Int:
    """QNParams.solver of 'sag' or 'saga' with its seed."""
    return method + QN_SOLVER_METHODS * (seed & 0xFFFFFFFF)


def qn_solver_method(word: Int) -> Int:
    return word % QN_SOLVER_METHODS


def qn_solver_seed(word: Int) -> Int:
    return word // QN_SOLVER_METHODS


def qn_solver_steps(word: Int) -> Bool:
    """The word names 'sag' or 'saga'."""
    var method = qn_solver_method(word)
    return method == QN_SOLVER_SAG or method == QN_SOLVER_SAGA


def qn_check_solver(solver: Int, loss: Int, l1: Float64, intercept_scaling: Float64 = 0.0) raises:
    """The solver word's refusals, once a fit, before a buffer exists (both columns)."""
    if solver == QN_SOLVER_QUASI:
        return
    if qn_solver_steps(solver):
        if (loss != QN_LOSS_LOGISTIC and loss != QN_LOSS_SOFTMAX) or intercept_scaling != 0.0:
            raise Error("qn_fit: 'sag' and 'saga' take the logistic and the softmax loss with an intercept that has no "
                        + "penalty")
        if l1 != 0.0 and qn_solver_method(solver) == QN_SOLVER_SAG:
            raise Error("qn_fit: 'sag' takes no l1 penalty; 'saga' does")
        return
    if solver != QN_SOLVER_NEWTON_CG and solver != QN_SOLVER_NEWTON_CHOLESKY:
        raise Error("qn_fit: unknown solver " + String(solver) + "; the methods are 0 to 4")
    if (loss != QN_LOSS_LOGISTIC and loss != QN_LOSS_SOFTMAX) or l1 != 0.0:
        raise Error("qn_fit: Newton's method takes the logistic and the softmax loss without an l1 penalty")


#: A row loss's own words, one kernel argument: [0] the SVR losses' epsilon, [1] the inverse of the smoothing width of
#: the hinge and the epsilon-insensitive loss (0: the loss itself), [2] half that width, [3] unused.
comptime QNLossWords = SIMD[DType.float32, 4]

# THE KINK OF THE HINGE AND THE EPSILON-INSENSITIVE LOSS. L-BFGS follows one subgradient, and at a kink that is not the
# optimum the chosen one need not descend: the line search fails and the fit ends there. By hand, LinearSVC(loss='hinge',
# C=1, fit_intercept=False) of the rows (1, 1) of class 1 and (-1/2, 1) of class 0: the first step, of length one, ends
# at w = (1, 0), on the first row's margin; the next direction, (1/2, 0), leaves that row, so the objective rises along it
# at the rate 1/2 - 1/4, and the fit answered (1, 0), of objective 1. The dual, max a + b - (2 a^2 + 5/4 b^2 - a b) / 2
# over 0 <= a, b <= 1, has b = 1, a = 3/4: w = (5/4, -1/4), of objective 15/16 on both sides (scikit-learn's answer).
# So the fit minimizes the loss with its corner rounded over a width (a parabola from 0 to the width, then the loss less
# half the width), whose gradient is continuous, for widths 2^-3, 2^-6, 2^-9, 2^-12, each from the last one's answer. The
# rounded objective is below the loss's by at most half a width, 1.3e-4 at the last, and its minimizer's margin rows sit
# less than one width inside the margin. The widths are powers of two, so the words are exact; none depends on the data.
comptime QN_SMOOTH_STAGES = 4


def qn_loss_kinked(loss: Int) -> Bool:
    """The losses minimized by the smoothing widths above."""
    return loss == QN_LOSS_SVC_L1 or loss == QN_LOSS_SVR_L1 or loss == QN_LOSS_CRAMMER_SINGER


def qn_loss_words(eps: Float32, stage: Int = -1) -> QNLossWords:
    """The loss words of `stage` (0 .. QN_SMOOTH_STAGES - 1), or of the loss itself (-1)."""
    if stage < 0:
        return QNLossWords(eps, 0.0, 0.0, 0.0)
    var inverse = Float32(8.0)
    var half = Float32(0.0625)
    for _ in range(stage):  # small-loop(the stages before this one: at most three exact products)
        inverse *= 8.0
        half *= 0.125
    return QNLossWords(eps, inverse, half, 0.0)


# THE PENALIZED INTERCEPT (scikit-learn's intercept_scaling). The intercept is the weight b of a synthetic feature whose
# every value is s, penalized with the others: the margin is x.w + s b, the gradient in b is s times the mean of dZ plus
# the penalty's l2 b, and intercept_ is s b. The feature is a constant, so X is never read for it: b is the solver's bias
# word (the last entry of W, per class), its margin term one multiply-add where the bias was added, its gradient the bias
# mean at the ratio s / n, and the penalty's sums run over C * (D + 1) words in place of C * D (glm_base.mojo GLMDims).


def qn_bias_ratio(n_rows: Int, bias_scale: Float32) -> Float32:
    """What the sum of dZ is multiplied by for the bias gradient, formed once per evaluation on the host for both
    columns: `bias_scale / n` (1 / n for a plain intercept)."""
    return ftz(Float32(1.0) / Float32(n_rows) * bias_scale)


@fieldwise_init
struct QNParams(ImplicitlyCopyable, Copyable, Movable):
    """`qn_params`. Field order and defaults are theirs (`qn.h:80-96`)."""

    var loss: Int
    var penalty_l1: Float64
    var penalty_l2: Float64
    var grad_tol: Float64
    var change_tol: Float64
    var max_iter: Int
    var linesearch_max_iter: Int
    var lbfgs_memory: Int
    var verbose: Int
    var fit_intercept: Bool
    var penalty_normalized: Bool
    # lane w530-t11 (store_history; not cuML's): the address of the core FitHistory (core/member_history.mojo) the
    # solver loop appends one row per iteration to; 0 (the default, every caller that does not ask) keeps none
    var history: Int
    # scikit-learn's intercept_scaling (not cuML's; THE PENALIZED INTERCEPT above), read with `fit_intercept`; 0 (the
    # default, every caller that does not ask) leaves the intercept without a penalty
    var intercept_scaling: Float64
    # QN_SOLVER_* (not cuML's; lane w1289), for 'sag' and 'saga' with their seed (`qn_solver_word`): how the objective is
    # minimized
    var solver: Int

    @staticmethod
    def default() -> Self:
        return Self(
            QN_LOSS_UNKNOWN, 0.0, 0.0, 1e-4, 1e-5, 1000, 50, 5, 0, True, True, 0, 0.0, QN_SOLVER_QUASI
        )

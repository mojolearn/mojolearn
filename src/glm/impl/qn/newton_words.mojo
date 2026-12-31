# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NEWTON'S METHOD FOR THE LOGISTIC AND THE SOFTMAX LOSS (scikit-learn's solver='newton-cg' and 'newton-cholesky'): the
row arithmetic and the host decisions that the device solver (newton.mojo) and the CPU column (glm/host/qn_oracle.mojo)
share. A leaf: no device import, no state.

THE MATHEMATICS. The objective is f(W) = (1/n) sum_i s_i loss(y_i, Z_i) + (l2/2) |W|^2 over the penalized words, Z = X W
+ b. Its Hessian is (1/n) X' D X + l2 I with D_i the loss's second derivative in row i's scores, times the row's weight:

  two classes     p (1 - p), p = sigmoid(z)
  C classes       diag(p) - p p', p = softmax(z): D_i v = p * (v - p'v)

A Newton step s solves H s = -g. 'newton-cg' solves it by conjugate gradients on products H v, each one forward and one
backward pass over X, until |H s + g|_1 <= min(1/2, sqrt |g|_1) |g|_1 (Nocedal and Wright, Numerical Optimization, 2nd
ed., Algorithm 7.1; the 1-norm as in scikit-learn). 'newton-cholesky' forms H and factors it. Both then take the
backtracking line search from a step of 1, and stop by the tests of the quasi-Newton solver.

THE FREE DIRECTION OF THE SOFTMAX. Adding one number to every class's word of a column changes no probability, so for a
column without a penalty H is singular along it and g has no part in it. 'newton-cholesky' adds t 1 1' to that column's
C x C block, t the block's first diagonal word: the system is then regular and its solution has no part along the free
direction, the one of least size."""
from std.math import sqrt

from checks.numerics import ftz, identical_mul_add
from glm.impl.qn.loss_words import logistic_dlz

comptime _P = MutPointer[Float32, MutAnyOrigin]

#: the most conjugate gradient steps of one Newton step (scikit-learn's newton-cg maxinner)
comptime NEWTON_CG_STEPS = 200


@always_inline
def newton_curvature(z: Float32) -> Float32:
    """p (1 - p) of a two-class score, as sigmoid(z) sigmoid(-z): no difference of nearly equal numbers."""
    return ftz(logistic_dlz(Float32(0.0), z) * logistic_dlz(Float32(0.0), -z))


@always_inline
def newton_apply_row(curv: _P, z: _P, i: Int, C: Int, weight: Float32):
    """Row i's scores v (z[c + C i]) become D_i v. `curv`: the row's p (1 - p) with its weight in it at C == 1, else its C
    probabilities, and `weight` its weight."""
    if C == 1:
        z.unsafe_store(i, ftz(curv.unsafe_load(i) * z.unsafe_load(i)))
        return
    var mean = Float32(0.0)
    for c in range(C):
        mean = ftz(identical_mul_add(curv.unsafe_load(c + C * i), z.unsafe_load(c + C * i), mean))
    for c in range(C):
        var part = ftz(curv.unsafe_load(c + C * i) * ftz(z.unsafe_load(c + C * i) - mean))
        z.unsafe_store(c + C * i, ftz(part * weight))


@always_inline
def newton_block_term(curv: _P, i: Int, C: Int, c: Int, k: Int, weight: Float32, value: Float32) -> Float32:
    """D_i[c, k] times `value`, one word of row i for the Hessian's column of class k whose row value is `value`."""
    if C == 1:
        return ftz(curv.unsafe_load(i) * value)
    var pk = curv.unsafe_load(k + C * i)
    var other = ftz(Float32(1.0) - pk) if c == k else -pk
    return ftz(ftz(ftz(curv.unsafe_load(c + C * i) * other) * weight) * value)


def newton_forcing(size: Float32) -> Float32:
    """The residual's 1-norm at which the conjugate gradients of a gradient of 1-norm `size` stop. Once a Newton step."""
    var share = sqrt(size)
    if not (share < Float32(0.5)):
        share = Float32(0.5)
    return ftz(share * size)

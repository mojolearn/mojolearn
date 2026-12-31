# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve Poisson's equation on a grid by conjugate gradients, with a multigrid cycle as the preconditioner."""
import numpy as np
from mojolearn import sparse
from mojolearn.sparse import linalg

side = 24
line = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side), format="csr")
A = sparse.kronsum(line, line, format="csr")                 # the five-point matrix of a 24 x 24 grid
b = np.random.default_rng(0).standard_normal(side * side).astype(np.float32)

_, plain = linalg.cg(A, b, maxiter=15)
levels = linalg.smoothed_aggregation_solver(A)
x, info = linalg.cg(A, b, maxiter=15, M=levels.aspreconditioner())   # a LinearOperator: no matrix is made

field = np.pad(np.asarray(x).reshape(side, side), 1)         # the residual, by the stencil itself
product = 4 * field[1:-1, 1:-1] - field[:-2, 1:-1] - field[2:, 1:-1] - field[1:-1, :-2] - field[1:-1, 2:]
residual = float(np.linalg.norm(product.ravel() - b) / np.linalg.norm(b))

print("levels", np.asarray(levels.levels()).tolist(), "plain cg", int(plain), "with multigrid", int(info),
      "residual", residual)
assert plain > 0                                             # 15 iterations are not enough alone
assert info == 0                                             # and are with the cycle
assert residual < 1e-4

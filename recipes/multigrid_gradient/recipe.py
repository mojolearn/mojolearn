# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve Poisson's equation on a grid by multigrid, and differentiate a reading of the answer in every source."""
import numpy as np
from mojolearn import ops, sparse

side = 24
line = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side), format="csr")
A = sparse.kronsum(line, line, format="csr")                 # the five-point matrix, symmetric
rng = np.random.default_rng(0)
sources = rng.standard_normal(side * side).astype(np.float32)
reading = np.zeros(side * side, np.float32)
reading[side * (side // 2) + side // 2] = 1.0                # the value at the middle of the grid

with ops.Session(record=True) as s:
    b = s.tensor(sources, requires_grad=True)
    matrix = ops.SparseTensor(s.tensor(np.asarray(A.data)), s.ids(np.asarray(A.indices)), s.ids(np.asarray(A.indptr)),
                              (side * side, side * side))
    solved = s.sparse.linalg.multigrid_solve(b=b, A=matrix, tol=1e-7)          # its hierarchy is made from A
    middle = s.sum(s.mul(solved.x, s.tensor(reading)))
    s.backward(middle)
    value, gradient = float(s.scalar(middle)), s.grad(b)

# by hand: the reading is r . A^-1 b, so its gradient is A^-1 r, one more solve, and r . x = (A^-1 r) . b
influence = np.asarray(sparse.linalg.multigrid_solve(None, reading, tol=1e-7, A=A)[0])
print("reading", round(value, 5), "from the gradient", round(float(gradient @ sources), 5),
      "strongest influence", round(float(gradient.max()), 4))
assert np.abs(gradient - influence).max() < 1e-4
assert abs(value - float(gradient @ sources)) < 1e-3

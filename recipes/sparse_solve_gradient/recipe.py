# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Differentiate through a sparse linear solve, in the right side and in every stored value of the matrix."""
import numpy as np
from mojolearn import ops

n = 6
dense = 3.0 * np.eye(n) - np.eye(n, k=1) - 0.5 * np.eye(n, k=-1)
rows, columns = np.nonzero(dense)                            # the matrix as CSR, row by row
values = dense[rows, columns].astype(np.float32)
starts = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int32)
right = np.arange(1.0, n + 1.0, dtype=np.float32)

with ops.Session(record=True) as s:
    data = s.tensor(values, requires_grad=True)
    b = s.tensor(right, requires_grad=True)
    matrix = ops.SparseTensor(data, s.ids(columns.astype(np.int32)), s.ids(starts), (n, n))
    x = s.sparse.linalg.spsolve(matrix, b)
    s.backward(s.sum(x))
    solution, grad_b, grad_data = s.numpy(x), s.grad(b), s.grad(data)

# by hand: with A^T m = (1, ..., 1) the gradient is m in b, and -m[i] x[j] in the entry (i, j)
m = np.linalg.solve(dense.T, np.ones(n))
expected = -m[rows] * np.linalg.solve(dense, right)[columns]

print("x", np.round(solution, 4).tolist(), "gradient in b", np.round(grad_b, 4).tolist())
assert np.abs(dense @ solution - right).max() < 1e-4
assert np.abs(grad_b - m).max() < 1e-4
assert np.abs(grad_data - expected).max() < 1e-4

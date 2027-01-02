# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Hessian of a loss through linalg.solve, times a vector, without the Hessian: l(A) = |x|^2 where A x = b."""
import numpy as np
import mojolearn as ml

A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 5.0]], np.float32)
b = np.array([1.0, -2.0, 3.0], np.float32)
V = np.array([[0.5, -1.0, 0.25], [1.0, 0.0, -0.5], [0.0, 0.75, 1.0]], np.float32)   # the direction, of A's shape

with ml.ops.Session(record=True) as s:
    matrix, right, direction = s.tensor(A, requires_grad=True), s.tensor(b), s.tensor(V)
    x = s.linalg.solve(matrix, right)                        # a function of the library on the session's tensors answers one of them
    loss = s.sum(s.mul(x, x))
    (product,) = s.hvp(loss, [matrix], [direction])          # one tensor for each parameter, of its shape
    bend = float((s.numpy(product) * V).sum())

# along A + t V the solution moves by x' = -A^-1 V x and bends by x'' = -2 A^-1 V x', so the second derivative of |x|^2 is 2 x'.x' + 2 x.x''
inverse = np.linalg.inv(A.astype(np.float64))
x0 = inverse @ b
x1 = -inverse @ V @ x0
x2 = -2 * inverse @ V @ x1
exact = 2 * x1 @ x1 + 2 * x0 @ x2
print("curvature along V", bend, "by the formula", float(exact))
assert abs(bend - exact) < 1e-3 * abs(exact)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a linear system to double precision from one single-precision factorization, by iterative refinement."""
import numpy as np
from mojolearn import linalg

rng = np.random.default_rng(0)
n = 200
A = rng.standard_normal((n, n)) + 20.0 * np.eye(n)                # float64, and well conditioned
truth = rng.standard_normal((n, 1))
b = np.asarray(linalg.matmul_fp64(A, truth))

factors = linalg.lu_factor(A.astype(np.float32))                  # the costly step, once, in float32
x = np.zeros((n, 1))
errors = []
for turn in range(6):
    residual = b - np.asarray(linalg.matmul_fp64(A, x))           # what is left, in float64
    scale = float(np.abs(residual).max()) or 1.0                  # (brought to size 1, so float32 holds its digits)
    x += scale * np.asarray(linalg.lu_solve(factors, (residual / scale).astype(np.float32)), np.float64)
    errors.append(float(np.abs(x - truth).max()))

print("largest error by turn", ["%.1e" % e for e in errors])
assert 1e-9 < errors[0] < 1e-4                                    # one solve has the digits of float32
assert errors[-1] < 1e-13                                         # refined, the answer has those of float64

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The lowest tone of a string held at both ends: the generalized eigenproblem K x = w M x of finite elements."""
import numpy as np
from mojolearn import fem
from mojolearn.sparse import linalg

mesh = fem.create_interval(32)
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
n = points.shape[0]
K = fem.assemble_matrix("stiffness", points, cells, degree=1)                 # the integral of u' v'
M = fem.assemble_matrix("mass", points, cells, degree=1)                      # the integral of u v: the same stored pattern


def table(matrix):
    """A csr matrix as a table, without its first and last unknown: the ends are held."""
    dense = np.zeros((n, n), np.float32)
    rows = np.repeat(np.arange(n), np.diff(np.asarray(matrix.indptr)))
    dense[rows, np.asarray(matrix.indices)] = np.asarray(matrix.data)
    return dense[1:-1, 1:-1]


start = (1.0 + np.linspace(0.0, 1.0, n - 2)).astype(np.float32).reshape(-1, 1)   # any vector that is not a mode
values, vectors = linalg.lobpcg(table(K), start, B=table(M), largest=False, tol=1e-6, maxiter=200)
lowest = float(np.asarray(values)[0])

print("lowest eigenvalue", round(lowest, 4), "pi^2", round(np.pi**2, 4))
assert np.array_equal(np.asarray(K.indices), np.asarray(M.indices))          # one pattern for every form of a mesh
assert abs(lowest - np.pi**2) < 0.05                                         # above pi^2 by about pi^4 h^2 / 12

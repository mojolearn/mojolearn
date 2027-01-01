# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Say how uncertain a finite element solution is, when the conductivity is known only within limits, from seven solves."""
import numpy as np
from mojolearn import fem, ops, pce, stats

mesh = fem.create_interval(16)                                                # a rod from 0 to 1, its ends held at 0
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
n = points.shape[0]


def solve(conductivity):
    """The solution u at the vertices of -(k u')' = 1 for one conductivity k."""
    with ops.Session(record=False) as s:
        p, c = s.tensor(points), s.ids(cells)
        A = s.fem.assemble_matrix("stiffness", p, c, coefficient=s.tensor(np.float32([conductivity])))
        held = s.fem.dirichlet_bc(ops.SparseTensor(A.data, A.indices, A.indptr, (n, n)), s.fem.assemble_vector("source", p, c),
                                  s.ids(np.array([0, n - 1], np.int32)))
        return s.numpy(s.sparse.linalg.multigrid_solve(b=held.b, A=ops.SparseTensor(held.data, A.indices, A.indptr, (n, n)), tol=1e-7).x)


law = stats.Uniform(a=1, b=3)
nodes, weights = pce.generate_quadrature(6, law, rule="gaussian")             # seven conductivities
solves = np.stack([solve(k) for k in np.asarray(nodes).ravel()])              # a row a solve, a column a vertex
surrogate = pce.fit_quadrature(pce.generate_expansion(6, law), nodes, weights, solves)
mean, deviation = np.asarray(surrogate.E()), np.asarray(surrogate.Std())       # under the law it was fitted under

middle = n // 2
print("middle of the rod:", round(float(mean[middle]), 5), "+-", round(float(deviation[middle]), 5))
# by hand: u = x (1 - x) / (2 k), and for k uniform from 1 to 3 the mean of 1 / k is log(3) / 2, that of 1 / k^2 is 1 / 3
x = points.ravel()
shape = x * (1 - x) / 2
assert mean.shape == (n,)
assert np.abs(mean - shape * np.log(3) / 2).max() < 1e-5
assert np.abs(deviation - shape * np.sqrt(1 / 3 - np.log(3) ** 2 / 4)).max() < 1e-4

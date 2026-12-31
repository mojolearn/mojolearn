# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A plate clamped at its left side and pulled down by its weight: linear elasticity by finite elements."""
import numpy as np
from mojolearn import fem, ops

mesh = fem.create_rectangle([[0.0, 0.0], [2.0, 1.0]], [16, 8], "quadrilateral")
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
facets, tags = np.asarray(mesh.facets), np.asarray(mesh.facet_tags)           # tag 1 is the side x = 0
n = 2 * points.shape[0]                                                       # two unknowns a vertex: (node, coordinate)
weight = np.array([0.0, -0.01], np.float32)                                   # the force a unit of area

with ops.Session(record=False) as s:
    p, c = s.tensor(points), s.ids(cells)
    A = s.fem.assemble_matrix("elasticity", p, c, coefficient=s.tensor(np.float32([1.0])), lmbda=s.tensor(np.float32([1.5])))
    b = s.fem.assemble_vector("source", p, c, block_size=2, coefficient=s.tensor(weight))
    clamped = s.fem.locate_dofs(p, c, s.ids(facets), s.ids(tags), 1, block_size=2)
    held = s.fem.dirichlet_bc(ops.SparseTensor(A.data, A.indices, A.indptr, (n, n)), b, clamped)
    system = ops.SparseTensor(held.data, A.indices, A.indptr, (n, n))
    solved = s.sparse.linalg.multigrid_solve(b=held.b, A=system, tol=1e-6, accel="cg", maxiter=400)
    u, info = s.numpy(solved.x).reshape(-1, 2), int(s.numpy(solved.info))
    data, columns, starts, right = (s.numpy(v) for v in (held.data, A.indices, A.indptr, held.b))

rows = np.repeat(np.arange(n), np.diff(starts))                               # the residual, by the stored entries
residual = np.zeros(n)
np.add.at(residual, rows, data.astype(np.float64) * u.reshape(-1)[columns])
residual = float(np.linalg.norm(residual - right) / np.linalg.norm(right))
tip = u[np.argmax(points[:, 0] + points[:, 1])]                               # the corner (2, 1)
print("info", info, "residual", residual, "the far corner moves by", np.round(tip, 4).tolist())
assert info == 0
assert residual < 1e-4
assert tip[1] < 0 and np.abs(u[points[:, 0] == 0.0]).max() < 1e-6             # down at the tip, nothing at the clamp

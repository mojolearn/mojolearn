# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve Poisson's equation on a square by finite elements, with multigrid as the preconditioner of conjugate gradients."""
import numpy as np
from mojolearn import fem, ops

side = 24
mesh = fem.create_rectangle([[0.0, 0.0], [1.0, 1.0]], [side, side])          # triangles; the boundary's edges are its facets
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
x, y = points[:, 0], points[:, 1]
exact = np.sin(np.pi * x) * np.sin(np.pi * y)                                 # -laplacian(u) = 2 pi^2 u, u = 0 on the boundary
source = (2.0 * np.pi**2 * exact).astype(np.float32)                          # the source at the vertices

with ops.Session(record=False) as s:
    p, c = s.tensor(points), s.ids(cells)
    A = s.fem.assemble_matrix("stiffness", p, c)                              # csr, assembled on the device
    b = s.fem.assemble_vector("source", p, c, coefficient=s.tensor(source))
    dofs = s.fem.locate_dofs(p, c, s.ids(np.asarray(mesh.facets)))            # every unknown on the boundary
    n = points.shape[0]
    held = s.fem.dirichlet_bc(ops.SparseTensor(A.data, A.indices, A.indptr, (n, n)), b, dofs)   # held at 0
    system = ops.SparseTensor(held.data, A.indices, A.indptr, (n, n))         # the pattern is A's own
    solved = s.sparse.linalg.multigrid_solve(b=held.b, A=system, tol=1e-6, accel="cg")
    u, info = s.numpy(solved.x), int(s.numpy(solved.info))

error = float(np.abs(u - exact).max())
print("unknowns", n, "info", info, "largest error", round(error, 5))
assert info == 0
assert error < 0.01                                                          # h = 1/24: the error is of the order h^2

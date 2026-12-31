# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Differentiate a finite element solution in the conductivity of every cell, the held values and the mesh's points."""
import numpy as np
from mojolearn import fem, ops

mesh = fem.create_interval(8)
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
n = points.shape[0]
conductivity = np.linspace(1.0, 3.0, 8).astype(np.float32)                    # one number a cell
ends = np.array([0, n - 1], np.int32)                                         # held at 0 and at 1
middle = np.zeros(n, np.float32)
middle[n // 2] = 1.0                                                          # the reading: the value at the middle vertex


def reading(values, session, want):
    """The middle value for these conductivities; with `want`, its gradients too."""
    p, k = session.tensor(points, requires_grad=want), session.tensor(values, requires_grad=want)
    held_at = session.tensor(np.float32([0.0, 1.0]), requires_grad=want)
    A = session.fem.assemble_matrix("stiffness", p, session.ids(cells), coefficient=k)
    held = session.fem.dirichlet_bc(ops.SparseTensor(A.data, A.indices, A.indptr, (n, n)), session.tensor(np.zeros(n, np.float32)),
                                    session.ids(ends), held_at)
    solved = session.sparse.linalg.multigrid_solve(b=held.b, A=ops.SparseTensor(held.data, A.indices, A.indptr, (n, n)), tol=1e-9)
    value = session.sum(session.mul(solved.x, session.tensor(middle)))
    if not want:
        return float(session.scalar(value))
    session.backward(value)                                                   # the adjoint: one more solve
    return float(session.scalar(value)), session.grad(k), session.grad(p), session.grad(held_at)


with ops.Session(record=True) as s:
    value, in_cells, in_points, in_ends = reading(conductivity, s, True)

# by hand: cells in a row are resistances h / k in series, and the middle value is the share of the first four of them
resistance = 0.125 / conductivity.astype(np.float64)
expected = resistance[:4].sum() / resistance.sum()
by_hand = np.where(np.arange(8) < 4, -(1.0 - expected), expected) * resistance / conductivity / resistance.sum()
print("middle value", round(value, 5), "by hand", round(expected, 5), "gradient in the cells", np.round(in_cells, 4).tolist())
assert abs(value - expected) < 1e-4
assert np.abs(in_cells - by_hand).max() < 1e-3
assert abs(float(np.sum(in_points))) < 1e-3                                  # moving every point alike changes nothing
assert abs(float(in_ends.sum()) - 1.0) < 1e-3                                # raising both ends by 1 raises the middle by 1

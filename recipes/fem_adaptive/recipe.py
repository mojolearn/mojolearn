# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a nonlinear equation by finite elements on a mesh that is refined where the error estimate says."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import fem, ops

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "form")
    with ops.Session(record=False) as s:                                      # -laplacian(u) + u^3 = f, as [f0, f1]: u^3 - f and grad u
        x, u, g = s.full([1, 2], 1.0), s.full([1, 1], 1.0), s.full([1, 2], 1.0)
        across = s.sin(s.scale(s.matmul(x, s.tensor(np.float32([[1], [0]]))), np.pi))
        along = s.sin(s.scale(s.matmul(x, s.tensor(np.float32([[0], [1]]))), np.pi))
        exact = s.mul(across, along)                                          # the solution sin(pi x) sin(pi y) that f is made for
        cube = s.mul(u, s.mul(u, u))
        f = s.add(s.scale(exact, 2.0 * np.pi**2), s.mul(exact, s.mul(exact, exact)))
        value = s.matmul(s.sub(cube, f), s.tensor(np.float32([[1, 0, 0]])))
        slope = s.matmul(g, s.tensor(np.float32([[0, 1, 0], [0, 0, 1]])))
        s.capture(inputs=[x, u, g], outputs=[s.add(value, slope)]).save(path)
    form = ml.optimize.UserObjective(path)

    mesh = fem.create_rectangle([[0.0, 0.0], [1.0, 1.0]], [6, 6])
    totals = []
    for step in range(5):
        dofs = fem.locate_dofs(mesh.points, mesh.cells, mesh.facets)          # held at 0
        found = fem.solve(form, mesh.points, mesh.cells, dofs, quadrature_degree=4)
        assert found.success
        eta, total = fem.estimate_error(form, found.u, mesh.points, mesh.cells, quadrature_degree=4)
        points = np.asarray(mesh.points)
        error = float(np.abs(np.asarray(found.u) - np.sin(np.pi * points[:, 0]) * np.sin(np.pi * points[:, 1])).max())
        totals.append(float(total))
        print("vertices", len(points), "Newton steps", int(found.nit), "estimate", round(totals[-1], 4), "largest error", round(error, 5))
        if step < 4:
            marked = fem.mark_cells(eta, 0.7)
            mesh = fem.refine(mesh.points, mesh.cells, mesh.facets, mesh.facet_tags, marked=marked)

assert totals[-1] < 0.5 * totals[0]
assert error < 0.02

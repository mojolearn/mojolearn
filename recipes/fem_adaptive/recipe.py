# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a nonlinear equation by finite elements on a mesh that is refined where the error estimate says, and differentiate through the refinement."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import fem, ops

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "form")
    with ops.Session(record=False) as s:                                      # -laplacian(u) + u^3 = a f, as [f0, f1]: u^3 - a f and grad u
        x, u, g, a = s.full([1, 2], 1.0), s.full([1, 1], 1.0), s.full([1, 2], 1.0), s.full([1, 1], 1.0)
        across = s.sin(s.scale(s.matmul(x, s.tensor(np.float32([[1], [0]]))), np.pi))
        along = s.sin(s.scale(s.matmul(x, s.tensor(np.float32([[0], [1]]))), np.pi))
        exact = s.mul(across, along)                                          # the solution sin(pi x) sin(pi y) that f is made for, with a = 1
        cube = s.mul(u, s.mul(u, u))
        f = s.add(s.scale(exact, 2.0 * np.pi**2), s.mul(exact, s.mul(exact, exact)))
        value = s.matmul(s.sub(cube, s.mul(a, f)), s.tensor(np.float32([[1, 0, 0]])))
        slope = s.matmul(g, s.tensor(np.float32([[0, 1, 0], [0, 0, 1]])))
        s.capture(inputs=[x, u, g, a], outputs=[s.add(value, slope)]).save(path)
    form = ml.optimize.UserObjective(path)
    settings = {"quadrature_degree": 4}

    first = mesh = fem.create_rectangle([[0.0, 0.0], [1.0, 1.0]], [6, 6])
    totals = []
    for step in range(5):
        dofs = fem.locate_dofs(mesh.points, mesh.cells, mesh.facets)          # held at 0
        found = fem.solve(form, mesh.points, mesh.cells, dofs, args=[1.0], **settings)
        assert found.success
        eta, total = fem.estimate_error(form, found.u, mesh.points, mesh.cells, args=[1.0], **settings)
        points = np.asarray(mesh.points)
        error = float(np.abs(np.asarray(found.u) - np.sin(np.pi * points[:, 0]) * np.sin(np.pi * points[:, 1])).max())
        totals.append(float(total))
        print("vertices", len(points), "Newton steps", int(found.nit), "estimate", round(totals[-1], 4), "largest error", round(error, 5))
        if step < 4:
            marked = fem.mark_cells(eta, 0.7)
            mesh = fem.refine(mesh.points, mesh.cells, mesh.facets, mesh.facet_tags, marked=marked)

    def integral(session, amount, marks, want):
        """The integral of u for a = amount after two adaptive passes from the first mesh. `marks`: the cells to cut in each, chosen here where None."""
        p = session.tensor(np.asarray(first.points), requires_grad=want)
        a = session.tensor(np.float32([amount]), requires_grad=want)
        c, edges, tags = (session.ids(np.asarray(part)) for part in (first.cells, first.facets, first.facet_tags))
        chosen = []
        for step in range(3):
            u = session.fem.solve(form, p, c, session.fem.locate_dofs(p, c, edges), args=a, **settings).u
            if step == 2:
                break
            if marks is None:
                eta, _ = session.fem.estimate_error(form, u, p, c, args=a, **settings)
                marked, margin = session.fem.mark_cells(eta, 0.7, return_margin=True)
                print("how far the choice is from another:", np.round(np.asarray(session.numpy(margin), np.float64), 5).tolist())
                chosen.append(session.numpy(marked))
            else:
                marked = session.ids(marks[step])
            finer = session.fem.refine(p, c, edges, tags, marked=marked)
            p, c, edges, tags = finer.points, finer.cells, finer.facets, finer.facet_tags  # (p moves with the ends of the edges halved)
        value = session.sum(session.mul(u, session.fem.assemble_vector("source", p, c)))
        return value, a, chosen

    with ops.Session(record=True) as s:                                       # the gradient with the marked cells held
        value, a, marks = integral(s, 1.0, None, True)
        s.backward(value)
        in_amount = float(np.asarray(s.grad(a))[0])
    with ops.Session(record=False) as s:                                      # beside it, two computations on the same cells
        above, below = (float(s.scalar(integral(s, amount, marks, False)[0])) for amount in (1.05, 0.95))
    print("gradient of the integral in a", round(in_amount, 5), "by differences", round((above - below) / 0.1, 5))

assert totals[-1] < 0.5 * totals[0]
assert error < 0.02
assert abs(in_amount - (above - below) / 0.1) < 1e-2 * abs(in_amount)

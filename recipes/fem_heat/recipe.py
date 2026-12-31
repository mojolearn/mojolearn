# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The heat equation on a rod by finite elements in space and the library's stiff stepper in time."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import fem

cells_n = 16
mesh = fem.create_interval(cells_n)                                           # the rod from 0 to 1
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
n = points.shape[0]
K = fem.assemble_matrix("stiffness", points, cells)                           # the integral of u' v'
lumped = np.asarray(fem.assemble_vector("source", points, cells))             # the integral of each function: the lumped mass

dense = np.zeros((n, n), np.float32)                                          # 17 unknowns: the matrix as a table
rows = np.repeat(np.arange(n), np.diff(np.asarray(K.indptr)))
dense[rows, np.asarray(K.indices)] = np.asarray(K.data)
inner = slice(1, n - 1)                                                       # the ends are held at 0
rate = (-dense[inner, inner] / lumped[inner, None]).astype(np.float32)       # u' = -M^-1 K u

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "heat.program")
    with ml.ops.Session(record=False) as c:                                   # the right-hand side takes t and u
        t, u = c.full([1], 0.0), c.full([n - 2, 1], 0.0)
        c.capture(inputs=[t, u], outputs=[c.matmul(c.tensor(rate), u)]).save(path)
    start = np.sin(np.pi * points[inner, 0]).astype(np.float32)
    solution = ml.integrate.solve_ivp(ml.optimize.UserObjective(path), (0.0, 0.05), start, method="BDF", t_eval=[0.05],
                                      rtol=1e-5, atol=1e-7)

end = np.asarray(solution.y)[:, -1]
exact = np.exp(-np.pi**2 * 0.05) * np.sin(np.pi * points[inner, 0])           # the first mode decays at the rate pi^2
error = float(np.abs(end - exact).max())
print("largest error at t = 0.05", round(error, 5))
assert error < 0.005

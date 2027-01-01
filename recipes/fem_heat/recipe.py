# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The heat equation on an insulated rod: sparse finite element matrices handed as they are to the stiff stepper."""
import numpy as np
import mojolearn as ml
from mojolearn import fem

cells_n = 200
mesh = fem.create_interval(cells_n)                                           # the rod from 0 to 1
points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
M = fem.assemble_matrix("mass", points, cells)                                # the integral of u v, sparse
L = fem.assemble_matrix("stiffness", points, cells, coefficient=[-1.0])       # the integral of -u' v': no heat leaves at the ends

start = np.cos(np.pi * points[:, 0]).astype(np.float32)
solution = ml.integrate.solve_ivp(None, (0.0, 0.05), start, method="BDF", t_eval=[0.05], rtol=1e-4, atol=1e-6,
                                  linear=L, mass=M)                           # M u' = L u, factored sparse

end = np.asarray(solution.y)[:, -1]
exact = np.exp(-np.pi**2 * 0.05) * np.cos(np.pi * points[:, 0])               # the first mode decays at the rate pi^2
error = float(np.abs(end - exact).max())
print("unknowns", points.shape[0], "largest error at t = 0.05", round(error, 5))
assert error < 0.005

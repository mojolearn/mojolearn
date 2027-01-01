# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A travelling front of u_t = u_xx + u - u^3: the diffusion a sparse matrix, the reaction a program, by three stiff methods."""
import os
import tempfile

import numpy as np
import mojolearn as ml

h, n = 0.1, 401
x = -15.0 + h * np.arange(n)                                                  # the line from -15 to 25
main, right, left = np.full(n, -2.0 / h**2), np.full(n - 1, 1.0 / h**2), np.full(n - 1, 1.0 / h**2)
right[0] = left[-1] = 2.0 / h**2                                              # no flux through the ends
L = ml.sparse.diags([left, main, right], [-1, 0, 1], shape=(n, n), format="csr")


def front(t):                                                                 # the exact solution: its speed is 3 / sqrt(2)
    return 0.5 - 0.5 * np.tanh((x - 3.0 * t / np.sqrt(2.0)) / (2.0 * np.sqrt(2.0)))


with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "reaction.program")
    with ml.ops.Session(record=False) as s:                                   # u - u^3, a point at a time
        t, u = s.full([1], 0.0), s.full([n, 1], 0.0)
        cube = s.mul(u, s.mul(u, u))
        s.capture(inputs=[t, u], outputs=[s.add(u, s.scale(cube, -1.0))]).save(path)
    reaction = ml.optimize.UserObjective(path)
    for method, how in (("BDF", {"linear_solver": "gmres", "preconditioner": "ilu"}),   # both parts implicit, matrix-free
                        ("ARK324L2SA", {"linear_solver": "sparse"}),                    # the diffusion implicit, the reaction explicit
                        ("ETDRK4", {})):                                                # the diffusion solved exactly
        solution = ml.integrate.solve_ivp(reaction, (0.0, 4.0), front(0.0).astype(np.float32), method=method, t_eval=[4.0],
                                          rtol=1e-4, atol=1e-6, linear=L, **how)
        error = float(np.abs(np.asarray(solution.y)[:, -1] - front(4.0)).max())
        print(method, "largest error at t = 4", round(error, 4))
        assert error < 0.02

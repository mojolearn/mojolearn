# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""u_t = D (u_xx + u_yy) - u_x - u_y / 2 on a periodic square, stated as a program over derivatives and integrated by implicit steps whose
matrices are sparse. A wave sin(2 pi x) sin(2 pi y) moves with the flow and fades as exp(-8 pi^2 D t)."""
import os
import tempfile

import numpy as np
import mojolearn as ml

n, spread, end = 32, 0.01, 0.5
side = np.arange(n) / n                                      # a periodic axis ends one step behind its last node
x, y = np.meshgrid(side, side, indexing="ij")
wave = lambda t: np.exp(-8 * np.pi ** 2 * spread * t) * np.sin(2 * np.pi * (x - t)) * np.sin(2 * np.pi * (y - t / 2))

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "rate.program")
    with ml.ops.Session(record=False) as s:                  # the time, then each of terms at all the nodes
        t, u_x, u_y, curve = s.full([1], 0.0), s.full([n * n], 0.0), s.full([n * n], 0.0), s.full([n * n], 0.0)
        carried = s.add(u_x, s.scale(u_y, 0.5))
        s.capture([t, u_x, u_y, curve], [s.sub(s.scale(curve, spread), carried)]).save(path)
    # the flow comes from the low side of both axes, so its derivatives are taken from there: 'u_x-' and 'u_y-'
    equation = dict(program=ml.optimize.UserObjective(path), terms=["u_x-", "u_y-", "laplacian"], boundary=["periodic"], scheme="upwind3")
    system = ml.optimize.UserObjective(ml.pde.method_of_lines(side, side, **equation))
    places = ml.pde.method_of_lines_sparsity(side, side, **equation)
    solution = ml.integrate.solve_ivp(system, (0.0, end), wave(0.0).ravel().astype(np.float32), method="BDF", t_eval=[end],
                                      jac_sparsity=places, rtol=2e-5, atol=1e-6)

field = np.asarray(solution.y)[:, -1].reshape(n, n)          # the state is the field in the order of an array (x, y)
error = float(np.abs(field - wave(end)).max())
print("unknowns", n * n, "entries of the Jacobian", int(np.asarray(places.nnz)), "largest error", round(error, 5))
assert error < 0.02

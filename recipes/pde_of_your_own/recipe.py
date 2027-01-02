# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""State a partial differential equation as a program over derivatives and give it to the stiff solver: the heat equation, which
pde.heat also solves, and the front of Fisher's equation u_t = u_xx + u (1 - u)."""
import os
import tempfile

import numpy as np
import mojolearn as ml


def saved(folder, name, nodes, rate):
    """The program c(t, u, u_xx) of a rate at every node."""
    path = os.path.join(folder, name)
    with ml.ops.Session(record=False) as c:
        t, u, u_xx = c.full([1], 0.0), c.full([nodes], 0.0), c.full([nodes], 0.0)
        c.capture(inputs=[t, u, u_xx], outputs=[rate(c, u, u_xx)]).save(path)
    return ml.optimize.UserObjective(path)


with tempfile.TemporaryDirectory() as folder:
    # the heat equation on a ring: the same three-point differences as pde.heat, the steps chosen by the solver
    x = np.arange(32) / 32
    start = np.sin(2 * np.pi * x).astype(np.float32)
    heat = saved(folder, "heat.program", 32, lambda c, u, u_xx: c.mul(u_xx, c.full([1], 0.1)))
    lines = os.path.join(folder, "heat_lines.program")
    ml.pde.method_of_lines(x, program=heat, terms=["u", "u_xx"], path=lines)
    y = ml.integrate.solve_ivp(ml.optimize.UserObjective(lines), (0.0, 0.2), start, t_eval=[0.2], rtol=1e-5, atol=1e-7).y
    stepped = ml.pde.heat(start, diffusivity=0.1, dt=0.001, steps=200, dx=1 / 32)
    apart = float(np.abs(np.asarray(y)[:, -1] - np.asarray(stepped)).max())

    # Fisher's equation to fourth order, closed at both ends, by implicit steps that know where the Jacobian is not 0
    x = np.linspace(-20.0, 40.0, 121)
    front = lambda t: (1 + np.exp((x - 5 * t / np.sqrt(6)) / np.sqrt(6))) ** -2.0      # a front that moves at the speed 5 / sqrt(6)
    growth = saved(folder, "fisher.program", 121, lambda c, u, u_xx: c.add(u_xx, c.mul(u, c.sub(c.full([1], 1.0), u))))
    lines = os.path.join(folder, "fisher_lines.program")
    equation = dict(program=growth, terms=["u", "u_xx"], boundary=["neumann"], order=4)
    ml.pde.method_of_lines(x, path=lines, **equation)
    places = ml.pde.method_of_lines_sparsity(x, **equation)
    solution = ml.integrate.solve_ivp(ml.optimize.UserObjective(lines), (0.0, 10.0), front(0).astype(np.float32), method="BDF",
                                      t_eval=[10.0], jac_sparsity=places, rtol=1e-5, atol=1e-6)
    error = float(np.abs(np.asarray(solution.y)[:, -1] - front(10.0)).max())

print("heat: solve_ivp and pde.heat apart by", round(apart, 5))
print("front at t = 10: largest error", round(error, 5))
assert apart < 0.002 and error < 0.01

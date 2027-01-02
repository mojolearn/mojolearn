# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Write a function of your own for a solver: the library never calls back into Python, so the function is computed once on tensors of
its arguments' shapes, captured, saved, and handed over by its path. Here the right-hand side of x'' = -k x - c x'."""
import os
import tempfile

import numpy as np
import mojolearn as ml

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "spring.program")
    with ml.ops.Session(record=False) as s:
        # one tensor for each argument, in the order the solver asks (the time, the state, the numbers of args); their values do not matter
        t, y, args = s.full([1], 0.0), s.full([2], 1.0), s.full([2], 1.0)
        place, speed = y[0:1], y[1:2]                        # a slice keeps its axis, (1,); y[0] would drop it
        stiffness, drag = args[0:1], args[1:2]
        push = -(stiffness * place) - drag * speed           # tensors alone: a Python number in * or + would make a row, (1, 1)
        slopes = s.cat([speed, push], 0)                     # (2,), as the state; cat joins tensors of one count of axes
        s.capture([t, y, args], [slopes]).save(path)         # t is an argument too, though nothing reads it
    spring = ml.optimize.UserObjective(path)

    times = np.array([0.5, 1.0, 2.0, 4.0])
    solution = ml.integrate.solve_ivp(spring, (0, 4), [1.0, 0.0], t_eval=times, args=[1.0, 2.0], rtol=2e-5, atol=1e-7)

exact = (1 + times) * np.exp(-times)                         # k = 1 and c = 2: critically damped
error = float(np.abs(np.asarray(solution.y)[0] - exact).max())
print("largest error", error)
assert error < 1e-4

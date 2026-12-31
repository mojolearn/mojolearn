# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve Robertson's stiff reaction of three species, whose amounts always add up to one."""
import os
import tempfile

import numpy as np
import mojolearn as ml

mass = np.diag([1.0, 1.0, 0.0])                              # the third equation is algebraic: y1 + y2 + y3 = 1


def matrix(rows):
    return np.array(rows, dtype=np.float32)


with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "robertson.program")
    with ml.ops.Session(record=False) as c:                  # takes t and y (three values); answers mass @ y'
        t, y = c.full([1], 1.0), c.full([1, 3], 1.0)
        y2 = c.matmul(y, c.tensor(matrix([[0], [1], [0]])))
        y3 = c.matmul(y, c.tensor(matrix([[0], [0], [1]])))
        linear = c.matmul(y, c.tensor(matrix([[-0.04, 0.04, 1], [0, 0, 1], [0, 0, 1]])))
        fast = c.mul(c.mul(y2, y3), c.tensor(matrix([[1e4, -1e4, 0]])))
        faster = c.mul(c.mul(y2, y2), c.tensor(matrix([[0, -3e7, 0]])))
        total = c.sub(c.add(c.add(linear, fast), faster), c.tensor(matrix([[0, 0, 1]])))
        c.capture(inputs=[t, y], outputs=[total]).save(path)
    solution = ml.dae.solve_dae(ml.optimize.UserObjective(path), (0, 40), [1.0, 0.0, 0.0], method="BDF", mass=mass,
                                t_eval=[0.4, 40.0], rtol=1e-4, atol=1e-7)

y = np.asarray(solution.y)                                   # a row a species, a column a time
print("at 0.4", y[:, 0].tolist(), "at 40", y[:, 1].tolist())
assert solution.success
assert np.abs(y.sum(axis=0) - 1).max() < 1e-4
assert np.abs(y[0] - [0.98517, 0.71583]).max() < 0.005       # the published values of this test problem
assert np.abs(y[2] - [0.014794, 0.28416]).max() < 0.005

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a differential-algebraic system, y1' = -k y1 with y1 + y2 = 1, and learn its rate k."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = np.array([0.5, 1.0, 2.0])
mass = [[1.0, 0.0], [0.0, 0.0]]                              # the row of zeros is the algebraic equation
TRUE = 1.2

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "reaction.program")
    with ml.ops.Session(record=False) as c:                  # takes t, y (two values) and k; answers mass @ y'
        t, y, k = c.full([1], 1.0), c.full([1, 2], 1.0), c.full([1], 1.0)
        decay = c.matmul(y, c.tensor(np.array([[-1.0, 0.0], [0.0, 0.0]], np.float32)))      # (-y1, 0)
        total = c.matmul(y, c.tensor(np.array([[0.0, 1.0], [0.0, 1.0]], np.float32)))       # (0, y1 + y2)
        balance = c.sub(total, c.tensor(np.array([[0.0, 1.0]], np.float32)))
        c.capture(inputs=[t, y, k], outputs=[c.add(c.mul(k, decay), balance)]).save(path)
    reaction = ml.optimize.UserObjective(path)
    solved = np.asarray(ml.dae.solve_dae(reaction, (0, 2), [1.0, 0.5], mass=mass, t_eval=times, args=[TRUE]).y)
    exact = np.stack([np.exp(-TRUE * times), 1 - np.exp(-TRUE * times)])

    with ml.ops.Session(record=True) as s:
        y0, target = s.tensor(np.array([1.0, 0.5], np.float32)), s.tensor(solved)
        rate = s.tensor(np.array([0.5], np.float32), requires_grad=True)
        adam = s.optimizer("adam", lr=0.05)
        for step in range(150):
            solution = s.dae.solve_dae(reaction, (0, 2), y0, mass=mass, t_eval=times, args=rate)
            s.backward(s.mse_loss(solution.y, target))
            s.step(adam, [rate])
            s.reset()
        learned = float(s.numpy(rate)[0])

print("largest error of the solve", float(np.abs(solved - exact).max()), "rate", round(learned, 4), "true", TRUE)
assert np.abs(solved - exact).max() < 0.01                   # the guess 0.5 of y2 was made consistent first
assert abs(learned - TRUE) < 0.05

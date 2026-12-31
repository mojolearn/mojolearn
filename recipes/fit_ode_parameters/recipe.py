# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the rate and the capacity of logistic growth, y' = r y (1 - y / K), through the solver of the equation."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
TRUE = np.array([1.0, 3.0], np.float32)                      # r and K

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "growth.program")
    with ml.ops.Session(record=False) as c:                  # the right-hand side takes t, y, r and K
        t, y, r, k = (c.full([1], 1.0) for _ in range(4))
        rate = c.mul(c.mul(r, y), c.sub(c.full([1], 1.0), c.div(y, k)))
        c.capture(inputs=[t, y, r, k], outputs=[rate]).save(path)
    growth = ml.optimize.UserObjective(path)
    measured = np.asarray(ml.integrate.solve_ivp(growth, (0, 8), [0.2], t_eval=times, args=TRUE).y)

    with ml.ops.Session(record=True) as s:
        y0, target = s.tensor(np.array([0.2], np.float32)), s.tensor(measured)
        theta = s.tensor(np.array([0.5, 2.0], np.float32), requires_grad=True)
        adam = s.optimizer("adam", lr=0.05)
        for step in range(300):
            solution = s.integrate.solve_ivp(growth, (0, 8), y0, t_eval=times, args=theta)
            s.backward(s.mse_loss(solution.y, target))       # the exact derivative of the steps taken
            s.step(adam, [theta])
            s.reset()
        learned = s.numpy(theta)

print("rate and capacity", np.round(learned, 3).tolist(), "true", TRUE.tolist())
assert np.abs(learned - TRUE).max() < 0.05

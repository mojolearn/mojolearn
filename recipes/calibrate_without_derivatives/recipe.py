# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Find the rate and the capacity of logistic growth, y' = r y (1 - y / K), from a few measurements, by an ensemble of guesses: the
equation is solved for every member at once, and no derivative of it is taken."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
TRUE = np.array([1.0, 3.0], np.float32)                      # r and K

with tempfile.TemporaryDirectory() as folder:
    rate_path, model_path = os.path.join(folder, "growth.program"), os.path.join(folder, "model.program")
    with ml.ops.Session(record=False) as c:                  # the right-hand side takes t, y, r and K
        t, y, r, k = (c.full([1], 1.0) for _ in range(4))
        rate = c.mul(c.mul(r, y), c.sub(c.full([1], 1.0), c.div(y, k)))
        c.capture(inputs=[t, y, r, k], outputs=[rate]).save(rate_path)
    growth = ml.optimize.UserObjective(rate_path)
    with ml.ops.Session(record=False) as c:                  # the model: from (r, K) to y at the times, through the solver
        theta = c.full([2], 1.0)
        solution = c.integrate.solve_ivp(growth, (0, 8), c.full([1], 0.2), t_eval=times, args=theta)
        c.capture(inputs=[theta], outputs=[c.reshape(solution.y, [len(times)])]).save(model_path)
    measured = np.asarray(ml.integrate.solve_ivp(growth, (0, 8), [0.2], t_eval=times, args=TRUE).y).ravel()

    guesses = ml.stats.multivariate_normal.rvs([0.8, 2.5], [[0.04, 0.0], [0.0, 0.25]], size=32, random_state=0)
    found = ml.statespace.ensemble_kalman_inversion(ml.optimize.UserObjective(model_path), guesses, measured, np.full(len(times), 1e-4),
                                                    method="etkf", max_iter=100)

spread = np.std(found.ensemble, axis=0)
print("rate and capacity", np.round(found.x, 3).tolist(), "+-", np.round(spread, 3).tolist(), "after", int(found.nit), "iterations")
# By the equation's own sensitivities at these times the measurements fix r to 0.0036 and K to 0.0077 (one standard deviation), and what was
# known before pulls the answer 5e-5 off: 0.1 is more than ten deviations of either.
assert np.abs(found.x - TRUE).max() < 0.1

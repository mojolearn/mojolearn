# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Start a forecast from observations: 4D-Var finds the state of Lorenz's equations that a window of observations and an earlier guess agree on. The
model is an integration of the equations, and its adjoint is the solver's own."""
import os
import tempfile

import numpy as np
import mojolearn as ml

STEP, STEPS = 0.1, 6
truth0 = np.array([1.0, 3.0, 20.0], np.float32)
guess = truth0 + np.array([1.0, -1.0, 1.0], np.float32)      # what was known: off by 1 in every number
linear = np.array([[-10.0, 28.0, 0.0], [10.0, -1.0, 0.0], [0.0, 0.0, -8.0 / 3.0]], np.float32)

with tempfile.TemporaryDirectory() as folder:
    rate_path, step_path, see_path = (os.path.join(folder, name + ".program") for name in ("rate", "step", "see"))
    with ml.ops.Session(record=False) as c:                  # the right-hand side takes t and y = (x, y, z)
        t, y = c.full([1], 0.0), c.full([1, 3], 1.0)
        x = c.matmul(y, c.tensor(np.array([[1.0], [0.0], [0.0]], np.float32)))
        turned = c.matmul(y, c.tensor(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], np.float32)))
        c.capture(inputs=[t, y], outputs=[c.add(c.matmul(y, c.tensor(linear)), c.mul(x, turned))]).save(rate_path)
    rate = ml.optimize.UserObjective(rate_path)
    with ml.ops.Session(record=False) as c:                  # the model: the state a step later, and what is observed of a state
        state = c.full([3], 1.0)
        later = c.integrate.solve_ivp(rate, (0, STEP), state, t_eval=[STEP], rtol=2e-5, atol=1e-6)
        c.capture(inputs=[state], outputs=[c.reshape(later.y, [3])]).save(step_path)
        c.capture(inputs=[state], outputs=[c.scale(state, 1.0)]).save(see_path)
    times = [STEP * k for k in range(STEPS)]
    seen = np.asarray(ml.integrate.solve_ivp(rate, (0, times[-1]), truth0, t_eval=times, rtol=2e-5, atol=1e-6).y).T

    found = ml.statespace.four_d_var(
        seen, guess, ml.optimize.UserObjective(see_path), np.full(3, 0.01), np.ones(3), ml.optimize.UserObjective(step_path))

print("first state", np.round(found.x, 3).tolist(), "true", truth0.tolist(), "guessed", guess.tolist())
print("cost", round(float(found.cost), 3), "in", int(found.nit), "steps and", int(found.inner_nit), "runs of the adjoint model")
# The state is observed itself at the first step with the variance 0.01 and was guessed with the variance 1: of the guess's error 1.73 at most
# 0.01 / 1.01 is left, 0.017, and less by what the later steps add.
assert np.linalg.norm(found.x - truth0) < 0.05

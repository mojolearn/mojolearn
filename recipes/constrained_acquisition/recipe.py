# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit a Gaussian process, find its best point under a linear constraint, and ask how that value moves with each observation."""
import os
import tempfile

import numpy as np
import mojolearn as ml

grid = np.linspace(0.0, 1.0, 5, dtype=np.float32)
X = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)          # 25 points of the unit square
Y = -((X - 0.8) ** 2).sum(axis=1, keepdims=True)                                     # largest at (0.8, 0.8)

with tempfile.TemporaryDirectory() as folder, ml.ops.Session(record=True) as s:
    outcomes = s.tensor(Y, requires_grad=True)
    model = s.bayesopt.single_task_gp(s.tensor(X), outcomes)
    mean = s.bayesopt.posterior_mean(model)                       # the acquisition function; expected improvement goes here as well

    # a solver takes the function as a saved program of x: here the mean there, negated to be minimized
    path = os.path.join(folder, "mean.program")
    held = s.numpy(mean)
    with ml.ops.Session(record=False) as c:
        x = c.tensor(np.zeros(2, np.float32))
        value = c.bayesopt.acqf_value(held, c.reshape(x, [1, 2]))
        c.capture(inputs=[x], outputs=[c.scale(c.sum(value), -1.0)]).save(path)
    budget = ml.optimize.LinearConstraint([[1.0, 1.0]], -np.inf, 1.0)                # x0 + x1 is at most 1
    found = ml.optimize.minimize(ml.optimize.UserObjective(path), np.float32([0.2, 0.3]), method="SLSQP", constraints=budget)
    best = np.asarray(found.x, np.float32)

    s.backward(s.sum(s.bayesopt.acqf_value(mean, s.tensor(best[None, :]))))
    moves = s.grad(outcomes).ravel()

print("point", np.round(best, 3).tolist(), "mean there", round(-float(found.fun), 4), "sum of the slopes", round(float(moves.sum()), 4))
# by symmetry the nearest allowed point to (0.8, 0.8) is the middle of the line x0 + x1 = 1
assert best.sum() <= 1 + 1e-4 and np.abs(best - 0.5).max() < 0.05
# outcomes all larger by c make the mean larger by c everywhere, so its slopes in the outcomes sum to 1
assert abs(float(moves.sum()) - 1) < 0.02

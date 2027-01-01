# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a decay, u' + c u = 0, with a PINN, find the unknown c from a few measurements of u, and bound the error by the residual."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = np.linspace(0, 1, 9, dtype=np.float32).reshape(-1, 1)
measured = np.exp(-2 * times)                                     # u(t) = exp(-2 t): c is 2

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "decay.program")
    with ml.ops.Session(record=False) as s:                       # the equation: of t, u, u' and c
        t, u, ut = (s.full([2, 1], 0.0) for _ in range(3))
        c = s.full([1, 1], 1.0)
        s.capture(inputs=[t, u, ut, c], outputs=[s.add(ut, s.mul(c, u))]).save(path)
    model = ml.neuralops.PINN(
        [1, 16, 16, 1], ml.optimize.UserObjective(path), lower=[0.0], upper=[1.0], derivatives=[[0]], coefficients=[1.0],
        n_collocation=64, batch_size=48, refine_every=500, refine_count=8, condition_weight=10.0, epochs=2000, learning_rate=3e-3,
        random_state=0)
    model.fit(times, measured)
    line = np.linspace(0, 1, 1001, dtype=np.float32).reshape(-1, 1)
    residual = np.asarray(model.pde_residual(line))
    solved = np.asarray(model.predict(line))

learned = float(np.asarray(model.coefficients_)[0])
# What the network answers obeys u' + c u = r with r the residual, so it lies within the integral of |r| of the equation's own solution
# from its first value (times exp(-c) where c is below 0). The integral is read at 1001 points, and allowed a twentieth for what lies between.
exact = solved[0] * np.exp(-learned * line)
error = float(np.max(np.abs(solved - exact)))
bound = 1.05 * float(np.mean(np.abs(residual))) * np.exp(max(-learned, 0.0)) + 1e-5
print("c", round(learned, 3), "of 2; largest distance from the solution for that c", error, "bound", bound)
print("loss", float(model.losses[0]), "->", float(model.losses[-1]), "points", len(model.collocation))
assert len(model.collocation) == 64 + 3 * 8                       # three refinements in two thousand epochs
assert error <= bound

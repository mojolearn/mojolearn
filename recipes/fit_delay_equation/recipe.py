# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a delay equation, y'(t) = -a y(t - 1) with y = 1 up to time 0, and learn its coefficient a."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = [0.5, 1.0, 1.5, 2.0]

with tempfile.TemporaryDirectory() as folder:
    slope_path, history_path = os.path.join(folder, "f.program"), os.path.join(folder, "history.program")
    with ml.ops.Session(record=False) as c:                  # f takes t, y(t), y(t - 1) and a
        t, y, delayed, a = (c.full([1], 1.0) for _ in range(4))
        c.capture(inputs=[t, y, delayed, a], outputs=[c.scale(c.mul(a, delayed), -1.0)]).save(slope_path)
        c.capture(inputs=[t], outputs=[c.add(c.scale(t, 0.0), c.full([1], 1.0))]).save(history_path)
    f, history = ml.optimize.UserObjective(slope_path), ml.optimize.UserObjective(history_path)
    solved = np.asarray(ml.dde.solve_dde(f, history, (0, 2), 1.0, t_eval=times, args=[1.0]).y)

    with ml.ops.Session(record=True) as s:
        target = s.tensor(solved)
        coefficient = s.tensor(np.array([0.4], np.float32), requires_grad=True)
        adam = s.optimizer("adam", lr=0.05)
        for step in range(150):
            solution = s.dde.solve_dde(f, history, (0, 2), 1.0, t_eval=times, args=coefficient)
            s.backward(s.mse_loss(solution.y, target))
            s.step(adam, [coefficient])
            s.reset()
        learned = float(s.numpy(coefficient)[0])

print("y at", times, np.round(solved, 4).tolist(), "coefficient", round(learned, 4))
# by hand: y = 1 - t up to time 1, then y = -(t - 1) + (t - 1)^2 / 2
assert np.abs(solved.ravel() - [0.5, 0.0, -0.375, -0.5]).max() < 1e-3
assert abs(learned - 1.0) < 0.05

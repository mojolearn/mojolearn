# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit a network u(x) to an equation and its two boundary values: u'' = -u, u(0) = 0, u(pi / 2) = 1, which is sin(x)."""
import os
import tempfile

import numpy as np
import mojolearn as ml

end = np.pi / 2
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "equation.program")
    with ml.ops.Session(record=False) as s:                  # the points, the network's values, then each of derivatives: a row a point
        x, u, u_xx = (s.full([4, 1], 1.0) for _ in range(3))
        s.capture([x, u, u_xx], [s.add(u_xx, u)]).save(path)  # what is 0 where the equation holds
    net = ml.neuralops.PINN([1, 24, 24, 1], ml.optimize.UserObjective(path), [0.0], [end], derivatives=[[0, 0]],
                            n_collocation=64, epochs=4000, learning_rate=3e-3, random_state=0)
    net.fit(np.array([[0.0], [end]]), np.array([0.0, 1.0]))  # the boundary's points and the values there
    points = np.linspace(0.0, end, 33)[:, None]
    answer = np.asarray(net.predict(points))[:, 0]
    left = np.abs(np.asarray(net.pde_residual(points))).max()

error = float(np.abs(answer - np.sin(points[:, 0])).max())
print("loss", float(net.losses[0]), "->", float(net.losses[-1]), "largest residual", float(left), "largest error", error)
assert error < 0.05

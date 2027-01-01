# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the operator that integrates a line with a DeepONet, from the equation G(a)'(x) = a(x) alone, and bound its error by the residual."""
import os
import tempfile

import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
functions = rng.uniform(-1, 1, (32, 2)).astype(np.float32)        # a line on [0, 1] by its first and its last value
points = np.array([[0.0]], np.float32)                            # the one condition: G(a)(0) = 0
zeros = np.zeros((32, 1), np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "integral.program")
    with ml.ops.Session(record=False) as s:                       # of the functions, the points, G and dG/dx
        a, x = s.full([2, 2], 0.0), s.full([3, 1], 0.0)
        g, gx = s.full([2, 3], 0.0), s.full([2, 3], 0.0)
        start = s.matmul(a, s.tensor(np.array([[1], [0]], np.float32)))
        rise = s.matmul(a, s.tensor(np.array([[-1], [1]], np.float32)))
        line = s.add(start, s.matmul(rise, s.transpose(x)))
        s.capture(inputs=[a, x, g, gx], outputs=[s.sub(gx, line)]).save(path)
    model = ml.neuralops.DeepONet(
        layer_sizes_branch=[2, 16, 16], layer_sizes_trunk=[1, 16, 16], residual=ml.optimize.UserObjective(path), lower=[0.0],
        upper=[1.0], derivatives=[[0]], n_collocation=32, sampler="sobol", epochs=2000, learning_rate=2e-3, random_state=0)
    model.fit(functions, points, zeros)
    new = rng.uniform(-1, 1, (20, 2)).astype(np.float32)          # functions it has not seen
    at = np.linspace(0, 1, 1001, dtype=np.float32).reshape(-1, 1)
    answer = np.asarray(model.predict(new, at))
    residual = np.asarray(model.pde_residual(new, at))

integral = new[:, :1] * at.T + (new[:, 1:] - new[:, :1]) * at.T ** 2 / 2
error = np.max(np.abs(answer - integral), axis=1)
# G' - a is the residual, so G misses the integral by what it is at 0 and the integral of the residual, a function each. That integral is
# read at 1001 points, and allowed a twentieth for what lies between them.
bound = np.abs(answer[:, 0]) + 1.05 * np.mean(np.abs(residual), axis=1) + 1e-5
print("largest error", float(error.max()), "largest bound", float(bound.max()), "largest integral", float(np.abs(integral).max()))
assert np.all(error <= bound)

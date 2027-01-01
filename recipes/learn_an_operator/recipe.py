# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the operator that integrates a function with a DeepONet, from the equation G(a)'(x) = a(x) alone, without solutions."""
import os
import tempfile

import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
sensors = np.linspace(0, 1, 17, dtype=np.float32)


def draw(count):
    """a(x) = p + q x, by its values at the sensors, and its integral from 0."""
    p, q = rng.uniform(-1, 1, (2, count, 1)).astype(np.float32)
    return p + q * sensors, lambda x: p * x.T + q * x.T ** 2 / 2


functions, _ = draw(64)
points = np.array([[0.0]], np.float32)                            # the one condition: G(a)(0) = 0
zeros = np.zeros((64, 1), np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "integral.program")
    with ml.ops.Session(record=False) as s:                       # of the functions, the points, G and dG/dx
        a, x = s.full([2, 17], 0.0), s.full([3, 1], 0.0)
        g, gx = s.full([2, 3], 0.0), s.full([2, 3], 0.0)
        first, last = (s.tensor(np.eye(17, dtype=np.float32)[:, [k]]) for k in (0, 16))
        start, end = s.matmul(a, first), s.matmul(a, last)        # a line between its first and its last value
        line = s.add(start, s.matmul(s.sub(end, start), s.transpose(x)))
        s.capture(inputs=[a, x, g, gx], outputs=[s.sub(gx, line)]).save(path)
    model = ml.neuralops.DeepONet(
        layer_sizes=[1, 32, 32], branch_sizes=[17, 32, 32], residual=ml.optimize.UserObjective(path), lower=[0.0], upper=[1.0],
        derivatives=[[0]], n_collocation=64, sampler="sobol", epochs=3000, learning_rate=2e-3, random_state=0)
    model.fit(functions, points, zeros)

new, integral = draw(20)                                          # functions it has not seen
at = np.linspace(0, 1, 11, dtype=np.float32).reshape(-1, 1)
truth = integral(at)
error = float(np.sqrt(np.mean((np.asarray(model.predict(new, at)) - truth) ** 2)))
size = float(np.sqrt(np.mean(truth ** 2)))
print("error of the integrals", round(error, 4), "their size", round(size, 4))
assert error < 0.15 * size

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Write a root find for one starting point, and map it over a thousand."""
import os
import tempfile

import numpy as np
import mojolearn as ml

starts = np.random.default_rng(0).uniform(0.5, 3.0, (1000, 2)).astype(np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "circle.program")
    with ml.ops.Session(record=False) as s:                       # x0^2 + x1^2 - 2 = 0 and x0 - x1 = 0: the root is (1, 1)
        x = s.tensor(np.ones(2, np.float32))
        circle = s.add(s.reshape(s.sum(s.mul(x, x)), [1, 1]), s.full([1, 1], -2.0))
        first = s.matmul(circle, s.tensor(np.array([[1.0, 0.0]], np.float32)))
        second = s.matmul(s.reshape(x, [1, 2]), s.tensor(np.array([[0.0, 1.0], [0.0, -1.0]], np.float32)))
        s.capture(inputs=[x], outputs=[s.reshape(s.add(first, second), [2])]).save(path)
    equations = ml.optimize.UserObjective(path)

    with ml.ops.Session(record=False) as s:
        start = s.tensor(np.ones(2, np.float32))
        one = s.capture(inputs=[start], outputs=[s.optimize.root(equations, start).x])      # the find, for ONE start
        many = one.vmap(axis_size=len(starts))                                              # the same program for a thousand
        roots = np.asarray(many.run(starts))

print("roots", roots.shape, "farthest from (1, 1)", float(np.abs(roots - 1).max()))
assert roots.shape == (1000, 2)
assert np.abs(roots - 1).max() < 1e-3

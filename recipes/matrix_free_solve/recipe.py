# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a linear system whose matrix is never made: only its product with a vector is written down."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn.sparse import linalg

n = 64
b = np.random.default_rng(0).standard_normal(n).astype(np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "ring.program")
    with ml.ops.Session(record=False) as c:                  # 3 v[i] - v[i - 1] - v[i + 1] around a ring
        v = c.full([n], 0.0)
        neighbours = c.add(c.roll(v, 1, 0), c.roll(v, -1, 0))
        c.capture(inputs=[v], outputs=[c.sub(c.scale(v, 3.0), neighbours)]).save(path)
    ring = linalg.LinearOperator((n, n), ml.optimize.UserObjective(path))
    x, info = linalg.cg(ring, b)

x = np.asarray(x)
residual = float(np.linalg.norm(3 * x - np.roll(x, 1) - np.roll(x, -1) - b) / np.linalg.norm(b))
print("info", int(info), "residual", residual)
assert info == 0
assert residual < 1e-4

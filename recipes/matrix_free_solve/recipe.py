# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a linear system whose matrix is never made: only its product with a vector is written down."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn.sparse import linalg

n = 1000
rng = np.random.default_rng(0)
diagonal = np.linspace(1.0, 3.0, n, dtype=np.float32)
u = (rng.standard_normal(n) / np.sqrt(n)).astype(np.float32)
b = rng.standard_normal(n).astype(np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "product.program")
    with ml.ops.Session(record=False) as c:                  # (diag(d) + u u') v = d v + u (u . v): no n x n array
        v, d, w = c.full([n], 0.0), c.tensor(diagonal), c.tensor(u)
        c.capture(inputs=[v], outputs=[c.add(c.mul(d, v), c.mul(w, c.sum(c.mul(w, v))))]).save(path)
    operator = linalg.LinearOperator((n, n), ml.optimize.UserObjective(path))
    x, info = linalg.cg(operator, b)

x = np.asarray(x, dtype=np.float64)
residual = float(np.linalg.norm(diagonal * x + u * (u @ x) - b) / np.linalg.norm(b))
print("info", int(info), "residual", residual)
assert info == 0
assert residual < 1e-4                                       # cg stops at 1e-5

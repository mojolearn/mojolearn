# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Capture a composition as a Program, train it in one call, save it and run the saved file."""
import os
import tempfile

import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
X = rng.standard_normal((256, 3)).astype(np.float32)
Y = (X @ np.array([[1.0], [-2.0], [0.5]], dtype=np.float32)).astype(np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "line.program")
    with ops.Session() as s:
        x = s.tensor(X)
        w = s.tensor(np.zeros((3, 1), np.float32))
        program = s.capture(inputs=[x], outputs=[s.matmul(x, w)])
        adam = s.optimizer("adam", lr=0.05)
        program.fit(X, targets=Y, optimizer=adam, loss="mse", epochs=40, batch_size=32)
        weights = s.numpy(w)
        predicted = np.asarray(program.run(X))
        program.save(path)
    with ops.Session() as s:                          # any process, any device, any language package
        served = np.asarray(s.load_program(path).run(X))

print("weights", np.round(weights.ravel(), 3).tolist())
assert np.abs(weights.ravel() - [1.0, -2.0, 0.5]).max() < 0.02
assert np.array_equal(served, predicted)              # the same bits

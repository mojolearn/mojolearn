# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Check that a fit repeats to the bit: twice here, on this machine's CPU, and from a saved file."""
import os
import tempfile

import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.random((800, 6), dtype=np.float32)
y = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2]


def fit(device=None):
    return ml.GradientBoosting(iterations=30, depth=4, learning_rate=0.2, device=device).fit(X, y)


first, second, on_cpu = fit(), fit(), fit("cpu")
expected = np.asarray(first.predict(X))
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "model.npz")
    first.save(path)
    loaded = np.asarray(ml.load_model(path).predict(X))

print("ran on", ml.column()["vendor"], "fitted digest", first.fitted_digest())
print("prediction digest", ml.digest(expected))               # compare these lines between machines
assert first.fitted_digest() == second.fitted_digest()
assert np.array_equal(expected, np.asarray(second.predict(X)))
assert np.array_equal(expected, np.asarray(on_cpu.predict(X)))
assert np.array_equal(expected, loaded)

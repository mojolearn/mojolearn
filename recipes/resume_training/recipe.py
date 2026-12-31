# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Stop a training run, save it, and finish it from the file, on this device or another one, to the same bits."""
import os
import tempfile

import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.random((256, 4), dtype=np.float32)
y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)


def network():
    return (ml.nn.Sequential().linear(16).relu().linear(1)
            .configure(ml.nn.MSELoss(), ml.optim.Adam(lr=0.01)))


whole = network().fit(X, y, epochs=6, batch_size=32, seed=0)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "half.ckpt")
    network().fit(X, y, epochs=2, batch_size=32, seed=0).save(path)      # the optimizer's state goes with it
    resumed = ml.nn.Sequential.load(path, device="cpu")                  # any device: here, the CPU
    resumed.fit(X, y, epochs=4, batch_size=32, resume=True)

print("parameters equal", np.array_equal(whole.params_, resumed.params_), "digest", ml.digest(np.asarray(whole.params_)))
assert np.array_equal(whole.params_, resumed.params_)
assert np.array_equal(whole.predict(X), resumed.predict(X))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the map from a function a to the solution u of u - u'' = a on a circle, from pairs (a, u), and ask it of new functions."""
import numpy as np
import mojolearn as ml
from mojolearn import nn, optim

rng = np.random.default_rng(0)
n = 32
grid = 2 * np.pi * np.arange(n) / n
waves = np.stack([np.sin(grid), np.cos(grid), np.sin(2 * grid), np.cos(2 * grid)])
shrink = np.array([1 / 2, 1 / 2, 1 / 5, 1 / 5])              # a wave of frequency k solves u - u'' = a times 1 / (1 + k^2)


def pairs(count):
    sizes = rng.uniform(-1, 1, (count, 4))
    a, u = sizes @ waves, (sizes * shrink) @ waves
    return a.astype(np.float32)[:, None], u.astype(np.float32)[:, None]   # (functions, channels, points)


a, u = pairs(128)
model = nn.FNO([8], 1, 1, 16, n_layers=2).configure(nn.MSELoss(), optim.Adam(lr=3e-3))
model.fit(a, u, epochs=100, batch_size=16, seed=0)

new_a, new_u = pairs(16)
answer = np.asarray(model.predict(new_a)).reshape(new_u.shape)            # predict answers a row a function
error = np.linalg.norm(answer - new_u, axis=2) / np.linalg.norm(new_u, axis=2)
print("largest relative error on new functions", float(error.max()))
assert error.max() < 0.2

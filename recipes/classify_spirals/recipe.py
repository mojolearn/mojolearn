# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Tell spirals that turn left from spirals that turn right, each seen at times of its own: a neural controlled equation."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
grid = np.linspace(0.0, 1.0, 24)


def spirals(count):
    """(count, 24, 3): the time, then a point's x and y, NaN at the times a spiral was not seen."""
    turns = np.arange(count) % 2                                    # 0: to the left, 1: to the right
    start = rng.uniform(0, 2 * np.pi, (count, 1))
    angle = start + np.where(turns[:, None] == 0, 1.0, -1.0) * 2 * np.pi * grid
    radius = 1.0 - 0.5 * grid
    points = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=2)
    points += rng.normal(0, 0.02, points.shape)
    points[rng.random((count, grid.size)) < 0.5] = np.nan           # half of the times are missing
    time = np.broadcast_to(grid[None, :, None], (count, grid.size, 1))
    return np.concatenate([time, points], axis=2).astype(np.float32), turns


x, y = spirals(128)
x_new, y_new = spirals(128)

# a path through what was seen of each spiral, then dz = F(z) dX along it
path = ml.cde.hermite_cubic_coefficients_with_backward_differences(x, grid)
model = ml.cde.NeuralCDE(3, 8, 2, 32, loss="cross_entropy", epochs=60, batch_size=32, learning_rate=0.01, random_state=0)
model.fit(path, y, grid)

path_new = ml.cde.hermite_cubic_coefficients_with_backward_differences(x_new, grid)
scores = np.asarray(model.predict(path_new, grid))
accuracy = float((scores.argmax(axis=1) == y_new).mean())
losses = np.asarray(model.losses)

print("seen of each spiral:", int(np.isfinite(x[0, :, 1]).sum()), "of", grid.size, "times; loss", round(float(losses[:4].mean()), 3),
      "to", round(float(losses[-4:].mean()), 3), "; accuracy on new spirals", round(accuracy, 3))
assert losses[-4:].mean() < 0.5 * losses[:4].mean()
assert accuracy > 0.9

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn a pendulum's energy from states and their derivatives, then follow the learned motion with a method that keeps it."""
import os
import tempfile

import numpy as np
import mojolearn as ml

line = np.linspace(-2.0, 2.0, 21, dtype=np.float32)
y = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)    # the states [q, p]
dy = np.stack([y[:, 1], -np.sin(y[:, 0])], axis=1)               # what is observed: q' = p, p' = -sin(q)

# two networks, one of q and one of p, so that the explicit methods can follow the learned motion
model = ml.mechanics.HamiltonianNN(1, 32, separable=True, epochs=2000, learning_rate=0.01, random_state=0).fit(y, dy)
losses = np.asarray(model.losses)

times = np.linspace(0.0, 20.0, 201)
start = [1.0, 0.0]
learned = np.asarray(model.solve(start, times, method="leapfrog"))

with tempfile.TemporaryDirectory() as folder:                    # the pendulum itself, from its energy p^2 / 2 - cos(q)
    path = os.path.join(folder, "pendulum.program")
    with ml.ops.Session(record=False) as s:
        t, q, p = (s.full([1], 0.0) for _ in range(3))
        s.capture(inputs=[t, q, p], outputs=[s.sub(s.scale(s.mul(p, p), 0.5), s.cos(q))]).save(path)
    true = np.asarray(ml.mechanics.solve_hamiltonian(ml.optimize.UserObjective(path), start, times, order=4))

energy = learned[:, 1] ** 2 / 2 - np.cos(learned[:, 0])          # the pendulum's own energy along the learned motion
print("loss", float(losses[0]), "->", float(losses[-1]))
print("largest error of the energy over three turns", float(np.abs(energy - energy[0]).max()))
print("largest error of the angle", float(np.abs(learned[:, 0] - true[:, 0]).max()))
assert losses[-1] < 1e-2 * losses[0]
assert np.abs(energy - energy[0]).max() < 0.05

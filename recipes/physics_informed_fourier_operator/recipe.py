# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Train a Fourier neural operator on an equation alone, u - u'' = a on a circle, and bound its error by the residual."""
import os
import tempfile

import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
n, count = 32, 32
step = 2 * np.pi / n
grid = step * np.arange(n)
waves = np.stack([np.sin(grid), np.cos(grid), np.sin(2 * grid), np.cos(2 * grid)])
identity = np.eye(n)
slopes = (np.roll(identity, 1, 0) + np.roll(identity, -1, 0) - 2 * identity) / step ** 2    # u'' by differences on the circle
equation = identity - slopes


def draw(how_many):
    return (rng.uniform(-1, 1, (how_many, 4)) @ waves).astype(np.float32).reshape(how_many, 1, n)


with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "circle.program")
    with ml.ops.Session(record=False) as s:                       # of the functions a and the operator's answer u
        a, u = s.full([2, 1, n], 0.0), s.full([2, 1, n], 0.0)
        s.capture(inputs=[a, u], outputs=[s.sub(s.matmul(u, s.tensor(equation.astype(np.float32))), a)]).save(path)
    model = ml.neuralops.PINO(
        [8], 1, 1, 16, ml.optimize.UserObjective(path), n_layers=2, epochs=400, batch_size=16, learning_rate=3e-3, random_state=0)
    model.fit(draw(count))
    new = draw(8)                                                 # functions it has not seen
    answer = np.asarray(model.predict(new))[:, 0]
    residual = np.asarray(model.pde_residual(new))[:, 0]

exact = np.linalg.solve(equation, new[:, 0].T).T
error = np.linalg.norm(answer - exact, axis=1)
# The matrix of u - u'' has no eigenvalue below 1, so its inverse makes nothing longer: the error, which is the inverse of the residual, is
# no longer than the residual. The added 1e-3 is for float32, whose roundings the matrix, of norm 105, makes that large at most.
bound = np.linalg.norm(residual, axis=1) + 1e-3
print("loss", float(model.losses[0]), "->", float(model.losses[-1]))
print("largest error", float(error.max()), "largest bound", float(bound.max()), "largest solution", float(np.linalg.norm(exact, axis=1).max()))
assert np.all(error <= bound)

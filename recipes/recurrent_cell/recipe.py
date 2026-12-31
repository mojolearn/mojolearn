# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Write a recurrent cell of your own and train it through every step of a sequence."""
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
W = 0.3 * rng.standard_normal((1, 8)).astype(np.float32)
U = 0.3 * rng.standard_normal((8, 8)).astype(np.float32)
V = 0.3 * rng.standard_normal((8, 1)).astype(np.float32)
sequence = 0.3 * rng.standard_normal((6, 64, 1)).astype(np.float32)     # (steps, batch, features)
total = sequence.sum(axis=0)                                            # what the last state must tell

with ops.Session() as c:
    h, x = c.tensor(np.zeros((64, 8), np.float32)), c.tensor(np.zeros((64, 1), np.float32))
    new = c.tanh(c.add(c.matmul(x, c.tensor(W)), c.matmul(h, c.tensor(U))))
    cell = c.capture(inputs=[h, x], outputs=[new, new])                 # the next state, the step's output

    with ops.Session(record=True) as s:
        w, u, v = (s.tensor(a, requires_grad=True) for a in (W, U, V))
        xs, start, target = s.tensor(sequence), s.tensor(np.zeros((64, 8), np.float32)), s.tensor(total)
        adam = s.optimizer("adam", lr=0.01)
        losses = []
        for step in range(300):
            _, last = s.scan(cell, xs, start, params=[w, u])
            loss = s.mse_loss(s.matmul(last, v), target)
            losses.append(s.scalar(loss))
            s.backward(loss)
            s.step(adam, [w, u, v])
            s.reset()

variance = float(np.mean(total ** 2))
print("loss", round(losses[0], 4), "->", round(losses[-1], 5), "variance of the sums", round(variance, 4))
assert losses[-1] < 0.4 * variance     # each step holds a sixth: a cell that remembers three explains half at most

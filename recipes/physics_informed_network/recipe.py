# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Train a network u(x) to satisfy a differential equation, u'' = -sin(x), through its second derivative."""
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
points = np.linspace(-3, 3, 64, dtype=np.float32).reshape(-1, 1)

with ops.Session(record=True) as s:
    w1 = s.tensor(rng.standard_normal((16, 1)).astype(np.float32), requires_grad=True)      # (out, in)
    b1 = s.tensor(rng.standard_normal((1, 16)).astype(np.float32), requires_grad=True)
    w2 = s.tensor(0.5 * rng.standard_normal((16, 1)).astype(np.float32), requires_grad=True)
    x, source = s.tensor(points, requires_grad=True), s.tensor(np.sin(points))
    adam = s.optimizer("adam", lr=0.01)
    losses = []
    for step in range(300):
        u = s.matmul(s.linear(x, w1, b1, activation="tanh"), w2)
        s.backward(s.sum(u), create_graph=True)              # the rows are independent: du/dx row by row
        du = s.grad_tensor(x)
        s.zero_grad()                                        # backward adds to the stored gradients
        s.backward(s.sum(du), create_graph=True)
        d2u = s.grad_tensor(x)
        loss = s.mean(s.square(s.add(d2u, source)))          # the residual u'' + sin(x)
        losses.append(s.scalar(loss))
        s.zero_grad()
        s.backward(loss)
        s.step(adam, [w1, b1, w2])
        s.reset()

print("squared residual", round(losses[0], 4), "->", round(losses[-1], 5))
assert losses[-1] < 0.2 * losses[0]

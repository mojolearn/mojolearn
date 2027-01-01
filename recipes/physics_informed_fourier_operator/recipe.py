# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Train a Fourier neural operator on an equation alone, u - u'' = a on a circle: the residual of its own answer is the loss."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
n, count = 32, 32
step = 2 * np.pi / n
grid = step * np.arange(n)
waves = np.stack([np.sin(grid), np.cos(grid), np.sin(2 * grid), np.cos(2 * grid)])
a = (rng.uniform(-1, 1, (count, 4)) @ waves).astype(np.float32)
identity = np.eye(n)
slopes = (np.roll(identity, 1, 0) + np.roll(identity, -1, 0) - 2 * identity) / step ** 2    # u'' on the circle
equation = (identity - slopes).astype(np.float32)

model = ml.nn.FNO(4, 1, 1, 16, n_layers=2, size=n).configure(ml.nn.MSELoss(), ml.optim.Adam(lr=3e-3))
fields = a.reshape(count, 1, n)
model.loss_and_grads(fields, fields)                              # (the first call draws the weights)
losses = []
for turn in range(400):
    u = np.asarray(model.forward(fields))
    with ml.ops.Session(record=True) as s:                        # the residual and its gradient in the answer
        answer = s.tensor(u.reshape(count, n), requires_grad=True)
        residual = s.sub(s.matmul(answer, s.tensor(equation)), s.tensor(a))
        loss = s.mean(s.square(residual))
        losses.append(s.scalar(loss))
        s.backward(loss)
        pull = s.numpy(s.grad_tensor(answer)).reshape(u.shape)
    # a mean squared error whose gradient in the answer is that one: its target lies half of it, times the count, below
    _, grads = model.loss_and_grads(fields, u - 0.5 * u.size * pull)
    model.apply_gradients(grads)

flat = float(np.mean(a ** 2))                                     # the residual of u = 0
print("squared residual", round(losses[0], 4), "->", round(losses[-1], 4), "that of u = 0", round(flat, 4))
assert losses[-1] < 0.1 * flat

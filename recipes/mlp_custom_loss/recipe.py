# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Train a network with a loss of your own: the pinball loss, whose minimum is the 90th percentile."""
import numpy as np
from mojolearn import ops

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (512, 1)).astype(np.float32)
Y = (np.sin(3 * X) + rng.uniform(0, 1, (512, 1))).astype(np.float32)

with ops.Session(record=True) as s:
    x, y = s.tensor(X), s.tensor(Y)
    w1 = s.tensor(rng.standard_normal((16, 1)).astype(np.float32), requires_grad=True)      # (out, in)
    b1 = s.tensor(rng.standard_normal((1, 16)).astype(np.float32), requires_grad=True)
    w2 = s.tensor(0.3 * rng.standard_normal((1, 16)).astype(np.float32), requires_grad=True)
    b2 = s.tensor(np.zeros((1, 1), np.float32), requires_grad=True)
    params = [w1, b1, w2, b2]
    adam = s.optimizer("adam", lr=0.02)

    def predict():
        return s.linear(s.linear(x, w1, b1, activation="tanh"), w2, b2)

    for step in range(500):
        error = s.sub(y, predict())
        loss = s.mean(s.maximum(s.scale(error, 0.9), s.scale(error, -0.1)))   # the pinball loss
        s.backward(loss)
        s.step(adam, params)      # updated on the device
        s.reset()                 # drop this pass's graph, keep the parameters
    predicted = s.numpy(predict())

below = float(np.mean(Y <= predicted))
print("share of targets below the prediction", round(below, 3))
assert 0.84 < below < 0.96

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Write your own training loop: read each batch's gradient, clip it, then take the optimizer step."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.random((256, 4), dtype=np.float32)
y = X @ np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)

model = (ml.nn.Sequential().linear(16).relu().linear(1)
         .configure(ml.nn.MSELoss(), ml.optim.Adam(lr=0.01)))
first = None
for epoch in range(60):
    for start in range(0, 256, 32):
        loss, grads = model.loss_and_grads(X[start:start + 32], y[start:start + 32])
        norm = float(np.linalg.norm(grads))
        model.apply_gradients(grads * min(1.0, 5.0 / max(norm, 1e-12)))   # a clip at norm 5, written by hand
        first = float(loss) if first is None else first

predicted = np.asarray(model.predict(X)).ravel()
error, variance = float(np.mean((predicted - y) ** 2)), float(np.var(y))
print("first loss", round(first, 4), "error", round(error, 5), "variance of y", round(variance, 4))
assert error < 0.1 * variance                 # y is a linear function of X; the mean of y alone leaves the variance

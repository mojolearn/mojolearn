# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Stack layers into a small network and train it for classification with one call."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((600, 4)).astype(np.float32)
y = (X[:, 0] * X[:, 1] > 0).astype(np.int64)      # a curved boundary: no linear model learns it

model = (ml.nn.Sequential()
         .linear(32).relu()
         .linear(2)
         .configure(ml.nn.CrossEntropyLoss(), ml.optim.Adam(lr=0.01)))
model.fit(X, y, epochs=60, batch_size=32, seed=0)

accuracy = float(np.mean(np.asarray(model.predict(X)) == y))
curve = np.asarray(model.loss_curve_)
print("loss", round(float(curve[0]), 3), "->", round(float(curve[-1]), 3), "accuracy", round(accuracy, 3))
assert model.predict_proba(X).shape == (600, 2)
assert curve[-1] < 0.5 * curve[0]
assert accuracy > 0.9

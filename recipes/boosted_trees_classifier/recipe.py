# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Train gradient-boosted trees on a two-class table and score them on rows they have not seen."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.random((2000, 5), dtype=np.float32)
y = (X[:, 0] + X[:, 1] > 1.0).astype(np.float32)
X_train, y_train, X_test, y_test = X[:1500], y[:1500], X[1500:], y[1500:]

model = ml.GradientBoosting(iterations=60, learning_rate=0.2, depth=4, loss_function="Logloss")
model.fit(X_train, y_train)
labels = np.asarray(model.predict(X_test)).ravel()
proba = model.predict_proba(X_test)
accuracy = float(np.mean(labels.astype(np.float32) == y_test))

print("test accuracy", round(accuracy, 3), "probabilities", proba.shape)
assert proba.shape == (500, 2)
assert accuracy > 0.9

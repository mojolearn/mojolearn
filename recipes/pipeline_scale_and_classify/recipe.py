# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Chain a scaler and a logistic regression in one Pipeline, so both are fitted on the training rows only."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
Z = rng.standard_normal((800, 3)).astype(np.float32)
y = (Z[:, 0] - Z[:, 1] > 0).astype(np.int64)
X = Z * np.array([1000.0, 0.01, 1.0], dtype=np.float32) + np.array([50.0, 0.0, -3.0], dtype=np.float32)

model = ml.pipeline.Pipeline([
    ("scale", ml.preprocessing.StandardScaler()),
    ("classify", ml.linear_model.LogisticRegression(C=10.0)),
])
model.fit(X[:600], y[:600])
accuracy = float(model.score(X[600:], y[600:]))

print("test accuracy", round(accuracy, 3))
assert accuracy > 0.95

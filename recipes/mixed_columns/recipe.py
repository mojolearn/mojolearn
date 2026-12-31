# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Give number columns and a category column their own preparation, then classify, all in one model."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
amount = 100.0 * rng.standard_normal(600)
category = rng.integers(0, 3, size=600)                       # codes 0, 1, 2 without an order
effect = np.array([-1.0, 2.0, -1.0])[category]
y = (amount / 100.0 + effect > 0).astype(np.int64)
X = np.column_stack([amount, category]).astype(np.float32)

prepare = ml.compose.ColumnTransformer([
    ("number", ml.preprocessing.StandardScaler(), [0]),
    ("category", ml.preprocessing.OneHotEncoder(sparse_output=False), [1]),
])
model = ml.pipeline.Pipeline([("prepare", prepare), ("classify", ml.linear_model.LogisticRegression(C=10.0))])
model.fit(X[:450], y[:450])
accuracy = float(model.score(X[450:], y[450:]))

print("test accuracy", round(accuracy, 3))
assert accuracy > 0.93

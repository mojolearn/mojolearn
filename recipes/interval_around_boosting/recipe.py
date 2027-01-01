# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Put intervals with 90 percent coverage around boosted trees, from the errors they make on rows they have not seen."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (4000, 3)).astype(np.float32)
y = (np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * rng.standard_normal(4000)).astype(np.float32)
fitted, held, new = slice(0, 2000), slice(2000, 3000), slice(3000, 4000)

model = ml.GradientBoosting(iterations=200, learning_rate=0.1, depth=5, loss_function="RMSE")
model.fit(X[fitted], y[fitted])
predicted = np.asarray(model.predict(X[new])).ravel()
intervals = np.asarray(ml.conformal.split_conformal_interval(predicted, y[held], np.asarray(model.predict(X[held])).ravel(), confidence_level=0.9))

low, high = intervals[:, 0, 0], intervals[:, 1, 0]
coverage, width = float(np.mean((y[new] >= low) & (y[new] <= high))), float(np.mean(high - low))
print("coverage", round(coverage, 3), "width", round(width, 3))
assert 0.85 < coverage < 0.95                                # 0.9 with a standard deviation near 0.013: 1,000 rows on each side
assert width < 0.5 * 3.29 * float(np.std(y))                 # half the width that 90 percent of a normal y would need without a model

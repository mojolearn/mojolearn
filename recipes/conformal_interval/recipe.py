# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Put prediction intervals with 90 percent coverage around a regression, by split conformal prediction."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((3000, 2)).astype(np.float32)
y = (X @ np.array([1.0, -2.0], dtype=np.float32) + 0.5 * rng.standard_normal(3000)).astype(np.float32)

model = ml.conformal.SplitConformalRegressor(ml.linear_model.Ridge(), confidence_level=0.9, prefit=False)
model.fit(X[:1000], y[:1000])                     # fit the regression
model.conformalize(X[1000:2000], y[1000:2000])    # measure its errors on rows it has not seen
predicted, intervals = model.predict_interval(X[2000:])
low, high = intervals[:, 0, 0], intervals[:, 1, 0]
coverage = float(np.mean((y[2000:] >= low) & (y[2000:] <= high)))

print("coverage", round(coverage, 3), "width", round(float(np.mean(high - low)), 3))
assert predicted.shape == (1000,)
assert 0.85 < coverage < 0.95                     # 0.9 with a standard deviation near 0.013: 1,000 rows on each side

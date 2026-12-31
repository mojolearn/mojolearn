# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit a ridge regression and recover the coefficients that made the data."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((500, 3)).astype(np.float32)
true_coef = np.array([2.0, -1.0, 0.5], dtype=np.float32)
y = X @ true_coef + 3.0 + 0.01 * rng.standard_normal(500).astype(np.float32)

model = ml.linear_model.Ridge(alpha=0.1).fit(X, y)
r2 = model.score(X, y)

print("coef", np.round(model.coef_, 3), "intercept", round(float(model.intercept_), 3), "R2", round(float(r2), 4))
assert np.abs(np.asarray(model.coef_).ravel() - true_coef).max() < 0.01
assert abs(float(model.intercept_) - 3.0) < 0.01
assert r2 > 0.999

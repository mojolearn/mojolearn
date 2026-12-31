# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Model counts with a generalized linear model: Poisson regression with a log link."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((3000, 2)).astype(np.float32)
true_coef = np.array([0.4, -0.3])
counts = rng.poisson(np.exp(1.0 + X @ true_coef)).astype(np.float32)

model = ml.linear_model.PoissonRegressor(alpha=0.0).fit(X, counts)
coef = np.asarray(model.coef_).ravel()

print("coef", np.round(coef, 3).tolist(), "intercept", round(float(model.intercept_), 3),
      "deviance explained", round(float(model.score(X, counts)), 3))
assert np.abs(coef - true_coef).max() < 0.05
assert abs(float(model.intercept_) - 1.0) < 0.05
assert np.asarray(model.predict(X)).min() > 0

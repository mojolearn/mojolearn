# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit a linear regression by sampling: a distribution for every coefficient, not one number."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 2))
y = X @ np.array([1.5, -2.0]) + 0.5 + 0.4 * rng.standard_normal(200)

model = ml.bayes.LinearRegressionModel(X, y)
mcmc = ml.bayes.MCMC(ml.bayes.NUTS(model), num_warmup=300, num_samples=500, num_chains=2)
mcmc.run(rng_key=0)
draws = mcmc.get_samples()
coef = np.asarray(draws["coef"])
low, high = np.quantile(coef, [0.025, 0.975], axis=0)
noise = float(np.mean(draws["sigma"]))

print("coef mean", np.round(coef.mean(axis=0), 3).tolist(), "95 percent from", np.round(low, 3).tolist(),
      "to", np.round(high, 3).tolist(), "noise", round(noise, 3))
assert np.abs(coef.mean(axis=0) - [1.5, -2.0]).max() < 0.15
assert np.all(high - low < 0.25)
assert abs(noise - 0.4) < 0.1

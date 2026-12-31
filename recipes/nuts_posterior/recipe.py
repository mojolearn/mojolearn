# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Draw from a correlated two-dimensional density with the No-U-Turn sampler and check convergence."""
import numpy as np
import mojolearn as ml

covariance = np.array([[1.0, 0.8], [0.8, 1.0]])
target = ml.bayes.MultivariateNormalModel(loc=np.array([1.0, -1.0]), covariance_matrix=covariance)
mcmc = ml.bayes.MCMC(ml.bayes.NUTS(target), num_warmup=300, num_samples=1000, num_chains=4)
mcmc.run(rng_key=0)

draws = np.asarray(mcmc.get_samples()["x"])
r_hat = np.asarray(mcmc.summary()["x"]["r_hat"])
correlation = float(np.corrcoef(draws.T)[0, 1])

print("mean", np.round(draws.mean(axis=0), 3).tolist(), "correlation", round(correlation, 3),
      "r_hat", np.round(r_hat, 4).tolist())
assert draws.shape == (4000, 2)
assert np.abs(draws.mean(axis=0) - [1.0, -1.0]).max() < 0.15
assert abs(correlation - 0.8) < 0.08
assert r_hat.max() < 1.05

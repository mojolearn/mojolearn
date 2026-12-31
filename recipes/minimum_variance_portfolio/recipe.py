# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Choose the portfolio of least variance, with and without a limit on each weight."""
import numpy as np
from mojolearn import portfolio

covariance = np.array([[1.0, 0.0], [0.0, 4.0]])              # two uncorrelated assets, variances 1 and 4

free = portfolio.min_variance(covariance)
capped = portfolio.min_variance(covariance, weight_bounds=(0.0, 0.7))

print("weights", np.round(free.weights, 4).tolist(), "with a limit of 0.7", np.round(capped.weights, 4).tolist())
# by hand: the weights go as 1 / variance, 4 to 1; with the limit the first stops at 0.7
assert np.abs(np.asarray(free.weights) - [0.8, 0.2]).max() < 1e-3
assert np.abs(np.asarray(capped.weights) - [0.7, 0.3]).max() < 1e-3

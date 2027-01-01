# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ask a fitted model which of its inputs matter: the Sobol indices of its predictions."""
import numpy as np
from mojolearn import sensitivity
from mojolearn.linear_model import Ridge

rng = np.random.default_rng(0)
X = rng.uniform(-1.0, 1.0, (400, 4)).astype(np.float32)
y = (X @ np.array([3.0, -2.0, 1.0, 0.0]) + 0.1 * rng.standard_normal(400)).astype(np.float32)
model = Ridge(alpha=0.1).fit(X, y)

names = ["heat", "flow", "salt", "noise"]
problem = sensitivity.ProblemSpec([[-1, 1]] * 4, names=names)
points = np.asarray(sensitivity.sample.sobol(problem, 1024))           # the rows the analysis needs the model at
indices = sensitivity.analyze.sobol(problem, np.asarray(model.predict(points.astype(np.float32))))
first, total = np.asarray(indices["S1"]), np.asarray(indices["ST"])
for row in zip(names, np.round(first, 3).tolist(), np.round(total, 3).tolist()):
    print("%-6s alone %6.3f  with the others %6.3f" % row)

# of a linear model of independent inputs of one width, an input's share of the variance is its squared weight's share of them all,
# and no input acts through another: both indices are that share
share = np.asarray(model.coef_, np.float64).ravel() ** 2
share /= share.sum()
assert np.abs(first - share).max() < 0.03
assert np.abs(total - share).max() < 0.03

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Tune two hyperparameters by Bayesian optimization of a cross-validated score, in 16 evaluations."""
import numpy as np
from mojolearn.bayesopt import BayesOptimizer
from mojolearn.kernel_ridge import KernelRidge
from mojolearn.model_selection import KFold, cross_val_score

rng = np.random.default_rng(0)
X = rng.uniform(-3.0, 3.0, (90, 1)).astype(np.float32)
y = (np.sin(2.0 * X[:, 0]) + 0.1 * rng.standard_normal(90)).astype(np.float32)
folds = KFold(3, shuffle=True, random_state=0)


def score(point):
    """The mean R^2 at (log10 alpha, log10 gamma)."""
    model = KernelRidge(alpha=10.0 ** float(point[0]), kernel="rbf", gamma=10.0 ** float(point[1]))
    return float(np.mean(cross_val_score(model, X, y, cv=folds)))


opt = BayesOptimizer([[-4.0, -3.0], [2.0, 2.0]], maximize=True, num_initial=6, seed=0)   # the box of the two exponents
scores = []
for _ in range(16):
    point = np.asarray(opt.suggest(1))
    scores.append(score(point[0]))
    opt.observe(point, [[scores[-1]]])

best = opt.best()
print("best alpha", 10.0 ** float(best.x[0]), "gamma", 10.0 ** float(best.x[1]), "score", round(float(best.fun), 4))
assert best.fun > 0.9                          # the noise leaves about 0.98 to be explained
assert best.fun >= scores[0] - 1e-6

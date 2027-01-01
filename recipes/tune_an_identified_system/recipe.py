# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Find the equations of a damped oscillator in noisy measurements, the sparsity of the search tuned by Bayesian optimization."""
import numpy as np
from mojolearn.bayesopt import BayesOptimizer
from mojolearn.sindy import SINDy, STLSQ, FiniteDifference, PolynomialLibrary

t = np.arange(0, 6, 0.01)
exact = 2 * np.exp(-0.5 * t)[:, None] * np.stack([np.cos(2 * t), -np.sin(2 * t)], axis=1)     # x' = -0.5 x + 2 y, y' = -2 x - 0.5 y
measured = (exact + 1e-3 * np.random.default_rng(0).standard_normal(exact.shape)).astype(np.float32)
fitted, held = slice(0, 400), slice(400, 600)


def identify(log_threshold):
    """The model whose coefficients below 10 ** log_threshold are left out, from the first 400 measurements."""
    model = SINDy(STLSQ(threshold=10.0 ** log_threshold), PolynomialLibrary(degree=3), FiniteDifference(order=2))
    model.fit(measured[fitted], t[fitted])
    return model


def score(log_threshold):
    """How well the model explains the slopes it was not fitted to, less a hundredth for each of its terms."""
    model = identify(log_threshold)
    return float(model.score(measured[held], t[held])) - 0.01 * int(np.count_nonzero(np.asarray(model.coefficients())))


search = BayesOptimizer([[-3.0], [0.0]], maximize=True, num_initial=5, seed=0)       # the threshold from 0.001 to 1
scores = []
for _ in range(12):
    point = np.asarray(search.suggest(1))
    scores.append(score(float(point[0, 0])))
    search.observe(point, [[scores[-1]]])

best = search.best()
model = identify(float(best.x[0]))
for name, right in zip("xy", model.equations()):
    print(name + "' =", right)
print("threshold", round(10.0 ** float(best.x[0]), 4), "score", round(float(best.fun), 4))
again = np.asarray(model.simulate(exact[0].astype(np.float32), t, integrator="DOP853", rtol=1e-6, atol=1e-6))

truth = np.zeros((2, 10))                                    # over 1, x, y and the products up to the third degree
truth[0, [1, 2]], truth[1, [1, 2]] = [-0.5, 2.0], [-2.0, -0.5]
assert ((np.asarray(model.coefficients()) != 0) == (truth != 0)).all()       # the four terms there are, and no other
assert best.fun >= scores[0] - 1e-6
assert np.abs(again - exact).max() < 0.05                    # and the equations give the motion back

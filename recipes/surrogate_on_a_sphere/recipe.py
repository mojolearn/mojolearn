# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Replace a costly model by a polynomial chaos surrogate from 27 evaluations, and minimize the surrogate over the unit sphere."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import manifoldopt, pce, stats

A = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, -0.3], [0.0, -0.3, 3.0]])


def model(points):
    """The costly model, here x' A x, at the columns of `points`."""
    return np.einsum("in,ij,jn->n", points, A, points)


law = pce.J([stats.Uniform(a=-1, b=1) for _ in range(3)])
nodes, weights = pce.generate_quadrature(2, law, rule="gaussian")       # three nodes a variable
surrogate = pce.fit_quadrature(pce.generate_expansion(2, law), nodes, weights, model(np.asarray(nodes)))

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "surrogate.program")
    with ml.ops.Session(record=False) as s:
        x = s.tensor(np.zeros(3, np.float32))
        value = s.pce.polynomial_value(np.asarray(surrogate.coef), np.asarray(surrogate.expansion), x)
        s.capture(inputs=[x], outputs=[s.sum(value)]).save(path)
    problem = manifoldopt.Problem(manifoldopt.Sphere(3), ml.optimize.UserObjective(path))
    best = manifoldopt.ConjugateGradient().run(problem, np.ones(3) / np.sqrt(3))

point, cost = np.asarray(best.point).ravel(), float(np.asarray(best.cost))
lowest = float(np.linalg.eigvalsh(A)[0])
print("point", np.round(point, 4).tolist(), "cost", round(cost, 5), "evaluations of the model", np.asarray(nodes).shape[1])
# the surrogate has degree 2, as the model has, so it is the model; and the least of x' A x over unit vectors is A's lowest eigenvalue
check = np.random.default_rng(0).uniform(-1, 1, (3, 20))
assert np.abs(np.asarray(surrogate(check)) - model(check)).max() < 1e-6
assert abs(float(np.linalg.norm(point)) - 1) < 1e-5
assert abs(cost - lowest) < 1e-3 and abs(model(point[:, None])[0] - lowest) < 1e-3

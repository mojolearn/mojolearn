# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A reaction network three ways: what its stoichiometry conserves, its rate equations, and its counts as they jump, with the gradient of a
mean count in a rate."""
import math

import numpy as np
import mojolearn as ml

# 2 A <-> B: a row a reaction, a column a species
pairs = ml.kinetics.ReactionNetwork(reactants=[[2, 0], [0, 1]], products=[[0, 1], [2, 0]])
about = pairs.structure()
laws = np.asarray(about.conservation_laws)
print("conserved:", laws.tolist(), "deficiency:", int(about.deficiency))

# A -> B at the rate 1 from 100 copies: the rate equations, and 1024 paths of the jump process
decay = ml.kinetics.ReactionNetwork(reactants=[[1, 0]], products=[[0, 1]])
end = math.log(2.0)
rate_equations = ml.optimize.UserObjective(decay.to_program())
solved = ml.integrate.solve_ivp(rate_equations, (0.0, end), [100.0, 0.0], t_eval=[end], args=[1.0], rtol=1e-5, atol=1e-4)
counts = np.asarray(decay.simulate([1.0], [100, 0], [0.0, end], n_paths=1024, random_state=1))
print("A at log 2: the rate equations", float(np.asarray(solved.y)[0, 0]), "the mean of the paths", counts[1, :, 0].mean())

# the gradient of E[A] in the rate, from 10 copies: a path of counts has none, so each path is weighed by its likelihood at the rate
with ml.ops.Session(record=True) as s:
    rate = s.tensor(np.array([1.0], np.float32), requires_grad=True)
    ys, log_ratio, scores = s.kinetics.simulate_network([[1, 0]], [[0, 1]], rate, [10.0, 0.0], [0.0, end], n_paths=4096, return_score=True,
                                                        random_state=5)
    last_a = s.tensor(np.array([[[0.0, 0.0]], [[1.0, 0.0]]], np.float32))
    off_the_mean = s.sub(s.detach(ys), s.tensor(np.full((1, 1, 1), 5.0, np.float32)))
    weighed = s.mul(s.mul(off_the_mean, last_a), s.reshape(s.exp(log_ratio), [2, 4096, 1]))
    s.backward(s.scale(s.sum(weighed), 1.0 / 4096))
    gradient = float(s.grad(rate)[0])
print("dE[A]/dk", gradient, "exact", -5.0 * end)

assert laws.tolist() == [[1, 2]]
assert (counts.sum(axis=2) == 100).all()                     # A + B, in every path at every time
assert abs(float(np.asarray(solved.y)[0, 0]) - 50.0) < 0.05
assert abs(counts[1, :, 0].mean() - 50.0) < 0.79             # five standard deviations: 5 x 5 / 32
assert abs(gradient + 5.0 * end) < 0.47                      # five standard deviations, bounded by the moments of ten decays

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Split a reaction from a diffusion, each advanced by the step that suits it, and carry an uncertain rate of the reaction through: u_t = 0.01 u_xx +
r u (1 - u) on a ring, the diffusion by the method of lines, the reaction by its own closed form, joined by Strang's splitting."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import coupling, integrate, ops, pce, pde, stats

n = 32
x = np.arange(n) / n


def saved(folder, name, shapes, answer):
    """A program of inputs of the given lengths."""
    path = os.path.join(folder, name)
    with ops.Session(record=False) as s:
        inputs = [s.full([k], 0.0) for k in shapes]
        s.capture(inputs=inputs, outputs=[answer(s, *inputs)]).save(path)
    return ml.optimize.UserObjective(path)


def reacted(s, t, h, u, r):
    """u / (u + (1 - u) e^(-r h)): the reaction alone over a step h, exactly."""
    left = s.mul(s.sub(s.full([n], 1.0), u), s.exp(s.scale(s.mul(r, h), -1.0)))
    return s.div(u, s.add(u, left))


with tempfile.TemporaryDirectory() as folder:
    spread = saved(folder, "spread.program", [1, n], lambda s, t, u_xx: s.scale(u_xx, 0.01))
    both = saved(folder, "both.program", [1, n, n], lambda s, t, u, u_xx: s.add(
        s.scale(u_xx, 0.01), s.scale(s.mul(u, s.sub(s.full([n], 1.0), u)), 2.0)))
    diffusion = ml.optimize.UserObjective(pde.method_of_lines(x, program=spread, terms=["u_xx"]))
    whole = ml.optimize.UserObjective(pde.method_of_lines(x, program=both, terms=["u", "u_xx"]))
    reaction = saved(folder, "reaction.program", [1, 1, n, 1], reacted)

    # one rate, r = 2: twenty windows beside the equation integrated whole
    start = np.float32(0.3 + 0.2 * np.sin(2 * np.pi * x))
    split = coupling.solve_coupled(diffusion, reaction, start, np.linspace(0, 1, 21), np.float32([2.0]), second_kind="step", scheme="strang")
    truth = integrate.solve_ivp(whole, (0.0, 1.0), start, t_eval=[1.0], rtol=2e-5, atol=1e-7).y
    apart = float(np.abs(np.asarray(split.y)[:, -1] - np.asarray(truth)[:, -1]).max())

    # the rate known only to lie between 1 and 3: seven rates at once, from 1/2 everywhere
    law = stats.Uniform(a=1, b=3)
    nodes, weights = pce.generate_quadrature(6, law, rule="gaussian")
    rates = np.float32(np.asarray(nodes).reshape(-1, 1))
    runs = coupling.solve_coupled(diffusion, reaction, np.full(n, 0.5, np.float32), np.linspace(0, 1, 11), rates, second_kind="step", scheme="strang")
    surrogate = pce.fit_quadrature(pce.generate_expansion(6, law), nodes, weights, np.asarray(runs.y)[:, :, -1])
    mean = np.asarray(surrogate.E())

print("split and whole apart by", round(apart, 6))
print("mean of u at t = 1:", round(float(mean[0]), 5))
assert apart < 1e-3
# by hand: from 1/2 the solution is 1 / (1 + e^(-r)), whose mean over r from 1 to 3 is log((1 + e^3) / (1 + e)) / 2
assert np.abs(mean - np.log((1 + np.exp(3)) / (1 + np.exp(1))) / 2).max() < 1e-4

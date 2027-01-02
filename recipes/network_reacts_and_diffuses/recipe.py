# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A reaction network in space: its rate equations are the reaction term of a reaction-diffusion equation, and a rate is a number with a gradient."""
import numpy as np
import mojolearn as ml

# A -> B at the rate k: a row a reaction, a column a species
network = ml.kinetics.ReactionNetwork(reactants=[[1, 0]], products=[[0, 1]])
reaction = ml.optimize.UserObjective(network.to_program())

n, k, spread, t, steps = 16, 0.5, 0.1, 2.0, 20
x = np.arange(n) * 2 * np.pi / n
start = np.stack([1 + 0.5 * np.cos(x), np.zeros(n)]).astype(np.float32)             # (species, grid): B is not there yet
run = {"reaction": reaction, "dt": t / steps, "steps": steps, "grid_axes": 1}
later = np.asarray(ml.pde.reaction_diffusion(start, diffusivity=spread, args=np.array([k], np.float32), **run))

with ml.ops.Session(record=True) as s:
    rate = s.tensor(np.array([k], np.float32), requires_grad=True)
    after = s.pde.reaction_diffusion(s.tensor(start), diffusivity=s.tensor(np.array([spread], np.float32)), args=rate, **run)
    first = s.tensor(np.array([[2.0], [0.0]], np.float32))                            # the mean of this times both species is that of A
    s.backward(s.mean(s.mul(after, first)))
    slope = float(s.grad(rate)[0])

# the sum A + B only diffuses, and A is that wave times exp(-k t)
wave = 1 + 0.5 * np.exp(-spread * t) * np.cos(x)
print("A is off by", np.abs(later[0] - np.exp(-k * t) * wave).max(), "the mean of A moves with k by", slope, "exact", -t * np.exp(-k * t))

# a step of fourth order errs by (k dt)^5 / 120, 3e-9, and its transforms by some 30 roundings of 6e-8 in each of 20 steps: 4e-5
assert np.abs(later[0] - np.exp(-k * t) * wave).max() < 1e-4
assert np.abs(later.sum(axis=0) - wave).max() < 1e-4
assert abs(slope + t * np.exp(-k * t)) < 2e-4

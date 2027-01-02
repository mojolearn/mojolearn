# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn a closure of the Navier-Stokes equations: a neural network for the stress that a model with too little viscosity leaves out."""
import os
import tempfile

import numpy as np
import mojolearn as ml

n = 16
x = np.arange(n) * 2 * np.pi / n
X, Y = np.meshgrid(x, x)
starts = np.stack([np.cos(X) * np.cos(Y + 0.4) + 0.5 * np.sin(2 * X - Y), np.sin(X + Y) + 0.7 * np.cos(2 * Y)]).astype(np.float32)
run = {"dt": 0.1, "steps": 10}
seen = np.asarray(ml.pde.navier_stokes_2d(starts, viscosity=0.06, **run).vorticity)   # what is observed
model = np.asarray([0.01], np.float32)                                                # what the model knows

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "closure.program")
    network = ml.integrate.universal_equation(n_states=4, hidden_layer_sizes=[8], random_state=0)   # of the velocity's gradient, a stress
    ml.integrate.universal_program(network.equation, "all", path)
    closure = ml.optimize.UserObjective(path)

    weights, first = np.asarray(network.args), None
    mean, square = np.zeros_like(weights), np.zeros_like(weights)
    for step in range(1, 81):                                                         # Adam, through every step of the flow
        with ml.ops.Session(record=True) as s:
            w = s.tensor(weights, requires_grad=True)
            flow = s.pde.navier_stokes_2d(s.tensor(starts), viscosity=s.tensor(model), closure=closure, args=w, **run)
            miss = s.sub(flow.vorticity, s.tensor(seen))
            loss = s.mean(s.mul(miss, miss))
            s.backward(loss)
            value, slope = float(s.numpy(loss)), np.asarray(s.grad(w))
        first = value if first is None else first
        mean, square = 0.9 * mean + 0.1 * slope, 0.99 * square + 0.01 * slope ** 2
        weights = (weights - 0.01 * mean / (1 - 0.9 ** step) / (np.sqrt(square / (1 - 0.99 ** step)) + 1e-8)).astype(np.float32)
    alone = np.mean((np.asarray(ml.pde.navier_stokes_2d(starts, viscosity=0.01, **run).vorticity) - seen) ** 2)

print("mean squared error: without a closure", float(alone), "at first", first, "learned", value)
assert value < alone and value < first          # the learned stress explains what the model alone does not, and more than the untrained one

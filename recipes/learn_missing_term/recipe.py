# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn what a stated equation leaves out with a neural network, write the learned term as a formula, and refine its numbers through the solver."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn.sindy import SINDy, STLSQ, CustomLibrary, PolynomialLibrary

# a population that grows by y' = y - y^2 / 2; known is only that it grows by y' = y while it is small
times = np.linspace(0.0, 8.0, 33)
seen = (2.0 / (1.0 + 19.0 * np.exp(-times))).astype(np.float32)[None]
start = seen[:, 0]

with tempfile.TemporaryDirectory() as folder:
    known, missing = os.path.join(folder, "growth.program"), os.path.join(folder, "missing.program")
    with ml.ops.Session(record=False) as c:                  # the stated physics takes t, y and the rate of growth
        t, y, rate = c.full([1], 0.0), c.full([1], 0.0), c.full([1], 1.0)
        c.capture(inputs=[t, y, rate], outputs=[c.mul(y, rate)]).save(known)

    # y' = rate y + network(y): the rate is held at 1, the network's numbers are learned
    model = ml.integrate.UniversalDE(ml.optimize.UserObjective(known), hidden_layer_sizes=[8], physics_args=[1.0], random_state=0)
    numbers = np.asarray(model.args)
    held = np.arange(len(numbers)) < 1
    fit = ml.integrate.universal_fit(model.equation, times, seen, start, numbers, args_fixed=held, training="multiple_shooting", n_segments=8,
                                     continuity="constraint")
    print("mean squared error of the learned equation", float(np.asarray(fit.loss)))

    # the learned term at the states that were seen, and a formula for the whole right side there
    ml.integrate.universal_program(model.equation, "network", missing, args=fit.args)
    term = np.asarray(CustomLibrary(program=ml.optimize.UserObjective(missing)).transform(seen.T))
    found = SINDy(STLSQ(threshold=0.1), PolynomialLibrary(degree=2)).fit(seen.T, times, x_dot=seen.T + term)
    print("found    y' =", found.equations()[0])

    found.refine(seen.T, times, n_segments=8)                # the formula's numbers, fitted to the trajectory itself
    print("refined  y' =", found.equations()[0])

coefficients = np.asarray(found.coefficients())[0]
assert float(np.asarray(fit.loss)) < 1e-4
assert np.abs(coefficients - [0.0, 1.0, -0.5]).max() < 0.01

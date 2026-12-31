# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit absorption, elimination and volume to one subject's concentrations by nonlinear least squares."""
import os
import tempfile

import numpy as np
import mojolearn as ml

DOSE = 100.0
time = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
true = np.array([1.5, 0.1, 20.0])                            # ka, k and V


def concentration(ka, k, volume):
    return DOSE * ka / (volume * (ka - k)) * (np.exp(-k * time) - np.exp(-ka * time))


with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "oral.program")
    with ml.ops.Session(record=False) as c:                  # the same formula, as a program the library runs
        t = c.full([len(time)], 1.0)
        ka, k, volume = c.full([1], 2.0), c.full([1], 1.0), c.full([1], 1.0)
        size = c.div(c.scale(ka, DOSE), c.mul(volume, c.sub(ka, k)))
        shape = c.sub(c.exp(c.scale(c.mul(k, t), -1.0)), c.exp(c.scale(c.mul(ka, t), -1.0)))
        c.capture(inputs=[t, ka, k, volume], outputs=[c.mul(size, shape)]).save(path)
    model = ml.optimize.UserObjective(path)
    fitted, covariance = ml.optimize.curve_fit(model, time, concentration(*true), p0=[1.0, 0.05, 15.0])

print("ka, k, V", np.round(fitted, 4).tolist(), "true", true.tolist())
assert np.abs(np.asarray(fitted) / true - 1).max() < 0.02
assert np.asarray(covariance).shape == (3, 3)

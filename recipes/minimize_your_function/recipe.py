# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Minimize a function you write: inside bounds from a start, and over many minima without one."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import optimize

with tempfile.TemporaryDirectory() as folder:
    bowl_path, waves_path = os.path.join(folder, "bowl.program"), os.path.join(folder, "waves.program")
    with ml.ops.Session(record=False) as c:
        x = c.full([2], 0.0)
        away = c.sub(x, c.tensor(np.array([1.0, -2.0], np.float32)))
        c.capture(inputs=[x], outputs=[c.sum(c.mul(away, away))]).save(bowl_path)
        ripple = c.scale(c.cos(c.scale(x, 2 * np.pi)), -10.0)            # Rastrigin's function: a minimum at
        waves = c.add(c.sum(c.add(c.mul(x, x), ripple)), c.full([1], 20.0))   # every whole number, 0 the lowest
        c.capture(inputs=[x], outputs=[waves]).save(waves_path)

    bounded = optimize.minimize(optimize.UserObjective(bowl_path), [3.0, 3.0], bounds=[(2, 5), (-1, 5)])
    lowest = optimize.differential_evolution(optimize.UserObjective(waves_path), [(-5, 5), (-5, 5)], rng=0)

print("inside the bounds", np.round(bounded.x, 4).tolist(), "global", np.round(lowest.x, 4).tolist())
assert np.abs(np.asarray(bounded.x) - [2.0, -1.0]).max() < 1e-3          # the nearest corner to (1, -2)
assert np.abs(np.asarray(lowest.x)).max() < 1e-2

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the diffusivity of a heat equation from one later measurement of its field."""
import numpy as np
import mojolearn as ml

TRUE = 0.7
grid = np.arange(32) * 2 * np.pi / 32
u0 = (np.sin(2 * grid) + 0.5 * np.cos(3 * grid)).astype(np.float32)
measured = np.asarray(ml.pde.heat(u0, diffusivity=TRUE, dt=0.2, steps=50))

with ml.ops.Session(record=True) as s:
    start, target = s.tensor(u0), s.tensor(measured)
    diffusivity = s.tensor(np.array([0.3], np.float32), requires_grad=True)
    adam = s.optimizer("adam", lr=0.02)
    for step in range(200):
        field = s.pde.heat(start, diffusivity=diffusivity, dt=0.2, steps=50)
        s.backward(s.mse_loss(field, target))        # the exact gradient of the solver's own steps
        s.step(adam, [diffusivity])
        s.reset()
    learned = float(s.numpy(diffusivity)[0])

print("diffusivity", round(learned, 4), "true", TRUE)
assert abs(learned - TRUE) < 0.02

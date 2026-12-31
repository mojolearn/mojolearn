# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn a conductivity that differs from place to place, from how three fields of heat spread."""
import numpy as np
import mojolearn as ml

angle = 2 * np.pi * np.arange(16) / 16                       # sixteen points around a ring
truth = (1.5 + 0.5 * np.sin(angle)).astype(np.float32)
starts = [f.astype(np.float32) for f in (np.sin(angle), np.cos(angle), np.sin(2 * angle))]
settings = dict(diffusivity=1.0, dt=0.2, steps=10)
measured = [np.asarray(ml.pde.heat(u, coefficient=truth, **settings)) for u in starts]


def between(field):
    return 0.5 * (field + np.roll(field, -1))                # what the scheme uses between two points


with ml.ops.Session(record=True) as s:
    pairs = [(s.tensor(u), s.tensor(m)) for u, m in zip(starts, measured)]
    field = s.tensor(np.full(16, 1.5, np.float32), requires_grad=True)
    adam = s.optimizer("adam", lr=0.02)
    for step in range(300):
        for start, target in pairs:                          # backward adds the three gradients
            s.backward(s.mse_loss(s.pde.heat(start, coefficient=field, **settings), target))
        s.step(adam, [field])
        s.reset()
    learned = s.numpy(field)

before = float(np.abs(between(np.full(16, 1.5)) - between(truth)).mean())
after = float(np.abs(between(learned) - between(truth)).mean())
print("mean error of the conductivity", round(before, 3), "->", round(after, 4))
assert after < before / 3

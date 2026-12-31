# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An inverse problem: recover the first temperature of a ring from the blurred one measured later."""
import numpy as np
import mojolearn as ml

position = np.arange(32)
truth = np.exp(-((position - 16) ** 2) / 8.0).astype(np.float32)
settings = dict(diffusivity=1.0, dt=0.25, steps=4)
measured = np.asarray(ml.pde.heat(truth, **settings))

with ml.ops.Session(record=True) as s:
    target = s.tensor(measured)
    guess = s.tensor(measured, requires_grad=True)           # begin from what was measured
    descent = s.optimizer("sgd", lr=0.4)
    for step in range(100):
        misfit = s.sum(s.square(s.sub(s.pde.heat(guess, **settings), target)))
        s.backward(misfit)
        s.step(descent, [guess])
        s.reset()
    recovered = s.numpy(guess)

before = float(np.linalg.norm(measured - truth))
after = float(np.linalg.norm(recovered - truth))
print("distance to the truth", round(before, 4), "->", round(after, 4))
assert after < 0.5 * before

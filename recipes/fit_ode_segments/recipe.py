# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit the frequency of an oscillation from a first guess that is far off, by multiple shooting, and ask how the fit moves with its data."""
import os
import tempfile

import numpy as np
import mojolearn as ml

TRUE = 3.0
times = np.linspace(0.0, 10.0, 41)                           # almost five turns
turn = np.array([[0.0, 1.0], [-1.0, 0.0]], np.float32)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "turn.program")
    with ml.ops.Session(record=False) as c:                  # the right-hand side takes t, y and the frequency
        t, y, w = c.full([1], 0.0), c.full([2, 1], 0.0), c.full([1, 1], 1.0)
        c.capture(inputs=[t, y, w], outputs=[c.mul(c.matmul(c.tensor(turn), y), w)]).save(path)
    swing = ml.optimize.UserObjective(path)
    seen = np.stack([np.cos(TRUE * times), -np.sin(TRUE * times)]).astype(np.float32)

    # one trajectory from a third of the frequency is out of step after half a turn; each of twenty short ones is not
    fit = ml.integrate.multiple_shooting(swing, times, seen, [1.0, 0.0], [1.0], n_segments=20, continuity="constraint")
    learned = float(np.asarray(fit.args)[0])
    gap = float(np.abs(np.asarray(fit.gaps)).max())

    with ml.ops.Session(record=True) as s:                   # the same fit inside a program: its derivative in the data
        data = s.tensor(seen, requires_grad=True)
        again = s.integrate.multiple_shooting(swing, times, data, [1.0, 0.0], [learned], n_segments=20)
        s.backward(s.sum(again.args))
        pull = np.abs(s.numpy(s.grad_tensor(data))).sum(axis=0)

print("frequency", round(learned, 3), "true", TRUE, "largest gap", gap)
print("the observation that moves it most is at t =", float(times[pull.argmax()]))
assert abs(learned - TRUE) < 0.01 and gap < 1e-4

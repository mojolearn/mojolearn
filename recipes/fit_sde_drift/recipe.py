# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the drift of a stochastic differential equation, dy = -a y dt + b dW, from the mean of its paths."""
import os
import tempfile

import numpy as np
import mojolearn as ml

TRUE_A, B = 1.5, 0.3
starts = np.full((256, 1), 2.0, np.float32)                  # 256 paths, each with its own Brownian motion
settings = dict(method="euler", dt=1 / 32, random_state=3)

with tempfile.TemporaryDirectory() as folder:
    drift_path, noise_path = os.path.join(folder, "f.program"), os.path.join(folder, "g.program")
    with ml.ops.Session(record=False) as c:                  # both programs take t, y, a and b
        t, y, a, b = (c.full([1], 1.0) for _ in range(4))
        c.capture(inputs=[t, y, a, b], outputs=[c.scale(c.mul(a, y), -1.0)]).save(drift_path)
        c.capture(inputs=[t, y, a, b], outputs=[c.scale(b, 1.0)]).save(noise_path)
    f, g = ml.optimize.UserObjective(drift_path), ml.optimize.UserObjective(noise_path)
    paths = np.asarray(ml.sde.sdeint(f, g, starts, [0.0, 0.5, 1.0], [TRUE_A, B], **settings))
    mean_path = paths.mean(axis=1)                           # (times, 1)

    with ml.ops.Session(record=True) as s:
        y0, target = s.tensor(starts), s.tensor(mean_path)
        rate = s.tensor(np.array([0.5], np.float32), requires_grad=True)
        noise = s.tensor(np.array([B], np.float32))
        adam = s.optimizer("adam", lr=0.05)
        for step in range(150):
            ys = s.sde.sdeint(f, g, y0, [0.0, 0.5, 1.0], s.cat([rate, noise]), **settings)
            s.backward(s.mse_loss(s.mean(ys, dim=1), target))
            s.step(adam, [rate])
            s.reset()
        learned = float(s.numpy(rate)[0])

print("drift rate", round(learned, 4), "true", TRUE_A)
assert paths.shape == (3, 256, 1)
assert abs(learned - TRUE_A) < 0.05

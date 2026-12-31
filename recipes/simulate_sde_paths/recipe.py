# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Simulate dy = a y dt + b y dW and compare every path with the exact answer on the same Brownian motion."""
import os
import tempfile

import numpy as np
import mojolearn as ml

A, B, PATHS, SEED = 0.5, 0.3, 4096, 7

with tempfile.TemporaryDirectory() as folder:
    drift_path, noise_path = os.path.join(folder, "f.program"), os.path.join(folder, "g.program")
    with ml.ops.Session(record=False) as c:                  # both programs take t, y, a and b
        t, y, a, b = (c.full([1], 1.0) for _ in range(4))
        c.capture(inputs=[t, y, a, b], outputs=[c.mul(a, y)]).save(drift_path)
        c.capture(inputs=[t, y, a, b], outputs=[c.mul(b, y)]).save(noise_path)
    f, g = ml.optimize.UserObjective(drift_path), ml.optimize.UserObjective(noise_path)
    paths = np.asarray(ml.sde.sdeint(f, g, np.ones((PATHS, 1), np.float32), [0.0, 1.0], [A, B],
                                     method="milstein", dt=1 / 64, random_state=SEED))

end = paths[-1, :, 0]
w, _ = ml.sde.brownian_interval(0.0, 1.0, t0=0.0, t1=1.0, n_paths=PATHS, random_state=SEED)   # the same motion
exact = np.exp((A - B ** 2 / 2) + B * np.asarray(w)[:, 0])

print("mean", round(float(end.mean()), 4), "expected", round(float(np.exp(A)), 4),
      "mean distance to the exact paths", round(float(np.abs(end - exact).mean()), 5))
assert paths.shape == (2, PATHS, 1)
assert abs(end.mean() - np.exp(A)) < 0.04                    # five standard errors: 0.51 / sqrt(4096) each
assert np.abs(end - exact).mean() < 0.02                     # of the order of the step, 1 / 64

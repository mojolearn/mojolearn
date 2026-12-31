# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""See a delayed correction, y'(t) = -y(t - lag), settle, swing or run away as its lag grows."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = np.linspace(0.0, 20.0, 81)
answers = {}

with tempfile.TemporaryDirectory() as folder:
    slope_path, history_path = os.path.join(folder, "f.program"), os.path.join(folder, "history.program")
    with ml.ops.Session(record=False) as c:                  # f takes t, y(t) and y(t - lag)
        t, y, delayed = (c.full([1], 1.0) for _ in range(3))
        c.capture(inputs=[t, y, delayed], outputs=[c.scale(delayed, -1.0)]).save(slope_path)
        c.capture(inputs=[t], outputs=[c.add(c.scale(t, 0.0), c.full([1], 1.0))]).save(history_path)
    f, history = ml.optimize.UserObjective(slope_path), ml.optimize.UserObjective(history_path)
    for lag in (0.3, 1.0, 2.0):
        answers[lag] = np.asarray(ml.dde.solve_dde(f, history, (0, 20), lag, t_eval=times).y)[0]

for lag, y in answers.items():
    print("lag", lag, "lowest", round(float(y.min()), 3), "largest after time 15", round(float(np.abs(y[60:]).max()), 4))
# the theory of this equation: no swing up to a lag of 1 / e, a swing that dies out up to pi / 2, a growing one past it
assert answers[0.3].min() > -1e-3
assert answers[1.0].min() < -0.4 and np.abs(answers[1.0][60:]).max() < 0.05
assert np.abs(answers[2.0][60:]).max() > 2.0

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve an oscillator, u'' + c u = 0, with a PINN, and find the unknown c from a few measurements of u."""
import os
import tempfile

import numpy as np
import mojolearn as ml

TRUE_C = 4.0
times = np.linspace(0, 2, 9, dtype=np.float32).reshape(-1, 1)
x = np.vstack([times, [[0.0]]]).astype(np.float32)                # nine measurements, and the first slope
y = np.vstack([np.sin(2 * times), [[2.0]]]).astype(np.float32)    # u(t) = sin(2 t), u'(0) = 2
kind = np.array([-1] * 9 + [1])                                   # -1: y is u; 1: y is row 1 of the derivatives, u'

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "oscillator.program")
    with ml.ops.Session(record=False) as s:                       # the equation: of x, u, u'', u' and c
        t, u, utt, ut = (s.full([2, 1], 0.0) for _ in range(4))
        c = s.full([1, 1], 1.0)
        s.capture(inputs=[t, u, utt, ut, c], outputs=[s.add(utt, s.mul(c, u))]).save(path)
    model = ml.neuralops.PINN(
        [1, 32, 32, 1], ml.optimize.UserObjective(path), lower=[0.0], upper=[2.0], derivatives=[[0, 0], [0, -1]],
        coefficients=[1.0], n_collocation=128, refine_every=1000, refine_count=16, condition_weight=10.0,
        epochs=4000, learning_rate=3e-3, random_state=0)
    model.fit(x, y, y_derivative=kind)
    residual = np.asarray(model.pde_residual(times))

new = np.linspace(0, 2, 50, dtype=np.float32).reshape(-1, 1)
error = float(np.max(np.abs(np.asarray(model.predict(new)) - np.sin(2 * new))))
learned = float(np.asarray(model.coefficients)[0])
print("c", round(learned, 3), "true", TRUE_C, "largest error of u", round(error, 4))
print("loss", float(model.losses[0]), "->", float(model.losses[-1]), "points", len(model.collocation))
assert len(model.collocation) == 128 + 3 * 16                     # three refinements in four thousand epochs
assert residual.shape == (9, 1)
assert abs(learned - TRUE_C) < 0.2
assert error < 0.05

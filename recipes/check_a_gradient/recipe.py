# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Differentiate a function numerically, and see whether automatic differentiation gives the same gradient."""
import os
import tempfile

import numpy as np
import mojolearn as ml

with tempfile.TemporaryDirectory() as folder:
    def saved(name, build):
        path = os.path.join(folder, name)
        with ml.ops.Session(record=False) as c:
            x = c.full([1], 1.0)
            c.capture(inputs=[x], outputs=[build(c, x)]).save(path)
        return ml.optimize.UserObjective(path)

    grow = saved("grow.program", lambda c, x: c.exp(c.scale(x, 2.0)))
    held = saved("held.program", lambda c, x: c.mul(x, c.detach(x)))     # x * x, half of whose gradient is cut off

    res = ml.differentiate.derivative(grow, np.array([0.0, 0.5, 1.0]))
    good = ml.differentiate.check_gradient(grow, np.array([1.0]))
    cut = ml.differentiate.check_gradient(held, np.array([3.0]))

df = np.asarray(res.df)
print("derivatives", df.tolist(), "errors", np.asarray(res.error).tolist())
print("agrees", bool(np.all(good.agrees)), "and behind detach", bool(np.all(cut.agrees)), "off by", float(np.ravel(cut.difference)[0]))
assert np.abs(df - 2 * np.exp(2 * np.array([0.0, 0.5, 1.0]))).max() < 1e-8
assert np.all(good.agrees)
assert not np.any(cut.agrees) and abs(float(np.ravel(cut.difference)[0]) + 3.0) < 1e-6    # 3 for the true 6

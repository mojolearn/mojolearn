# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ask whether measurements can determine a model's parameters before trusting the fit: decay y' = -a b y, of which only a b is seen."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import sensitivity

times = np.array([0.5, 1.0, 2.0, 3.0, 4.0], np.float32)
sigma = 0.05                                                         # the measurements' standard deviation
fit = np.array([0.5, 1.2])                                           # a and b
measured = np.exp(-0.6 * times) + sigma * np.array([0.4, -0.7, 0.2, 0.5, -0.3])

with tempfile.TemporaryDirectory() as folder:
    with ml.ops.Session(record=False) as c:                          # the right-hand side takes t, y, a and b
        t, y, a, b = (c.full([1], 1.0) for _ in range(4))
        c.capture(inputs=[t, y, a, b], outputs=[c.scale(c.mul(c.mul(a, b), y), -1.0)]).save(os.path.join(folder, "decay"))
    with ml.ops.Session(record=False) as c:                          # the residuals of the solved equation, in units of sigma
        a, b, k = (c.full([1], 1.0) for _ in range(3))
        at, seen = c.tensor(times), c.tensor(measured.astype(np.float32))
        for name, inputs, rate in (("product", [a, b], c.mul(a, b)), ("rate", [k], k)):
            left = c.sub(c.exp(c.scale(c.mul(rate, at), -1.0)), seen)
            c.capture(inputs=inputs, outputs=[c.scale(left, 1.0 / sigma)]).save(os.path.join(folder, name))

    # how the solution moves with a and b, straight from the solver: (states, parameters, times)
    moved = ml.integrate.forward_sensitivity(ml.optimize.UserObjective(os.path.join(folder, "decay")), (0, 4), [1.0],
                                             args=fit, t_eval=times, wrt="args", rtol=1e-5)
    seen = sensitivity.sensitivity_rank(moved.dy, sigma, axis=1, rtol=1e-3)
    print("rank", int(np.asarray(seen["rank"])[0]), "unseen direction", np.round(np.asarray(seen["Vh"])[1], 3).tolist())

    both = sensitivity.identifiability(ml.optimize.UserObjective(os.path.join(folder, "product")), fit)
    alone = sensitivity.identifiability(ml.optimize.UserObjective(os.path.join(folder, "rate")), [0.6])
print("a and b:", list(both["verdict"]), "-", both["reason"][0])
print("their product:", list(alone["verdict"]), np.asarray(alone["conf_low"]), np.asarray(alone["conf_high"]))

# the solution moves by b per unit of a and by a per unit of b, so along (a, -b) it does not move
assert int(np.asarray(seen["rank"])[0]) == 1
assert abs(abs(np.asarray(seen["Vh"])[1] @ (fit * [1, -1])) - np.linalg.norm(fit)) < 1e-3
assert list(both["verdict"]) == ["structurally suspect"] * 2 and list(alone["verdict"]) == ["identifiable"]
assert np.asarray(alone["conf_low"])[0] < 0.6 < np.asarray(alone["conf_high"])[0]

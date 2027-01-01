# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Find a fluid's viscosity from one look at its vorticity, by the gradient of the simulation."""
import numpy as np
import mojolearn as ml

n, true = 32, 0.02
x = np.arange(n) * 2 * np.pi / n
X, Y = np.meshgrid(x, x)
start = (np.sin(X + 0.3) * np.cos(2 * Y) + np.cos(3 * X - Y) + 0.5 * np.sin(2 * X + 2 * Y)).astype(np.float32)
when = {"dt": 0.05, "steps": 40}
seen = np.asarray(ml.pde.navier_stokes_2d(start, viscosity=true, **when).vorticity)

log_viscosity = np.log(0.1)                                        # a first guess, five times too large
for step in range(8):                                              # Gauss-Newton's step in the one unknown
    with ml.ops.Session(record=True) as s:
        nu = s.tensor(np.exp([log_viscosity]).astype(np.float32), requires_grad=True)
        flow = s.pde.navier_stokes_2d(s.tensor(start), viscosity=nu, **when)
        miss = s.sub(flow.vorticity, s.tensor(seen))
        loss = s.mean(s.mul(miss, miss))
        s.backward(loss)
        value, slope = float(s.numpy(loss)), float(s.grad(nu)[0]) * np.exp(log_viscosity)
    if value < 1e-8:                                               # the two fields agree to float32
        break
    log_viscosity -= np.clip(2 * value / slope, -1.0, 1.0)         # the loss is a square: its root falls along a line
    print(step, "viscosity", round(float(np.exp(log_viscosity)), 5), "loss", value)

assert abs(np.exp(log_viscosity) / true - 1) < 0.02

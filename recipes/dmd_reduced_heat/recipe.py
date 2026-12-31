# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A reduced model of a simulated heat equation: three modes found in 20 snapshots forecast the next 20."""
import numpy as np
import mojolearn as ml

points, ratio, steps = 32, 0.25, 4                                            # a ring; diffusivity dt / dx^2; steps a snapshot
angle = 2 * np.pi * np.arange(points) / points
u = (1.0 + np.sin(angle) + 0.5 * np.cos(3 * angle)).astype(np.float32)       # a mean and two waves

course = [u]
for _ in range(39):                                                           # the full simulation: 40 snapshots
    u = np.asarray(ml.pde.heat(u, diffusivity=ratio, dt=1.0, steps=steps))
    course.append(u)
course = np.stack(course, axis=1)                                             # a column a time

model = ml.dmd.DMD(svd_rank=3, sorted_eigs="abs")
model.fit(course[:, :20])                                                     # it sees the first half alone
ahead = np.asarray(model.forecast(np.arange(20, 40, dtype=np.float32))).real

# the scheme's own decay of a wave of k periods, by hand: 1 - 4 ratio sin^2(pi k / points) a step
decay = [(1 - 4 * ratio * np.sin(np.pi * k / points) ** 2) ** steps for k in (3, 1, 0)]
eigs = np.asarray(model.eigs)
error = float(np.abs(ahead - course[:, 20:]).max())
print("decay a snapshot", np.round(eigs.real, 4), "by hand", np.round(decay, 4))
print("largest error of the forecast", round(error, 5))
assert np.abs(eigs - decay).max() < 1e-3
assert error < 5e-3

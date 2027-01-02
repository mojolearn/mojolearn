# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A reduced model learned from snapshots of a heat equation, without its operator, run from a start it never saw."""
import numpy as np
import mojolearn as ml

points, step = 64, 0.02
angle = 2 * np.pi * np.arange(points) / points                                # a ring of length 2 pi


def heat(start, t):                                                           # the full model: u_t = u_xx
    return np.asarray(ml.pde.spectral_heat(start, diffusivity=1.0, t=t))


start = (1.0 + np.sin(angle) + 0.5 * np.cos(3 * angle)).astype(np.float32)   # a mean and two waves
X = np.stack([start] + [heat(start, step * k) for k in range(1, 51)], axis=1)  # a column a time

basis, s, _, energy = ml.dmd.pod(X, svd_rank=3)                               # 64 numbers a state become 3
Z = np.asarray(ml.dmd.pod_project(X, basis))
ddts = ml.sindy.differentiate(Z, ml.sindy.finite_difference(order=4, axis=1), step)
A = ml.dmd.operator_inference(Z, ddts, modelform="A")                         # z' = A z, fitted to the data alone
model = ml.optimize.UserObjective(ml.dmd.reduced_program(A=A))

other = (2.0 - np.sin(angle) + np.cos(3 * angle)).astype(np.float32)         # another start of the same waves
times = [0.1, 0.5, 1.0]
z = ml.integrate.solve_ivp(model, (0, 1), ml.dmd.pod_project(other, basis), t_eval=times, rtol=1e-6, atol=1e-7).y
ahead = np.asarray(ml.dmd.pod_reconstruct(z, basis))
full = np.stack([heat(other, t) for t in times], axis=1)

rates = np.sort(np.linalg.eigvals(np.asarray(A, dtype=np.float64)).real)     # by hand: -k^2 for k = 3, 1, 0
error = float(np.abs(ahead - full).max())
print("energy held", round(float(energy), 6), "rates", np.round(rates, 3), "by hand [-9 -1 0]")
print("largest error of the reduced model", round(error, 5))
assert np.abs(rates - [-9, -1, 0]).max() < 0.05
assert error < 5e-3

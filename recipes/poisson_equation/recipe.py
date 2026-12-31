# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve Poisson's equation, laplacian(u) = f, on a periodic square and compare with the exact answer."""
import numpy as np
from mojolearn import pde

side = 32
axis = np.arange(side) * 2 * np.pi / side
x, y = np.meshgrid(axis, axis, indexing="ij")
exact = np.sin(x) * np.cos(2 * y)
source = (-5.0 * exact).astype(np.float32)                   # the laplacian of the exact answer: -(1 + 4) u

u = np.asarray(pde.spectral_poisson(source, length=2 * np.pi))
error = float(np.abs(u - exact).max())

print("largest error", error)
assert u.shape == (side, side)
assert error < 1e-4

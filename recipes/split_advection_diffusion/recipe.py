# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Split an advection from a diffusion: u_t + u_x = 0.01 u_xx on a ring. In a window as long as the wind takes from one node to the next the advection is a
shift by one node, which smears nothing; the diffusion is stepped by the method of lines."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import coupling, ops, pde

n = 32
x = np.arange(n) / n
start = np.float32(np.sin(2 * np.pi * x))

with tempfile.TemporaryDirectory() as folder:
    rate, lines, shift = (os.path.join(folder, name) for name in ("rate.program", "lines.program", "shift.program"))
    with ops.Session(record=False) as s:
        t, u_xx = s.full([1], 0.0), s.full([n], 0.0)
        s.capture(inputs=[t, u_xx], outputs=[s.scale(u_xx, 0.01)]).save(rate)
        h, u = s.full([1], 0.0), s.full([n, 1], 0.0)                       # the advection's step takes its length h, here always 1 / n
        s.capture(inputs=[t, h, u], outputs=[s.matmul(s.tensor(np.float32(np.roll(np.eye(n), 1, axis=0))), u)]).save(shift)
    pde.method_of_lines(x, program=ml.optimize.UserObjective(rate), terms=["u_xx"], path=lines)
    split = coupling.solve_coupled(ml.optimize.UserObjective(lines), ml.optimize.UserObjective(shift), start, np.arange(n + 1) / n,
                                   second_kind="step", scheme="strang")

end = np.asarray(split.y)[:, -1]
print("height of the wave after one turn:", round(float(end.max()), 4))
# by hand: after one turn the wave stands where it began, lower by exp(-0.01 (2 pi)^2) = 0.6738
assert np.abs(end - start * np.exp(-0.01 * (2 * np.pi) ** 2)).max() < 2e-3

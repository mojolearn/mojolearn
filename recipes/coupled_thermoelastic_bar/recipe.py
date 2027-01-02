# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Heat a bar and let it expand: a heat equation and an elasticity on two meshes, coupled both ways, each with the sparse matrices of its own finite
elements. The temperature strains the bar, and a bar that is being stretched cools."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import coupling, fem, ops, sparse

h, steps = 0.1, 40                     # the windows at whose ends the two exchange
expansion, cooling = 1.0, 0.2


def forms(count):
    """A mesh of (0, 1) with its mass, stiffness and slope matrices, sparse."""
    mesh = fem.create_interval(count)
    points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
    return (points, cells, sparse.csr_array(fem.assemble_matrix("mass", points, cells)),
            sparse.csr_array(fem.assemble_matrix("stiffness", points, cells)),
            sparse.csr_array(fem.assemble_matrix("advection", points, cells, velocity=np.float32([1.0]))))


def diagonal(numbers):
    return sparse.diags([np.float32(numbers)], [0], format="csr")


heat_points, heat_cells, mass, conduction, slope = forms(12)
bar_points, bar_cells, _, stiffness, bar_slope = forms(5)
n, m = len(heat_points), len(bar_points)
heat_free, bar_free = np.ones((n, 1), np.float32), np.ones((m, 1), np.float32)      # 0 in the rows of the held ends
heat_free[[0, -1]] = bar_free[0] = 0.0

# each is M u' = L u + f, and its state holds what it reads beside its own field, by an equation without a time: 0 = -copy + read
# the heat equation, M (T' + cooling strain') = -K T, where M strain is the slope matrix times the displacement d; the ends are held at 0 and 1
heat_mass = sparse.block_array([[mass * heat_free, (slope * heat_free) * cooling], [None, diagonal(np.zeros(n))]])
heat_linear = sparse.block_array([[conduction * -heat_free - diagonal(1 - heat_free[:, 0]), None], [None, diagonal(-np.ones(n))]])
# the elasticity has no time of its own: 0 = -K d + expansion (slope matrix)^T T, the left end held
bar_mass = diagonal(np.zeros(2 * m))
bar_linear = sparse.block_array([[stiffness * -bar_free - diagonal(1 - bar_free[:, 0]), (sparse.csr_array(bar_slope.T) * bar_free) * expansion],
                                 [None, diagonal(-np.ones(m))]])
# the field alone crosses, the first half of what the other writes, to the vertices of the other mesh
to_bar = sparse.hstack([coupling.transfer_matrix(heat_points, heat_cells, bar_points), sparse.csr_array((m, n))])
to_heat = sparse.hstack([coupling.transfer_matrix(bar_points, bar_cells, heat_points), sparse.csr_array((n, m))])


def rest(folder, name, held):
    """f(t, u, r) = (held, r)."""
    path, count = os.path.join(folder, name), len(held)
    with ops.Session(record=False) as s:
        t, u, r = s.full([1], 0.0), s.full([2 * count, 1], 0.0), s.full([count, 1], 0.0)
        s.capture(inputs=[t, u, r], outputs=[s.cat([s.tensor(np.float32(held)[:, None]), r], 0)]).save(path)
    return ml.optimize.UserObjective(path)


with tempfile.TemporaryDirectory() as folder:
    heat, bar = rest(folder, "heat.program", np.r_[np.zeros(n - 1), 1.0]), rest(folder, "bar.program", np.zeros(m))
    solved = coupling.solve_coupled(heat, bar, np.zeros(2 * n + 2 * m, np.float32), h * np.arange(steps + 1), n_first=2 * n,
                                    first_kind="linearly-implicit", first_linear=heat_linear, first_mass=heat_mass,
                                    second_kind="linearly-implicit", second_linear=bar_linear, second_mass=bar_mass,
                                    to_first=to_heat, to_second=to_bar, waveform="constant")

    # where it comes to rest, in one block system: both weak forms on one mesh, the displacement of degree 2, joined in one for fem.solve
    conducts, strained = os.path.join(folder, "conducts.program"), os.path.join(folder, "strained.program")
    with ops.Session(record=False) as s:
        x, field, gradient, other = s.full([1], 0.0), s.full([1, 1], 0.0), s.full([1, 1], 0.0), s.full([1, 2], 0.0)
        flux = s.matmul(gradient, s.tensor(np.float32([[0, 1]])))                            # the row (0, its gradient)
        stress = s.sub(flux, s.matmul(other, s.tensor(np.float32([[0, expansion], [0, 0]]))))  # (0, strain less the thermal one)
        s.capture(inputs=[x, field, gradient], outputs=[flux]).save(conducts)
        s.capture(inputs=[x, field, gradient, other], outputs=[stress]).save(strained)
    joined = coupling.coupled_program(ml.optimize.UserObjective(conducts), ml.optimize.UserObjective(strained), 1, 1, kind="form", gdim=1)
    still = np.asarray(fem.solve(ml.optimize.UserObjective(joined), heat_points, heat_cells, [0, n - 1, n], np.float32([0, 1, 0]),
                                 spaces=[[1, 1], [2, 1]]).u)

y = np.asarray(solved.y)[:, -1]
temperature, moved = y[:n], y[2 * n:2 * n + m]
print("passes a window:", int(np.asarray(solved.iterations).max()), "at most")
print("the free end moved by", round(float(moved[-1]), 4))
# by hand: at rest the temperature is x, the strain x and the displacement x^2 / 2, which linear elements give exactly at their vertices
assert np.asarray(solved.converged).all()
assert np.abs(temperature - heat_points.ravel()).max() < 1e-3
assert np.abs(moved - bar_points.ravel() ** 2 / 2).max() < 1e-3
assert np.abs(still[:n] - heat_points.ravel()).max() < 1e-3 and np.abs(still[n:2 * n] - heat_points.ravel() ** 2 / 2).max() < 1e-3

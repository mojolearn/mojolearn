# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Heat a bar and let it expand: a heat equation and an elasticity on two meshes, coupled both ways, each a program of its own. The temperature strains the
bar, and a bar that is being stretched cools."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn import coupling, fem, ops

h, steps = 0.1, 40                     # the windows at whose ends the two exchange
expansion, cooling = 1.0, 0.2


def dense(A):
    """A csr record's numbers as an array."""
    data, columns, starts = np.asarray(A.data), np.asarray(A.indices), np.asarray(A.indptr)
    made = np.zeros(tuple(int(k) for k in A.shape))
    made[np.repeat(np.arange(len(made)), np.diff(starts)), columns] = data
    return made


def forms(count):
    """A mesh of (0, 1) with its mass, stiffness and slope matrices."""
    mesh = fem.create_interval(count)
    points, cells = np.asarray(mesh.points), np.asarray(mesh.cells)
    return (points, cells, dense(fem.assemble_matrix("mass", points, cells)), dense(fem.assemble_matrix("stiffness", points, cells)),
            dense(fem.assemble_matrix("advection", points, cells, velocity=np.float32([1.0]))))


heat_points, heat_cells, mass, conduction, slope = forms(12)
bar_points, bar_cells, _, stiffness, bar_slope = forms(5)
n, m = len(heat_points), len(bar_points)

# the heat equation's backward Euler step, 0 and 1 held at the ends; its state is the temperature, and the strain of the step before
system, right = mass + h * conduction, mass.copy()
for end in (0, n - 1):
    system[end], right[end] = np.eye(n)[end], 0.0
step = np.linalg.solve(system, right)
held = np.linalg.solve(system, np.eye(n)[n - 1])
strain = np.linalg.solve(mass, slope)                                  # of a displacement at the same points
heat_state = np.block([[step, cooling * step], [np.zeros((n, 2 * n))]])
heat_reads = np.vstack([-cooling * step @ strain, strain])
# the elasticity has no time of its own: the displacement that a temperature calls for, the left end held
stiffness[0], load = np.eye(m)[0], expansion * bar_slope.T
load[0] = 0.0
displacement = np.linalg.solve(stiffness, load)


def saved(folder, name, state, reads, answer):
    """The step g(t, h, u, r) of a participant."""
    path = os.path.join(folder, name)
    with ops.Session(record=False) as s:
        t, length, u, r = s.full([1], 0.0), s.full([1], 0.0), s.full([state, 1], 0.0), s.full([reads, 1], 0.0)
        s.capture(inputs=[t, length, u, r], outputs=[answer(s, u, r)]).save(path)
    return ml.optimize.UserObjective(path)


with tempfile.TemporaryDirectory() as folder:
    heat = saved(folder, "heat.program", 2 * n, n, lambda s, u, r: s.add(
        s.add(s.matmul(s.tensor(np.float32(heat_state)), u), s.matmul(s.tensor(np.float32(heat_reads)), r)),
        s.tensor(np.float32(np.r_[held, np.zeros(n)])[:, None])))
    bar = saved(folder, "bar.program", m, m, lambda s, u, r: s.add(s.scale(u, 0.0), s.matmul(s.tensor(np.float32(displacement)), r)))
    # the temperature, the first n numbers of what the heat writes, to the bar's mesh, and the displacement back
    to_bar = np.hstack([dense(coupling.transfer_matrix(heat_points, heat_cells, bar_points)), np.zeros((m, n))])
    to_heat = coupling.transfer_matrix(bar_points, bar_cells, heat_points)
    solved = coupling.solve_coupled(heat, bar, np.zeros(2 * n + m, np.float32), h * np.arange(steps + 1), n_first=2 * n, first_kind="step",
                                    second_kind="step", to_first=to_heat, to_second=np.float32(to_bar), waveform="constant")

    # where it comes to rest, in one block system: both weak forms on one mesh, the displacement of degree 2, joined in one for fem.solve
    conducts, strained = os.path.join(folder, "conducts.program"), os.path.join(folder, "strained.program")
    with ops.Session(record=False) as s:
        x, field, gradient, other = s.full([1], 0.0), s.full([1, 1], 0.0), s.full([1, 1], 0.0), s.full([1, 2], 0.0)
        flux = s.matmul(gradient, s.tensor(np.float32([[0, 1]])))                            # the row (0, its gradient)
        stress = s.sub(flux, s.matmul(other, s.tensor(np.float32([[0, expansion], [0, 0]]))))  # (0, strain less the thermal one)
        s.capture(inputs=[x, field, gradient], outputs=[flux]).save(conducts)
        s.capture(inputs=[x, field, gradient, other], outputs=[stress]).save(strained)
    joined = coupling.coupled_program(ml.optimize.UserObjective(conducts), ml.optimize.UserObjective(strained), 1, 1, kind="form", gdim=1)
    rest = np.asarray(fem.solve(ml.optimize.UserObjective(joined), heat_points, heat_cells, [0, n - 1, n], np.float32([0, 1, 0]),
                                spaces=[[1, 1], [2, 1]]).u)

y = np.asarray(solved.y)[:, -1]
temperature, moved = y[:n], y[2 * n:]
print("passes a window:", int(np.asarray(solved.iterations).max()), "at most")
print("the free end moved by", round(float(moved[-1]), 4))
# by hand: at rest the temperature is x, the strain x and the displacement x^2 / 2, which linear elements give exactly at their vertices
assert np.asarray(solved.converged).all()
assert np.abs(temperature - heat_points.ravel()).max() < 1e-3
assert np.abs(moved - bar_points.ravel() ** 2 / 2).max() < 1e-3
assert np.abs(rest[:n] - heat_points.ravel()).max() < 1e-3 and np.abs(rest[n:2 * n] - heat_points.ravel() ** 2 / 2).max() < 1e-3

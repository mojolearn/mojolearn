# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A pendulum in x and y, whose rod is an equation between its states: differentiated, solved, and compiled again where other states are better."""
import numpy as np
import mojolearn as ml

system = ml.integrate.EquationSystem()
D = system.D
x, y = system.state("x", 1.0), system.state("y")
u, v, T = system.state("u"), system.state("v"), system.variable("T")
system.equations(D(x) == u, D(y) == v, D(u) == -T * x, D(v) == -T * y - 1, x ** 2 + y ** 2 == 1)
structure = system.structure()
print("index", int(structure.structural_index), "differentiated", np.asarray(structure.differentiations).tolist())

model, now, reached, chosen = system.compile(), 0.0, {}, []
for part in range(8):                                        # let go from the horizontal, until t = 2
    names = list(model.names("states")[0])
    chosen.append(names[:2])
    choice = ml.optimize.UserObjective(model.to_program("selection"))
    solved = ml.dae.solve_dae(ml.optimize.UserObjective(model.to_program()), (now, 2.0), model.y0, mass=model.mass, events=choice, terminal=[True],
                              rtol=2e-5, atol=1e-6)
    now, last = float(np.asarray(solved.t)[-1]), np.asarray(solved.y)[:, -1]
    reached = dict(zip(names, last.tolist()))
    if int(solved.status) != 1:
        break
    model = system.compile(initial_names=names, initial=last, t0=now)   # other states from here on

rod = reached["x"] ** 2 + reached["y"] ** 2 - 1
energy = (reached["u"] ** 2 + reached["v"] ** 2) / 2 + reached["y"]
print("states", chosen, "rod", rod, "energy", energy)

assert int(structure.structural_index) == 3 and np.asarray(structure.differentiations).tolist() == [1, 1, 0, 0, 2]
assert chosen[:2] == [["y", "v"], ["x", "u"]]
assert now == 2.0 and abs(rod) < 2e-4 and abs(energy) < 1e-2

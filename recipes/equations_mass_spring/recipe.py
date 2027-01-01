# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A mass on a spring with a damper, written as its two equations, solved, and its damping learned from the motion."""
import numpy as np
import mojolearn as ml

system = ml.integrate.EquationSystem()
D = system.D
x = system.state("x", 1.0, "m")
v = system.state("v", 0.0, "m/s")
m = system.parameter("m", 2000.0, "g")                       # (compiled in the SI's units: 2 kg)
k = system.parameter("k", 2.0, "N/m")
c = system.parameter("c", 4.0, "N s/m")
system.equations(D(x) == v, m * D(v) == -k * x - c * v)
print(system.describe())

model = system.compile()                                     # a wrong unit would be refused here
motion = ml.optimize.UserObjective(model.to_program())
times = np.array([0.5, 1.0, 2.0, 3.0])
solved = np.asarray(ml.integrate.solve_ivp(motion, (0, 3), model.y0, t_eval=times, args=model.args, rtol=1e-5, atol=1e-7).y)
exact = (1 + times) * np.exp(-times)                         # m = k = 2 and c = 4: critically damped

with ml.ops.Session(record=True) as s:
    y0, target = s.tensor(np.asarray(model.y0)), s.tensor(solved)
    keep = s.tensor(np.array([2.0, 2.0, 0.0], np.float32))
    only = s.tensor(np.array([0.0, 0.0, 1.0], np.float32))   # the damping's place in args
    damping = s.tensor(np.array([2.0], np.float32), requires_grad=True)
    adam = s.optimizer("adam", lr=0.05)
    for step in range(200):
        solution = s.integrate.solve_ivp(motion, (0, 3), y0, t_eval=times, args=s.add(keep, s.mul(damping, only)))
        s.backward(s.mse_loss(solution.y, target))
        s.step(adam, [damping])
        s.reset()
    learned = float(s.numpy(damping)[0])

print("largest error of the solve", float(np.abs(solved[0] - exact).max()), "damping", round(learned, 3))
assert np.abs(solved[0] - exact).max() < 0.001
assert abs(learned - 4.0) < 0.1

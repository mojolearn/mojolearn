# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Follow the steady state of a chemical oscillator, the Brusselator, until it starts to oscillate; follow the oscillation; and ask how its start moves."""
import os
import tempfile

import numpy as np
import mojolearn as ml

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "brusselator.program")
    with ml.ops.Session(record=False) as c:                  # x' = a - (b + 1) x + x^2 y,  y' = b x - x^2 y
        t, u, a, b = c.full([1], 0.0), c.full([1, 2], 1.0), c.full([1], 1.0), c.full([1], 1.0)
        x = c.matmul(u, c.tensor(np.array([[1.0], [0.0]], np.float32)))
        y = c.matmul(u, c.tensor(np.array([[0.0], [1.0]], np.float32)))
        net = c.sub(c.mul(x, b), c.mul(c.mul(x, x), y))
        rate = c.add(c.mul(c.sub(a, x), c.tensor(np.array([[1.0, 0.0]], np.float32))), c.mul(net, c.tensor(np.array([[-1.0, 1.0]], np.float32))))
        c.capture(inputs=[t, u, a, b], outputs=[rate]).save(path)
    fun = ml.optimize.UserObjective(path)

    steady = ml.integrate.continuation(fun, [1.0, 1.5], [1.0, 1.5], 1, ds=0.05, dsmax=0.2, p_max=3.0)
    start = list(steady["point_kind"]).index("hopf")
    onset = float(steady["point_parameter"][start])

    # the orbits that are born there: the point, its period, and the direction in which they leave it
    orbits = ml.integrate.continuation(fun, steady["point_y"][start], [1.0, onset], 1, kind="periodic_orbit", period=steady["point_period"][start],
                                       tangent0=steady["point_direction"][start], ds=0.05, max_steps=12, tol_stability=1e-3)
    last = int(orbits["length"][0]) - 1
    b_last, period = float(orbits["parameter"][last]), float(orbits["period"][last])
    turn = ml.integrate.solve_ivp(fun, (0.0, period), orbits["y"][last], t_eval=[period], args=[1.0, b_last], rtol=2e-5, atol=1e-7)
    gap = float(np.abs(np.asarray(turn.y)[:, -1] - np.asarray(orbits["y"][last])).max())

    with ml.ops.Session(record=True) as s:                   # the onset inside a program: its slope in a
        args = s.tensor(np.array([1.0, 1.9], np.float32), requires_grad=True)
        point = s.integrate.bifurcation_point(fun, [1.1, 1.9], args, 1, kind="hopf")
        s.backward(s.sum(point.parameter))
        slope = float(s.numpy(s.grad_tensor(args))[0])

print("oscillations start at b =", round(onset, 6), "with the coefficient", round(float(steady["point_normal_form"][start]), 4))
print("at b =", round(b_last, 3), "the period is", round(period, 3), "and after it the state is back within", gap)
print("d onset / d a =", round(slope, 4))
assert abs(onset - 2.0) < 1e-6 and abs(slope - 2.0) < 1e-4 and last > 0 and gap < 0.01

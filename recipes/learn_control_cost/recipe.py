# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the control weight of a model predictive controller from the path that a better tuned one drives."""
import os
import tempfile

import numpy as np
import mojolearn as ml

TRUE_R, STEPS = 0.3, 15
start = np.array([1.0, 0.0], np.float32)                     # a cart one unit from its place, at rest
first_plan = np.zeros((10, 1), np.float32)                   # ten stages ahead, one force
limits = dict(u_lower=-1.5, u_upper=1.5)

with tempfile.TemporaryDirectory() as folder:
    plant_path, cost_path = os.path.join(folder, "plant.program"), os.path.join(folder, "cost.program")
    with ml.ops.Session(record=False) as c:                  # both programs take the state, the force and r
        x, u, r = c.full([2], 1.0), c.full([1], 1.0), c.full([1], 1.0)
        turned_a = c.tensor(np.array([[1.0, 0.0], [0.2, 1.0]], np.float32))
        turned_b = c.tensor(np.array([[0.02, 0.2]], np.float32))
        after = c.add(c.matmul(c.reshape(x, [1, 2]), turned_a), c.matmul(c.reshape(u, [1, 1]), turned_b))
        c.capture(inputs=[x, u, r], outputs=[c.add(c.reshape(after, [2]), c.scale(r, 0.0))]).save(plant_path)
        c.capture(inputs=[x, u, r], outputs=[c.add(c.sum(c.mul(x, x)), c.sum(c.mul(r, c.mul(u, u))))]).save(cost_path)
    plant, cost = ml.optimize.UserObjective(plant_path), ml.optimize.UserObjective(cost_path)
    controller = ml.control.MPC(plant, cost, first_plan, np.array([TRUE_R], np.float32), **limits)
    wanted, forces = (np.asarray(v) for v in controller.simulate(start, STEPS))

    with ml.ops.Session(record=True) as s:
        x0, plan, target = s.tensor(start), s.tensor(first_plan), s.tensor(wanted)
        weight = s.tensor(np.array([1.0], np.float32), requires_grad=True)
        adam = s.optimizer("adam", lr=0.02)
        for step in range(200):
            path, _ = s.control.mpc_simulate(plant, cost, x0, plan, STEPS, weight, **limits)
            s.backward(s.mse_loss(path, target))
            s.step(adam, [weight])
            s.reset()
        learned = float(s.numpy(weight)[0])

print("control weight", round(learned, 4), "true", TRUE_R)
assert wanted.shape == (STEPS + 1, 2) and np.abs(forces).max() <= 1.5
assert abs(learned - TRUE_R) < 0.02

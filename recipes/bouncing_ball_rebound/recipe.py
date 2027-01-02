# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn how high a ball was dropped from and how much of its speed a bounce keeps, through the solver that bounces it."""
import os
import tempfile

import numpy as np
import mojolearn as ml

times = [0.5, 1.25, 1.5, 1.75, 2.0]
TRUE = np.array([1.0, 0.8], np.float32)                      # the height, and the part of the speed that is kept

with tempfile.TemporaryDirectory() as folder:
    with ml.ops.Session(record=False) as c:                  # y = (height, speed); the pull is 2
        t, y, keep = c.full([1], 0.0), c.full([1, 2], 0.0), c.full([1], 0.0)
        fall = c.add(c.matmul(y, c.tensor([[0.0, 0.0], [1.0, 0.0]])), c.tensor([[0.0, -2.0]]))
        floor = c.matmul(y, c.tensor([[1.0], [0.0]]))        # the event: the height falls through 0
        bounce = c.mul(c.mul(y, c.tensor([[0.0, -1.0]])), keep)   # the state after it: (0, -keep speed)
        programs = {"fall": fall, "floor": floor, "bounce": bounce}
        for name, answer in programs.items():
            path = os.path.join(folder, name + ".program")
            c.capture(inputs=[t, y, keep], outputs=[answer]).save(path)
            programs[name] = ml.optimize.UserObjective(path)
    ball = dict(t_eval=times, events=programs["floor"], direction=-1, reset=programs["bounce"], rtol=2e-5, atol=1e-7)
    measured = np.asarray(ml.integrate.solve_ivp(programs["fall"], (0, 2), [TRUE[0], 0.0], args=TRUE[1:], **ball).y)

    with ml.ops.Session(record=True) as s:
        target, still = s.tensor(measured), s.tensor(np.zeros(1, np.float32))
        height = s.tensor(np.array([1.1], np.float32), requires_grad=True)
        kept = s.tensor(np.array([0.6], np.float32), requires_grad=True)
        adam = s.optimizer("adam", lr=0.01)
        for step in range(300):
            solution = s.integrate.solve_ivp(programs["fall"], (0, 2), s.cat([height, still], 0), args=kept, **ball)
            s.backward(s.mse_loss(solution.y, target))       # across the bounce, whose own time moves too
            s.step(adam, [height, kept])
            s.reset()
        learned = np.concatenate([s.numpy(height), s.numpy(kept)])

print("height and rebound", np.round(learned, 3).tolist(), "true", TRUE.tolist())
assert np.abs(learned - TRUE).max() < 0.02

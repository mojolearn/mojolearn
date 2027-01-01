# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Choose when to measure a decay y' = -k y, whose start and rate are not known: among candidate times, then at any time, then one by one;
and where to put sensors."""
import os
import tempfile

import numpy as np
import mojolearn as ml
from mojolearn.sensitivity import design

grid = np.arange(0.0, 5.01, 0.25, np.float32)                        # when a measurement could be made
start, rate = np.array([1.0], np.float32), np.array([0.9], np.float32)   # what is believed so far

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "decay")
    with ml.ops.Session(record=False) as c:                          # the right-hand side takes t, y and k
        t, y, k = (c.full([1], 1.0) for _ in range(3))
        c.capture(inputs=[t, y, k], outputs=[c.scale(c.mul(k, y), -1.0)]).save(path)
    decay = ml.optimize.UserObjective(path)

    # every candidate time at once: how the solution moves with y0 and k, (states, parameters, times)
    moved = ml.integrate.forward_sensitivity(decay, (0, 5), start, args=rate, t_eval=grid, rtol=1e-5)
    best = design.select(moved.dy, 2, axis=1, candidate_axis=2)
    chosen = np.sort(grid[np.asarray(best["indices"])])

    # the later of the two moves between the candidates, by the gradient of the criterion in the time itself
    with ml.ops.Session(record=True) as s:
        first, y0, k = s.tensor(chosen[:1]), s.tensor(start), s.tensor(rate)
        later = s.tensor(chosen[1:], requires_grad=True)
        adam = s.optimizer("adam", lr=0.01)
        for step in range(150):
            run = s.integrate.forward_sensitivity(decay, (0, 5), y0, args=k, t_eval=s.cat([first, later], 0), rtol=1e-5)
            told = s.sensitivity.design.optimality(s.sensitivity.fisher_information(run.dy, axis=1))
            s.backward(s.scale(s.sum(told), -1.0))
            s.step(adam, [later])
            s.reset()
        refined = float(s.numpy(later)[0])

# without a best guess: 256 rates the decay could have, what each would show at each time, and measurements with errors of 0.05
rates = np.exp(np.random.default_rng(0).normal(np.log(0.9), 0.4, 256))
shown = np.exp(-grid[:, None] * rates)
before = design.expected_information_gain(shown, 0.05)
when = int(np.argmax(np.asarray(before["lower"])))
seen = np.exp(-0.7 * grid[when])                                     # measured there: the next one is planned with it known
after = design.expected_information_gain(shown, 0.05, log_weights=-0.5 * ((seen - shown[when]) / 0.05) ** 2)

# where to put three sensors on a rod whose temperature is a mix of three shapes: QR with column pivoting takes them one by one, and the
# exchanges go on from there
place = np.linspace(-1.0, 1.0, 21)
modes = np.stack([np.ones(21), place, place ** 2], axis=1)           # a row a place, a column a shape
pivots = np.asarray(ml.linalg.qr(modes.T, mode="economic", pivoting=True)[2])[:3].tolist()
sensors = design.select(modes, 3)

print("best two of the candidate times", chosen.tolist(), "the later one refined", round(refined, 3), "1 / k =", round(1 / 0.9, 3))
print("one measurement at", grid[when], "is worth", np.asarray(before["lower"])[when], "nats, the next one", np.asarray(after["lower"]).max())
print("three sensors on the rod by pivots", pivots, "and by exchanges", sorted(np.asarray(sensors["indices"]).tolist()))

# y0 and k are seen through exp(-k t) and -t exp(-k t): the determinant (t2 - t1)^2 exp(-2 k (t1 + t2)) is largest at 0 and 1 / k
assert chosen[0] == 0.0 and abs(chosen[1] - 1 / 0.9) <= 0.25
assert abs(refined - 1 / 0.9) < 0.02
assert 0 < np.asarray(after["lower"]).max() < np.asarray(before["lower"])[when] < np.log(256)
# of 1, s and s^2 on [-1, 1] the best three places are the two ends and the middle
assert sorted(np.asarray(sensors["indices"]).tolist()) == [0, 10, 20]
assert float(sensors["value"]) >= float(design.optimality(modes[pivots].T @ modes[pivots])) - 1e-9

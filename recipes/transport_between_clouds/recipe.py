# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Learn the shift between two clouds of points whose pairs are not known, by the cost of optimal transport in a training step."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
shift = np.array([1.5, -0.7], np.float32)
cloud = rng.standard_normal((40, 2)).astype(np.float32)
target = (cloud + shift)[rng.permutation(40)]                 # the same cloud, moved, its points in another order
weights = np.full(40, 1 / 40, np.float32)

costs = []
with ml.ops.Session(record=True) as s:
    x, y = s.tensor(cloud), s.tensor(np.ascontiguousarray(target.T))           # (40, 2) and (2, 40)
    lengths = s.tensor((target ** 2).sum(axis=1, keepdims=True).T)             # the targets' squared lengths, (1, 40)
    move = s.tensor(np.zeros((1, 2), np.float32), requires_grad=True)
    descent = s.optimizer("sgd", lr=0.25)
    for step in range(20):
        moved = s.add(x, move)
        # every squared distance, |p - q|^2 = |p|^2 - 2 p.q + |q|^2
        distances = s.add(s.sub(s.sum(s.mul(moved, moved), dim=1), s.scale(s.matmul(moved, y), 2.0)), lengths)
        cost = s.ot.emd2(weights, weights, distances)
        costs.append(float(s.numpy(cost).ravel()[0]))
        s.backward(s.sum(cost))
        s.step(descent, [move])
        s.reset()
    found = s.numpy(move).ravel()

print("found", np.round(found, 4).tolist(), "first cost", round(costs[0], 4), "last", costs[-1])
# a cloud and the same cloud moved by t cost |t|^2 to match, whatever the points are: each step halves what is left of t
assert abs(costs[0] - float(shift @ shift)) < 1e-3
assert abs(costs[1] - float(shift @ shift) / 4) < 1e-3
assert np.abs(found - shift).max() < 1e-3

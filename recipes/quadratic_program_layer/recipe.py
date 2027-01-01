# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Put a quadratic program behind a linear layer, and learn the layer from the decisions the program makes."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
features = rng.standard_normal((64, 3)).astype(np.float32)
truth = np.array([[1.0, -0.5, 0.2, 0.0], [0.0, 0.8, -0.4, 0.3], [-0.6, 0.1, 0.5, -0.9]], np.float32)     # four scores of three features

# the decision: shares x of a budget of 1, at least 0, nearest to the scores: minimize |x|^2 / 2 - scores.x, sum x = 1, -x <= 0
quadratic, at_least_0, budget = np.eye(4, dtype=np.float32), -np.eye(4, dtype=np.float32), np.ones((1, 4), np.float32)


def decide(session, scores):
    """The program's solution for each row of scores: 64 programs in one call."""
    return session.cvxlayers.quadratic_program(quadratic, session.scale(scores, -1.0), at_least_0, np.zeros(4, np.float32),
                                               budget, np.ones(1, np.float32)).x


losses = []
with ml.ops.Session(record=True) as s:
    x = s.tensor(features)
    wanted = s.tensor(s.numpy(decide(s, s.matmul(x, s.tensor(truth)))))             # the decisions alone: the scores are not seen
    weights = s.tensor(np.zeros((3, 4), np.float32), requires_grad=True)
    adam = s.optimizer("adam", lr=0.05)
    for step in range(200):
        loss = s.mse_loss(decide(s, s.matmul(x, weights)), wanted)
        losses.append(float(s.numpy(loss)))
        s.backward(loss)
        s.step(adam, [weights])
        s.reset()
    shares = s.numpy(decide(s, s.matmul(x, weights)))

print("loss", round(losses[0], 5), "->", round(losses[-1], 7), "shares of the first row", np.round(shares[0], 3).tolist())
# each answer meets the program's constraints, whatever the layer learned
assert np.abs(shares.sum(axis=1) - 1).max() < 1e-4 and shares.min() > -1e-4
assert losses[-1] < 0.01 * losses[0]

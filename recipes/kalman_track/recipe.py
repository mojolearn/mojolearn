# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Track a moving target from noisy positions with a Kalman filter and smoother."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
steps = np.arange(60)
path = np.column_stack([1.0 * steps, 0.5 * steps])           # a constant velocity of (1, 0.5)
observed = (path + 0.7 * rng.standard_normal((60, 2))).astype(np.float32)

move = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
watch = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)     # the state: position, then velocity
model = ml.statespace.KalmanFilter(
    transition_matrices=move, observation_matrices=watch,
    transition_covariance=1e-4 * np.eye(4), observation_covariance=0.49 * np.eye(2),
    initial_state_mean=np.zeros(4), initial_state_covariance=10.0 * np.eye(4))
filtered, _ = model.filter(observed)
smoothed, _ = model.smooth(observed)


def error(positions):
    return float(np.sqrt(np.mean((np.asarray(positions) - path) ** 2)))


print("error observed", round(error(observed), 3), "filtered", round(error(np.asarray(filtered)[:, :2]), 3),
      "smoothed", round(error(np.asarray(smoothed)[:, :2]), 3), "last velocity", np.round(filtered[-1][2:], 3).tolist())
assert error(np.asarray(smoothed)[:, :2]) < 0.6 * error(observed)
assert np.abs(np.asarray(filtered)[-1, 2:] - [1.0, 0.5]).max() < 0.15

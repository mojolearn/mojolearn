# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit a population pharmacokinetic model: typical clearance and volume, and how much subjects differ."""
import numpy as np
from mojolearn import pharmacometrics as pmx

SUBJECTS = 24
ids = np.repeat(np.arange(1, SUBJECTS + 1), 5).astype(np.float32)
time = np.tile([0, 1, 2, 4, 8], SUBJECTS).astype(np.float32)
amount = np.where(time == 0, 100, 0).astype(np.float32)      # one intravenous dose each

truth = pmx.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.05, 0.05], sigma=[0.01])
observed = truth.simulate(ids, time, AMT=amount, seed=1)

model = pmx.NonlinearMixedEffects(theta=[1.0, 10.0], omega=[0.1, 0.1], sigma=[0.02], covariance=False)
model.fit(ids, time, observed, AMT=amount)
theta = np.asarray(model.theta_).ravel()

print("clearance and volume", np.round(theta, 3).tolist(), "objective", round(float(model.ofv_), 2))
assert np.abs(theta / [2.0, 20.0] - 1).max() < 0.2
assert np.asarray(model.eta_).shape[0] == SUBJECTS           # each subject's own departure

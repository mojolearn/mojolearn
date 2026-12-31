# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Estimate the effect of covariates on survival with a Cox model, some subjects censored."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((800, 2))
hazard = np.exp(0.7 * X[:, 0])                               # the second covariate has no effect
event_time = rng.exponential(1.0 / hazard)
durations = np.minimum(event_time, 2.0)                      # the study ends at time 2
observed = (event_time <= 2.0).astype(np.int64)

model = ml.CoxPHFitter().fit(X, durations, event_observed=observed)
effect = np.asarray(model.params_).ravel()
risk = np.asarray(model.predict_partial_hazard(X))

print("log hazard ratios", np.round(effect, 3).tolist(), "events", int(observed.sum()))
assert abs(effect[0] - 0.7) < 0.2
assert abs(effect[1]) < 0.2
assert risk.shape == (800,)

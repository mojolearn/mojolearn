# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ask which effects of a logistic regression are real: standard errors, p-values and confidence intervals."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((3000, 3)).astype(np.float32)
y = (X[:, 0] - X[:, 1] + rng.logistic(size=3000) > 0).astype(np.int64)      # the third column does nothing

model = ml.linear_model.LogisticRegression(penalty=None).fit(X, y)
result = ml.logistic_inference(model, X, y)
p_values = np.asarray(result.pvalues).ravel()
interval = np.asarray(result.conf_int())

print("parameters", np.round(np.asarray(result.params).ravel(), 3).tolist(), "p-values", p_values.tolist())
assert np.abs(np.asarray(model.coef_).ravel() - [1.0, -1.0, 0.0]).max() < 0.2
assert int(np.sum(p_values < 1e-6)) == 2                     # the two real effects, not the third or the intercept
assert interval.shape[-1] == 2

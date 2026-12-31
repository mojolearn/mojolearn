# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Choose a parameter by cross-validation: search the strength of a ridge penalty over a grid."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((120, 4)).astype(np.float32)
y = X @ np.array([3.0, -2.0, 1.0, 0.0], dtype=np.float32) + 0.1 * rng.standard_normal(120).astype(np.float32)

folds = ml.model_selection.KFold(4, shuffle=True, random_state=0)
search = ml.model_selection.GridSearchCV(ml.linear_model.Ridge(), {"alpha": [0.01, 1.0, 1000.0]}, cv=folds)
search.fit(X, y)

print("best", search.best_params_, "score", round(float(search.best_score_), 4))
assert search.best_params_["alpha"] < 1000.0   # that penalty shrinks the coefficients about tenfold
assert search.best_score_ > 0.99
assert search.predict(X[:5]).shape == (5,)     # the best candidate, refitted on every row

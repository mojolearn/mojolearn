# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Estimate how well a random forest generalizes, by five-fold cross-validation."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.random((600, 4), dtype=np.float32)
y = ((X[:, 0] > 0.5) ^ (X[:, 1] > 0.5)).astype(np.int64)   # no straight line separates these classes

forest = ml.ensemble.RandomForestClassifier(n_estimators=40, max_depth=8, random_state=0)
folds = ml.model_selection.KFold(5, shuffle=True, random_state=0)
scores = np.asarray(ml.model_selection.cross_val_score(forest, X, y, cv=folds))

print("fold accuracies", np.round(scores, 3).tolist(), "mean", round(float(scores.mean()), 3))
assert scores.shape == (5,)
assert scores.mean() > 0.8

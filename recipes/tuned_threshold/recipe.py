# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Move a classifier's decision threshold for a rare class, chosen by cross-validation."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
y = (rng.random(2000) < 0.1).astype(np.int64)                 # one row in ten is positive
X = (rng.standard_normal((2000, 2)) + 1.2 * y[:, None]).astype(np.float32)

plain = ml.linear_model.LogisticRegression().fit(X, y)
tuned = ml.model_selection.TunedThresholdClassifierCV(ml.linear_model.LogisticRegression(),
                                                      scoring="balanced_accuracy", cv=5).fit(X, y)

score = ml.metrics.balanced_accuracy_score
before = float(score(y, plain.predict(X)))
after = float(score(y, tuned.predict(X)))

print("threshold", round(float(tuned.best_threshold_), 3), "balanced accuracy", round(before, 3), "->", round(after, 3))
assert 0.0 < tuned.best_threshold_ < 0.5
assert after > before + 0.05

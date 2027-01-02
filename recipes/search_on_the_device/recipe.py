# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Cross-validate a ridge penalty on tensors of a session: on a GPU library the folds, the fits and the scores are made where the data
lie, and the session's own report says what was copied."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
X = rng.standard_normal((240, 5)).astype(np.float32)
y = (X @ np.array([3.0, -2.0, 1.0, 0.0, 0.5]) + 0.1 * rng.standard_normal(240)).astype(np.float32)
grid = {"alpha": [0.01, 1.0, 1000.0]}

with ml.ops.Session(record=False) as s:
    rows, targets = s.tensor(X), s.tensor(y)                 # one copy to the device each
    search = s.GridSearchCV(s.Ridge(), grid, cv=4)           # estimators of the session, by their own names
    search.fit(rows, targets)
    copies = [r for r in s.function_report(["function", "uploads", "downloads"]) if r["function"] == "GridSearchCV.fit"]
    answer = s.numpy(search.predict(rows))                   # one read, at the end

plain = ml.model_selection.GridSearchCV(ml.linear_model.Ridge(), grid, cv=4).fit(X, y)    # the same search on arrays
print("copies of the search's fit", copies, "best", plain.best_params_)
assert copies[0]["downloads"] == 0
assert np.abs(np.asarray(answer).ravel() - np.asarray(plain.predict(X)).ravel()).max() < 1e-4

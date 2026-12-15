# SPDX-License-Identifier: Apache-2.0
"""The Python install check (tools/ops/install_checks.sh): run by the INSTALLED package (`pip install mojolearn` from
the release's wheels in a fresh venv, from a directory outside the checkout, `python -I`), never by the checkout's
tree. One small fit and predict over the real library, the same fit in every language's install check: KMeans with
2 clusters and seed 0 over the 6 rows below. It prints what the library says it is (runtime_report: its version,
vendor and schema hash), the column it runs on and the predicted rows; exit 1 when the prediction is not one label per
row."""
import json
import sys

import numpy as np

import mojolearn as ml

X = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], dtype=np.float32)
model = ml.KMeans(n_clusters=2, random_state=0).fit(X)
labels = np.asarray(model.predict(X))
report = ml.runtime_report()
print("INSTALL_CHECK report " + (report if isinstance(report, str) else json.dumps(report, sort_keys=True, default=str)))
print("INSTALL_CHECK column " + json.dumps(ml.column(), sort_keys=True, default=str))
print("INSTALL_CHECK rows %d" % (labels.shape[0] if labels.ndim == 1 else -1))
sys.exit(0 if labels.shape == (6,) else 1)

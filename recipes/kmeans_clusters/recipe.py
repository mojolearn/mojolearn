# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Find three clusters with k-means and check their centers."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
true_centers = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]], dtype=np.float32)
X = np.repeat(true_centers, 100, axis=0) + 0.3 * rng.standard_normal((300, 2)).astype(np.float32)

model = ml.KMeans(n_clusters=3, n_init=5, random_state=7).fit(X)
labels = np.asarray(model.predict(X))
centers = np.asarray(model.cluster_centers_)
centers = centers[np.argsort(centers[:, 0])]

print("centers", np.round(centers, 2).tolist(), "sizes", np.bincount(labels).tolist())
assert np.abs(centers - true_centers).max() < 0.15
assert sorted(np.bincount(labels).tolist()) == [100, 100, 100]

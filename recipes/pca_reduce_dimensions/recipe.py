# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Reduce six correlated columns to the two directions that hold their variance."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
hidden = rng.standard_normal((400, 2)).astype(np.float32)
mixing = rng.standard_normal((2, 6)).astype(np.float32)
X = hidden @ mixing + 0.01 * rng.standard_normal((400, 6)).astype(np.float32)

pca = ml.decomposition.PCA(n_components=2).fit(X)
Z = np.asarray(pca.transform(X))
explained = float(np.sum(pca.explained_variance_ratio_))
back = np.asarray(pca.inverse_transform(Z))

print("shape", Z.shape, "explained variance", round(explained, 5))
assert Z.shape == (400, 2)
assert explained > 0.999
assert np.abs(back - X).max() < 0.1

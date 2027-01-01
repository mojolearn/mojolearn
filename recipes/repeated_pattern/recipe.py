# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A pattern of 20 times put twice into noise, the second time larger and higher, and found by the matrix profile."""
import numpy as np
import mojolearn as ml

m = 20
series = np.random.default_rng(0).normal(size=200).astype(np.float32)
pattern = np.sin(np.linspace(0.0, 9.0, m)).astype(np.float32)
series[40:40 + m] = pattern
series[130:130 + m] = 3.0 * pattern + 1.0                          # each window is compared less its mean, over its deviation

profile = ml.tsml.stump(series, m)[0]                              # of every window: how far its nearest other window is
distances, places = ml.tsml.motifs(series, profile, max_distance=1.0)
found = np.sort(np.asarray(places)[0])
print("the pattern stands at", found)
assert found.tolist() == [40, 130]

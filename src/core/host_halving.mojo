# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The halving tree of a block's sum on the host, the one body (audit w1103a): what core/pinned_reduce.mojo's
`pinned_block_sum` does over a block's threads in `identical`, replayed over a list of their partials. Read by the host
columns of the tile folds, the row norms, k-means, DBSCAN, the PCA family and gradient boosting, which each held a copy.
A leaf: it imports nothing.

Plain float32 adds with no flush inside: a caller flushes the total where its kernel does. The trees that flush every add
(resample/host/resample_host.mojo, preprocessing/host/scaler_oracle.mojo, svm/host/smo_oracle.mojo) are another sum."""


@always_inline
def host_halving_fold(mut red: List[Float32], width: Int) -> Float32:
    """`red[t] += red[t + step]`, `step = width / 2 .. 1`: the sum of the first `width` words (a power of two), which it
    overwrites."""
    var step = width // 2
    while step > 0:
        for t in range(step):
            red[t] = red[t] + red[t + step]
        step //= 2
    return red[0]

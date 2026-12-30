# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KFold's contiguous folds of n rows (scikit-learn's KFold without shuffle): the first n % k folds hold n // k + 1 rows, the
rest n // k. The one body (audit w1103a) of the RidgeCV folds, CSP's cross-validated shrinkage, the target encoder's folds,
the metrics splitter and the conformal folds, on the host and in their kernels. A leaf: it imports nothing."""


@always_inline
def kf_start(n: Int, k: Int, f: Int) -> Int:
    """The first row of fold f."""
    return f * (n // k) + min(f, n % k)


@always_inline
def kf_end(n: Int, k: Int, f: Int) -> Int:
    """One past the last row of fold f."""
    return kf_start(n, k, f) + n // k + (1 if f < n % k else 0)


@always_inline
def kf_fold_of(p: Int, n: Int, k: Int) -> Int:
    """The fold of position p of the row order."""
    var q = n // k
    var r = n - q * k
    var border = r * (q + 1)
    if p < border:
        return p // (q + 1)
    return r + (p - border) // q

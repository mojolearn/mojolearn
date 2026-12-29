# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sign of an eigenvector or a singular vector (scikit-learn's svd_flip): the entry of the largest size, the first of
equal ones, is not negative. The one body (audit w1103a) of one thread's column: the host column's sign flip
(x_decomp/pca_oracle.mojo `host_sign_flip`: PCA, TruncatedSVD, eigh and the kernel solvers), KernelPCA's
(x_neighbors/items.mojo), the batched eigensolver's (x_decomp/rr_batch.mojo) and the tridiagonal functions'. The device's
`sign_flip_kernel` (x_decomp/pca.mojo) is the same rule for a team of threads on one column, by two block reductions.
Comparisons and a negation only: no rounding, the same words on every column. A leaf: it imports nothing."""


@always_inline
def sign_column[origin: MutOrigin](v: MutPointer[Float32, origin], n: Int, stride: Int, col: Int):
    """Column `col` of the n rows of `v` (row stride `stride`), negated when its first entry of the largest magnitude is
    below zero. A NaN is never the largest; a column of zeros or NaNs stays as it is."""
    var biggest = Float32(0.0)
    var first = -1
    for f in range(n):  # the column's rows, ascending (the first maximum is kept)
        var m = abs(v.unsafe_load(f * stride + col))
        if m > biggest:
            biggest = m
            first = f
    if first >= 0 and v.unsafe_load(first * stride + col) < Float32(0.0):
        for f in range(n):  # the negation
            v.unsafe_store(f * stride + col, -v.unsafe_load(f * stride + col))

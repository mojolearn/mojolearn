# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What a PCA fit refuses of its shapes, once a call, on both columns. A leaf, no import, no state."""


def pca_validate(n_rows: Int, n_cols: Int, n_components: Int) raises:
    """The four shape refusals `pca_fit` makes first (cuML's `pcaFit` asserts, in their order).

    One column is admitted (lane sk-kernels, 2026-10-15): scikit-learn's PCA
    fits a single feature (check_fit2d_1feature), and `eig_and_truncate`
    takes the 1 x 1 covariance without the Jacobi. cuML's assert refuses it;
    the full (R-SVD) arm keeps that refusal in `pca_full_validate`."""
    if n_cols < 1:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if n_rows <= 1:
        raise Error("Parameter n_rows: number of rows cannot be less than two")
    if n_components <= 0:
        raise Error(
            "Parameter n_components: number of components cannot be less than one"
        )
    if n_components > n_cols:
        raise Error("n_components cannot exceed n_cols")

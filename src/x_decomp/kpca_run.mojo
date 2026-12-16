# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN pieces of bindings/kpca_native.mojo: the float32 rounding of a scalar setting. Typed Mojo only, no Python
import (tools/python_free_dirs.sh); moved unchanged (lane rs-decomposition,
2026-11-12). Lane typed-core-L1 wave 2 (2026-12-04): the gamma default, the query route and every width refusal the
door (bindings/kpca_native_door.mojo) and the member (core/xneighbors_member.mojo `_kp_fit` / `_kp_transform`) each
wrote, once, on typed words."""


def _f32_scalar(value: Float64) -> Float64:
    return Float64(Float32(value))


def kpca_gamma(given: Bool, value: Float64, cols: Int) -> Float64:
    """gamma (`given` False: None, 1 / n_features), rounded to float32 as the kernels read it."""
    return _f32_scalar(value if given else 1.0 / Float64(cols))


def kpca_check_precomputed_fit(precomputed: Bool, rows: Int, cols: Int) raises:
    """A precomputed kernel matrix is square (scikit-learn's words)."""
    if precomputed and rows != cols:
        raise Error("Precomputed matrix must be a square matrix.")


def kpca_check_precomputed_query(precomputed: Bool, cols: Int, fitted_rows: Int) raises:
    """A precomputed query holds one column per fitted row."""
    if precomputed and cols != fitted_rows:
        raise Error("KernelPCA: a precomputed kernel needs " + String(fitted_rows)
            + " columns (the fitted rows), got " + String(cols))


def kpca_check_query_features(precomputed: Bool, cols: Int, fitted_cols: Int) raises:
    """A feature-space query has the fitted input's width."""
    if not precomputed and fitted_cols != cols:
        raise Error("KernelPCA: query and fitted input feature counts differ")


def kpca_check_query_cover(alpha_rows: Int, fitted_rows: Int, column_rows: Int, total_rows: Int) raises:
    """Rebound public storage must hold every word the query kernels read (longer vectors keep their prefix)."""
    if alpha_rows != fitted_rows or column_rows < fitted_rows or total_rows < 1:
        raise Error("KernelPCA: fitted query buffers do not cover the fitted row count")


def kpca_check_alpha(values_rows: Int, vector_cols: Int) raises:
    """eigenvalues_ covers every stored eigenvector."""
    if values_rows < vector_cols:
        raise Error("KernelPCA: eigenvalues_ is shorter than the eigenvector count")


def kpca_query_fused(rows: Int, count: Int) -> Bool:
    """The fused query; an empty query or no components takes the centered query and its finish."""
    return rows != 0 and count != 0

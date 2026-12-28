# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SILHOUETTE'S DISTANCE OF TWO ROWS under each metric (one body for the host's rows and the device's kernels).

A metric is a compile-time word, the public distance functions' code (neighbors/impl/distance/detail/distance_cells.mojo
PD_*, whose bodies compute it), or one of the two forms of a distance matrix the caller has:

  PD_PRECOMPUTED (-1)   X is the n x n matrix itself.
  SIL_COLUMNS (-2)      X holds the matrix's rows of a drawn sample, all its columns: column j of the sample is the matrix's
                        column COLUMNS[j].

THE AUX WORDS (int32), given to every metric but the default: 0 whether a distance of the matrix is negative, 1 whether its
diagonal holds one above SIL_DIAGONAL_TOL (scikit-learn's two refusals of a precomputed matrix), 2 .. COLUMNS. A row that
finds one stores the constant 1, so the threads' order does not matter.

UNDEFINED DISTANCES. scikit-learn takes SciPy's NaN for 'correlation' of a constant row and 'braycurtis' of two rows of
zeros, and its own 1 for 'cosine' of a zero row; a silhouette whose mean distances hold a NaN is 0 (its nan_to_num)."""
from checks.numerics import ftz
from metrics.checks.pinned_distance import l2sqrt_unexpanded
from neighbors.impl.distance.detail.distance_cells import (
    PD_COSINE, PD_EUCLIDEAN, PD_HAVERSINE, PD_METRIC_COUNT, PD_PRECOMPUTED, PD_JENSENSHANNON, PD_MAHALANOBIS, PD_NAN_EUCLIDEAN,
    PD_SEUCLIDEAN, pair_distance,
)

comptime SIL_COLUMNS = -2
#: the aux words before COLUMNS
comptime SIL_AUX_HEAD = 2
#: scikit-learn's bound on a precomputed diagonal: a hundred times the float type's epsilon
comptime SIL_DIAGONAL_TOL = Float32(1.1920929e-05)

comptime _X = MutPointer[Float32, MutAnyOrigin]
comptime _AUX = MutPointer[Int32, MutAnyOrigin]


@always_inline
def sil_is_matrix(metric: Int) -> Bool:
    """Whether X holds distances, not samples."""
    return metric == PD_PRECOMPUTED or metric == SIL_COLUMNS


@always_inline
def sil_has_kernel(metric: Int) -> Bool:
    """Whether the rows' kernel computes this metric. 'seuclidean' and 'mahalanobis' read a parameter of the whole of X, so
    their distances come from `metrics.pairwise_distances` first (metrics/silhouette_forms.mojo)."""
    if metric < SIL_COLUMNS or metric >= PD_METRIC_COUNT:
        return False
    return (metric != PD_SEUCLIDEAN and metric != PD_MAHALANOBIS and metric != PD_JENSENSHANNON
            and metric != PD_NAN_EUCLIDEAN)


@always_inline
def sil_cell[METRIC: Int](x: _X, row: Int, j: Int, n_cols: Int, aux: _AUX, p: Float32) -> Float32:
    """The distance of rows `row` and `j`."""
    comptime if METRIC == PD_EUCLIDEAN:
        return l2sqrt_unexpanded(x, row, j, n_cols)
    elif METRIC == PD_PRECOMPUTED:
        return ftz(x.unsafe_load(row * n_cols + j))
    elif METRIC == SIL_COLUMNS:
        return ftz(x.unsafe_load(row * n_cols + Int(aux.unsafe_load(SIL_AUX_HEAD + j))))
    else:
        # (no weights and no inverse covariance: X stands in for the two pointers no unweighted metric reads)
        return pair_distance[METRIC, False](
            x, row * n_cols, x, j * n_cols, n_cols, x, x, p, Float32(1.0), Float32(0.0), True, METRIC != PD_COSINE)


@always_inline
def sil_check_cell[METRIC: Int](x: _X, row: Int, j: Int, n_cols: Int, aux: _AUX):
    """Cell (row, j) of a precomputed matrix against scikit-learn's two rules (module note)."""
    var v = sil_cell[METRIC](x, row, j, n_cols, aux, Float32(0.0))
    if v < Float32(0.0):
        aux.unsafe_store(0, Int32(1))
    if j == row and abs(v) > SIL_DIAGONAL_TOL:
        aux.unsafe_store(1, Int32(1))


def sil_check_said(negative: Int32, diagonal: Int32) raises:
    """scikit-learn's refusals of a precomputed matrix, from the two aux words."""
    if negative != 0:
        raise Error("ValueError: Negative values in data passed to `pairwise_distances`. Precomputed distance  need to have"
                    + " non-negative values.")
    if diagonal != 0:
        raise Error("ValueError: The precomputed distance matrix contains non-zero elements on the diagonal. Use "
                    + "np.fill_diagonal(X, 0).")


def sil_check_shape(metric: Int, n_rows: Int, n_cols: Int) raises:
    """The shapes a metric takes: a precomputed matrix is square, 'haversine' has two columns."""
    if metric == PD_PRECOMPUTED and n_rows != n_cols:
        raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(n_rows) + ", "
                    + String(n_cols) + ") for " + String(n_rows) + " indexed.")
    if metric == PD_HAVERSINE and n_cols != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")

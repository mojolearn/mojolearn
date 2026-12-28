# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SILHOUETTE'S DISTANCE OF TWO ROWS under each metric (one body for the host's rows and the device's kernels).

A metric is a compile-time word, the public distance functions' code (neighbors/impl/distance/detail/distance_cells.mojo
PD_*, whose bodies compute it), or PD_PRECOMPUTED: X is the n x n matrix of the distances itself, the caller's or the one
`metrics.pairwise_distances` made for a metric without a kernel here (metrics/silhouette_forms.mojo).

THE METRIC'S NUMBER (`aux`, one word of the request): Minkowski's p as its float32 bits; for PD_PRECOMPUTED SIL_OURS where the
library computed the matrix. A caller's matrix is judged by scikit-learn's two rules (`sil_marks`); one of ours is not, since a
rounded distance may lie a last bit below 0.

UNDEFINED DISTANCES. scikit-learn takes SciPy's NaN for 'correlation' of a constant row and 'braycurtis' of two rows of
zeros, and its own 1 for 'cosine' of a zero row; a silhouette whose mean distances hold a NaN is 0 (its nan_to_num)."""
from checks.numerics import ftz
from metrics.checks.pinned_distance import l2sqrt_unexpanded
from neighbors.impl.distance.detail.distance_cells import (
    DPtr, PD_COSINE, PD_EUCLIDEAN, PD_HAVERSINE, PD_JENSENSHANNON, PD_MAHALANOBIS, PD_METRIC_COUNT, PD_NAN_EUCLIDEAN,
    PD_PRECOMPUTED, PD_SEUCLIDEAN, pair_distance,
)

#: PD_PRECOMPUTED's `aux` word for a matrix the library computed
comptime SIL_OURS = 1
#: `sil_marks`' answers, and the words the kernel flags them in: a distance below 0, a diagonal above SIL_DIAGONAL_TOL
comptime SIL_NEGATIVE = Int32(1)
comptime SIL_DIAGONAL = Int32(2)
comptime SIL_FLAGS = 2
#: scikit-learn's bound on a precomputed diagonal: a hundred times the float type's epsilon
comptime SIL_DIAGONAL_TOL = Float32(1.1920929e-05)


@always_inline
def sil_has_kernel(metric: Int) -> Bool:
    """Whether the rows' kernel computes this metric. 'seuclidean' and 'mahalanobis' read a parameter of the whole of X, so
    their distances come from `metrics.pairwise_distances` first (metrics/silhouette_forms.mojo)."""
    if metric < PD_PRECOMPUTED or metric >= PD_METRIC_COUNT:
        return False
    return (metric != PD_SEUCLIDEAN and metric != PD_MAHALANOBIS and metric != PD_JENSENSHANNON
            and metric != PD_NAN_EUCLIDEAN)


@always_inline
def sil_cell[METRIC: Int](x: DPtr, row: Int, j: Int, n_cols: Int, p: Float32) -> Float32:
    """The distance of rows `row` and `j`."""
    comptime if METRIC == PD_EUCLIDEAN:
        return l2sqrt_unexpanded(x, row, j, n_cols)
    elif METRIC == PD_PRECOMPUTED:
        return ftz(x.unsafe_load(row * n_cols + j))
    else:
        # (no weights and no inverse covariance: X stands in for the two pointers no unweighted metric reads)
        return pair_distance[METRIC, False](
            x, row * n_cols, x, j * n_cols, n_cols, x, x, p, Float32(1.0), Float32(0.0), True, METRIC != PD_COSINE)


@always_inline
def sil_marks(v: Float32, diagonal: Bool) -> Int32:
    """What a cell of a caller's matrix breaks of scikit-learn's two rules, OR-ed (SIL_NEGATIVE, SIL_DIAGONAL)."""
    var marks = SIL_NEGATIVE if v < Float32(0.0) else Int32(0)
    if diagonal and abs(v) > SIL_DIAGONAL_TOL:
        marks |= SIL_DIAGONAL
    return marks


def sil_check_said(marks: Int32) raises:
    """scikit-learn's refusals of a precomputed matrix, in its order: the diagonal (silhouette_samples), then a negative
    distance (pairwise_distances)."""
    if (marks & SIL_DIAGONAL) != 0:
        raise Error("ValueError: The precomputed distance matrix contains non-zero elements on the diagonal. Use "
                    + "np.fill_diagonal(X, 0).")
    if (marks & SIL_NEGATIVE) != 0:
        raise Error("ValueError: Negative values in data passed to `pairwise_distances`. Precomputed distance  need to have"
                    + " non-negative values.")


def sil_check_shape(metric: Int, n_rows: Int, n_cols: Int) raises:
    """The shapes a metric takes: a precomputed matrix is square, 'haversine' has two columns."""
    if metric == PD_PRECOMPUTED and n_rows != n_cols:
        raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(n_rows) + ", "
                    + String(n_cols) + ") for " + String(n_rows) + " indexed.")
    if metric == PD_HAVERSINE and n_cols != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")

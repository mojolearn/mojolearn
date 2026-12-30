# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The k-NN metric names and their codes: the brute-force table and the ball cover's, which the search's admission
(neighbors/neighbors_knn_run.mojo) and the model file's reader (neighbors/native_archive_knn.mojo) share. A leaf: it imports
nothing, so a reader of a file compiles no search."""

#: cuVS `DistanceType` values (`cuvs/distance/distance.h:22-69`), mirrored
#: from `neighbors/impl/distance/detail/distance_ops.mojo`. The value gaps
#: are theirs. The tables below are the only copy.
comptime KNN_DIST_L2_EXPANDED = 0
comptime KNN_DIST_L2_SQRT_EXPANDED = 1
#: cuVS `DistanceType.CosineExpanded`: its zero-row refusal reads host query rows.
comptime KNN_DIST_COSINE = 2
comptime KNN_DIST_L1 = 3
comptime KNN_DIST_L2_SQRT_UNEXPANDED = 5
comptime KNN_DIST_INNER_PRODUCT = 6
comptime KNN_DIST_LINF = 7
comptime KNN_DIST_CANBERRA = 8
comptime KNN_DIST_LP = 9
comptime KNN_DIST_CORRELATION_EXPANDED = 10
#: cuVS `Haversine`
comptime KNN_DIST_HAVERSINE = 13
comptime KNN_DIST_BRAY_CURTIS = 14
comptime KNN_DIST_JS = 15


def knn_metric_code(key: String) -> Int:
    """The brute-force table (cuML's `NearestNeighbors._build_metric_type`,
    `nearest_neighbors.pyx:520-553`, the rows this tree computes, plus the
    extra metrics of `distance_ops.mojo::extra_metric_cell`): the
    `DistanceType` of a lower-cased metric name, -1 when it is not a row.
    NOT the `pairwise_distances` table: cuML has two and they disagree about
    'euclidean' (that one sends it to L2SqrtUnexpanded, this one to
    L2SqrtExpanded)."""
    if key == "euclidean" or key == "l2":
        return KNN_DIST_L2_SQRT_EXPANDED
    if key == "sqeuclidean":
        return KNN_DIST_L2_EXPANDED
    if key == "cityblock" or key == "l1" or key == "manhattan" or key == "taxicab":
        return KNN_DIST_L1
    if key == "chebyshev" or key == "linf":
        return KNN_DIST_LINF
    if key == "cosine":
        return KNN_DIST_COSINE
    if key == "minkowski" or key == "lp":
        return KNN_DIST_LP
    if key == "canberra":
        return KNN_DIST_CANBERRA
    if key == "braycurtis":
        return KNN_DIST_BRAY_CURTIS
    if key == "correlation":
        return KNN_DIST_CORRELATION_EXPANDED
    if key == "jensenshannon":
        return KNN_DIST_JS
    if key == "inner_product":
        return KNN_DIST_INNER_PRODUCT
    if key == "haversine":
        return KNN_DIST_HAVERSINE
    return -1


def knn_rbc_metric_code(key: String) -> Int:
    """THE BALL COVER'S OWN TABLE, and it is NOT `knn_metric_code`. Two rows
    differ, both for reasons about the INDEX and not the metric's name
    (`neighbors/impl/ball_cover/common.mojo`, DEVIATIONS 564 and 565):
    'euclidean'/'l2' goes to L2SqrtUNexpanded (the index stores radii
    computed by summing differences directly, and the query compares
    against them; DEVIATION 2 in `ball_cover.mojo`), and 'sqeuclidean' and
    'cosine' are absent (not metrics: the pruning IS the triangle
    inequality). -1 when the name is not a row."""
    if key == "euclidean" or key == "l2":
        return KNN_DIST_L2_SQRT_UNEXPANDED
    if key == "cityblock" or key == "l1" or key == "manhattan" or key == "taxicab":
        return KNN_DIST_L1
    if key == "chebyshev" or key == "linf":
        return KNN_DIST_LINF
    if key == "minkowski" or key == "lp":
        return KNN_DIST_LP
    return -1

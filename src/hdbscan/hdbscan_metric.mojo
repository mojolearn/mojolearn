# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HDBSCAN's METRIC WORD: what the metric's name packs (core/schema/hdbscan.json, NEW word 6), and which stages serve it.

  1                    the euclidean distance: the fit's own k-NN and spanning tree (every stage as it was). 'seuclidean',
                       'mahalanobis' and minkowski at p = 2 are this word too: their rows are moved into the metric's
                       space first (neighbors/metric_space.mojo)
  HDB_METRIC_BASE + c  the metric c of the one pairwise distance body (neighbors/impl/distance/detail/distance_cells.mojo
                       PD_*); c = PD_PRECOMPUTED (-1): X is the n x n distance matrix itself
  a minkowski power    neighbors/minkowski_cells.mojo's word: 4 in the low eight bits, the float32 p above them. It is
                       above 255, so it is none of the words before

Every metric but word 1 goes through THE DISTANCE TABLE (hdbscan/impl/detail/metric_table.mojo on a GPU column,
hdbscan/host/metric_table_host.mojo on the host column).

The names pack their words in the schema; minkowski's power is written by its hook (neighbors/metric_params_schema.mojo
`_hdbscan_p`: 1 and 2 are the manhattan and the euclidean words). A leaf: it imports the distance codes only, so the
member and both columns read one table. State: none."""
from neighbors.impl.distance.detail.distance_cells import (
    PD_BRAYCURTIS, PD_CANBERRA, PD_CHEBYSHEV, PD_CITYBLOCK, PD_CORRELATION, PD_COSINE, PD_DICE, PD_HAMMING, PD_HAVERSINE,
    PD_JACCARD, PD_MINKOWSKI, PD_PRECOMPUTED, PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH, PD_SQEUCLIDEAN, PD_YULE,
)
from neighbors.impl.distance.detail.distance_ops import DIST_BRAY_CURTIS, DIST_CANBERRA, DIST_L1, DIST_LINF, DIST_LP_UNEXPANDED
from neighbors.minkowski_cells import dbscan_is_minkowski, dbscan_minkowski_power

comptime HDB_METRIC_EUCLIDEAN = 1
comptime HDB_METRIC_BASE = 100
comptime HDB_METRIC_PRECOMPUTED = HDB_METRIC_BASE + PD_PRECOMPUTED
#: cluster/space_tree_cells.mojo TREE_METRIC_PD, restated (a leaf imports no tree): the ball tree's word of a metric it
#: measures by the distance body itself ('hamming', 'jaccard', ..., 'haversine')
comptime _TREE_PAIR = 100


@always_inline
def hdb_cell_served(c: Int) -> Bool:
    """Whether the distance table holds the distance body's code `c` (each is one fill kernel on a GPU column)."""
    return (c == PD_PRECOMPUTED or c == PD_SQEUCLIDEAN or c == PD_CITYBLOCK or c == PD_CHEBYSHEV or c == PD_MINKOWSKI
            or c == PD_COSINE or c == PD_CORRELATION or c == PD_CANBERRA or c == PD_BRAYCURTIS or c == PD_HAMMING
            or c == PD_JACCARD or c == PD_DICE or c == PD_ROGERSTANIMOTO or c == PD_RUSSELLRAO or c == PD_SOKALSNEATH
            or c == PD_YULE or c == PD_HAVERSINE)


@always_inline
def hdb_cell_predicts(c: Int) -> Bool:
    """Whether a new point can be placed under the code `c`: the hdbscan package keeps prediction data for the metrics its
    space trees take (hdbscan/hdbscan_.py `generate_prediction_data`), which leaves out 'cosine', 'correlation',
    'sqeuclidean', 'yule' and 'precomputed'."""
    return hdb_cell_served(c) and not (c == PD_COSINE or c == PD_CORRELATION or c == PD_SQEUCLIDEAN or c == PD_YULE
                                       or c == PD_PRECOMPUTED)


def hdb_metric_cell(metric: Int) -> Int:
    """The distance body's code (PD_*) of a table metric's word; -2 for a word that names none."""
    if dbscan_is_minkowski(metric):
        return PD_MINKOWSKI
    var c = metric - HDB_METRIC_BASE
    return c if hdb_cell_served(c) and c != PD_MINKOWSKI else -2


def hdb_metric_power(metric: Int) -> Float32:
    """Minkowski's p (2, unread, for every other metric)."""
    return dbscan_minkowski_power(metric) if dbscan_is_minkowski(metric) else Float32(2.0)


def hdb_metric_name(metric: Int) -> String:
    """The metric's name in a refusal."""
    if metric == HDB_METRIC_EUCLIDEAN:
        return String("euclidean")
    var c = hdb_metric_cell(metric)
    if c == PD_PRECOMPUTED:
        return String("precomputed")
    if c == PD_MINKOWSKI:
        return String("minkowski")
    if c == PD_SQEUCLIDEAN:
        return String("sqeuclidean")
    if c == PD_CITYBLOCK:
        return String("manhattan")
    if c == PD_CHEBYSHEV:
        return String("chebyshev")
    if c == PD_COSINE:
        return String("cosine")
    if c == PD_CORRELATION:
        return String("correlation")
    if c == PD_CANBERRA:
        return String("canberra")
    if c == PD_BRAYCURTIS:
        return String("braycurtis")
    if c == PD_HAMMING:
        return String("hamming")
    if c == PD_JACCARD:
        return String("jaccard")
    if c == PD_DICE:
        return String("dice")
    if c == PD_ROGERSTANIMOTO:
        return String("rogerstanimoto")
    if c == PD_RUSSELLRAO:
        return String("russellrao")
    if c == PD_SOKALSNEATH:
        return String("sokalsneath")
    if c == PD_YULE:
        return String("yule")
    if c == PD_HAVERSINE:
        return String("haversine")
    return String(metric)


def hdb_metric_check(metric: Int, rows: Int, features: Int) raises:
    """A metric word a stage was handed: refused when it names no metric, and scikit-learn's refusals of the two shapes a
    metric fixes ('precomputed': a square X, sklearn/cluster/_hdbscan/hdbscan.py `_hdbscan_brute`; 'haversine': two
    columns, sklearn/metrics/_dist_metrics.pyx.tp). Once per fit."""
    if metric == HDB_METRIC_EUCLIDEAN:
        return
    var c = hdb_metric_cell(metric)
    if c == -2:
        raise Error("HDBSCAN: metric=" + String(metric) + " is not a metric's word; pass the metric by name "
            + "(metric='euclidean')")
    if c == PD_PRECOMPUTED and rows != features:
        raise Error("ValueError: The precomputed distance matrix is expected to be symmetric, however it has shape ("
            + String(rows) + ", " + String(features) + "). Please verify that the distance matrix was constructed "
            + "correctly.")
    if c == PD_HAVERSINE and features != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")


def hdb_metric_predicts(metric: Int) -> Bool:
    """`hdb_cell_predicts` of a metric's word."""
    return metric == HDB_METRIC_EUCLIDEAN or hdb_cell_predicts(hdb_metric_cell(metric))


def hdb_metric_tree_code(metric: Int) -> Int:
    """The neighbour search's distance code (neighbors/impl/distance/detail/distance_ops.mojo DIST_*) of a table metric a
    KD tree or a ball tree may search, -1 for one neither takes; the tree of the asked kind is then tested by
    cluster/neighbor_words.mojo `neighbor_tree_serves`."""
    var c = hdb_metric_cell(metric)
    if c == PD_CITYBLOCK:
        return DIST_L1
    if c == PD_CHEBYSHEV:
        return DIST_LINF
    if c == PD_MINKOWSKI:
        return DIST_LP_UNEXPANDED
    if c == PD_CANBERRA:
        return DIST_CANBERRA
    if c == PD_BRAYCURTIS:
        return DIST_BRAY_CURTIS
    return _TREE_PAIR + c if hdb_cell_predicts(c) else -1

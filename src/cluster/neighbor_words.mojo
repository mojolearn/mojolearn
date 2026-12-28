# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF THE NEIGHBOUR ESTIMATORS' `algorithm` (split out of cluster/neighbor_search.mojo, statements unchanged:
lane w767): the algorithm codes, the metrics a KD tree and a ball tree serve and the refusal of the others. A LEAF: the
members of another family (Isomap, LocallyLinearEmbedding: decomposition/xdecomp_member.mojo) admit the word with these
and ask for the search itself through cluster/seam_neighbor_tree.mojo, so their unit compiles no tree. Imports the
distance codes only; no state, no allocation but a refusal's text."""
from neighbors.impl.distance.detail.distance_ops import (
    DIST_BRAY_CURTIS, DIST_CANBERRA, DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_L2_SQRT_UNEXPANDED, DIST_LINF,
    DIST_LP_UNEXPANDED,
)

#: The euclidean distance's code, for an estimator that holds no distance code of its own (LocalOutlierFactor is
#: euclidean only): what `neighbor_tree_build` and `neighbor_tree_serves` take as `code`.
comptime NEIGHBOR_CODE_EUCLIDEAN = DIST_L2_SQRT_EXPANDED

#: the algorithm word of a neighbour estimator's state (1 is the neighbours member's random ball cover, its own route)
comptime NEIGHBOR_ALGORITHM_BRUTE = 0
comptime NEIGHBOR_ALGORITHM_KD_TREE = 2
comptime NEIGHBOR_ALGORITHM_BALL_TREE = 3
comptime NEIGHBOR_ALGORITHM_AUTO = 4


def neighbor_tree_metric(code: Int) -> Int:
    """The tree's metric word of a search's distance code (a brute-force code or the radius search's), -1 when no
    tree serves it. The euclidean distance is one tree metric whichever cell the brute-force search sums it with:
    the tree's k-NN walk takes the k-NN search's expanded cell and its radius walk the radius search's direct sum
    (cluster/space_tree_cells.mojo `tree_cover_code`)."""
    if code == DIST_L2_SQRT_EXPANDED or code == DIST_L2_SQRT_UNEXPANDED:
        return DIST_L2_SQRT_EXPANDED
    if (code == DIST_L1 or code == DIST_LINF or code == DIST_LP_UNEXPANDED or code == DIST_CANBERRA
            or code == DIST_BRAY_CURTIS):
        return code
    # the metrics a ball tree measures by the distance body itself (cluster/space_tree_cells.mojo TREE_METRIC_PD + PD_*:
    # 'hamming', 'jaccard', 'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath', 'haversine')
    if (code >= 112 and code <= 117) or code == 119:
        return code
    return -1


def neighbor_tree_serves(algorithm: Int, code: Int) -> Bool:
    """Whether the tree of `algorithm` (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE) searches distance code `code`."""
    var metric = neighbor_tree_metric(code)
    if metric < 0:
        return False
    if algorithm == NEIGHBOR_ALGORITHM_KD_TREE:
        return metric != DIST_CANBERRA and metric != DIST_BRAY_CURTIS and metric < 100
    return True


def neighbor_algorithm_name(algorithm: Int) -> String:
    if algorithm == NEIGHBOR_ALGORITHM_KD_TREE:
        return String("kd_tree")
    if algorithm == NEIGHBOR_ALGORITHM_BALL_TREE:
        return String("ball_tree")
    if algorithm == NEIGHBOR_ALGORITHM_AUTO:
        return String("auto")
    return String("brute")


def neighbor_algorithm_refuse(estimator: String, algorithm: Int, metric_name: String) raises:
    """A tree word with a metric its tree does not search: refused by name, with the metrics the tree serves and the
    word that serves this metric (scikit-learn refuses the same pair: "Metric '...' not valid. Use
    sorted(sklearn.neighbors.VALID_METRICS['kd_tree']) to get valid options")."""
    var served = String("'euclidean', 'manhattan', 'chebyshev' and 'minkowski' (and 'seuclidean' and 'mahalanobis' "
        + "with metric_params)")
    if algorithm == NEIGHBOR_ALGORITHM_BALL_TREE:
        served = String("'euclidean', 'manhattan', 'chebyshev', 'minkowski', 'canberra' and 'braycurtis' (and "
            + "'seuclidean' and 'mahalanobis' with metric_params)")
    raise Error("ValueError: mojolearn " + estimator + ": Metric '" + metric_name + "' not valid for algorithm='"
        + neighbor_algorithm_name(algorithm) + "', which searches " + served
        + ". Pass algorithm='brute' (or 'auto') for this metric")

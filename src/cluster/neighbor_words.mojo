# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF THE NEIGHBOUR ESTIMATORS' `algorithm` (split out of cluster/neighbor_search.mojo, statements unchanged:
lane w767): the algorithm codes, the metrics a KD tree and a ball tree serve and the refusal of the others. A LEAF: the
members of another family (Isomap, LocallyLinearEmbedding: decomposition/xdecomp_member.mojo) admit the word with these
and ask for the search itself through cluster/seam_neighbor_tree.mojo, so their unit compiles no tree. Imports the
distance codes only; no state, no allocation but a refusal's text."""
from neighbors.impl.distance.detail.distance_cells import (
    PD_BRAYCURTIS, PD_CANBERRA, PD_CHEBYSHEV, PD_HAVERSINE, PD_MAHALANOBIS, PD_MINKOWSKI, PD_SEUCLIDEAN,
)
from neighbors.impl.distance.detail.distance_ops import (
    DIST_BRAY_CURTIS, DIST_CANBERRA, DIST_HAVERSINE, DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_L2_SQRT_UNEXPANDED, DIST_LINF,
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

#: a metric of pairwise_distances (PD_*) as a tree's distance code: this and its PD_* code (cluster/space_tree_cells.mojo
#: TREE_METRIC_PD, restated: a leaf imports no tree; cluster/space_tree.mojo `tree_cells_checked` holds the sums)
comptime NEIGHBOR_CODE_PD = 100
#: those the neighbour estimators search by that code (lane w1289c): 'hamming' (112) to 'yule' (118)
comptime NEIGHBOR_CODE_PAIR_FIRST = 112
comptime NEIGHBOR_CODE_PAIR_LAST = 118


def neighbor_pair_code(code: Int) -> Bool:
    """Whether a neighbour estimator's distance code is one of those: its own brute-force and radius passes have no such
    distance, and the tree entry answers every search (cluster/neighbors_member.mojo `_search_kind`)."""
    return code >= NEIGHBOR_CODE_PAIR_FIRST and code <= NEIGHBOR_CODE_PAIR_LAST


#: added to the distance code of a tree over rows MOVED INTO THE METRIC'S SPACE (neighbors/metric_space.mojo): seuclidean,
#: mahalanobis and a weighted minkowski, whose distances are the euclidean and the minkowski distances of the moved rows
comptime NEIGHBOR_CODE_MOVED = 2000


def neighbor_moved_code(metric: Int, power: Float64) -> Int:
    """The code of a metric (PD_*) whose metric_params' values move the rows, NEIGHBOR_CODE_MOVED added; -1 for a metric the
    values cannot move: scikit-learn's ball tree takes a keyword for these three only."""
    if metric == PD_MINKOWSKI and power != 2.0:
        return NEIGHBOR_CODE_MOVED + (DIST_L1 if power == 1.0 else DIST_LP_UNEXPANDED)
    if metric == PD_MINKOWSKI or metric == PD_SEUCLIDEAN or metric == PD_MAHALANOBIS:
        return NEIGHBOR_CODE_MOVED + DIST_L2_SQRT_EXPANDED
    return -1


def neighbor_tree_admit(estimator: String, algorithm: Int, code: Int, metric_name: String, power: Float64,
                        keywords: Bool) raises:
    """A tree word of an estimator that follows scikit-learn's VALID_METRICS of each tree (OPTICS, Isomap): the refusals of
    its NearestNeighbors.fit, before anything is computed. `code` the tree's distance code (`neighbor_pairwise_code`,
    `neighbor_moved_code`), `power` minkowski's, `keywords`: metric_params holds values. Once per fit or transform."""
    var moved = code >= NEIGHBOR_CODE_MOVED
    var base = code - NEIGHBOR_CODE_MOVED if moved else code
    var name = neighbor_algorithm_name(algorithm)
    if base == DIST_LP_UNEXPANDED and power < 1.0:
        raise Error("ValueError: algorithm=\"" + name + "\" does not support 0 < p < 1 for the Minkowski metric. To resolve "
            + "this problem either set p >= 1 or algorithm=\"brute\".")
    if moved and algorithm == NEIGHBOR_ALGORITHM_KD_TREE and metric_name == "minkowski":
        raise Error("ValueError: algorithm='kd_tree' is not valid for metric='minkowski' with a weight parameter 'w': try "
            + "algorithm='ball_tree' or algorithm='brute' instead.")
    if base == DIST_LP_UNEXPANDED and moved and power > 3.4028234663852886e38:
        raise Error("ValueError: MinkowskiDistance requires finite p. For p=inf, use ChebyshevDistance.")
    if (moved and algorithm != NEIGHBOR_ALGORITHM_BALL_TREE) or not neighbor_tree_serves(algorithm, base):
        neighbor_algorithm_refuse(estimator, algorithm, metric_name, keywords, True)


def neighbor_pairwise_code(metric: Int, keywords: Bool, power: Float64 = 2.0) -> Int:
    """The tree's distance code of a metric of pairwise_distances (its PD_* code) that a member holds by that code (OPTICS and
    Isomap: core/pairwise_ask.mojo), -1 for one no tree searches. With `keywords` (metric_params' values) that of the moved
    rows (`neighbor_moved_code`). `neighbor_tree_admit` then tests the tree of the asked kind. Once per fit."""
    if keywords:
        return neighbor_moved_code(metric, power)
    if metric < 0:
        return -1
    if metric == PD_CHEBYSHEV:  # (DBSCAN's; OPTICS and Isomap have a code of their own for it)
        return DIST_LINF
    if metric == PD_CANBERRA:
        return DIST_CANBERRA
    if metric == PD_BRAYCURTIS:
        return DIST_BRAY_CURTIS
    return neighbor_tree_metric(NEIGHBOR_CODE_PD + metric)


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
    if code == NEIGHBOR_CODE_PAIR_LAST:  # 'yule': no tree of its name (`neighbor_tree_serves`), a search of every row
        return code
    # the metrics a ball tree measures by the distance body itself (cluster/space_tree_cells.mojo TREE_METRIC_PD + PD_*:
    # 'hamming', 'jaccard', 'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath', 'haversine')
    if (code >= 112 and code <= 117) or code == 119:
        return code
    if code == DIST_HAVERSINE:  # the brute-force search's code of the same distance body (lane w1096)
        return NEIGHBOR_CODE_PD + PD_HAVERSINE
    return -1


def neighbor_tree_serves(algorithm: Int, code: Int) -> Bool:
    """Whether the tree of `algorithm` (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE) searches distance code `code`."""
    var metric = neighbor_tree_metric(code)
    if metric < 0 or metric == NEIGHBOR_CODE_PAIR_LAST:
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


def neighbor_algorithm_refuse(estimator: String, algorithm: Int, metric_name: String, keywords: Bool = False,
                              listed: Bool = False) raises:
    """A tree word with a metric its tree does not search: refused by name, with the metrics the tree serves and the
    word that serves this metric (scikit-learn refuses the same pair: "Metric '...' not valid. Use
    sorted(sklearn.neighbors.VALID_METRICS['kd_tree']) to get valid options"). An estimator that refuses 'seuclidean' or
    'mahalanobis' itself is not told that a tree serves them; `keywords`: the metric is refused with its metric_params;
    `listed`: the estimator takes for each tree what scikit-learn lists for it (`neighbor_tree_admit`), so a k-d tree takes
    neither of the two."""
    var served = String("'euclidean', 'manhattan', 'chebyshev' and 'minkowski'")
    if algorithm == NEIGHBOR_ALGORITHM_BALL_TREE:
        served = String("'euclidean', 'manhattan', 'chebyshev', 'minkowski', 'canberra', 'braycurtis', 'hamming', "
            + "'jaccard', 'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath' and 'haversine'")
    if (metric_name != "seuclidean" and metric_name != "mahalanobis"
            and not (listed and algorithm == NEIGHBOR_ALGORITHM_KD_TREE)):
        served += " (and 'seuclidean' and 'mahalanobis' with metric_params)"
    raise Error("ValueError: mojolearn " + estimator + ": Metric '" + metric_name + ("' with metric_params" if keywords else "'")
        + " not valid for algorithm='" + neighbor_algorithm_name(algorithm) + "', which searches " + served
        + ". Pass algorithm='brute' (or 'auto') for this metric")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF THE NEIGHBOUR ESTIMATORS' `algorithm` (split out of cluster/neighbor_search.mojo, statements unchanged:
lane w767): the algorithm codes, the metrics a KD tree and a ball tree serve and the refusal of the others. A LEAF: the
members of another family (Isomap, LocallyLinearEmbedding: decomposition/xdecomp_member.mojo) admit the word with these
and ask for the search itself through cluster/seam_neighbor_tree.mojo, so their unit compiles no tree. Imports the
distance codes only; no state, no allocation but a refusal's text."""
from std.memory import bitcast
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


# THE TWO FORMS A SEAM'S FIXED WORDS CARRY (lane w997, 2026-12-28; cluster/neighbor_search.mojo
# `neighbor_tree_knn_once` TWO MORE FORMS). A family behind another library asks for a tree search through
# cluster/seam_neighbor_tree.mojo, whose fourteen words are fixed; the radius of a radius query and the key of a kept
# tree travel in two of them, as values those words never take otherwise (a neighbour count is at least 1, a leaf
# size is at least 1). Made and read here only: a caller writes `neighbor_radius_word(r)` for `k` and
# `neighbor_kept_word(key)` for `leaf_size`.


def neighbor_radius_word(r: Float64) -> Int:
    """THE RADIUS FORM's `k`: below 0, holding the radius as the float32 the trees compare with (the radius search's
    own word). -1 - bits: every float32 bit pattern gives a negative word."""
    return -1 - Int(bitcast[DType.uint32](Float32(r)))


def neighbor_radius_of(k: Int) -> Float32:
    """The radius a `neighbor_radius_word` holds (`k` below 0)."""
    return bitcast[DType.float32](UInt32(-1 - k))


def neighbor_kept_word(key: Int) -> Int:
    """THE KEPT FORM's `leaf_size`: below 0, naming the caller's key (above 0: a member's state handle) under which
    the entry keeps the tree between calls."""
    return -key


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
    return -1


def neighbor_tree_serves(algorithm: Int, code: Int) -> Bool:
    """Whether the tree of `algorithm` (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE) searches distance code `code`."""
    var metric = neighbor_tree_metric(code)
    if metric < 0:
        return False
    if algorithm == NEIGHBOR_ALGORITHM_KD_TREE:
        return metric != DIST_CANBERRA and metric != DIST_BRAY_CURTIS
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fingerprint similarity WORDS (lane untangle-series-stats, 2026-12-09): the public metric names, the metric words
and the k-NN metric codes, and the argument checks of the fingerprint operations, moved unchanged out of
neighbors/fp_run.mojo, which imports them back (so every importer of fp_run keeps its names). A layering leaf of the
neighbors stack (tools/ops/layering.json): it imports only x_neighbors/fp_cells.mojo (a cluster leaf), so a family
that needs only the words (chem/host_entry.mojo) links this module and not the fingerprint run and its driver. Once
per public call; no state.
"""
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX

#: The public metric names, in the order of the metric words.
comptime FP_METRIC_NAMES: StaticString = "'tanimoto', 'minmax'"


def fp_metric_word(name: String, caller: String) raises -> Int:
    """The metric word of a lower-cased public metric name, refused by name."""
    if name == "tanimoto" or name == "jaccard":
        return FP_TANIMOTO
    if name == "minmax":
        return FP_MINMAX
    raise Error("ValueError: " + caller + ": metric must be one of " + String(FP_METRIC_NAMES) + ", got '"
                + name + "'")


#: The k-NN estimators' metric codes of the fingerprint metrics (lane
#: chem-graph-2, 2026-11-29): `NearestNeighbors` / `KNeighborsClassifier` /
#: `KNeighborsRegressor(metric='tanimoto' | 'jaccard' | 'minmax')`. Outside
#: every cuVS `DistanceType` value, so no neighbors-table entry ever reads
#: them: the k-NN door resolves them only where `knn_metric_code` returned
#: -1 (the refusal path of every older metric) and routes the fitted model to
#: the fingerprint operations, never to the neighbors table's search.
comptime KNN_DIST_FP_TANIMOTO = 200
comptime KNN_DIST_FP_MINMAX = 201


def fp_knn_metric_code(key: String) -> Int:
    """The k-NN metric code of a lower-cased fingerprint metric name, -1
    for any other name ('jaccard' is scikit-learn's name for the same index
    on boolean rows)."""
    if key == "tanimoto" or key == "jaccard":
        return KNN_DIST_FP_TANIMOTO
    if key == "minmax":
        return KNN_DIST_FP_MINMAX
    return -1


def fp_knn_metric_word(code: Int) -> Int:
    """The fingerprint metric word (`FP_TANIMOTO` / `FP_MINMAX`) of a k-NN
    fingerprint metric code."""
    return FP_MINMAX if code == KNN_DIST_FP_MINMAX else FP_TANIMOTO


def fp_fitted_width_check(caller: String, width: Int, fitted: Int, metric: Int) raises:
    """A query's packed byte (Tanimoto) or feature (MinMax) count is the
    fitted one."""
    if width != fitted:
        var unit = String(" features") if metric == FP_MINMAX else String(" packed bytes")
        raise Error("ValueError: " + caller + ": X has " + String(width) + unit + " per row, but the model was "
                    "fitted on " + String(fitted) + unit + " per row")


def fp_shape_check(caller: String, n: Int, width: Int, what: String) raises:
    """A fingerprint matrix has at least one row and one column."""
    if n < 1 or width < 1:
        raise Error("ValueError: " + caller + ": " + what + " must be a non-empty 2-D array, got shape ("
                    + String(n) + ", " + String(width) + ")")


def fp_width_check(caller: String, x_width: Int, y_width: Int) raises:
    """X and Y rows have the same packed byte (or feature) count."""
    if x_width != y_width:
        raise Error("ValueError: " + caller + ": X has " + String(x_width) + " columns and Y has "
                    + String(y_width) + "; both must hold the same fingerprint length")


def fp_neighbors_check(caller: String, k: Int, available: Int) raises:
    """sklearn's `kneighbors` refusal: 1 <= n_neighbors <= the index rows
    (one fewer when every query row is excluded from its own list)."""
    if k < 1:
        raise Error("ValueError: " + caller + ": Expected n_neighbors > 0. Got " + String(k))
    if k > available:
        raise Error("ValueError: " + caller + ": Expected n_neighbors <= n_samples_fit, but n_neighbors = "
                    + String(k) + ", n_samples_fit = " + String(available))


def fp_radius_check(caller: String, radius: Float64) raises:
    """A radius is a non-negative distance."""
    if not (radius >= 0.0):
        raise Error("ValueError: " + caller + ": radius must be a non-negative number, got "
                    + String(radius))

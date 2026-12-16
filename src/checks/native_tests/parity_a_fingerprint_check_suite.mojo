# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The fingerprint similarity operations' argument words (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_fingerprint_check.mojo runs it). From the old package's
bindings/mojolearn/tests/test_fingerprint.py at e8b04101e1^ (`test_radius_graph`: a negative radius refused;
`test_nearest_neighbors_fingerprint_refusals` and `test_radius_neighbors_minmax_and_refusals`: the metric name, the
fitted width, n_neighbors and empty inputs refused by name; 'jaccard' is scikit-learn's name for the Tanimoto index on
boolean rows). No current check reads neighbors/fp_words.mojo, the words every fingerprint door (neighbors, chem, the
k-NN estimators) shares.

    metric        'tanimoto' and 'jaccard' are the Tanimoto word, 'minmax' the MinMax word, 'cosine' refused naming
                  the two (`fp_metric_word`); the k-NN codes 200 / 201 and -1 for any other name, and back
                  (`fp_knn_metric_code`, `fp_knn_metric_word`)
    radius        -0.5 and NaN refused "radius must be a non-negative number"; 0 admitted (`fp_radius_check`)
    n_neighbors   0 refused "Expected n_neighbors > 0. Got 0"; 6 of 5 refused naming both; 5 of 5 admitted
                  (`fp_neighbors_check`, scikit-learn's kneighbors words)
    widths        a query of 3 packed bytes on a model of 4 (Tanimoto) and of 3 features on 4 (MinMax) refused in
                  their units; X of 3 columns against Y of 4 refused; a (0, 4) matrix refused as non-empty 2-D
                  (`fp_fitted_width_check`, `fp_width_check`, `fp_shape_check`)

Every row is a scalar rule: the table's rows are independent units across the host cores (`check_cases`).
"""
from std.math import nan
from checks.native_tests.testsuite_cases import check_cases, require
from neighbors.fp_words import (
    fp_metric_word, fp_knn_metric_code, fp_knn_metric_word, fp_radius_check, fp_neighbors_check,
    fp_fitted_width_check, fp_width_check, fp_shape_check, KNN_DIST_FP_TANIMOTO, KNN_DIST_FP_MINMAX,
)
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX

comptime PARITY_FINGERPRINT_ROWS = 11
comptime _C = "w"


def _refusal(unit: Int) raises -> String:
    try:
        if unit == 0:
            require(fp_metric_word("tanimoto", _C) == FP_TANIMOTO and fp_metric_word("jaccard", _C) == FP_TANIMOTO
                    and fp_metric_word("minmax", _C) == FP_MINMAX, "the metric words")
            require(fp_knn_metric_code("tanimoto") == KNN_DIST_FP_TANIMOTO
                    and fp_knn_metric_code("jaccard") == KNN_DIST_FP_TANIMOTO
                    and fp_knn_metric_code("minmax") == KNN_DIST_FP_MINMAX and fp_knn_metric_code("cosine") == -1,
                    "the k-NN metric codes")
            require(fp_knn_metric_word(KNN_DIST_FP_MINMAX) == FP_MINMAX
                    and fp_knn_metric_word(KNN_DIST_FP_TANIMOTO) == FP_TANIMOTO, "the k-NN codes' metric words")
            fp_radius_check(_C, 0.0)
            fp_neighbors_check(_C, 5, 5)
            fp_fitted_width_check(_C, 4, 4, FP_TANIMOTO)
            fp_width_check(_C, 4, 4)
            fp_shape_check(_C, 1, 1, "X")
            return String("")
        elif unit == 1:
            _ = fp_metric_word("cosine", _C)
        elif unit == 2:
            fp_radius_check(_C, -0.5)
        elif unit == 3:
            fp_radius_check(_C, nan[DType.float64]())
        elif unit == 4:
            fp_neighbors_check(_C, 0, 5)
        elif unit == 5:
            fp_neighbors_check(_C, 6, 5)
        elif unit == 6:
            fp_fitted_width_check(_C, 3, 4, FP_TANIMOTO)
        elif unit == 7:
            fp_fitted_width_check(_C, 3, 4, FP_MINMAX)
        elif unit == 8:
            fp_width_check(_C, 3, 4)
        elif unit == 9:
            fp_shape_check(_C, 0, 4, "X")
        else:
            fp_shape_check(_C, 3, 0, "Y")
    except problem:
        return String(problem)
    return String("<admitted>")


def _want(unit: Int) -> String:
    if unit == 0:
        return String("")
    if unit == 1:
        return String("ValueError: w: metric must be one of 'tanimoto', 'minmax', got 'cosine'")
    if unit == 2 or unit == 3:
        return String("ValueError: w: radius must be a non-negative number, got ")
    if unit == 4:
        return String("ValueError: w: Expected n_neighbors > 0. Got 0")
    if unit == 5:
        return String("ValueError: w: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6, n_samples_fit = 5")
    if unit == 6:
        return String("ValueError: w: X has 3 packed bytes per row, but the model was fitted on 4 packed bytes per row")
    if unit == 7:
        return String("ValueError: w: X has 3 features per row, but the model was fitted on 4 features per row")
    if unit == 8:
        return String("ValueError: w: X has 3 columns and Y has 4; both must hold the same fingerprint length")
    if unit == 9:
        return String("ValueError: w: X must be a non-empty 2-D array, got shape (0, 4)")
    return String("ValueError: w: Y must be a non-empty 2-D array, got shape (3, 0)")


def fingerprint_row(unit: Int) raises:
    var said = _refusal(unit)
    var want = _want(unit)
    if want.byte_length() == 0:
        require(said.byte_length() == 0, "row 0: admitted words were refused: " + said)
        return
    require(said.startswith(want), "row " + String(unit) + ": expected '" + want + "', got '" + said + "'")


def check_fingerprint_words() raises:
    check_cases("parity_a_fingerprint words", PARITY_FINGERPRINT_ROWS, fingerprint_row)


def run_checks() raises:
    check_fingerprint_words()

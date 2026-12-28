# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Neighbors local door RUN (`neighbors/neighbors_local_run.mojo`) without
Python: LocalOutlierFactor, NearestCentroid and KNNImputer.

Each fixture is one typed check, plan or host buffer step: accepted and
refused values, the refusal wording, plan fields and buffer contents.
Independent fixtures run across the host's cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from neighbors.knn_imputer_run import (
    ImpFitRequest, ImpTransformRequest, imp_selects, imp_selected_columns, imp_result_columns, imp_i32_words,
    imp_scratch_f32,
)
from neighbors.neighbors_local_run import (
    LOF_RESULT_SCORES, LOF_RESULT_DECISION, LOF_RESULT_LABELS, LOF_AUTO_OFFSET,
    local_check_n_neighbors, local_copy_f32, local_write_i32,
    lof_check_fit_rows,
    lof_fit_neighbors, lof_plan, lof_refuse_fit_predict_novelty, lof_check_novelty,
    nc_check_classes, nc_check_priors_size,
    nc_check_variance, nc_refuse_decision_metric, nc_fused, nc_proba_mode,
    imp_round_f32, imp_cells_length,
    imp_colmiss_length, imp_read_count, imp_fit_columns, imp_check_features, imp_cells_operation, imp_keep_plan,
)

comptime NEIGHBORS_LOCAL_RUN_FIXTURES = 20


def fixture(unit: Int) raises:
    if unit == 0:
        # accepted values pass every check
        local_check_n_neighbors(1)
        lof_check_fit_rows(2, 3)
        lof_check_novelty(True, "predict")
        nc_check_classes(2)
        nc_check_priors_size(3, 3)
        nc_check_variance(False)
        imp_check_features(5, 5)
        require(LOF_RESULT_SCORES == 0 and LOF_RESULT_DECISION == 1 and LOF_RESULT_LABELS == 2, "result kinds")
        require(LOF_AUTO_OFFSET == -1.5, "auto offset")
    elif unit == 1:
        try:
            local_check_n_neighbors(0)
            raise Error("accepted")
        except e:
            require(String(e) == "n_neighbors must be >= 1", "n_neighbors refusal wording")
    elif unit == 2:
        var values: List[Int] = [4, 0, 9]
        var dst = List[Int32](length=3, fill=0)
        local_write_i32(values, Int(dst.unsafe_ptr()))
        require(dst[0] == 4 and dst[1] == 0 and dst[2] == 9, "int32 words")
    elif unit == 3:
        var src: List[Float32] = [1.0, -2.5, 3.25]
        var dst = List[Float32](length=3, fill=0)
        local_copy_f32(Int(dst.unsafe_ptr()), Int(src.unsafe_ptr()), 3)
        _ = src
        require(dst[0] == 1.0 and dst[1] == -2.5 and dst[2] == 3.25, "float32 copy")
    elif unit == 4:
        try:
            lof_check_fit_rows(1, 3)
            raise Error("accepted")
        except e:
            require(String(e) == "Found array with 1 sample(s) (shape=(1, 3)) while a minimum of 2 is required.",
                    "fit rows refusal wording")
    elif unit == 5:
        require(lof_fit_neighbors(20, 10) == 9, "k is capped at n - 1")
        require(lof_fit_neighbors(3, 10) == 3, "k below the cap is kept")
    elif unit == 6:
        var plan = lof_plan(7, 8, 3, 2, True, False)
        require(plan.rows == 7 and plan.reference_rows == 8 and plan.features == 3 and plan.neighbors == 2,
                "plan shape")
        require(plan.exclude_self and not plan.unfused, "fused plan")
        var unfused = lof_plan(7, 8, 3, 2, False, True)
        require(not unfused.exclude_self and unfused.unfused, "the unfused arm")
    elif unit == 7:
        try:
            lof_refuse_fit_predict_novelty()
            raise Error("accepted")
        except e:
            require(String(e) == "AttributeError: fit_predict is not available when novelty=True; use predict on new data",
                    "fit_predict novelty refusal")
        try:
            lof_check_novelty(False, "score_samples")
            raise Error("accepted")
        except e:
            require(String(e) == "AttributeError: score_samples is not available when novelty=False; use fit_predict",
                    "novelty refusal")
    elif unit == 8:
        try:
            nc_refuse_decision_metric()
            raise Error("accepted")
        except e:
            require(String(e) == "AttributeError: decision_function is available for metric='euclidean' only",
                    "nc decision refusal")
    elif unit == 9:
        try:
            nc_check_classes(1)
            raise Error("accepted")
        except e:
            require(String(e) == "The number of classes has to be greater than one; got 1 class", "classes refusal")
    elif unit == 10:
        try:
            nc_check_priors_size(2, 3)
            raise Error("accepted")
        except e:
            require(String(e) == "priors must have one entry per class", "priors size refusal")
    elif unit == 11:
        try:
            nc_check_variance(True)
            raise Error("accepted")
        except e:
            require(String(e) == "All features have zero variance. Division by zero.", "variance refusal")
    elif unit == 12:
        require(nc_fused(True, 3) and not nc_fused(True, 0) and not nc_fused(False, 3), "fused needs rows")
        require(nc_proba_mode(True, True) == 1 and nc_proba_mode(False, True) == 2
                and nc_proba_mode(False, False) == 0, "probability modes")
    elif unit == 13:
        var present: List[Bool] = [True, False, True]
        var plan = imp_keep_plan(present)
        require(len(plan.keep) == 2 and plan.keep[0] == 0 and plan.keep[1] == 2, "kept columns")
        require(len(plan.flags) == 3 and plan.flags[0] == 0 and plan.flags[1] == 1 and plan.flags[2] == 0,
                "empty flags")
        require(not plan.all_valid, "a dropped column")
        var all_present: List[Bool] = [True, True]
        require(imp_keep_plan(all_present).all_valid, "every column valid")
    elif unit == 14:
        try:
            imp_check_features(4, 5)
            raise Error("accepted")
        except e:
            require(String(e) == "X has a different number of features than during fit", "features refusal")
    elif unit == 15:
        require(imp_round_f32(0.1) == Float64(Float32(0.1)), "missing value rounds once to float32")
        require(imp_round_f32(2.0) == 2.0, "exact value kept")
    elif unit == 16:
        require(imp_cells_length(3, 4, False) == 12 and imp_cells_length(0, 4, False) == 1
                and imp_cells_length(3, 4, True) == 1, "cell list length")
        require(imp_colmiss_length(0) == 1 and imp_colmiss_length(5) == 5, "column count length")
        require(imp_cells_operation() == "knn_impute_tiled", "cells operation")
    elif unit == 17:
        var info: List[Int32] = [7]
        require(imp_read_count(Int(info.unsafe_ptr())) == 7, "info count")
        _ = info
    elif unit == 18:
        # counts per column over n = 3 rows: none missing, some, all
        var counts: List[Int32] = [0, 2, 3, 1]
        var columns = imp_fit_columns(Int(counts.unsafe_ptr()), 4, 3)
        _ = counts
        require(len(columns.valid) == 4 and columns.valid[0] and columns.valid[1] and not columns.valid[2]
                and columns.valid[3], "valid columns")
        require(len(columns.missing) == 3 and columns.missing[0] == 1 and columns.missing[1] == 2
                and columns.missing[2] == 3, "missing columns")
    else:
        # KNNImputer RUN (neighbors/knn_imputer_run.mojo): the request, the
        # column step's decision and the public result's width
        var fit = ImpFitRequest(1, 0, 3, 4, 0.0, True)
        require(fit.x == 1 and fit.masked == 0 and fit.rows == 3 and fit.features == 4 and fit.lean, "fit request")
        var request = ImpTransformRequest(1, 2, 3, 5, 6, 4, 2, True, True, 0.5, False, True)
        require(request.x == 1 and request.fit_x == 2 and request.dst == 3 and request.rows == 5
                and request.fit_rows == 6 and request.features == 4 and request.neighbors == 2 and request.distance
                and request.mask and request.missing == 0.5 and not request.uncompact
                and request.keep_empty, "transform request")
        var present: List[Bool] = [True, False, True, True]
        var plan = imp_keep_plan(present)
        require(imp_selects(5, 4, True, plan) and not imp_selects(0, 4, True, plan), "empty columns are zeroed")
        require(imp_selects(5, 4, False, plan) and imp_selects(0, 4, False, plan), "empty columns are dropped")
        require(imp_selected_columns(4, True, plan) == 4 and imp_selected_columns(4, False, plan) == 3,
                "selected columns")
        require(imp_result_columns(4, False, plan, 2) == 5 and imp_result_columns(4, True, plan, 0) == 4,
                "result columns")
        var every: List[Bool] = [True, True]
        var whole = imp_keep_plan(every)
        require(not imp_selects(5, 2, True, whole) and not imp_selects(5, 2, False, whole), "no column step")
        var words = imp_i32_words(plan.keep)
        require(len(words) == 3 and words[0] == 0 and words[1] == 2 and words[2] == 3, "kept columns as int32")
        var none = List[Int]()
        require(len(imp_i32_words(none)) == 1 and len(imp_scratch_f32(0)) == 1 and len(imp_scratch_f32(6)) == 6,
                "an empty span still has an address")


def test_fixtures() raises:
    check_cases("fixture", NEIGHBORS_LOCAL_RUN_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

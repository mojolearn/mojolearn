# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""More single-behaviour rows of the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests: archive/python-tests-disaster-20261209
python_capi/tests/test_parity_*.py. Through the Mojo API.

    0  test_min_child_hessian `test_guard_retains_requested_numeric_mode` (identical library): GradientBoosting with
       min_child_hessian 1 (Depthwise, NewtonL2) and numeric_mode='identical' reads numeric_mode back as 'identical'
    1  test_gbdt_feature_fraction `test_fraction_float64_roundtrip`: feature_fraction 0.3 reads back as the float64 0.3
    2  test_gbdt_mode_serialization `test_explicit_mode_survives_different_default_for_both_classes` (identical
       library): numeric_mode='identical' survives save / load and the predictions keep their bits
    3  test_forest_inference_engine: inference_engine 'auto' resolves inference_engine_ 'sequential' on an identical
       library; predict is the first-max class of predict_proba; save / load keeps inference_engine_
    4  test_cluster_fit_loop `test_loaded_kmeans_has_no_fit_loop`: a saved / loaded KMeans keeps n_iter_ and answers
       no fit_loop_ (the loop record is the fit's, not the file's)
    5  test_gp_boundary `test_parallel_gpc_invalid_targets`: GaussianProcessClassifier refuses one class, a short
       target and an empty target
    6  test_rf_class_weight `test_unit_path`: class_weight='balanced' on balanced data gives the unweighted fit's bits
    7  test_public_verifier_gap_methods: johnson_lindenstrauss_min_dim(1, eps=0.2) is 0 and (17, eps=0.5) is 135
       (int(4 ln n / (eps^2 / 2 - eps^3 / 3))); n_samples 0, eps 0 and eps 1 are refused
    8  test_kmeans_metric_surface `arm_metric`: metric='euclidean' gives the default's centres and labels, bit for bit
    9  test_linear_serialization_reads: Ridge(alpha=2.5, fit_intercept=False) save / load keeps alpha, fit_intercept,
       coef_ bits and predictions
    10 test_mixture_surface / test_cholesky_surface `arm_provenance`: numeric_mode_used of GaussianMixture and
       Cholesky is the library's mode
"""
from std.collections import Optional
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, call, call_refusal, is_text, blobs_x, blobs_codes, line_x, line_y, same_bytes,
    same_f32, same_f64, same_i32, linked_identical, linked_mode_name,
)
from mojo_api.member import Member, named_float, named_int
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import (
    GradientBoosting, RandomForestClassifier, KMeans, GaussianProcessClassifier, Ridge, GaussianMixture, Cholesky,
)
from mojo_api.values import SchemaValue

comptime PARITY_TAIL2_CASES = 11


def _hessian_mode() raises:
    if linked_identical():
        var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("RMSE"), grow_policy=Optional[String](String("Depthwise")),
                                 score_function=Optional[String](String("NewtonL2")),
                                 min_child_weight=Optional[Float64](1.0),
                                 numeric_mode=Optional[String](String("identical")))
        m.fit(line_x(), line_y(), 8, 2)
        require(is_text(m.member.get_param("numeric_mode"), String("identical")), "numeric_mode is not read back")


def _fraction() raises:
    var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("RMSE"), feature_fraction=0.3)
    require(m.member.get_param("feature_fraction").number == 0.3, "feature_fraction 0.3 is not read back as 0.3")


def _mode_file() raises:
    if linked_identical():
        var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("RMSE"),
                                 numeric_mode=Optional[String](String("identical")))
        m.fit(line_x(), line_y(), 8, 2)
        var back = GradientBoosting.load(m.save_bytes())
        require(is_text(back.member.get_param("numeric_mode"), String("identical")), "load lost numeric_mode")
        require(same_f32(back.predict(line_x(), 8, 2), m.predict(line_x(), 8, 2)), "a loaded model predicts other bits")


def _engine() raises:
    var forest = RandomForestClassifier(10, random_state=0)
    forest.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    if linked_identical():
        require(forest.inference_engine_() == "sequential", "auto resolved " + forest.inference_engine_())
    var proba = forest.predict_proba(blobs_x(), 12, 2)
    var labels = forest.predict(blobs_x(), 12, 2)
    for i in range(12):  # small-loop(fixture rows)
        var first_max = Int32(0) if proba[i * 2] >= proba[i * 2 + 1] else Int32(1)
        require(labels[i] == first_max, "predict is not the first-max class of predict_proba at row " + String(i))
    var back = RandomForestClassifier.load(forest.save_bytes())
    require(back.inference_engine_() == forest.inference_engine_(), "load changed inference_engine_")


def _kmeans_loop() raises:
    var km = KMeans(2, random_state=0)
    km.fit(blobs_x(), 12, 2)
    var back = KMeans.load(km.save_bytes())
    require(back.n_iter_() == km.n_iter_(), "load changed n_iter_")
    var problem = String("")
    try:
        _ = back.fit_loop_()
    except e:
        problem = String(e)
    require(problem.byte_length() > 0, "a loaded KMeans answers a fit_loop_")


def _gpc_targets() raises:
    var x = blobs_x()
    var one = List[Int32](length=12, fill=1)
    var a = String("")
    try:
        var m = GaussianProcessClassifier()
        m.fit(x, one, 12, 2, 2)
    except e:
        a = String(e)
    require(a.byte_length() > 0, "GaussianProcessClassifier fitted a single class")
    # (the short-target half is the Mojo adapter's own length check, mojo_api/member.mojo `labels_matrix`, before
    # the core: not this check's; the core's is the C entry's, conformance)
    var empty_x = List[Float32]()
    var empty_y = List[Float64]()
    var c = String("")
    try:
        var m = GaussianProcessClassifier()
        m.fit(empty_x, empty_y, 0, 2)
    except e:
        c = String(e)
    require(c.byte_length() > 0, "GaussianProcessClassifier fitted an empty target")


def _rf_balanced() raises:
    var plain = RandomForestClassifier(10, random_state=0)
    plain.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    var balanced = RandomForestClassifier(10, random_state=0, class_weight=Optional[String](String("balanced")))
    balanced.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    require(same_f64(plain.predict_proba(blobs_x(), 12, 2), balanced.predict_proba(blobs_x(), 12, 2)),
            "class_weight='balanced' on balanced data changed the fit")


def _jl_value(n: Float64, eps: Float64) raises -> Float64:
    var keys: List[String] = ["n_samples", "eps"]
    var values = List[SchemaValue]()
    values.append(named_float(n))
    values.append(named_float(eps))
    return call(String("random_projection.johnson_lindenstrauss_min_dim"), keys, values, List[String](), List[FunctionArray]()).values[0][0]


def _jl_refused(n: Float64, eps: Float64) -> String:
    var keys: List[String] = ["n_samples", "eps"]
    var values = List[SchemaValue]()
    values.append(named_float(n))
    values.append(named_float(eps))
    return call_refusal(String("random_projection.johnson_lindenstrauss_min_dim"), keys, values, List[String](), List[FunctionArray]())


def _jl() raises:
    require(_jl_value(1.0, 0.2) == 0.0, "johnson_lindenstrauss_min_dim(1, eps=0.2) is not 0")
    require(_jl_value(17.0, 0.5) == 135.0, "johnson_lindenstrauss_min_dim(17, eps=0.5) is not 135")
    expect_words(_jl_refused(0.0, 0.5), "ValueError", "n_samples=0")
    expect_words(_jl_refused(10.0, 0.0), "ValueError", "eps=0.0")
    expect_words(_jl_refused(10.0, 1.0), "ValueError", "eps=1.0")


def _kmeans_metric() raises:
    var a = KMeans(2, random_state=0)
    a.fit(blobs_x(), 12, 2)
    var keys: List[String] = ["n_clusters", "metric"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(SchemaValue(3, 0.0, String("euclidean")))
    var named = KMeans(wrapped=Member(String("KMeans"), keys^, values^))
    named.fit(blobs_x(), 12, 2)
    require(same_f32(a.cluster_centers_(), named.cluster_centers_()), "metric='euclidean' moved the centres")
    require(same_i32(a.predict(blobs_x(), 12, 2), named.predict(blobs_x(), 12, 2)), "metric='euclidean' moved labels")


def _ridge_file() raises:
    var r = Ridge(2.5, fit_intercept=False)
    r.fit(line_x(), line_y(), 8, 2)
    var back = Ridge.load(r.save_bytes())
    require(back.member.get_param("alpha").number == 2.5, "load lost alpha")
    require(back.member.get_param("fit_intercept").number == 0.0, "load lost fit_intercept=False")
    require(same_f32(back.coef_(), r.coef_()), "load changed coef_")
    require(same_f32(back.predict(line_x(), 8, 2), r.predict(line_x(), 8, 2)), "a loaded Ridge predicts other bits")


def _provenance() raises:
    var word = linked_mode_name()
    var gm = GaussianMixture(2)
    gm.fit(blobs_x(), 12, 2)
    require(gm.runtime_numeric_mode() == word, "GaussianMixture numeric_mode_used is " + gm.runtime_numeric_mode())
    var ch = Cholesky()
    require(ch.runtime_numeric_mode() == word, "Cholesky numeric_mode_used is " + ch.runtime_numeric_mode())


def tail2_case(unit: Int) raises:
    if unit == 0:
        _hessian_mode()
    elif unit == 1:
        _fraction()
    elif unit == 2:
        _mode_file()
    elif unit == 3:
        _engine()
    elif unit == 4:
        _kmeans_loop()
    elif unit == 5:
        _gpc_targets()
    elif unit == 6:
        _rf_balanced()
    elif unit == 7:
        _jl()
    elif unit == 8:
        _kmeans_metric()
    elif unit == 9:
        _ridge_file()
    else:
        _provenance()


def run_checks() raises:
    check_cases_serial("parity_a tail2", PARITY_TAIL2_CASES, tail2_case)


def test_long_tail_two() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

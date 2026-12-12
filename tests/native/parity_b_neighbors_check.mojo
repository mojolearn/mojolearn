# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_neighbors_suite.mojo and its wrapper
# parity_b_neighbors_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""NEIGHBORS AND KERNEL BEHAVIOURS (lane checks-b, 2026-12-09) of old tests with no successor check (parity-audit-E
chunks 5-6: test_radius_estimators, test_nearest_centroid_native_state, test_optics_native_boundary,
test_peer1_provider_boundary), driven by name through the core (checks/native_tests/parity_b_common.mojo). The
references are the old tests' own hand-computed values (no reference library), restated beside each check:

  check_radius_hand_votes            RadiusNeighborsClassifier / Regressor(radius 1) on XH, three metrics x two
                                     weights: q0's class-0 probability and regression value as computed by hand, q1
                                     only (2, 2) (class 1, value 3)
  check_radius_docstring_and_outliers scikit-learn's docstring example (predict [[1.5]] -> 0, proba [[1]] -> 2/3,
                                     1/3; the regressor 0.5); a point with no neighbour refused "No neighbors found
                                     for test samples"; outlier_label='most_frequent' predicts 0; the regressor's
                                     lonely point is NaN
  check_radius_refusals              algorithm='cover_tree' refused naming algorithm; metric='cosine' refused
  check_nearest_centroid_log_proba   exp(predict_log_proba) == predict_proba (rtol 3e-6, atol 1e-7)
  check_nearest_centroid_variance    NearestCentroid(priors=[2, 1]) on an all-ones X refused "All features have zero
                                     variance"; neither class_prior_ nor centroids_ is published
  check_optics_min_samples           OPTICS(min_samples 2 / 2.0 / 0.4, dbscan, max_eps 2, eps 1.1) on 0, 1, 2, 10, 11,
                                     12: labels [0, 0, 0, 1, 1, 1], core_distances_ all 1; min_samples=7 on 6 rows
                                     refused "min_samples must be no greater", no ordering_
  check_optics_dbscan_refit          a xi fit, then set_params(cluster_method='dbscan', eps=1.1) and a refit: labels
                                     [0, 0, 0, 1, 1, 1]
  check_kernel_ridge_precomputed_multioutput  KernelRidge(alpha 1, precomputed) on diag(1, 2, 3) with y [[2, 4], [3, 6],
                                     [4, 8]]: predict K (K + I)^-1 y = [[1, 2], [2, 4], [3, 6]] (2e-6)
  check_kernel_features_check_ignored_y  Nystroem / RBFSampler(n_components=2) refuse a y of the wrong length or with
                                     a NaN although y is ignored, then fit and transform to (2, 2)

Light: four to eight rows per fixture; serial.
"""
from std.math import isnan, nan
from native.libm_ref import exp, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_y2, pb_fit_codes, pb_fit_refusal, pb_fit_codes_refusal,
    pb_call, pb_call_refusal, pb_attr, pb_attr_refusal, pb_set_params, f64s, all_close, same_values, has_words,
    shown, close_to, pb_fit_y_rows_refusal, fl,
)

# XH: (0, 0), (1, 0), (0, 1), (2, 2); YH 0, 0, 1, 1; TH 0, 1, 2, 3; QH (0.5, 0.25), (2, 1.5)


def _xh() -> List[Float32]:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 2.0]
    return x^


def _qh() -> List[Float32]:
    var q: List[Float32] = [0.5, 0.25, 2.0, 1.5]
    return q^


def check_radius_hand_votes() raises:
    var a = 1.0 / sqrt(0.3125)
    var b = 1.0 / sqrt(0.8125)
    var metrics: List[String] = [String("minkowski"), String("manhattan"), String("chebyshev")]
    # (q0 class-0 probability, q0 regression) per metric, uniform then distance
    var p_uniform: List[Float64] = [2.0 / 3.0, 1.0, 2.0 / 3.0]
    var r_uniform: List[Float64] = [1.0, 0.5, 1.0]
    var p_distance: List[Float64] = [2.0 * a / (2.0 * a + b), 1.0, 0.75]
    var r_distance: List[Float64] = [(a + 2.0 * b) / (2.0 * a + b), 0.5, 0.875]
    var weights: List[String] = [String("uniform"), String("distance")]
    var codes: List[Int32] = [0, 0, 1, 1]
    var th: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var failures = Failures()
    for m in range(3):  # small-loop(three metrics)
        for w in range(2):  # small-loop(two weights)
            var p0 = p_uniform[m] if w == 0 else p_distance[m]
            var r0 = r_uniform[m] if w == 0 else r_distance[m]
            var label = metrics[m] + "/" + weights[w]
            failures.ran += 1
            try:
                var kw = Kw()
                kw.put_float(String("radius"), 1.0)
                kw.put_text(String("weights"), weights[w])
                kw.put_text(String("metric"), metrics[m])
                var clf = pb_new(String("RadiusNeighborsClassifier"), kw)
                try:
                    pb_fit_codes(clf, _xh(), 4, 2, codes, 2)
                    var proba = f64s(pb_call(clf, String("predict_proba"), _qh(), 2, 2)[0])
                    var want: List[Float64] = [p0, 1.0 - p0, 0.0, 1.0]
                    require(all_close(proba, want, 2e-6), "predict_proba " + shown(proba) + ", want " + shown(want))
                    var pred = f64s(pb_call(clf, String("predict"), _qh(), 2, 2)[0])
                    var want_pred: List[Float64] = [0.0 if p0 > 0.5 else 1.0, 1.0]
                    require(same_values(pred, want_pred), "predict " + shown(pred))
                finally:
                    pb_free(clf)
                var rkw = Kw()
                rkw.put_float(String("radius"), 1.0)
                rkw.put_text(String("weights"), weights[w])
                rkw.put_text(String("metric"), metrics[m])
                var reg = pb_new(String("RadiusNeighborsRegressor"), rkw)
                try:
                    pb_fit(reg, _xh(), 4, 2, th)
                    var r = f64s(pb_call(reg, String("predict"), _qh(), 2, 2)[0])
                    require(len(r) == 2 and close_to(r[0], r0, 2e-6 * max(1.0, abs(r0))) and close_to(r[1], 3.0, 6e-6),
                            "regressor predict " + shown(r) + ", want [" + String(r0) + ", 3]")
                finally:
                    pb_free(reg)
            except error:
                failures.note(label, error)
    failures.raise_if_any(String("radius hand votes"))


def check_radius_docstring_and_outliers() raises:
    var x4: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var y4: List[Int32] = [0, 0, 1, 1]
    var kw = Kw()
    kw.put_float(String("radius"), 1.0)
    var clf = pb_new(String("RadiusNeighborsClassifier"), kw)
    try:
        pb_fit_codes(clf, x4, 4, 1, y4, 2)
        var q: List[Float32] = [1.5]
        require(same_values(f64s(pb_call(clf, String("predict"), q, 1, 1)[0]), fl(0.0)), "predict([[1.5]]) is not 0")
        var one: List[Float32] = [1.0]
        var proba = f64s(pb_call(clf, String("predict_proba"), one, 1, 1)[0])
        require(all_close(proba, fl(2.0 / 3.0, 1.0 / 3.0), 1e-6), "predict_proba([[1]]) = " + shown(proba))
        var far: List[Float32] = [9.0]
        var said = pb_call_refusal(clf, String("predict"), far, 1, 1)
        require(has_words(said, "No neighbors found for test samples"), "a lonely point answered '" + said + "'")
    finally:
        pb_free(clf)
    var mf = Kw()
    mf.put_float(String("radius"), 1.0)
    mf.put_text(String("outlier_label"), String("most_frequent"))
    var clf2 = pb_new(String("RadiusNeighborsClassifier"), mf)
    try:
        pb_fit_codes(clf2, x4, 4, 1, y4, 2)
        var far2: List[Float32] = [9.0]
        var got = f64s(pb_call(clf2, String("predict"), far2, 1, 1)[0])
        require(same_values(got, fl(0.0)), "outlier_label='most_frequent' predicts " + shown(got))
    finally:
        pb_free(clf2)
    var rkw = Kw()
    rkw.put_float(String("radius"), 1.0)
    var reg = pb_new(String("RadiusNeighborsRegressor"), rkw)
    try:
        var t4: List[Float32] = [0.0, 0.0, 1.0, 1.0]
        pb_fit(reg, x4, 4, 1, t4)
        var mid: List[Float32] = [1.5]
        var r = f64s(pb_call(reg, String("predict"), mid, 1, 1)[0])
        require(all_close(r, fl(0.5), 1e-6), "the regressor predicts " + shown(r) + " at 1.5")
        var far3: List[Float32] = [9.0]
        var lonely = f64s(pb_call(reg, String("predict"), far3, 1, 1)[0])
        require(len(lonely) == 1 and isnan(lonely[0]), "the regressor's lonely point is " + shown(lonely))
    finally:
        pb_free(reg)


def check_radius_refusals() raises:
    var x4: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var y4: List[Int32] = [0, 0, 1, 1]
    var t4: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    var alg = Kw()
    alg.put_text(String("algorithm"), String("cover_tree"))
    var said = String("")
    try:
        var h = pb_new(String("RadiusNeighborsRegressor"), alg)
        said = pb_fit_refusal(h, x4, 4, 1, t4)
        pb_free(h)
    except error:
        said = String(error)
    require(has_words(said, "algorithm"), "algorithm='cover_tree' answered '" + said + "'")
    var cos = Kw()
    cos.put_text(String("metric"), String("cosine"))
    var said_cos = String("")
    try:
        var h2 = pb_new(String("RadiusNeighborsClassifier"), cos)
        said_cos = pb_fit_codes_refusal(h2, x4, 4, 1, y4, 2)
        pb_free(h2)
    except error:
        said_cos = String(error)
    require(said_cos.byte_length() > 0, "RadiusNeighborsClassifier(metric='cosine') was fitted")


def check_nearest_centroid_log_proba() raises:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.5, 0.5, 1.0, 4.0, 4.0, 5.0, 3.5, 4.5, 5.0]
    var codes: List[Int32] = [0, 0, 0, 1, 1, 1]
    var h = pb_new0(String("NearestCentroid"))
    try:
        pb_fit_codes(h, x, 6, 2, codes, 2)
        var proba = f64s(pb_call(h, String("predict_proba"), x, 6, 2)[0])
        var logp = f64s(pb_call(h, String("predict_log_proba"), x, 6, 2)[0])
        require(len(proba) == 12 and len(logp) == 12, "predict_proba / predict_log_proba are not (6, 2)")
        for i in range(12):  # small-loop(twelve probabilities)
            require(abs(exp(logp[i]) - proba[i]) <= 1e-7 + 3e-6 * abs(proba[i]), "exp(log proba)[" + String(i)
                    + "] = " + String(exp(logp[i])) + ", proba " + String(proba[i]))
    finally:
        pb_free(h)


def check_nearest_centroid_variance() raises:
    var kw = Kw()
    var priors: List[Float64] = [2.0, 1.0]
    kw.put_numbers(String("priors"), priors^)
    var h = pb_new(String("NearestCentroid"), kw)
    try:
        var ones = List[Float32](length=8, fill=Float32(1.0))
        var codes: List[Int32] = [0, 0, 1, 1]
        var said = pb_fit_codes_refusal(h, ones, 4, 2, codes, 2)
        require(has_words(said, "All features have zero variance"), "an all-ones X answered '" + said + "'")
        require(pb_attr_refusal(h, String("class_prior_")).byte_length() > 0, "class_prior_ published by a refused fit")
        require(pb_attr_refusal(h, String("centroids_")).byte_length() > 0, "centroids_ published by a refused fit")
    finally:
        pb_free(h)


def _points() -> List[Float32]:
    var x: List[Float32] = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0]
    return x^


def check_optics_min_samples() raises:
    var failures = Failures()
    for form in range(3):  # small-loop(the int 2, the float 2.0, the fraction 0.4)
        failures.ran += 1
        try:
            var kw = Kw()
            if form == 0:
                kw.put_int(String("min_samples"), 2)
            elif form == 1:
                kw.put_float(String("min_samples"), 2.0)
            else:
                kw.put_float(String("min_samples"), 0.4)
            kw.put_text(String("cluster_method"), String("dbscan"))
            kw.put_float(String("max_eps"), 2.0)
            kw.put_float(String("eps"), 1.1)
            var h = pb_new(String("OPTICS"), kw)
            try:
                pb_fit(h, _points(), 6, 1, List[Float32]())
                var labels = pb_attr(h, String("labels_"))
                require(same_values(labels, fl(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)), "labels_ " + shown(labels))
                var core = pb_attr(h, String("core_distances_"))
                require(same_values(core, fl(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)), "core_distances_ " + shown(core))
            finally:
                pb_free(h)
        except error:
            failures.note(String("min_samples form ") + String(form), error)
    failures.raise_if_any(String("OPTICS min_samples forms"))
    var seven = Kw()
    seven.put_int(String("min_samples"), 7)
    var h2 = pb_new(String("OPTICS"), seven)
    try:
        var said = pb_fit_refusal(h2, _points(), 6, 1, List[Float32]())
        require(has_words(said, "min_samples must be no greater"), "min_samples=7 on 6 rows answered '" + said + "'")
        require(pb_attr_refusal(h2, String("ordering_")).byte_length() > 0, "ordering_ published by a refused fit")
    finally:
        pb_free(h2)


def check_optics_dbscan_refit() raises:
    var kw = Kw()
    kw.put_int(String("min_samples"), 2)
    kw.put_int(String("min_cluster_size"), 2)
    kw.put_float(String("max_eps"), 2.0)
    var h = pb_new(String("OPTICS"), kw)
    try:
        pb_fit(h, _points(), 6, 1, List[Float32]())
        var change = Kw()
        change.put_text(String("cluster_method"), String("dbscan"))
        change.put_float(String("eps"), 1.1)
        pb_set_params(h, change)
        pb_fit(h, _points(), 6, 1, List[Float32]())
        var labels = pb_attr(h, String("labels_"))
        require(same_values(labels, fl(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)), "labels_ after the dbscan refit "
                + shown(labels))
    finally:
        pb_free(h)


def check_kernel_ridge_precomputed_multioutput() raises:
    var kw = Kw()
    kw.put_float(String("alpha"), 1.0)
    kw.put_text(String("kernel"), String("precomputed"))
    var h = pb_new(String("KernelRidge"), kw)
    try:
        var gram: List[Float32] = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]
        var y: List[Float32] = [2.0, 4.0, 3.0, 6.0, 4.0, 8.0]
        pb_fit_y2(h, gram, 3, 3, y, 2)
        var got = f64s(pb_call(h, String("predict"), gram, 3, 3)[0])
        var want: List[Float64] = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0]
        for i in range(6):  # small-loop(six values)
            require(len(got) == 6 and abs(got[i] - want[i]) <= 2e-6 + 2e-6 * abs(want[i]),
                    "KernelRidge(precomputed).predict = " + shown(got) + ", want " + shown(want))
    finally:
        pb_free(h)


def check_kernel_features_check_ignored_y() raises:
    var names: List[String] = [String("Nystroem"), String("RBFSampler")]
    var x: List[Float32] = [0.0, 1.0, 2.0, 1.0, 0.5, 0.0, 2.0, 2.0, 1.0, 0.5, 1.5, 0.25, 3.0, 0.0, 1.0, 1.0, 1.0, 2.0]
    var y: List[Float32] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    var failures = Failures()
    for n in range(2):  # small-loop(two kernel feature maps)
        failures.ran += 1
        try:
            var kw = Kw()
            kw.put_int(String("n_components"), 2)
            kw.put_int(String("random_state"), 0)
            var h = pb_new(names[n], kw)
            try:
                var short: List[Float32] = [0.0, 1.0]
                var said = pb_fit_y_rows_refusal(h, x, 6, 3, short)
                require(said.byte_length() > 0, "a y of 2 rows for 6 was admitted")
                var bad = y.copy()
                bad[0] = nan[DType.float32]()
                var said_nan = pb_fit_refusal(h, x, 6, 3, bad)
                require(said_nan.byte_length() > 0, "a NaN in the ignored y was admitted")
                pb_fit(h, x, 6, 3, y)
                var t = pb_call(h, String("transform"), x, 2, 3)
                require(t[0].rows == 2 and t[0].cols == 2, "transform of 2 rows is (" + String(t[0].rows) + ", "
                        + String(t[0].cols) + "), want (2, 2)")
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("kernel features check the ignored y"))


def run_checks() raises:
    var failures = Failures()
    var labels: List[String] = [
        String("radius_hand_votes"), String("radius_docstring_and_outliers"), String("radius_refusals"),
        String("nearest_centroid_log_proba"), String("nearest_centroid_variance"), String("optics_min_samples"),
        String("optics_dbscan_refit"), String("kernel_ridge_precomputed_multioutput"),
        String("kernel_features_check_ignored_y")]
    for i in range(len(labels)):  # small-loop(the family's checks)
        failures.ran += 1
        try:
            if i == 0:
                check_radius_hand_votes()
            elif i == 1:
                check_radius_docstring_and_outliers()
            elif i == 2:
                check_radius_refusals()
            elif i == 3:
                check_nearest_centroid_log_proba()
            elif i == 4:
                check_nearest_centroid_variance()
            elif i == 5:
                check_optics_min_samples()
            elif i == 6:
                check_optics_dbscan_refit()
            elif i == 7:
                check_kernel_ridge_precomputed_multioutput()
            else:
                check_kernel_features_check_ignored_y()
        except error:
            failures.note(labels[i], error)
    failures.raise_if_any(String("parity_b neighbors"))


def test_radius_hand_votes() raises:
    check_radius_hand_votes()


def test_radius_docstring_and_outliers() raises:
    check_radius_docstring_and_outliers()


def test_radius_refusals() raises:
    check_radius_refusals()


def test_nearest_centroid_log_proba() raises:
    check_nearest_centroid_log_proba()


def test_nearest_centroid_variance() raises:
    check_nearest_centroid_variance()


def test_optics_min_samples() raises:
    check_optics_min_samples()


def test_optics_dbscan_refit() raises:
    check_optics_dbscan_refit()


def test_kernel_ridge_precomputed_multioutput() raises:
    check_kernel_ridge_precomputed_multioutput()


def test_kernel_features_check_ignored_y() raises:
    check_kernel_features_check_ignored_y()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

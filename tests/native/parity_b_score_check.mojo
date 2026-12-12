# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_score_suite.mojo and its wrapper
# parity_b_score_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""SCORE IS THE METRIC OF THE ESTIMATOR'S OWN PREDICTIONS (lane checks-b, 2026-12-09): the old tests with no successor
check (parity-audit-E chunk 5: test_estimator_score_coverage_p1, test_estimator_score_p2), driven by name through the
core (checks/native_tests/parity_b_common.mojo). References are the definitions:

  check_regressor_score_is_r2        score(X, y) == R^2 = 1 - sum (y - p)^2 / sum (y - mean y)^2 of its own predict,
                                     to 1e-4 (float32 predictions, float64 sums here), for 13 regressors
  check_classifier_score_is_accuracy score(X, y) == the fraction of its own predict equal to y, to 1e-6, for 10
                                     classifiers
  check_score_refusals               score with 3 of the 4 fitted features refused naming features; score with y one
                                     row short refused; score on an unfitted state refused NotFittedError
  check_ridgecv                      RidgeCV(alphas=[0.1, 1, 10]) on y = X w (exact, no noise) picks alpha_ 0.1 and
                                     coef_ within 0.05 of w; a negative alpha and an empty alphas are refused naming
                                     alpha

Meta-estimators (AdaBoost, Bagging, Stacking) of the old lists are made with nested state handles and are not in
these tables. Light: 12-row fixtures; serial (states are made from one thread).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_codes, pb_call, pb_score, pb_score_codes,
    pb_score_refusal, pb_made_fit_refusal, pb_attr, f64s, has_words, shown,
)

comptime _N = 12
comptime _D = 4


def _x() -> List[Float32]:
    var x = List[Float32](length=_N * _D, fill=Float32(0.0))
    for i in range(_N):  # small-loop(fixture)
        for j in range(_D):  # small-loop(fixture)
            x[i * _D + j] = Float32((i * 7 + j * 5) % 11) * 0.25 - 1.0 + Float32(i % 3) * 0.5 * Float32(j + 1)
    return x^


def _y() -> List[Float32]:
    """y = 1.5 x0 - 2 x1 + 0.5 x3 + 1 + a small wiggle (so R^2 is below one for the nonlinear models too)."""
    var x = _x()
    var y = List[Float32](length=_N, fill=Float32(0.0))
    for i in range(_N):  # small-loop(fixture)
        y[i] = (Float32(1.5) * x[i * _D] - Float32(2.0) * x[i * _D + 1] + Float32(0.5) * x[i * _D + 3] + Float32(1.0)
                + Float32(0.1) * Float32((i * 3) % 5 - 2))
    return y^


def _codes() -> List[Int32]:
    var y = List[Int32](length=_N, fill=Int32(0))
    var x = _x()
    for i in range(_N):  # small-loop(fixture)
        y[i] = Int32(1) if x[i * _D] + x[i * _D + 1] > Float32(0.5) else Int32(0)
    y[0] = 1 - y[0]  # one label against the rule, so a classifier can miss
    return y^


def check_regressor_score_is_r2() raises:
    var names: List[String] = [
        String("LinearRegression"), String("Ridge"), String("Lasso"), String("ElasticNet"), String("BayesianRidge"),
        String("HuberRegressor"), String("KNeighborsRegressor"), String("DecisionTreeRegressor"),
        String("RandomForestRegressor"), String("ExtraTreesRegressor"), String("GradientBoostingRegressor"),
        String("SVR"), String("KernelRidge")]
    var x = _x()
    var y = _y()
    var mean = 0.0
    for i in range(_N):  # small-loop(fixture)
        mean += Float64(y[i])
    mean /= Float64(_N)
    var failures = Failures()
    for n in range(len(names)):  # small-loop(thirteen regressors)
        failures.ran += 1
        try:
            var h = pb_new0(names[n])
            try:
                pb_fit(h, x, _N, _D, y)
                var p = f64s(pb_call(h, String("predict"), x, _N, _D)[0])
                require(len(p) == _N, "predict answered " + String(len(p)) + " values")
                var ss_res = 0.0
                var ss_tot = 0.0
                for i in range(_N):  # small-loop(fixture)
                    ss_res += (Float64(y[i]) - p[i]) * (Float64(y[i]) - p[i])
                    ss_tot += (Float64(y[i]) - mean) * (Float64(y[i]) - mean)
                var r2 = 1.0 - ss_res / ss_tot
                var score = pb_score(h, x, _N, _D, y)
                require(abs(score - r2) <= 1e-4, "score " + String(score) + " is not R^2 " + String(r2)
                        + " of its own predictions")
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("regressor score is R^2"))


def check_classifier_score_is_accuracy() raises:
    var names: List[String] = [
        String("LogisticRegression"), String("KNeighborsClassifier"), String("DecisionTreeClassifier"),
        String("RandomForestClassifier"), String("ExtraTreesClassifier"), String("GradientBoostingClassifier"),
        String("LinearSVC"), String("SVC"), String("MLPClassifier"), String("NearestCentroid")]
    var x = _x()
    var codes = _codes()
    var failures = Failures()
    for n in range(len(names)):  # small-loop(ten classifiers)
        failures.ran += 1
        try:
            var h = pb_new0(names[n])
            try:
                pb_fit_codes(h, x, _N, _D, codes, 2)
                var p = f64s(pb_call(h, String("predict"), x, _N, _D)[0])
                require(len(p) == _N, "predict answered " + String(len(p)) + " values")
                var right = 0
                for i in range(_N):  # small-loop(fixture)
                    if p[i] == Float64(Int(codes[i])):
                        right += 1
                var acc = Float64(right) / Float64(_N)
                var score = pb_score_codes(h, x, _N, _D, codes)
                require(abs(score - acc) <= 1e-6, "score " + String(score) + " is not the accuracy " + String(acc)
                        + " of its own predictions " + shown(p))
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("classifier score is accuracy"))


def check_score_refusals() raises:
    var regressors: List[String] = [String("LinearRegression"), String("Ridge"), String("RandomForestRegressor"),
                                    String("KNeighborsRegressor")]
    var x = _x()
    var y = _y()
    var narrow = List[Float32](length=_N * 3, fill=Float32(0.5))
    var failures = Failures()
    for n in range(len(regressors)):  # small-loop(four regressors)
        failures.ran += 1
        try:
            var h = pb_new0(regressors[n])
            try:
                var early = pb_score_refusal(h, x, _N, _D, y, _N)
                require(early.startswith("NotFittedError"), "score before fit answered '" + early + "'")
                pb_fit(h, x, _N, _D, y)
                var wide = pb_score_refusal(h, narrow, _N, 3, y, _N)
                require(has_words(wide, "feature"), "score on 3 of 4 features answered '" + wide + "'")
                var short = pb_score_refusal(h, x, _N, _D, y, _N - 1)
                require(short.byte_length() > 0, "score with y one row short was answered")
            finally:
                pb_free(h)
        except error:
            failures.note(regressors[n], error)
    failures.raise_if_any(String("score refusals"))


def check_ridgecv() raises:
    var x = _x()
    var y = List[Float32](length=_N, fill=Float32(0.0))
    for i in range(_N):  # small-loop(fixture): y = X w exactly, w = (1.5, -2, 0, 0.5)
        y[i] = Float32(1.5) * x[i * _D] - Float32(2.0) * x[i * _D + 1] + Float32(0.5) * x[i * _D + 3]
    var kw = Kw()
    var alphas: List[Float64] = [0.1, 1.0, 10.0]
    kw.put_numbers(String("alphas"), alphas^)
    var h = pb_new(String("RidgeCV"), kw)
    try:
        pb_fit(h, x, _N, _D, y)
        var alpha = pb_attr(h, String("alpha_"))
        require(len(alpha) == 1 and abs(alpha[0] - 0.1) <= 1e-9, "RidgeCV.alpha_ = " + shown(alpha) + ", want 0.1")
        var coef = pb_attr(h, String("coef_"))
        var w: List[Float64] = [1.5, -2.0, 0.0, 0.5]
        require(len(coef) == _D, "RidgeCV.coef_ holds " + String(len(coef)) + " values")
        for j in range(_D):  # small-loop(four weights)
            require(abs(coef[j] - w[j]) <= 0.05, "coef_[" + String(j) + "] = " + String(coef[j]) + ", w is "
                    + String(w[j]))
    finally:
        pb_free(h)
    var negative = Kw()
    var bad: List[Float64] = [-1.0, 1.0]
    negative.put_numbers(String("alphas"), bad^)
    var said = pb_made_fit_refusal(String("RidgeCV"), negative, x, _N, _D, y)
    require(has_words(said, "alpha"), "alphas (-1, 1) answered '" + said + "'")
    var empty = Kw()
    empty.put_numbers(String("alphas"), List[Float64]())
    var said_empty = pb_made_fit_refusal(String("RidgeCV"), empty, x, _N, _D, y)
    require(has_words(said_empty, "alpha"), "alphas () answered '" + said_empty + "'")


def run_checks() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        check_regressor_score_is_r2()
    except error:
        failures.note(String("regressor_score_is_r2"), error)
    try:
        check_classifier_score_is_accuracy()
    except error:
        failures.note(String("classifier_score_is_accuracy"), error)
    try:
        check_score_refusals()
    except error:
        failures.note(String("score_refusals"), error)
    try:
        check_ridgecv()
    except error:
        failures.note(String("ridgecv"), error)
    failures.raise_if_any(String("parity_b score"))


def test_regressor_score_is_r2() raises:
    check_regressor_score_is_r2()


def test_classifier_score_is_accuracy() raises:
    check_classifier_score_is_accuracy()


def test_score_refusals() raises:
    check_score_refusals()


def test_ridgecv() raises:
    check_ridgecv()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

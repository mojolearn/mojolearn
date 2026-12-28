# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Conformal prediction, causal estimators and mixed models at the public boundary (lane checks-a run 3, 2026-12-09;
suite module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests
(archive/python-tests-disaster-20261209): python_capi/tests/test_parity_conformal.py, test_parity_causal.py,
test_parity_mixedmodels.py. Every expected value is the old test's hand-worked literal (restated beside the case);
functions through mojo_api/functions.mojo (the C entry's body), estimators by name.

    0  oR91 adaptive_conformal_interval(y=[1, 2, 0.5, 3], y_pred=0, confidence_level=0.5, gamma=0.1): intervals (4, 2,
       1), row 0 infinite both sides, rows 1-3 [-1, 1], [-2, 2], [-1, 1]; alpha [0.5, 0.55, ...]
    1  oR94 / oR95 conformalized_quantile_interval([0], [2], [3, 3.5, 1, 1], 0, 2, confidence_level=0.5,
       symmetric_correction=True) is (1, 2, 1) [-1, 3]; a list confidence_level refused "one float", calibration rows of
       other lengths refused "rows"
    2  oR96 / oR97 cross_conformal_interval([1, 2, 3, 4], oof [1.5, 2, 2, 5], folds [0, 0, 1, 1], mu [[10], [12]],
       confidence_level=0.5) is (1, 2, 1) [10, 13]; refused: folds [0, 0, 2, 1] "fold indices", method='base' without
       y_pred "y_pred", method='jackknife' "method", oof of 3 rows "rows"
    3  oR98 CrossConformalRegressor(LinearRegression, confidence_level=[0.8, 0.9], cv=4, random_state=0)
       .fit_conformalize(50 rows): folds_ and conformity_scores_ 50 each; predict_interval (10, 2, 2), the 0.9 interval
       contains the 0.8 one; predict == y_pred; aggregate_predictions='median' gives the same "plus" intervals; a second
       fit draws the same folds_
    4  oR99 / oR100 (identical library) SplitConformalRegressor / CrossConformalRegressor digest: refused before the
       fit, 64 hex digits after, unmoved by predict_interval / predict, moved by another conformalize set
    5  oR101 SplitConformalRegressor(a fitted LinearRegression, confidence_level=0.9, prefit=True).conformalize; fit is
       then refused naming prefit
    6  oR102 / oR103 SplitConformalClassifier(LogisticRegression, 0.8, prefit=False, conformity_score='aps',
       random_state=3): predict_set's sets are (5, 2, 1); conformity_score_params {'k': 1} refused naming
       include_last_label; a prefit classifier refuses conformalize labels outside classes_ naming classes_
    7  oR104 split_conformal_set refusals: class indices 3 and 0.5 ("class indices"), a calibration of other columns
       ("columns"), include_last_label='sometimes', k_reg=-1, lambda_reg=-0.1 (each named)
    8  oR105 regression_coverage_score([10.5, 3], split_conformal_interval([10, 0], [1, 2, 3, 4], [1.5, 2, 2, 5],
       confidence_level=[0.5, 0.9])) == [0.5, 0.5] and regression_mean_width_score of it == [2, 2]
    9  oR374 IPWEstimator().fit(None, T=[0, 1, 0, 1], Y=[1, 2, 3, 5], p=0.5): effect_ 1.5, mu1_ 3.5, mu0_ 2, stderr_
       sqrt(26) / 4 (rel 1e-14), n_kept_ 4, n_iter_ 0; horvitz_thompson stderr_ sqrt(147) / 4; att + horvitz_thompson
       stderr_ sqrt(90) / 4
    10 oR375 IPWEstimator(trim='crump') fitting its propensity on the 40-row fixed design: n_iter_ > 0, propensity_
       40 values, trim_bounds_[0] >= 0
    11 oR372 DRLearner().fit(Y, T, X) on the exact linear model x_i = ((3 i) mod 7) / 8 - 3/8, T_i = i mod 2, Y = 1 + 2
       x + (0.5 + x) T: ate_ 0.5 + 1/320, att_ 0.5 - 1/160 (abs 1e-4), coef_ [1], intercept_ 0.5, folds_ in {0, 1}, a
       second fit's pseudo_outcome_ the same bits; oR373 DRLearner(cv=3, random_state=4, Ridge(0.5), LogisticRegression(
       C=10)) on controls W only: n_features_in_ 0
    12 oR376 / oR377 NearestNeighborMatch(caliper=None, replace=True, shuffle=False).match(S7, T7): treated [1, 3, 6],
       control [4, 2, 2]; estimate_att 8/3 with stderr sqrt(7)/3; greedy without replacement control [4, 2, 5]; ratio 2
       control [4, 5, 2, 4, 2, 4]; refused: ratio 0, caliper -1, n_jobs 4, y of 3 values, a treatment 2
    13 oR378 SLearner on Y = 1 + 2 x + 0.5 T: effect 0.5 at every row (1e-4); TLearner, XLearner: effect 0.5 + x (1e-3)
    14 oR370 (identical library) LogisticRegressionPropensityModel digest unmoved by predict and the same for a second
       fit; IPWEstimator digest unmoved by conf_int; TLearner digest unmoved by effect, SLearner's another
    15 oR502 / oR503 GEE(1 + 2 x, [1, x], groups) params [1, 2] and fittedvalues the line (atol 1e-10) under
       independence / exchangeable / autoregressive; family 'binomial' on 0 / 1 data: scale 1, fitted means in (0, 1)
    16 oR504 GEE with text group labels: groups_ ['a', 'b', 'c']
    17 oR505 / oR506 / oR507 / oR508 MixedLM(Y, ones, groups) fe_params[0] == the grand mean 1.75 (1e-8); a random
       slope gives cov_re (2, 2) and random_effects (5, 2); MixedGLM(binomial) random_effects (5, 1), fitted means in
       (0, 1); refused: exog_vc, fit(method='bfgs'), family missing for MixedGLM
"""
from std.math import isinf, isnan
from checks.libm_ref import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, call, call_refusal, pseudo, fit_y, fit_refused, made, plain, predict64,
    same_f64, near_f64, linked_mode_name, head_f32,
)
from mojo_api.member import (
    Member, named_text, named_int, named_float, named_bool, named_none, named_array, named_texts, named_dict,
    f32_matrix, f32_vector, apply_float64, NamedOutputs,
)
from mojo_api.functions import FunctionArray, FunctionOutputs
from mojo_api.estimators_generated import (
    SplitConformalRegressor, CrossConformalRegressor, SplitConformalClassifier, GEE, MixedLM, MixedGLM,
)
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_F64, MEMBER_OP_PREDICT, MEMBER_CLASSES_GIVEN

comptime PARITY_STATS2_CASES = 18


def _arr(var values: List[Float64], rows: Int, cols: Int) raises -> FunctionArray:
    return FunctionArray.f64(values^, rows, cols)


def _fn(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
        var arrays: List[FunctionArray]) raises -> FunctionOutputs:
    return call(path, keys, values, array_keys, arrays)


def _fn_refused(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                var arrays: List[FunctionArray]) -> String:
    return call_refusal(path, keys, values, array_keys, arrays)


def _aci() raises:
    var ak: List[String] = ["y_true", "y_pred"]
    var arrays = List[FunctionArray]()
    arrays.append(_arr([1.0, 2.0, 0.5, 3.0], 4, 0))
    arrays.append(_arr([0.0, 0.0, 0.0, 0.0], 4, 0))
    var keys: List[String] = ["confidence_level", "gamma"]
    var values = List[SchemaValue]()
    values.append(named_float(0.5))
    values.append(named_float(0.1))
    var got = _fn(String("conformal.adaptive_conformal_interval"), keys, values, ak, arrays^)
    var iv = got.values[0].copy()
    var alpha = got.values[1].copy()
    require(len(iv) == 8 and len(alpha) == 4, "adaptive_conformal_interval is not (4, 2, 1) and (4,)")
    require(isinf(iv[0]) and isinf(iv[1]), "row 0's interval is not infinite on both sides")
    var want: List[Float64] = [-1.0, 1.0, -2.0, 2.0, -1.0, 1.0]
    for i in range(6):  # small-loop(rows 1-3)
        require(iv[2 + i] == want[i], "adaptive_conformal_interval row " + String(1 + i // 2) + " differs")
    require(alpha[0] == 0.5 and alpha[1] == 0.5 + 0.1 * 0.5, "alpha is not [0.5, 0.55, ...]")


def _cqr() raises:
    var ak: List[String] = ["y_pred_low", "y_pred_high", "y_conformalize", "y_pred_low_conformalize",
                            "y_pred_high_conformalize"]
    var arrays = List[FunctionArray]()
    arrays.append(_arr([0.0], 1, 0))
    arrays.append(_arr([2.0], 1, 0))
    arrays.append(_arr([3.0, 3.5, 1.0, 1.0], 4, 0))
    arrays.append(_arr([0.0, 0.0, 0.0, 0.0], 4, 0))
    arrays.append(_arr([2.0, 2.0, 2.0, 2.0], 4, 0))
    var keys: List[String] = ["confidence_level", "symmetric_correction"]
    var values = List[SchemaValue]()
    values.append(named_float(0.5))
    values.append(named_bool(True))
    var got = _fn(String("conformal.conformalized_quantile_interval"), keys, values, ak, arrays^)
    require(len(got.values[0]) == 2 and got.values[0][0] == -1.0 and got.values[0][1] == 3.0,
            "the symmetric CQR interval is not (1, 2, 1) [-1, 3]")
    var a2 = List[FunctionArray]()
    a2.append(_arr([0.0], 1, 0))
    a2.append(_arr([2.0], 1, 0))
    a2.append(_arr([3.0, 3.5, 1.0, 1.0], 4, 0))
    a2.append(_arr([0.0, 0.0, 0.0, 0.0], 4, 0))
    a2.append(_arr([2.0, 2.0, 2.0, 2.0], 4, 0))
    var levels: List[Float64] = [0.5, 0.8]
    expect_words(_fn_refused(String("conformal.conformalized_quantile_interval"), one_key("confidence_level"),
                             one_value(SchemaValue(levels^)), ak, a2^), "one float", "CQR with a list confidence_level")
    var a3 = List[FunctionArray]()
    a3.append(_arr([0.0], 1, 0))
    a3.append(_arr([2.0], 1, 0))
    a3.append(_arr([3.0, 3.5, 1.0, 1.0], 4, 0))
    a3.append(_arr([0.0, 0.0, 0.0], 3, 0))
    a3.append(_arr([2.0, 2.0, 2.0, 2.0], 4, 0))
    expect_words(_fn_refused(String("conformal.conformalized_quantile_interval"), List[String](), List[SchemaValue](),
                             ak, a3^), "rows", "CQR with calibration rows of other lengths")


def _cross_arrays(folds: List[Float64], oof_rows: Int) raises -> List[FunctionArray]:
    var arrays = List[FunctionArray]()
    arrays.append(_arr([1.0, 2.0, 3.0, 4.0], 4, 0))
    var oof: List[Float64] = [1.5, 2.0, 2.0, 5.0]
    var cut = List[Float64]()
    for i in range(oof_rows):  # small-loop(the oof rows)
        cut.append(oof[i])
    arrays.append(_arr(cut^, oof_rows, 0))
    arrays.append(_arr(folds.copy(), 4, 0))
    arrays.append(_arr([10.0, 12.0], 2, 1))
    return arrays^


def _cross() raises:
    var ak: List[String] = ["y_true", "y_pred_oof", "folds", "y_pred_folds"]
    var folds: List[Float64] = [0.0, 0.0, 1.0, 1.0]
    var got = _fn(String("conformal.cross_conformal_interval"), one_key("confidence_level"),
                  one_value(named_float(0.5)), ak, _cross_arrays(folds, 4))
    require(len(got.values[0]) == 2 and got.values[0][0] == 10.0 and got.values[0][1] == 13.0,
            "the plus interval is not (1, 2, 1) [10, 13]")
    var bad: List[Float64] = [0.0, 0.0, 2.0, 1.0]
    expect_words(_fn_refused(String("conformal.cross_conformal_interval"), List[String](), List[SchemaValue](), ak,
                             _cross_arrays(bad, 4)), "fold indices", "cross_conformal_interval with fold 2 of two")
    expect_words(_fn_refused(String("conformal.cross_conformal_interval"), one_key("method"), one_value(named_text("base")),
                             ak, _cross_arrays(folds, 4)), "y_pred", "method='base' without y_pred")
    expect_words(_fn_refused(String("conformal.cross_conformal_interval"), one_key("method"),
                             one_value(named_text("jackknife")), ak, _cross_arrays(folds, 4)), "method",
                 "method='jackknife'")
    expect_words(_fn_refused(String("conformal.cross_conformal_interval"), List[String](), List[SchemaValue](), ak,
                             _cross_arrays(folds, 3)), "rows", "an oof of 3 rows")


def _cv_data(n: Int) -> Tuple[List[Float32], List[Float32]]:
    """numpy.round(linspace(-1, 1, 2n).reshape(n, 2), 3); y = 2 x0 - x1 + 0.1 sin(i) (the old X_CV / YR_CV shape; a
    fixed curve, its exact values do not enter any expectation)."""
    var x = List[Float32](length=2 * n, fill=0.0)
    var y = List[Float32](length=n, fill=0.0)
    for i in range(2 * n):  # small-loop(fixture values)
        x[i] = Float32(-1.0 + 2.0 * Float64(i) / Float64(2 * n - 1))
    var s = pseudo(n, 80)
    for i in range(n):  # small-loop(fixture rows)
        y[i] = Float32(2.0 * Float64(x[i * 2]) - Float64(x[i * 2 + 1]) + 0.1 * Float64(s[i]))
    return (x^, y^)


struct HeldCcr(Movable):
    """CrossConformalRegressor(LinearRegression(), confidence_level=levels, cv=4, random_state=0) with its base."""

    var lr: Member
    var ccr: CrossConformalRegressor

    def __init__(out self, levels: List[Float64]) raises:
        self.lr = plain(String("LinearRegression"))
        var keys: List[String] = ["estimator", "confidence_level", "cv", "random_state"]
        var values = List[SchemaValue]()
        values.append(self.lr.estimator_value())
        values.append(SchemaValue(levels.copy()))
        values.append(named_int(4))
        values.append(named_int(0))
        self.ccr = CrossConformalRegressor(wrapped=Member(String("CrossConformalRegressor"), keys^, values^))


def _cross_regressor() raises:
    var data = _cv_data(60)
    var head = List[Float32]()
    var tail = List[Float32]()
    for i in range(100):  # small-loop(the first 50 rows)
        head.append(data[0][i])
    for i in range(100, 120):  # small-loop(the last 10 rows)
        tail.append(data[0][i])
    var y50 = List[Float32]()
    for i in range(50):  # small-loop(fixture rows)
        y50.append(data[1][i])
    var levels: List[Float64] = [0.8, 0.9]
    var held = HeldCcr(levels)
    ref ccr = held.ccr
    # (audit matlab-mojo: the generated method names its declared arrays X / y itself; the empty list's names last)
    # y one-dimensional (the old YR_CV's (50,)): f32_matrix(y, 50, 1) is the (50, 1) the conformal method refuses
    _ = ccr.fit_conformalize(f32_matrix(head, 50, 2, "X"), f32_vector(y50), List[MemberMatrix](), List[String]())
    require(len(ccr.folds_()) == 50 and len(ccr.conformity_scores_()) == 50, "folds_ / conformity_scores_ are not 50 long")
    var answer = ccr.predict_interval(f32_matrix(tail, 10, 2, "X"))
    var y_pred = answer.f64(answer.name_at(0))
    var iv = answer.f64(answer.name_at(1))
    require(len(iv) == 40, "predict_interval is not (10, 2, 2)")
    for r in range(10):  # small-loop(the query rows): [r, side, level], levels 0.8 then 0.9
        require(iv[r * 4 + 1] <= iv[r * 4 + 0] and iv[r * 4 + 3] >= iv[r * 4 + 2], "the 0.9 interval does not contain the 0.8 one")
    var p = ccr.predict(f32_matrix(tail, 10, 2, "X"))
    require(same_f64(p.f64(p.name_at(0)), y_pred), "predict differs from predict_interval's y_pred")
    var med_words = _words()  # (the `mut words` argument must be a variable)
    var med = ccr.member.call_admit(MEMBER_OP_PREDICT, 3, one_key("aggregate_predictions"), one_value(named_text("median")),
                                    _views1(f32_matrix(tail, 10, 2, "X")), _flags(2), med_words)
    require(same_f64(med.f64(med.name_at(1)), iv), "aggregate_predictions='median' moved the plus intervals")
    var again = HeldCcr(levels)
    _ = again.ccr.fit_conformalize(f32_matrix(head, 50, 2, "X"), f32_vector(y50), List[MemberMatrix](), List[String]())
    require(same_f64(again.ccr.folds_(), ccr.folds_()), "a second fit draws other folds_")
    _ = len(head)
    _ = len(tail)
    _ = len(y50)
    _ = held.lr.handle
    _ = again.lr.handle


def _views1(v: MemberMatrix) -> List[MemberMatrix]:
    var out = List[MemberMatrix]()
    out.append(v)
    return out^


def _flags(n: Int) -> List[Bool]:
    return List[Bool](length=n, fill=False)


def _words() -> List[Int64]:
    return List[Int64]()


def _digests() raises:
    if linked_mode_name() != "identical":
        return  # digest_ exists in identical mode only (the old test's gate)
    var x = List[Float32](length=40, fill=0.0)
    var y = List[Float32](length=20, fill=0.0)
    var step: List[Float32] = [0.25, -0.5, 0.0, 0.75]
    for i in range(40):  # small-loop(numpy.arange(40).reshape(20, 2))
        x[i] = Float32(i)
    for i in range(20):  # small-loop(fixture rows): x0 + 0.5 x1 + a tiled step
        y[i] = x[i * 2] + Float32(0.5) * x[i * 2 + 1] + step[i % 4]
    var lr = plain(String("LinearRegression"))
    var keys: List[String] = ["estimator", "confidence_level", "prefit"]
    var values = List[SchemaValue]()
    values.append(lr.estimator_value())
    values.append(named_float(0.8))
    values.append(named_bool(False))
    var scr = SplitConformalRegressor(wrapped=made(String("SplitConformalRegressor"), keys, values))
    var before = String("")
    try:
        before = scr.digest()
    except:
        before = String("")
    require(before.byte_length() == 0, "SplitConformalRegressor has a digest before its fit")
    # (audit matlab-mojo: the generated fit / conformalize name X_train / y_train / X_conformalize / y_conformalize
    # themselves; the params list's names last)
    # w31-pa (box run 0098 row 4): f32_matrix views exactly rows x cols values, so the leading rows are their own lists
    # (x10 / y10 / x3 / x4), and y is one-dimensional (f32_vector), as the old test's y[:10] was
    var x10 = head_f32(x, 20)
    var y10 = head_f32(y, 10)
    var x3 = head_f32(x, 6)
    var x4 = head_f32(x, 8)
    _ = scr.fit(f32_matrix(x10, 10, 2, "X"), f32_vector(y10), List[MemberMatrix](), List[String]())
    var xc = List[Float32]()
    var yc = List[Float32]()
    for i in range(20, 40):  # small-loop(rows 10-19)
        xc.append(x[i])
    for i in range(10, 20):  # small-loop(rows 10-19)
        yc.append(y[i])
    _ = scr.conformalize(f32_matrix(xc, 10, 2, "X"), f32_vector(yc), List[MemberMatrix](), List[String]())
    var first = scr.digest()
    require(first.byte_length() == 64, "the digest is not 64 hex digits")
    _ = scr.predict_interval(f32_matrix(x3, 3, 2, "X"))
    _ = scr.predict(f32_matrix(x3, 3, 2, "X"))
    require(scr.digest() == first, "a read-only call moved the digest")
    var other = SplitConformalRegressor(wrapped=Member(String("SplitConformalRegressor"), keys^, values^))
    _ = other.fit(f32_matrix(x10, 10, 2, "X"), f32_vector(y10), List[MemberMatrix](), List[String]())
    var xo = List[Float32]()
    var yo = List[Float32]()
    for i in range(24, 40):  # small-loop(rows 12-19)
        xo.append(x[i])
    for i in range(12, 20):  # small-loop(rows 12-19)
        yo.append(y[i])
    _ = other.conformalize(f32_matrix(xo, 8, 2, "X"), f32_vector(yo), List[MemberMatrix](), List[String]())
    require(other.digest() != first, "another conformalize set gives the same digest")
    var lr2 = plain(String("LinearRegression"))
    var kk: List[String] = ["estimator", "confidence_level", "cv", "random_state"]
    var kv = List[SchemaValue]()
    kv.append(lr2.estimator_value())
    kv.append(named_float(0.8))
    kv.append(named_int(3))
    kv.append(named_int(1))
    var ccr = CrossConformalRegressor(wrapped=Member(String("CrossConformalRegressor"), kk^, kv^))
    _ = ccr.fit_conformalize(f32_matrix(x, 20, 2, "X"), f32_vector(y), List[MemberMatrix](), List[String]())
    var cd = ccr.digest()
    _ = ccr.predict_interval(f32_matrix(x4, 4, 2, "X"))
    require(cd.byte_length() == 64 and ccr.digest() == cd, "CrossConformalRegressor's digest moved with a read")
    _ = len(x)
    _ = len(y)
    _ = len(x10)
    _ = len(y10)
    _ = len(x3)
    _ = len(x4)
    _ = len(xc)
    _ = len(yc)
    _ = len(xo)
    _ = len(yo)
    _ = lr.handle
    _ = lr2.handle


def _prefit() raises:
    var data = _cv_data(60)
    var y64 = List[Float64](capacity=60)
    for i in range(60):  # small-loop(fixture rows)
        y64.append(Float64(data[1][i]))
    var est = plain(String("LinearRegression"))
    var x30 = head_f32(data[0], 60)  # rows 0-29 (f32_matrix views exactly rows x cols values; box run 0098 row 5)
    fit_y(est, x30, 30, 2, y64, 30, 1)
    var keys: List[String] = ["estimator", "confidence_level"]
    var values = List[SchemaValue]()
    values.append(est.estimator_value())
    values.append(named_float(0.9))
    var scr = SplitConformalRegressor(wrapped=Member(String("SplitConformalRegressor"), keys^, values^))
    var xc = List[Float32]()
    var yc = List[Float32]()
    for i in range(60, 100):  # small-loop(rows 30-49)
        xc.append(data[0][i])
    for i in range(30, 50):  # small-loop(rows 30-49)
        yc.append(data[1][i])
    _ = scr.conformalize(f32_matrix(xc, 20, 2, "X"), f32_vector(yc), List[MemberMatrix](), List[String]())
    var problem = String("")
    try:
        _ = scr.fit(f32_matrix(xc, 20, 2, "X"), f32_vector(yc), List[MemberMatrix](), List[String]())
    except e:
        problem = String(e)
    expect_words(problem, "prefit", "SplitConformalRegressor(prefit=True).fit")
    _ = len(xc)
    _ = len(yc)
    _ = est.handle


def _classifier() raises:
    var data = _cv_data(60)
    var yc = List[Float32](length=60, fill=0.0)
    for i in range(60):  # small-loop(fixture rows)
        # Read both features into locals: two references into the same tuple element in one expression are an
        # invalidated interior reference for the compiler.
        var x0 = data[0][i * 2]
        var x1 = data[0][i * 2 + 1]
        yc[i] = Float32(1.0) if x0 + Float32(0.3) * x1 > Float32(0.0) else Float32(0.0)
    var even_x = List[Float32]()
    var even_y = List[Float32]()
    var odd_x = List[Float32]()
    var odd_y = List[Float32]()
    for i in range(60):  # small-loop(fixture rows)
        if i % 2 == 0:
            even_x.append(data[0][i * 2])
            even_x.append(data[0][i * 2 + 1])
            even_y.append(yc[i])
        else:
            odd_x.append(data[0][i * 2])
            odd_x.append(data[0][i * 2 + 1])
            odd_y.append(yc[i])
    var lr = plain(String("LogisticRegression"))
    var keys: List[String] = ["estimator", "confidence_level", "prefit", "conformity_score", "random_state"]
    var values = List[SchemaValue]()
    values.append(lr.estimator_value())
    values.append(named_float(0.8))
    values.append(named_bool(False))
    values.append(named_text("aps"))
    values.append(named_int(3))
    var scc = SplitConformalClassifier(wrapped=Member(String("SplitConformalClassifier"), keys^, values^))
    # w31-pa (box run 0098 row 6): y one-dimensional (f32_vector; the (n, 1) of f32_matrix is refused "must be
    # one-dimensional"), and the leading rows of X their own lists (f32_matrix views exactly rows x cols values)
    var x5 = head_f32(data[0], 10)
    var x4 = head_f32(data[0], 8)
    _ = scc.fit(f32_matrix(even_x, 30, 2, "X"), f32_vector(even_y), List[MemberMatrix](), List[String]())
    _ = scc.conformalize(f32_matrix(odd_x, 30, 2, "X"), f32_vector(odd_y), List[MemberMatrix](), List[String]())
    var sets = scc.predict_set(f32_matrix(x5, 5, 2, "X"))
    require(len(sets.f64(sets.name_at(1))) == 10, "predict_set's sets are not (5, 2, 1)")
    var kd: List[String] = ["k"]
    var vd: List[Float64] = [1.0]
    var problem = String("")
    try:
        var set_words = _words()  # (the `mut words` argument must be a variable)
        _ = scc.member.call_admit(MEMBER_OP_PREDICT, 3, one_key("conformity_score_params"), one_value(named_dict(kd, vd)),
                                  _views1(f32_matrix(x5, 5, 2, "X")), _flags(2), set_words)
    except e:
        problem = String(e)
    expect_words(problem, "include_last_label", "predict_set(conformity_score_params={'k': 1})")
    var fitted = plain(String("LogisticRegression"))
    var y64 = List[Float64](capacity=60)
    for i in range(60):  # small-loop(fixture rows)
        y64.append(Float64(yc[i]))
    fit_y(fitted, data[0], 60, 2, y64, 60, 1)
    var pk: List[String] = ["estimator", "confidence_level"]
    var pv = List[SchemaValue]()
    pv.append(fitted.estimator_value())
    pv.append(named_float(0.8))
    var pre = SplitConformalClassifier(wrapped=Member(String("SplitConformalClassifier"), pk^, pv^))
    var unknown: List[Float32] = [0.0, 1.0, 2.0, 0.0]
    var words = String("")
    try:
        _ = pre.conformalize(f32_matrix(x4, 4, 2, "X"), f32_vector(unknown), List[MemberMatrix](), List[String]())
    except e:
        words = String(e)
    expect_words(words, "classes_", "conformalize with a label outside classes_")
    _ = len(x5)
    _ = len(x4)
    _ = len(even_x)
    _ = len(even_y)
    _ = len(odd_x)
    _ = len(odd_y)
    _ = len(unknown)
    _ = lr.handle
    _ = fitted.handle


def _set_arrays(y_conf: List[Float64], cal_cols: Int) raises -> List[FunctionArray]:
    var arrays = List[FunctionArray]()
    arrays.append(_arr([0.5, 0.25, 0.25, 0.25, 0.25, 0.5], 2, 3))
    arrays.append(_arr(y_conf.copy(), 3, 0))
    if cal_cols == 3:
        arrays.append(_arr([0.5, 0.25, 0.25, 0.125, 0.625, 0.25, 0.75, 0.125, 0.125], 3, 3))
    else:
        arrays.append(_arr([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 3, 2))
    return arrays^


def _set_refusals() raises:
    var ak: List[String] = ["y_pred_proba", "y_conformalize", "y_pred_proba_conformalize"]
    var path = String("conformal.split_conformal_set")
    var three: List[Float64] = [1.0, 0.0, 3.0]
    expect_words(_fn_refused(path, List[String](), List[SchemaValue](), ak, _set_arrays(three, 3)), "class indices",
                 "split_conformal_set with class 3 of three")
    var half: List[Float64] = [1.0, 0.0, 0.5]
    expect_words(_fn_refused(path, List[String](), List[SchemaValue](), ak, _set_arrays(half, 3)), "class indices",
                 "split_conformal_set with class 0.5")
    var good: List[Float64] = [1.0, 0.0, 0.0]
    expect_words(_fn_refused(path, List[String](), List[SchemaValue](), ak, _set_arrays(good, 2)), "columns",
                 "split_conformal_set with a calibration of other columns")
    var k1: List[String] = ["conformity_score", "include_last_label"]
    var v1 = List[SchemaValue]()
    v1.append(named_text("aps"))
    v1.append(named_text("sometimes"))
    expect_words(_fn_refused(path, k1, v1, ak, _set_arrays(good, 3)), "include_last_label", "include_last_label='sometimes'")
    var k2: List[String] = ["conformity_score", "k_reg"]
    var v2 = List[SchemaValue]()
    v2.append(named_text("raps"))
    v2.append(named_int(-1))
    expect_words(_fn_refused(path, k2, v2, ak, _set_arrays(good, 3)), "k_reg", "k_reg=-1")
    var k3: List[String] = ["conformity_score", "lambda_reg"]
    var v3 = List[SchemaValue]()
    v3.append(named_text("raps"))
    v3.append(named_float(-0.1))
    expect_words(_fn_refused(path, k3, v3, ak, _set_arrays(good, 3)), "lambda_reg", "lambda_reg=-0.1")


def _metrics_read_back() raises:
    var ak: List[String] = ["y_pred", "y_conformalize", "y_pred_conformalize"]
    var arrays = List[FunctionArray]()
    arrays.append(_arr([10.0, 0.0], 2, 0))
    arrays.append(_arr([1.0, 2.0, 3.0, 4.0], 4, 0))
    arrays.append(_arr([1.5, 2.0, 2.0, 5.0], 4, 0))
    var levels: List[Float64] = [0.5, 0.9]
    var iv = _fn(String("conformal.split_conformal_interval"), one_key("confidence_level"), one_value(SchemaValue(levels^)),
                 ak, arrays^)
    var values = iv.values[0].copy()
    require(len(values) == 8, "split_conformal_interval is not (2, 2, 2)")
    var cover_arrays = List[FunctionArray]()
    cover_arrays.append(_arr([10.5, 3.0], 2, 0))
    var ivs = _arr(values.copy(), 2, 4)
    var three_d: List[Int64] = [2, 2, 2]
    ivs.shape = three_d^
    cover_arrays.append(ivs^)
    var ck: List[String] = ["y_true", "y_intervals"]
    var cover = _fn(String("conformal.regression_coverage_score"), List[String](), List[SchemaValue](), ck, cover_arrays^)
    var want: List[Float64] = [0.5, 0.5]
    require(same_f64(cover.values[0], want), "regression_coverage_score of the function's output is not [0.5, 0.5]")
    var width_arrays = List[FunctionArray]()
    var w = _arr(values^, 2, 4)
    var three_w: List[Int64] = [2, 2, 2]
    w.shape = three_w^
    width_arrays.append(w^)
    var width = _fn(String("conformal.regression_mean_width_score"), List[String](), List[SchemaValue](),
                    one_key("y_intervals"), width_arrays^)
    var want_w: List[Float64] = [2.0, 2.0]
    require(same_f64(width.values[0], want_w), "regression_mean_width_score of the function's output is not [2, 2]")


def _ipw(estimand: String, weighting: String) raises -> Member:
    var keys: List[String] = ["estimand", "weighting"]
    var values = List[SchemaValue]()
    values.append(named_text(estimand))
    values.append(named_text(weighting))
    var m = Member(String("IPWEstimator"), keys^, values^)
    var y: List[Float32] = [1.0, 2.0, 3.0, 5.0]
    var fk: List[String] = ["treatment", "p"]
    var fv = List[SchemaValue]()
    fv.append(named_array([0.0, 1.0, 0.0, 1.0], 0))
    fv.append(named_array([0.5, 0.5, 0.5, 0.5], 0))
    m.fit(MemberMatrix(), f32_matrix(y, 4, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN, fk, fv)
    _ = len(y)
    return m^


def _ipw_scores() raises:
    var hajek = _ipw(String("ate"), String("hajek"))
    require(hajek.attribute_float(String("effect_")) == 1.5, "IPW effect_ is not 1.5")
    require(hajek.attribute_float(String("mu1_")) == 3.5 and hajek.attribute_float(String("mu0_")) == 2.0,
            "IPW mu1_ / mu0_ are not 3.5 / 2")
    var se = hajek.attribute_float(String("stderr_"))
    require(abs(se - sqrt(26.0) / 4.0) <= 1e-14 * sqrt(26.0) / 4.0, "IPW stderr_ is not sqrt(26) / 4")
    require(hajek.attribute_int(String("n_kept_")) == 4 and hajek.attribute_int(String("n_iter_")) == 0,
            "IPW n_kept_ / n_iter_ are not 4 / 0")
    var ht = _ipw(String("ate"), String("horvitz_thompson"))
    var se_ht = ht.attribute_float(String("stderr_"))
    require(ht.attribute_float(String("effect_")) == 1.5 and abs(se_ht - sqrt(147.0) / 4.0) <= 1e-14 * sqrt(147.0) / 4.0,
            "horvitz_thompson stderr_ is not sqrt(147) / 4")
    var att = _ipw(String("att"), String("horvitz_thompson"))
    var se_att = att.attribute_float(String("stderr_"))
    require(att.attribute_float(String("effect_")) == 1.5 and abs(se_att - sqrt(90.0) / 4.0) <= 1e-14 * sqrt(90.0) / 4.0,
            "att horvitz_thompson stderr_ is not sqrt(90) / 4")


def _ipw_crump() raises:
    var n = 40
    var x = List[Float32](length=2 * n, fill=0.0)
    var t = List[Float64](length=n, fill=0.0)
    var y = List[Float32](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows): the old test's fixed design
        x[i * 2] = Float32(Float64((5 * i) % 11) / 5.0 - 1.0)
        x[i * 2 + 1] = Float32(Float64((7 * i) % 13) / 6.0 - 1.0)
        t[i] = 1.0 if x[i * 2] > Float32(0.0) else 0.0
        if i < 5:
            t[i] = 1.0 - t[i]
        y[i] = Float32(Float64(x[i * 2 + 1]) + 2.0 * t[i])
    var m = made(String("IPWEstimator"), one_key("trim"), one_value(named_text("crump")))
    m.fit(f32_matrix(x, n, 2, "X"), f32_matrix(y, n, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
          one_key("treatment"), one_value(named_array(t, 0)))
    _ = len(x)
    _ = len(y)
    require(m.attribute_int(String("n_iter_")) > 0, "a fitted propensity ran no iteration")
    require(len(m.attribute_as_f64(String("propensity_"))) == n, "propensity_ is not one per row")
    require(m.attribute_as_f64(String("trim_bounds_"))[0] >= 0.0, "trim_bounds_[0] is negative")


def _dr_data() -> Tuple[List[Float32], List[Float64], List[Float32]]:
    var x = List[Float32](length=40, fill=0.0)
    var t = List[Float64](length=40, fill=0.0)
    var y = List[Float32](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows)
        var xv = Float64((3 * i) % 7) / 8.0 - 0.375
        x[i] = Float32(xv)
        t[i] = Float64(i % 2)
        y[i] = Float32(1.0 + 2.0 * xv + (0.5 + xv) * t[i])
    return (x^, t^, y^)


def _dr() raises:
    var d = _dr_data()
    var a = plain(String("DRLearner"))
    a.fit(f32_matrix(d[0], 40, 1, "X"), f32_matrix(d[2], 40, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
          one_key("T"), one_value(named_array(d[1], 0)))
    require(abs(a.attribute_float(String("ate_")) - (0.5 + 1.0 / 320.0)) <= 1e-4, "DRLearner ate_ is not 0.5 + 1/320")
    require(abs(a.attribute_float(String("att_")) - (0.5 - 1.0 / 160.0)) <= 1e-4, "DRLearner att_ is not 0.5 - 1/160")
    var coef = a.attribute_as_f64(String("coef_"))
    require(len(coef) == 1 and abs(coef[0] - 1.0) <= 1e-4, "DRLearner coef_ is not [1]")
    require(abs(a.attribute_float(String("intercept_")) - 0.5) <= 1e-4, "DRLearner intercept_ is not 0.5")
    var folds = a.attribute_as_f64(String("folds_"))
    for i in range(len(folds)):  # small-loop(fixture rows)
        require(folds[i] == 0.0 or folds[i] == 1.0, "folds_ holds other than 0 / 1")
    var b = plain(String("DRLearner"))
    b.fit(f32_matrix(d[0], 40, 1, "X"), f32_matrix(d[2], 40, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
          one_key("T"), one_value(named_array(d[1], 0)))
    require(same_f64(b.attribute_as_f64(String("pseudo_outcome_")), a.attribute_as_f64(String("pseudo_outcome_"))),
            "a second DRLearner fit gives other pseudo_outcome_ bits")
    var ridge = made(String("Ridge"), one_key("alpha"), one_value(named_float(0.5)))
    var logit = made(String("LogisticRegression"), one_key("C"), one_value(named_float(10.0)))
    var keys: List[String] = ["cv", "random_state", "model_regression", "model_propensity"]
    var values = List[SchemaValue]()
    values.append(named_int(3))
    values.append(named_int(4))
    values.append(ridge.estimator_value())
    values.append(logit.estimator_value())
    var w = List[Float64](length=80, fill=0.0)
    var cs = pseudo(40, 81)
    for i in range(40):  # small-loop(fixture rows): [x, a fixed second control]
        w[i * 2] = Float64(d[0][i])
        w[i * 2 + 1] = Float64(cs[i])
    var c = Member(String("DRLearner"), keys^, values^)
    var fk: List[String] = ["T", "W"]
    var fv = List[SchemaValue]()
    fv.append(named_array(d[1], 0))
    fv.append(named_array(w, 2))
    c.fit(MemberMatrix(), f32_matrix(d[2], 40, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN, fk, fv)
    require(c.attribute_int(String("n_features_in_")) == 0, "a controls-only DRLearner has features")
    _ = len(d[0])
    _ = len(d[2])
    _ = ridge.handle
    _ = logit.handle


def _match_call(mut m: Member, query: Int, y: List[Float32]) raises -> NamedOutputs:
    var s: List[Float64] = [0.25, 0.5, 0.75, 0.625, 0.5, 0.5, 1.0]
    var t: List[Float64] = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    var ym = MemberMatrix()
    if len(y) > 0:
        ym = f32_matrix(y, len(y), 1, "y")
    var r = m.call_named(MEMBER_OP_PREDICT, query, MemberMatrix(Int(s.unsafe_ptr()), 7, 1, MEMBER_F64), ym, MemberMatrix(),
                         one_key("treatment"), one_value(named_array(t, 0)), MemberMatrix(), MemberMatrix())
    _ = len(s)
    _ = len(y)
    return r^


def _matcher(caliper_none: Bool, replace: Bool, ratio: Int) raises -> Member:
    var keys: List[String] = ["caliper", "replace", "shuffle", "ratio"]
    var values = List[SchemaValue]()
    values.append(named_none() if caliper_none else named_float(0.2))
    values.append(named_bool(replace))
    values.append(named_bool(False))
    values.append(named_int(ratio))
    return Member(String("NearestNeighborMatch"), keys^, values^)


def _matching() raises:
    var m = _matcher(True, True, 1)
    var pairs = _match_call(m, 1, List[Float32]())
    var treated: List[Float64] = [1.0, 3.0, 6.0]
    var control: List[Float64] = [4.0, 2.0, 2.0]
    require(same_f64(pairs.f64(pairs.name_at(0)), treated), "treated rows are not [1, 3, 6]")
    require(same_f64(pairs.f64(pairs.name_at(1)), control), "control rows are not [4, 2, 2]")
    var y7: List[Float32] = [0.0, 3.0, 1.0, 4.0, 2.0, 2.0, 5.0]
    var att = _match_call(m, 2, y7)
    var a = att.f64(att.name_at(0))[0]
    var se = att.f64(att.name_at(1))[0]
    require(abs(a - 8.0 / 3.0) <= 1e-15 * 8.0 / 3.0, "estimate_att is not 8/3")
    require(abs(se - sqrt(7.0) / 3.0) <= 1e-14 * sqrt(7.0) / 3.0, "the att stderr is not sqrt(7)/3")
    require(m.attribute_int(String("n_matched_")) == 3 and isinf(m.attribute_float(String("caliper_"))),
            "n_matched_ / caliper_ are not 3 / inf")
    var g = _matcher(True, False, 1)
    var greedy: List[Float64] = [4.0, 2.0, 5.0]
    var gp = _match_call(g, 1, List[Float32]())
    require(same_f64(gp.f64(gp.name_at(1)), greedy), "greedy matching without replacement is not [4, 2, 5]")
    var k = _matcher(True, True, 2)
    var two: List[Float64] = [4.0, 5.0, 2.0, 4.0, 2.0, 4.0]
    var kp = _match_call(k, 1, List[Float32]())
    require(same_f64(kp.f64(kp.name_at(1)), two), "ratio 2 matching is not [4, 5, 2, 4, 2, 4]")
    var settings: List[String] = ["ratio", "caliper", "n_jobs"]
    for which in range(3):  # small-loop(the three settings)
        var v = named_int(0) if which == 0 else (named_float(-1.0) if which == 1 else named_int(4))
        var problem = String("")
        try:
            var bad = Member(String("NearestNeighborMatch"), one_key(settings[which]), one_value(v^))
            _ = _match_call(bad, 1, List[Float32]())
        except e:
            problem = String(e)
        expect_words(problem, settings[which], "NearestNeighborMatch(" + settings[which] + ")")
    var short: List[Float32] = [0.0, 3.0, 1.0]
    var values_words = String("")
    try:
        var d = plain(String("NearestNeighborMatch"))
        _ = _match_call(d, 2, short)
    except e:
        values_words = String(e)
    require(values_words.byte_length() > 0, "estimate_att with y of 3 values was admitted")


def _learners() raises:
    var d = _dr_data()
    var ys = List[Float32](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows): a constant effect 0.5
        ys[i] = Float32(1.0 + 2.0 * Float64(d[0][i]) + 0.5 * d[1][i])
    var s = plain(String("SLearner"))
    s.fit(f32_matrix(d[0], 40, 1, "X"), f32_matrix(ys, 40, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
          one_key("T"), one_value(named_array(d[1], 0)))
    var se = s.call_named(MEMBER_OP_PREDICT, -1, f32_matrix(d[0], 40, 1, "X"), MemberMatrix(), MemberMatrix(),
                          List[String](), List[SchemaValue](), MemberMatrix(), MemberMatrix())
    var effect = se.f64(se.name_at(0))
    for i in range(40):  # small-loop(fixture rows)
        require(abs(effect[i] - 0.5) <= 1e-4, "SLearner's effect is not 0.5 at row " + String(i))
    var names: List[String] = ["TLearner", "XLearner"]
    for k in range(2):  # small-loop(the two learners)
        var m = plain(names[k])
        m.fit(f32_matrix(d[0], 40, 1, "X"), f32_matrix(d[2], 40, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
              one_key("T"), one_value(named_array(d[1], 0)))
        var r = m.call_named(MEMBER_OP_PREDICT, -1, f32_matrix(d[0], 40, 1, "X"), MemberMatrix(), MemberMatrix(),
                             List[String](), List[SchemaValue](), MemberMatrix(), MemberMatrix())
        var e = r.f64(r.name_at(0))
        for i in range(40):  # small-loop(fixture rows)
            require(abs(e[i] - (0.5 + Float64(d[0][i]))) <= 1e-3, names[k] + "'s effect is not 0.5 + x at row " + String(i))
    _ = len(d[0])
    _ = len(d[2])
    _ = len(ys)


def _causal_digests() raises:
    if linked_mode_name() != "identical":
        return  # digest_ exists in identical mode only (the old test's gate)
    var x8: List[Float32] = [0.0, 1.0, 1.0, 0.5, 2.0, -0.5, 3.0, 0.0, 0.5, 1.5, 2.5, -1.0, 1.5, 0.25, 3.5, 0.75]
    var t8: List[Float64] = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    var y8: List[Float32] = [1.0, 1.5, 3.0, 4.5, 0.5, 4.0, 2.0, 5.5]
    var pm = plain(String("LogisticRegressionPropensityModel"))
    fit_y(pm, x8, 8, 2, t8, 8, 1)
    var first = pm.digest()
    # w31-pa (box run 0098 row 14): the propensity model's methods answer in the call's RESULT (the core refuses a
    # caller-sized output for it: "read a RESULT"), so predict is read as named outputs, as TLearner's effect below
    _ = pm.call_named(MEMBER_OP_PREDICT, -1, f32_matrix(x8, 8, 2, "X"), MemberMatrix(), MemberMatrix(), List[String](),
                      List[SchemaValue](), MemberMatrix(), MemberMatrix())
    require(first.byte_length() == 64 and pm.digest() == first, "the propensity model's digest moved with predict")
    var pm2 = plain(String("LogisticRegressionPropensityModel"))
    fit_y(pm2, x8, 8, 2, t8, 8, 1)
    require(pm2.digest() == first, "a second propensity fit has another digest")
    var tl = plain(String("TLearner"))
    tl.fit(f32_matrix(x8, 8, 2, "X"), f32_matrix(y8, 8, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
           one_key("T"), one_value(named_array(t8, 0)))
    var before = tl.digest()
    _ = tl.call_named(MEMBER_OP_PREDICT, -1, f32_matrix(x8, 8, 2, "X"), MemberMatrix(), MemberMatrix(), List[String](),
                      List[SchemaValue](), MemberMatrix(), MemberMatrix())
    require(tl.digest() == before, "TLearner's digest moved with effect")
    var sl = plain(String("SLearner"))
    sl.fit(f32_matrix(x8, 8, 2, "X"), f32_matrix(y8, 8, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
           one_key("T"), one_value(named_array(t8, 0)))
    require(sl.digest() != before, "SLearner and TLearner have one digest")
    var ipw = _ipw(String("ate"), String("hajek"))
    var ib = ipw.digest()
    _ = ipw.call_named(MEMBER_OP_PREDICT, 1, MemberMatrix(), MemberMatrix(), MemberMatrix(), one_key("alpha"),
                       one_value(named_float(0.1)), MemberMatrix(), MemberMatrix())
    require(ipw.digest() == ib, "IPWEstimator's digest moved with conf_int")
    _ = len(x8)
    _ = len(y8)


def _mm_line() -> Tuple[List[Float64], List[Float64], List[Float64]]:
    var x1: List[Float64] = [0.0, 1.0, 2.0, 3.0, 0.5, 1.5, 2.5, 3.5, 1.0, 2.0, 0.0, 3.0]
    var exog = List[Float64](length=24, fill=1.0)
    var line = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        exog[i * 2 + 1] = x1[i]
        line[i] = 1.0 + 2.0 * x1[i]
    return (exog^, line^, x1^)


def _groups12() -> List[Float64]:
    var g: List[Float64] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    return g^


def _gee(endog: List[Float64], groups: SchemaValue, cov: String, family: String) raises -> Member:
    var d = _mm_line()
    var keys: List[String] = ["endog", "exog", "groups"]
    var values = List[SchemaValue]()
    values.append(named_array(endog, 0))
    values.append(named_array(d[0], 2))
    values.append(groups.copy())
    if cov.byte_length() > 0:
        keys.append(String("cov_struct"))
        values.append(named_text(cov))
    if family.byte_length() > 0:
        keys.append(String("family"))
        values.append(named_text(family))
    var m = Member(String("GEE"), keys^, values^)
    m.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    return m^


def _gee_cases() raises:
    var d = _mm_line()
    var covs: List[String] = ["", "independence", "exchangeable", "autoregressive"]
    for k in range(4):  # small-loop(the working correlations)
        var m = GEE(wrapped=_gee(d[1], named_array(_groups12(), 0), covs[k], String("")))
        var want: List[Float64] = [1.0, 2.0]
        require(near_f64(m.params(), want, 1e-10), "GEE(" + covs[k] + ") params are not [1, 2]")
        require(near_f64(m.fittedvalues(), d[1], 1e-10), "GEE(" + covs[k] + ") fittedvalues are not the line")
    var binary: List[Float64] = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var b = GEE(wrapped=_gee(binary, named_array(_groups12(), 0), String(""), String("binomial")))
    require(b.scale() == 1.0, "a binomial GEE's scale is not 1")
    var mu = b.fittedvalues()
    for i in range(12):  # small-loop(fixture rows)
        require(mu[i] > 0.0 and mu[i] < 1.0, "a binomial GEE's fitted mean is outside (0, 1)")


def _gee_text_groups() raises:
    var d = _mm_line()
    var labels: List[String] = ["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]
    var m = _gee(d[1], named_texts(labels), String(""), String(""))
    var got = m.attribute_texts(String("groups_"))
    require(len(got) == 3 and got[0] == "a" and got[1] == "b" and got[2] == "c", "groups_ is not ['a', 'b', 'c']")


def _mixed_y() -> List[Float64]:
    var effect: List[Float64] = [0.6, -0.4, 0.2, -0.7, 0.3]
    var tile: List[Float64] = [0.1, -0.15, 0.05, 0.0]
    var rep: List[Float64] = [0.0, 0.02, -0.03, 0.01, 0.0]
    var y = List[Float64](length=20, fill=0.0)
    for i in range(20):  # small-loop(fixture rows): 1 + 0.5 x + effect + wobble (the old test's Y)
        y[i] = 1.0 + 0.5 * Float64(i % 4) + effect[i // 4] + tile[i % 4] + rep[i // 4]
    return y^


def _mixed(name: String, endog: List[Float64], exog: List[Float64], cols: Int, extra_keys: List[String],
           extra_values: List[SchemaValue]) raises -> Member:
    var groups = List[Float64](length=20, fill=0.0)
    for i in range(20):  # small-loop(fixture rows)
        groups[i] = Float64(i // 4)
    var keys: List[String] = ["endog", "exog", "groups"]
    var values = List[SchemaValue]()
    values.append(named_array(endog, 0))
    values.append(named_array(exog, cols))
    values.append(named_array(groups, 0))
    for k in range(len(extra_keys)):  # small-loop(the extra settings)
        keys.append(extra_keys[k])
        values.append(extra_values[k].copy())
    return Member(name, keys^, values^)


def _mixed_cases() raises:
    var y = _mixed_y()
    var ones = List[Float64](length=20, fill=1.0)
    var grand = _mixed(String("MixedLM"), y, ones, 1, List[String](), List[SchemaValue]())
    grand.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    require(abs(grand.attribute_as_f64(String("fe_params"))[0] - 1.75) < 1e-8, "the balanced intercept is not 1.75")
    var exog = List[Float64](length=40, fill=1.0)
    for i in range(20):  # small-loop(fixture rows)
        exog[i * 2 + 1] = Float64(i % 4)
    var slope = _mixed(String("MixedLM"), y, exog, 2, one_key("exog_re"), one_value(named_array(exog, 2)))
    slope.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN, one_key("maxiter"),
              one_value(named_int(300)))
    require(len(slope.attribute_as_f64(String("cov_re"))) == 4, "a random slope's cov_re is not (2, 2)")
    require(len(slope.attribute_as_f64(String("random_effects"))) == 10, "a random slope's random_effects is not (5, 2)")
    var binary: List[Float64] = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
                                 0.0, 1.0, 1.0]
    var glmm = _mixed(String("MixedGLM"), binary, exog, 2, one_key("family"), one_value(named_text("binomial")))
    glmm.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    require(len(glmm.attribute_as_f64(String("random_effects"))) == 5, "MixedGLM random_effects is not (5, 1)")
    var mu = glmm.attribute_as_f64(String("fittedvalues"))
    for i in range(len(mu)):  # small-loop(fixture rows)
        require(mu[i] > 0.0 and mu[i] < 1.0, "a binomial MixedGLM's fitted mean is outside (0, 1)")
    var vc = String("")
    try:
        var m = _mixed(String("MixedLM"), y, exog, 2, one_key("exog_vc"), one_value(named_array(ones, 0)))
        m.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    except e:
        vc = String(e)
    expect_words(vc, "exog_vc", "MixedLM(exog_vc=...)")
    var method = String("")
    try:
        var m = _mixed(String("MixedLM"), y, exog, 2, List[String](), List[SchemaValue]())
        m.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN, one_key("method"),
              one_value(named_text("newton")))
    except e:
        method = String(e)
    expect_words(method, "method", "MixedLM.fit(method='newton')")
    var family = String("")
    try:
        var m = _mixed(String("MixedGLM"), binary, exog, 2, List[String](), List[SchemaValue]())
        m.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    except e:
        family = String(e)
    expect_words(family, "family", "MixedGLM without a family")


def stats2_case(which: Int) raises:
    if which == 0:
        _aci()
    elif which == 1:
        _cqr()
    elif which == 2:
        _cross()
    elif which == 3:
        _cross_regressor()
    elif which == 4:
        _digests()
    elif which == 5:
        _prefit()
    elif which == 6:
        _classifier()
    elif which == 7:
        _set_refusals()
    elif which == 8:
        _metrics_read_back()
    elif which == 9:
        _ipw_scores()
    elif which == 10:
        _ipw_crump()
    elif which == 11:
        _dr()
    elif which == 12:
        _matching()
    elif which == 13:
        _learners()
    elif which == 14:
        _causal_digests()
    elif which == 15:
        _gee_cases()
    elif which == 16:
        _gee_text_groups()
    else:
        _mixed_cases()


def run_checks() raises:
    check_cases_serial("parity_a stats2", PARITY_STATS2_CASES, stats2_case)


def test_conformal_causal_mixed_models() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

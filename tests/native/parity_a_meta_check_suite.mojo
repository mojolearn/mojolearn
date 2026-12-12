# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Meta-estimator and nested-member refusals at the public boundary (lane checks-a, 2026-12-09; suite module, no
`main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old test test_meta_boundary (python_capi/
tests/test_parity_meta.py, archive/python-tests-disaster-20261209): the rows the parity audit marked MISSING whose
behaviour the core has. Each case makes the states BY NAME (mojo_api/member.mojo `Member`, a nested estimator handed
as its ESTIMATOR value), fits, and compares the core's words: a refusal may come at construction or at fit (the
RFE admission runs at either), so `_made_and_fitted` reports the first.

    0  LinearDiscriminantAnalysis(n_components=0): scikit-learn's words "The 'n_components' parameter of
       LinearDiscriminantAnalysis must be an int in the range [1, inf) or None. Got 0 instead." (schema
       SCHEMA_TEXT_LINEARDISCRIMINANTANALYSIS_N_COMPONENTS_LOW)
    1  RFE(Cholesky): "TypeError: Cholesky.fit() takes 2 positional arguments but 3 were given"
       (model_selection/meta_admit_select.mojo `_rfe_leaf`: scikit-learn's RFE calls fit(X, y))
    2  RFE(AffinityPropagation(affinity='precomputed'), importance_getter='cluster_centers_'): "AttributeError:
       'AffinityPropagation' object has no attribute 'cluster_centers_'"
    3  RFE(MinCovDet(store_precision=False), importance_getter='precision_'): "AttributeError: 'NoneType' object
       has no attribute 'ndim'"
    4  DictionaryLearning(callback=<not None>): "NotImplementedError: callback is not carried" (schema refuse_text,
       core/schema/xdecomp.json)
    5  RFE(Ridge) with a NaN in y: refused naming NaN (the member's own words, never RFE's)
    6  RFE(LogisticRegression) with y one row short: "inconsistent numbers of samples: [12, 11]" before any fit
    7  OneHotEncoder(drop=[0]) on two features: "`drop` should have length equal to the number of features (2),
       got 1" (x_prep/prep_encode_onehot_run.mojo)
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from checks.native_tests.parity_a_public import expect_words, one_key, one_value, blobs_x, line_x, line_y
from mojo_api.member import Member, named_text, named_int, named_bool, named_array, f32_matrix
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F64, MEMBER_CLASSES_GIVEN
from std.math import nan

comptime PARITY_META_CASES = 8


def _made_and_fitted(estimator: String, keys: List[String], values: List[SchemaValue], x: List[Float32], rows: Int,
                     cols: Int, y: List[Float64], y_rows: Int) -> String:
    """The first refusal of making `estimator` by name and fitting it on (x, y) (y empty: X alone), "" when both
    run. y is handed AS GIVEN (MEMBER_CLASSES_GIVEN): the core routes it by the fit method's schema."""
    try:
        var m = Member(estimator, keys.copy(), values.copy())
        var ym = MemberMatrix()
        if len(y) > 0:
            ym = MemberMatrix(Int(y.unsafe_ptr()), y_rows, 1, MEMBER_F64)
        m.fit(f32_matrix(x, rows, cols, "X"), ym, MemberMatrix(), MEMBER_CLASSES_GIVEN)
        _ = len(y)  # viewed by the fit above (AGENTS.md part 6)
    except problem:
        return String(problem)
    return String("")


def _rfe_over(inner: String, inner_keys: List[String], inner_values: List[SchemaValue], getter: String, x: List[Float32],
              rows: Int, cols: Int, y: List[Float64], y_rows: Int) -> String:
    """RFE(estimator=<inner made by name>, importance_getter=getter) made and fitted: its first refusal."""
    try:
        var base = Member(inner, inner_keys.copy(), inner_values.copy())
        var keys: List[String] = ["estimator", "importance_getter"]
        var values = List[SchemaValue]()
        values.append(base.estimator_value())
        values.append(named_text(getter))
        var problem = _made_and_fitted(String("RFE"), keys, values, x, rows, cols, y, y_rows)
        _ = base.handle  # the nested base lives as long as the RFE that names it
        return problem^
    except problem:
        return String(problem)


def _labels(n: Int) -> List[Float64]:
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n // 2, n):  # small-loop(fixture rows)
        y[i] = 1.0
    return y^


def meta_case(unit: Int) raises:
    var x = blobs_x()
    var none_keys = List[String]()
    var none_values = List[SchemaValue]()
    if unit == 0:
        var codes = _labels(12)
        expect_words(_made_and_fitted(String("LinearDiscriminantAnalysis"), one_key("n_components"),
                                      one_value(named_int(0)), x, 12, 2, codes, 12),
                     "The 'n_components' parameter of LinearDiscriminantAnalysis must be an int in the range [1, inf) "
                     + "or None. Got 0 instead.", "LinearDiscriminantAnalysis(n_components=0)")
    elif unit == 1:
        expect_words(_rfe_over(String("Cholesky"), none_keys, none_values, String("auto"), x, 12, 2, line_y_12(), 12),
                     "Cholesky.fit() takes 2 positional arguments but 3 were given", "RFE(Cholesky)")
    elif unit == 2:
        expect_words(_rfe_over(String("AffinityPropagation"), one_key("affinity"), one_value(named_text("precomputed")),
                               String("cluster_centers_"), x, 12, 2, _labels(12), 12),
                     "'AffinityPropagation' object has no attribute 'cluster_centers_'",
                     "RFE(AffinityPropagation(affinity='precomputed'))")
    elif unit == 3:
        expect_words(_rfe_over(String("MinCovDet"), one_key("store_precision"), one_value(named_bool(False)),
                               String("precision_"), x, 12, 2, _labels(12), 12),
                     "'NoneType' object has no attribute 'ndim'", "RFE(MinCovDet(store_precision=False))")
    elif unit == 4:
        var empty = List[Float64]()
        expect_words(_made_and_fitted(String("DictionaryLearning"), one_key("callback"), one_value(named_text("cb")),
                                      x, 12, 2, empty, 0),
                     "callback is not carried", "DictionaryLearning(callback=...)")
    elif unit == 5:
        var y = line_y_12()
        y[3] = nan[DType.float64]()
        expect_words(_rfe_over(String("Ridge"), none_keys, none_values, String("auto"), x, 12, 2, y, 12), "NaN",
                     "RFE(Ridge) with a NaN in y")
    elif unit == 6:
        var short = _labels(12)
        expect_words(_rfe_over(String("LogisticRegression"), none_keys, none_values, String("auto"), x, 12, 2, short,
                               11),
                     "inconsistent numbers of samples", "RFE(LogisticRegression) with a short y")
    else:
        var drops: List[Float64] = [0.0]
        var codes = List[Float32](length=12, fill=0.0)
        for i in range(6):  # small-loop(fixture rows)
            codes[i * 2] = Float32(i % 3)
            codes[i * 2 + 1] = Float32(i % 2)
        var empty = List[Float64]()
        expect_words(_made_and_fitted(String("OneHotEncoder"), one_key("drop"), one_value(named_array(drops, 0)), codes,
                                      6, 2, empty, 0),
                     "`drop` should have length equal to the number of features (2), got 1", "OneHotEncoder(drop=[0])")


def line_y_12() -> List[Float64]:
    """A float64 regression target of 12 rows (y = 2 i - 3)."""
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = 2.0 * Float64(i) - 3.0
    return y^


def run_checks() raises:
    check_cases_serial("parity_a meta", PARITY_META_CASES, meta_case)


def test_meta_boundary() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
